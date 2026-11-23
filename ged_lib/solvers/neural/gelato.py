"""Gelato: GED via autoregressive neural combinatorial optimization.

Reference / upstream:
    Pellizzoni, P., Schulz, T., & Borgwardt, K. (2026).
    Gelato: Graph Edit Distance via Autoregressive Neural Combinatorial
    Optimization. ICLR 2026.
    https://github.com/BorgwardtLab/Gelato (MIT)

Faithful port of the upstream LinkGNN model (src/model.py), the matching
cost functions (src/utils.py), the sub-problem training instance generator
(src/subproblem_dataset.py + src/wl.py) and both inference procedures
(``simple_inference`` greedy, ``batch_ensemble_inference`` k-ensemble — the
evaluated protocol, upstream default k=32).

Differences from upstream, all behavioural no-ops:

- ``torch_scatter`` is replaced by native torch ops (``scatter_reduce_`` /
  ``index_add_``): this repo's neural extra only depends on torch +
  torch_geometric, and torch_scatter has no wheels for our torch/Windows
  combination. The replacements preserve torch_scatter's semantics
  (fill value 0 for empty groups in the max; first-occurrence argmax with
  the ``len(src)`` sentinel for empty groups, which upstream maps to -1).
- The joblib parallelism of the sub-problem generator is dropped
  (sequential generation; instance construction is unchanged).
- ``WeisfeilerLeman.run_exact`` (unused by training/inference) is omitted.

Input alphabet: upstream ``load_graphs(nomap=True)`` one-hot-encodes node
labels over a fixed 120-slot alphabet and edge labels over 6 slots, for
every dataset, so all upstream checkpoints expect input dims 120+2 / 6+1.
The port keeps the same fixed alphabet, which makes the checkpoints in the
upstream repo directly loadable via ``load_weights`` (label ids must match
the training data's integer labels — see ``label_map``).

The solver is an anytime UPPER BOUND: inference produces a complete
matching of the smaller graph's nodes and ``matching_cost`` computes the
true induced edit cost (unit node/edge costs, weights ``node_cost`` /
``edge_cost`` — upstream defaults 1.0/1.0).

Training (via GEDTrainer, which delegates to ``build_gelato_training_
instances`` here) follows the upstream protocol: sub-problems sampled by
masking random subsets of an optimal matching, positives = the remaining
optimal pairs, negatives = candidate pairs in different WL orbits
(5 WL iterations over one-hot + source/target tags + 6-dim random-walk
diagonal features), BCE-with-logits with pos_weight = #neg/#pos, AdamW
(lr 1e-3, weight decay 0), batch of sub-problem instances.
"""

import random

import torch
import torch.nn as nn
from torch_geometric.data import Data, Batch
from torch_geometric.nn import GINEConv
from torch_geometric.utils import unbatch

from ged_lib.solvers import register_solver
from ged_lib.solvers.neural.data_adapter import resolve_label
from ged_lib.solvers.neural.models import NeuralGEDSolver


# --------------------------------------------------------------------- #
# Native replacements for torch_scatter (see module docstring).
# --------------------------------------------------------------------- #


def _scatter_max_nonneg(src: torch.Tensor, index: torch.Tensor, dim_size: int):
    """torch_scatter.scatter_max(src, index, dim=0, dim_size)[0] for src >= 0.

    Zeros-init ``scatter_reduce_`` with ``include_self=True``: the max of a
    non-empty group is unaffected by the 0 seed (values are >= 0) and empty
    groups keep the torch_scatter fill value 0.
    """
    out = torch.zeros(dim_size, dtype=src.dtype, device=src.device)
    if src.numel():
        out.scatter_reduce_(0, index, src, reduce="amax", include_self=True)
    return out


def _scatter_argmax_first(src: torch.Tensor, index: torch.Tensor, dim_size: int):
    """Per-group argmax (torch_scatter.scatter_max(...)[1] equivalent).

    Ties resolve to the first occurrence. Empty groups get the sentinel
    ``src.numel()`` — the same value upstream compares against to map
    missing groups to -1.
    """
    n = src.numel()
    argmax = torch.full((dim_size,), n, dtype=torch.long, device=src.device)
    if n == 0:
        return argmax
    group_max = torch.full(
        (dim_size,), -float("inf"), dtype=src.dtype, device=src.device
    )
    group_max.scatter_reduce_(0, index, src, reduce="amax", include_self=True)
    pos = torch.arange(n, device=src.device)
    pos_key = torch.where(src >= group_max[index], pos, torch.full_like(pos, n))
    argmax.scatter_reduce_(0, index, pos_key, reduce="amin", include_self=True)
    return argmax


# --------------------------------------------------------------------- #
# Weisfeiler-Leman hashing (src/wl.py, run() only).
# --------------------------------------------------------------------- #


def _mash(input: torch.Tensor, modulo: int = 1000000007) -> torch.Tensor:
    output = torch.sum(
        input
        * torch.tensor(
            [2 ** ((input.shape[1] - 1 - i) % 57) for i in range(input.shape[1])]
        ),
        dim=1,
        dtype=torch.int64,
    )
    return output % modulo


def _mix(x: torch.Tensor) -> torch.Tensor:
    return ((x >> 16) ^ x) * torch.tensor(0x119DE1F3, dtype=torch.int64, device=x.device)


class WeisfeilerLeman:
    """1-WL color refinement with integer hashing (upstream src/wl.py)."""

    def __init__(self, num_iterations: int = 3):
        self.num_iterations = num_iterations

    def run(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor):
        n = x.size(0)
        labels = _mash(x)
        edge_labels = _mash(edge_attr)

        src, dst = edge_index
        for _ in range(self.num_iterations):
            edge_values = _mix(labels[src] + _mix(edge_labels))
            signatures = torch.zeros(
                n, dtype=torch.int64, device=x.device
            ).index_add_(0, dst, edge_values)
            labels = _mix(signatures) + labels

        return labels


# --------------------------------------------------------------------- #
# Matching edit cost (src/utils.py: matching_cost / ensemble_matching_cost)
# --------------------------------------------------------------------- #


def matching_cost(g1: Data, g2: Data, matching: torch.Tensor, node_cost, edge_cost):
    """True induced edit cost of a node matching (unit substitution costs).

    ``matching[u] = v >= 0`` maps g1 node u to g2 node v; ``v < 0`` deletes u.
    Unmatched g2 nodes are inserted. Edge ops follow from the mapped adjacency
    (an edge is preserved iff its image exists; attribute differences are
    relabelings). With unit costs this is a certified GED upper bound.
    """
    device = g1.x.device

    # node ops
    mask = matching >= 0
    g1_feats = g1.x[mask]
    g2_feats = g2.x[matching[mask]]
    node_rel_ops = (g1_feats != g2_feats).any(dim=1).sum().item()
    node_del_ops = g1.x.size(0) - g1_feats.size(0)
    node_ins_ops = g2.x.size(0) - g2_feats.size(0)

    # edge ops
    n = g2.x.size(0)
    adjm = torch.zeros((n, n), dtype=bool, device=device)
    attr = torch.zeros((n, n, g2.edge_attr.size(1)), dtype=g2.edge_attr.dtype, device=device)
    idx = g2.edge_index[0] * n + g2.edge_index[1]
    adjm.view(-1)[idx] = True
    attr.view(n * n, -1)[idx] = g2.edge_attr
    matched_index = matching[g1.edge_index]
    adjm = adjm[matched_index[0], matched_index[1]]
    attr = attr[matched_index[0], matched_index[1]]
    attr = attr[adjm]

    num_adj_matches = adjm.sum().item()
    edge_del_ops = (g1.edge_index.size(1) - num_adj_matches) // 2
    edge_ins_ops = (g2.edge_index.size(1) - num_adj_matches) // 2
    edge_rel_ops = (g1.edge_attr[adjm] != attr).any(dim=1).sum().item() // 2

    return (
        node_cost * (node_del_ops + node_ins_ops + node_rel_ops)
        + edge_cost * (edge_del_ops + edge_ins_ops + edge_rel_ops)
    )


def ensemble_matching_cost(
    g1: Data, g2: Data, matchings: torch.Tensor, node_cost, edge_cost
) -> torch.Tensor:
    """Vectorized matching_cost over a batch of ``matchings`` (B, n1)."""
    device = g1.x.device

    b = matchings.size(0)

    mask = matchings >= 0  # (B, n1)
    matchings_clamped = matchings.clamp(min=0)

    # -------- Node operations (vectorized over batch) --------
    g1_x_exp = g1.x.unsqueeze(0).expand(b, -1, -1)
    g2_x_mapped = g2.x[matchings_clamped]

    node_diff_any = (g1_x_exp != g2_x_mapped).any(dim=2)  # (B, n1)
    node_rel_ops = (node_diff_any & mask).sum(dim=1)
    node_del_ops = (~mask).sum(dim=1)
    node_ins_ops = g2.x.size(0) - mask.sum(dim=1)

    # -------- Edge operations (vectorized over batch) --------
    e1 = g1.edge_index.size(1)

    n2 = g2.x.size(0)
    adjm = torch.zeros((n2, n2), dtype=torch.bool, device=device)
    attr = torch.zeros((n2, n2, g2.edge_attr.size(1)), dtype=g2.edge_attr.dtype, device=device)

    idx = g2.edge_index[0] * n2 + g2.edge_index[1]
    adjm.view(-1)[idx] = True
    attr.view(n2 * n2, -1)[idx] = g2.edge_attr

    e_u = g1.edge_index[0]
    e_v = g1.edge_index[1]

    matched_u = matchings_clamped[:, e_u]  # (B, E1)
    matched_v = matchings_clamped[:, e_v]  # (B, E1)
    valid_edge_mask = mask[:, e_u] & mask[:, e_v]  # (B, E1)
    flat_idx = matched_u * n2 + matched_v  # (B, E1)

    adjm_flat = adjm.view(-1)
    attr_flat = attr.view(n2 * n2, -1)

    adj_exists = adjm_flat[flat_idx] & valid_edge_mask  # (B, E1)
    num_adj_matches = adj_exists.sum(dim=1)  # (B,)

    edge_del_ops = (e1 - num_adj_matches) // 2
    edge_ins_ops = (g2.edge_index.size(1) - num_adj_matches) // 2

    g2_edge_attrs_mapped = attr_flat[flat_idx]
    g1_edge_attr_exp = g1.edge_attr.unsqueeze(0).expand(b, -1, -1)

    edge_diff_any = (g1_edge_attr_exp != g2_edge_attrs_mapped).any(dim=2)
    edge_rel_ops = (edge_diff_any & adj_exists).sum(dim=1) // 2

    costs = node_cost * (node_del_ops + node_ins_ops + node_rel_ops).to(torch.float) + (
        edge_cost * (edge_del_ops + edge_ins_ops + edge_rel_ops).to(torch.float)
    )

    return costs


# --------------------------------------------------------------------- #
# LinkGNN model + autoregressive inference (src/model.py)
# --------------------------------------------------------------------- #


class LinkGNN(nn.Module):
    """Upstream LinkGNN: GINE encoder over merged source+target+dummy graphs
    with a link-prediction head on candidate (source, target) node pairs."""

    def __init__(self, num_node_labels, num_edge_labels, hidden_dim, num_layers, nc, ec):
        super().__init__()
        self.num_node_labels = num_node_labels
        self.num_edge_labels = num_edge_labels
        self.hidden_dim = hidden_dim

        self.embed = nn.Linear(num_node_labels, hidden_dim)
        self.layers = nn.ModuleList()
        self.bns = nn.ModuleList()
        for _ in range(num_layers):
            nn_seq = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.layers.append(GINEConv(nn_seq, edge_dim=num_edge_labels))
            self.bns.append(nn.BatchNorm1d(hidden_dim))
        self.out_head = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.nc = nc  # node costs
        self.ec = ec  # edge costs

    def forward(self, batch):
        x, edge_index, edge_attr = (
            batch.x.float(),
            batch.edge_index.long(),
            batch.edge_attr.float(),
        )
        # apply GINE layers
        x = self.embed(x)
        for conv, bn in zip(self.layers, self.bns):
            x_upd = conv(x, edge_index, edge_attr)
            x_upd = bn(x_upd)
            x_upd = torch.relu(x_upd)
            x = x_upd + x

        src, dst = batch.edge_label_index.long()
        out = torch.cat([x[src], x[dst]], dim=1)
        out = self.out_head(out)  # logits
        return out.view(-1)

    def batch_ensemble_inference(self, sources_, targets_, k=1):
        """k-ensemble autoregressive inference (upstream evaluation path).

        Returns a list of matchings (one per pair), each the argmin-cost
        member of the k candidate greedy matchings.
        """
        device = next(self.parameters()).device
        b = len(sources_)
        n_s_l, n_t_l = [None for _ in range(b)], [None for _ in range(b)]
        matching_l, unmatched_s_l, unmatched_t_l = (
            [None for _ in range(b)],
            [None for _ in range(b)],
            [None for _ in range(b)],
        )
        instance_l = [None for _ in range(b)]
        for i in range(b):
            source = sources_[i].clone()
            target = targets_[i].clone()
            n_s, n_t = source.x.shape[0], target.x.shape[0]
            n_s_l[i] = n_s
            n_t_l[i] = n_t
            matching = torch.full((k, n_s), -2, device=device)
            unmatched_s = torch.ones((k, n_s), dtype=bool, device=device)
            unmatched_t = torch.ones((k, n_t), dtype=bool, device=device)
            matching_l[i] = matching
            unmatched_s_l[i] = unmatched_s
            unmatched_t_l[i] = unmatched_t
            dummy = torch.zeros((1, source.x.shape[1]), device=device)
            x = torch.cat([source.x, target.x, dummy], dim=0).float()
            edge_index = torch.cat([source.edge_index, target.edge_index + n_s], dim=1).long()
            edge_attr = torch.cat([source.edge_attr, target.edge_attr], dim=0).float()
            edge_attr = torch.cat([edge_attr, torch.zeros((edge_attr.shape[0], 1), device=device)], dim=1)
            m_feat = torch.zeros(((n_s + n_t + 1), 2), device=device)
            m_feat[:n_s, 0] = 1
            m_feat[n_s:-1, 1] = 1
            x = torch.cat([x, m_feat], dim=1)
            edge_label_index = torch.cartesian_prod(
                torch.arange(n_s, device=device), torch.arange(n_t, device=device) + n_s
            ).t()
            instance = Data(
                x=x,
                edge_index=edge_index,
                edge_attr=edge_attr,
                edge_label_index=edge_label_index,
            )
            instance_l[i] = instance
        instance = Batch.from_data_list(instance_l, follow_batch=["edge_label_index"])
        preds = self.forward(instance.to(device)).cpu()
        preds_l = unbatch(preds, instance.edge_label_index_batch)
        batchs = []
        node_offsets = torch.zeros(b * k, device=device, dtype=int)
        prev_offset = 0
        for i in range(b):
            n_s = n_s_l[i]
            n_t = n_t_l[i]
            matching = matching_l[i]
            unmatched_s = unmatched_s_l[i]
            unmatched_t = unmatched_t_l[i]
            preds = preds_l[i].clone()
            instance = instance_l[i]
            batchs.append(
                i * k + torch.arange(k, device=device).repeat_interleave((n_s + n_t + 1))
            )
            node_offsets[i * k : (i + 1) * k] = prev_offset + (n_s + n_t + 1) * torch.arange(
                k, device=device, dtype=int
            )
            prev_offset = node_offsets[(i + 1) * k - 1] + (n_s + n_t + 1)
            psorted, sorted_pred_ids = torch.sort(preds, descending=True, stable=True)
            change_mask = torch.ones(preds.shape[0], device=device, dtype=torch.bool)
            change_mask[1:] = psorted[:-1] - psorted[1:] > 1e-3
            group_positions = torch.nonzero(change_mask, as_tuple=False).view(-1)
            idxs = torch.zeros(k, dtype=int, device=device)
            idxs[: min(k, group_positions.shape[0])] = group_positions[: min(k, group_positions.shape[0])]
            idxs = sorted_pred_ids[idxs]
            u = instance.edge_label_index[0][idxs]
            v = instance.edge_label_index[1][idxs] - n_s
            rows = torch.arange(k, device=device, dtype=torch.long)
            uu = (u + (n_s + n_t + 1) * rows).long()
            vv = (v + (n_s + n_t + 1) * rows + n_s).long()
            unmatched_s[rows, u] = False
            unmatched_t[rows, v] = False
            matching[rows, u] = v
            xs = instance.x.repeat(k, 1)
            edge_indexes = instance.edge_index.repeat(1, k) + torch.arange(k, device=device).repeat_interleave(
                instance.edge_index.shape[1]
            ) * (n_s + n_t + 1)
            edge_attrs = instance.edge_attr.repeat(k, 1)
            new_edge_index = torch.zeros((2, 2 * k), device=device, dtype=torch.long)
            new_edge_attr = torch.zeros((2 * k, edge_attrs.shape[1]), device=device)
            new_edge_attr[:, -1] = 1
            new_edge_index[:, :k] = torch.stack([uu, vv], dim=0)
            new_edge_index[:, k:] = torch.stack([vv, uu], dim=0)
            edge_indexes = torch.cat([edge_indexes, new_edge_index], dim=-1)
            edge_attrs = torch.cat([edge_attrs, new_edge_attr], dim=0)
            matching_index = torch.stack([uu, vv], dim=0)
            unmatched = torch.cat(
                [unmatched_s, unmatched_t, torch.zeros((k, 1))], dim=-1
            ).view(-1)
            assert unmatched.shape[0] == xs.shape[0]
            instance = Data(
                x=xs,
                edge_index=edge_indexes,
                edge_attr=edge_attrs,
                edge_label_index=edge_label_index,
                matching_index=matching_index,
                unmatched=unmatched,
            )
            instance_l[i] = instance
        n_s_max = max(n_s_l)
        batchs = torch.cat(batchs).to(device)
        instance = Batch.from_data_list(instance_l).to(device)
        n_s_tensor = torch.tensor(n_s_l, device=device, dtype=torch.long)
        n_t_tensor = torch.tensor(n_t_l, device=device, dtype=torch.long)
        unmatched_s_tensor = torch.zeros((b, k, n_s_max), dtype=bool, device=device)
        unmatched_t_tensor = torch.zeros((b, k, max(n_t_l)), dtype=bool, device=device)
        matching = torch.full((b, k, n_s_max), -2, device=device, dtype=torch.long)
        for i in range(b):
            n_s = n_s_l[i]
            n_t = n_t_l[i]
            unmatched_s_tensor[i, :, :n_s] = unmatched_s_l[i]
            unmatched_t_tensor[i, :, :n_t] = unmatched_t_l[i]
            matching[i, :, :n_s] = matching_l[i]
        node_offsets = node_offsets.to(device)
        for step in range(n_s_max - 1):
            has_unmatched_neigh = (
                _scatter_max_nonneg(
                    instance.unmatched[instance.edge_index[1]].float(),
                    instance.edge_index[0],
                    instance.x.shape[0],
                ).to(torch.bool)
            )
            has_unmatched_neigh = has_unmatched_neigh | instance.unmatched.to(torch.bool)
            s_idx, t_idx = instance.matching_index
            self_and_match_have_unmatched_neigh = has_unmatched_neigh[s_idx] & has_unmatched_neigh[t_idx]
            mask = has_unmatched_neigh
            mask[s_idx] = self_and_match_have_unmatched_neigh
            mask[t_idx] = self_and_match_have_unmatched_neigh
            src, dst = instance.edge_index
            keep = mask[src] & mask[dst]
            instance.edge_index = instance.edge_index[:, keep]
            instance.edge_attr = instance.edge_attr[keep]
            b_idx, k_idx, i_idx, j_idx = (
                unmatched_s_tensor.unsqueeze(-1) & unmatched_t_tensor.unsqueeze(-2)
            ).nonzero(as_tuple=True)
            start_offsets = node_offsets[b_idx * k + k_idx]
            instance.edge_label_index = torch.stack(
                [
                    start_offsets + i_idx.long(),
                    start_offsets + n_s_tensor[b_idx].long() + j_idx.long(),
                ],
                dim=0,
            )
            preds = self.forward(instance)
            graph_of_edge = batchs[instance.edge_label_index[0]]
            idxs_global = _scatter_argmax_first(preds, graph_of_edge, b * k)
            idxs_global[idxs_global == graph_of_edge.shape[0]] = -1
            uu_global = instance.edge_label_index[0, idxs_global]
            vv_global = instance.edge_label_index[1, idxs_global]
            b_idx = torch.arange(b, device=device).unsqueeze(1).expand(b, k)
            rows = torch.arange(k, device=device).unsqueeze(0).expand(b, k)
            mask = (step < (n_s_tensor - 1)).unsqueeze(1).expand(b, k)
            uu_local = (uu_global - node_offsets).view(b, k)
            vv_local = (vv_global - node_offsets).view(b, k)
            b_flat = b_idx[mask]
            rows_flat = rows[mask]
            u_flat = uu_local[mask]
            v_flat = (vv_local - n_s_tensor.unsqueeze(1))[mask]
            matching[b_flat, rows_flat, u_flat] = v_flat
            unmatched_s_tensor[b_flat, rows_flat, u_flat] = False
            unmatched_t_tensor[b_flat, rows_flat, v_flat] = False
            uu = instance.edge_label_index[0, idxs_global[idxs_global >= 0]]
            vv = instance.edge_label_index[1, idxs_global[idxs_global >= 0]]
            new_edge_index = torch.zeros((2, 2 * uu.shape[0]), device=device, dtype=torch.long)
            new_edge_attr = torch.zeros((2 * uu.shape[0], instance.edge_attr.shape[1]), device=device)
            new_edge_attr[:, -1] = 1
            new_edge_index[:, : uu.shape[0]] = torch.stack([uu, vv], dim=0)
            new_edge_index[:, uu.shape[0] :] = torch.stack([vv, uu], dim=0)
            instance.edge_index = torch.cat([instance.edge_index, new_edge_index], dim=-1)
            instance.edge_attr = torch.cat([instance.edge_attr, new_edge_attr], dim=0)
            instance.matching_index = torch.cat(
                [instance.matching_index, torch.stack([uu, vv], dim=0)], dim=-1
            )
            instance.unmatched[uu] = False
            instance.unmatched[vv] = False

        for i in range(b):
            n_s = n_s_l[i]
            matching_l[i] = matching[i, :, :n_s].to(device)

        costs = [
            ensemble_matching_cost(
                sources_[i], targets_[i], matching_l[i], node_cost=self.nc, edge_cost=self.ec
            ).tolist()
            for i in range(b)
        ]

        best_l = []
        for i in range(b):
            bestv, besti = 1e10, 0
            for k_idx in range(k):
                cost = costs[i][k_idx]
                if cost < bestv:
                    bestv = cost
                    besti = k_idx
            best_l.append(besti)

        return [matching_l[i][best_l[i]] for i in range(b)]

    @torch.no_grad()
    def simple_inference(self, source, target):
        """Single greedy autoregressive matching (no ensemble)."""
        device = next(self.parameters()).device
        out_device = source.x.device

        n_s = source.x.shape[0]
        n_t = target.x.shape[0]
        n = n_s + n_t + 1  # +1 dummy node

        # ---- build the combined source+target graph (+1 dummy node) ----
        dummy = torch.zeros((1, source.x.shape[1]))
        x = torch.cat([source.x, target.x, dummy], dim=0).float()

        # target node indices are shifted by n_s in the combined graph
        edge_index = torch.cat([source.edge_index, target.edge_index + n_s], dim=1).long()

        # real edges get a trailing 0 in the extra "is-matching-edge" channel
        edge_attr = torch.cat([source.edge_attr, target.edge_attr], dim=0).float()
        edge_attr = torch.cat([edge_attr, torch.zeros((edge_attr.shape[0], 1))], dim=1)

        # node features get a 2-dim [is_source, is_target] tag
        tag = torch.zeros((n, 2))
        tag[:n_s, 0] = 1
        tag[n_s:-1, 1] = 1
        x = torch.cat([x, tag], dim=1)

        instance = Data(x=x, edge_index=edge_index, edge_attr=edge_attr).to(device)
        instance.matching_index = torch.zeros((2, 0), dtype=torch.long, device=device)

        # ---- bookkeeping ----
        matching = torch.full((n_s,), -2, dtype=torch.long, device=device)
        unmatched = torch.ones(n, dtype=torch.bool, device=device)  # global, per-node
        unmatched[-1] = False

        # ---- greedy loop: match one (source, target) pair per step ----
        for _ in range(min(n_s, n_t)):
            # ---- prune: drop matched nodes whose pair is surrounded by matched nodes ----
            ei = instance.edge_index
            has_unmatched_neigh = (
                _scatter_max_nonneg(unmatched[ei[1]].float(), ei[0], n) > 0.5
            )
            has_unmatched_neigh = has_unmatched_neigh | unmatched
            s_idx, t_idx = instance.matching_index
            both = has_unmatched_neigh[s_idx] & has_unmatched_neigh[t_idx]
            mask = has_unmatched_neigh
            mask[s_idx] = both
            mask[t_idx] = both
            src, dst = ei
            keep = mask[src] & mask[dst]
            instance.edge_index = ei[:, keep]
            instance.edge_attr = instance.edge_attr[keep]

            # ---- candidate pairs: all still-unmatched source x target nodes ----
            s_nodes = unmatched[:n_s].nonzero(as_tuple=False).view(-1)
            t_nodes = unmatched[n_s : n_s + n_t].nonzero(as_tuple=False).view(-1)
            u, v = torch.cartesian_prod(s_nodes, t_nodes).t()
            instance.edge_label_index = torch.stack([u, v + n_s], dim=0)

            preds = self.forward(instance)  # one logit per candidate pair
            best = preds.argmax()
            bu, bv = u[best], v[best]  # local source / target ids

            # record the match
            matching[bu] = bv
            gu, gv = bu, bv + n_s  # global node ids
            unmatched[gu] = False
            unmatched[gv] = False

            # add the chosen pair as a "matching" edge
            new_ei = torch.tensor([[gu, gv], [gv, gu]], device=device, dtype=torch.long)
            new_ea = torch.zeros((2, instance.edge_attr.shape[1]), device=device)
            new_ea[:, -1] = 1
            instance.edge_index = torch.cat([instance.edge_index, new_ei], dim=1)
            instance.edge_attr = torch.cat([instance.edge_attr, new_ea], dim=0)
            instance.matching_index = torch.cat(
                [instance.matching_index, torch.stack([gu, gv]).view(2, 1)], dim=1
            )

        return matching.to(out_device)


# --------------------------------------------------------------------- #
# Sub-problem training instances (src/subproblem_dataset.py, sequential)
# --------------------------------------------------------------------- #


def make_instance(d1: Data, d2: Data, pm: torch.Tensor, delete_e: bool = True):
    """Merged instance graph for a partial matching ``pm`` (n_s,).

    Returns ``(x, edge_index, edge_attr)``: source and target graphs merged
    (target ids shifted by n_s) + one dummy node, node features tagged with
    the 2-dim [is_source, is_target] indicator, matching pairs added as
    edges in an extra final attribute channel. When ``delete_e``, edges of
    matched nodes that no longer influence future decisions are removed.
    """
    n_s = d1.x.shape[0]
    n_t = d2.x.shape[0]

    # merge graphs and add dummy
    dummy = torch.zeros((1, d1.x.shape[1]), device=d1.x.device)
    x = torch.cat([d1.x, d2.x, dummy], dim=0)
    edge_index = torch.cat([d1.edge_index, d2.edge_index + n_s], dim=1)
    edge_attr = torch.cat([d1.edge_attr, d2.edge_attr], dim=0)

    # mark source and target nodes
    m_feat = torch.zeros((x.shape[0], 2), device=x.device)
    m_feat[:n_s, 0] = 1
    m_feat[n_s:-1, 1] = 1
    x = torch.cat([x, m_feat], dim=1)

    # create new edges from matching
    s_idx = torch.nonzero(pm >= 0, as_tuple=True)[0]  # matching source nodes
    t_idx = pm[pm >= 0] + n_s  # matching target nodes
    m = s_idx.shape[0]

    edge_attr = torch.cat(
        [edge_attr, torch.zeros((edge_attr.shape[0], 1), device=edge_attr.device)], dim=1
    )
    new_edge_index = torch.zeros((2, 2 * m), device=edge_index.device, dtype=torch.long)
    new_edge_attr = torch.zeros((2 * m, edge_attr.shape[1]), device=edge_index.device)
    new_edge_attr[:, -1] = 1
    new_edge_index[:, :m] = torch.stack([s_idx, t_idx], dim=0)
    new_edge_index[:, m:] = torch.stack([t_idx, s_idx], dim=0)
    edge_index = torch.cat([edge_index, new_edge_index], dim=-1)
    edge_attr = torch.cat([edge_attr, new_edge_attr], dim=0)

    if not delete_e:
        return x, edge_index, edge_attr

    # compute disabled nodes
    unmatched_s = pm < 0
    unmatched_t = torch.ones(n_t, dtype=bool, device=x.device)
    unmatched_t[pm[pm >= 0]] = False

    src, dst = d1.edge_index
    src_s = torch.cat([src, torch.arange(n_s, device=x.device)])
    dst_s = torch.cat([dst, torch.arange(n_s, device=x.device)])
    src, dst = d2.edge_index
    src_t = torch.cat([src, torch.arange(n_t, device=x.device)])
    dst_t = torch.cat([dst, torch.arange(n_t, device=x.device)])

    has_unmatched_neigh_s = _scatter_max_nonneg(
        unmatched_s[dst_s].to(torch.long), src_s, x.shape[0]
    )
    has_unmatched_neigh_t = _scatter_max_nonneg(
        unmatched_t[dst_t].to(torch.long), src_t + n_s, x.shape[0]
    )
    has_unmatched_neigh = torch.maximum(has_unmatched_neigh_s, has_unmatched_neigh_t).to(torch.bool)

    self_and_match_have_unmatched_neigh = has_unmatched_neigh[s_idx] & has_unmatched_neigh[t_idx]
    mask = torch.cat((unmatched_s, unmatched_t), dim=0)  # keep just unmatched
    # source/target nodes with an unmatched neighbor whose match has an
    # unmatched neighbor too
    mask[s_idx] = self_and_match_have_unmatched_neigh
    mask[t_idx] = self_and_match_have_unmatched_neigh

    # delete edges with disabled nodes
    src, dst = edge_index
    keep = mask[src] & mask[dst]
    edge_index = edge_index[:, keep]
    edge_attr = edge_attr[keep]

    return x, edge_index, edge_attr


def _make_training_instance(d1, d2, pm, full_m):
    """One link-prediction training Data (upstream parallel_process).

    Positives: the optimal pairs of the still-unmatched source nodes.
    Negatives: unmatched candidate pairs in a different WL orbit than any
    positive (WL over one-hot + tags + 5-step random-walk diagonal feats).
    """
    n_s, n_t = d1.x.shape[0], d2.x.shape[0]

    x, edge_index, edge_attr = make_instance(d1, d2, pm, delete_e=True)

    # get RWPE to make WL stronger
    adj = torch.zeros((x.shape[0], x.shape[0]), device=x.device)
    adj[edge_index[0], edge_index[1]] = 1
    loop_index = torch.arange(x.shape[0], device=x.device)
    out = adj
    pe = [out[loop_index, loop_index]]
    for _ in range(5):
        out = out @ adj
        pe.append(out[loop_index, loop_index])
    pe = torch.stack(pe, dim=-1)
    x_pe = torch.cat([x, pe], dim=-1)

    # run WL to get node orbits
    wl = WeisfeilerLeman(5)
    wl_labels = wl.run(x=x_pe, edge_index=edge_index, edge_attr=edge_attr)

    # prepare link prediction labels
    unmatched_nodes_s = torch.nonzero(pm == -2, as_tuple=False).view(-1)
    unmatched_t = torch.ones(n_t, dtype=bool, device=x.device)
    unmatched_t[pm[pm >= 0]] = False
    unmatched_nodes_t = torch.nonzero(unmatched_t, as_tuple=False).view(-1)

    u = full_m[unmatched_nodes_s]
    wl_s = wl_labels[unmatched_nodes_s]
    wl_t = wl_labels[u + n_s]
    edge_label_index_pos = torch.stack([unmatched_nodes_s, u + n_s], dim=1)
    edge_classes = torch.unique(wl_s + wl_t)

    edge_label_index_neg = []
    for next_s in unmatched_nodes_s:
        wl_s = wl_labels[next_s]
        wl_u = wl_labels[unmatched_nodes_t + n_s]
        edge_class = wl_s + wl_u
        mask = ~((edge_class.view(1, -1) == edge_classes.view(-1, 1)).any(dim=0))
        u_idxs = unmatched_nodes_t[torch.nonzero(mask, as_tuple=True)[0]]
        edges = torch.stack([torch.full_like(u_idxs, next_s), u_idxs + n_s], dim=1)
        edge_label_index_neg.append(edges)
    edge_label_index_neg = torch.cat(edge_label_index_neg, dim=0)

    edge_label_index = torch.cat([edge_label_index_pos, edge_label_index_neg], dim=0).t()
    edge_label = torch.cat(
        [
            torch.ones(edge_label_index_pos.size(0), dtype=torch.int8),
            torch.zeros(edge_label_index_neg.size(0), dtype=torch.int8),
        ],
        dim=0,
    )

    return Data(
        x=x.to(torch.int8),
        edge_index=edge_index.to(torch.int32),
        edge_attr=edge_attr.to(torch.int8),
        edge_label_index=edge_label_index.to(torch.int32),
        edge_label=edge_label.to(torch.int8),
    )


def build_gelato_training_instances(
    items, num_instances_per_pair: int = 40, seed: int = 0
) -> list:
    """Sample sub-problem training instances (upstream get_data_list).

    Args:
        items: List of ``(g1, g2, full_matching)`` with ``g1`` the SMALLER
            graph (n1 <= n2, upstream reorder_graph_pairs convention) and
            ``full_matching`` a long tensor of shape (n1,) with the optimal
            target index of every g1 node (all >= 0).
        num_instances_per_pair: Upstream default 40 (the first instance is
            the empty partial matching, the others mask random subsets).
        seed: Seed of the subset sampling (upstream: process-time seed).

    Returns:
        List of torch_geometric Data with link-prediction fields
        (``edge_label_index`` / ``edge_label``), ready for a PyG DataLoader.
    """
    random.seed(seed)
    data_list = []
    for g1, g2, full_m in items:
        n_s = g1.x.shape[0]
        # target sizes: 0 (empty partial matching) + random subsets
        sizes = [0]
        for _ in range(num_instances_per_pair - 1):
            sizes.append(random.randint(1, n_s - 1) if n_s >= 2 else 0)
        for target_size in sizes:
            pm = torch.full((n_s,), -2, dtype=torch.long)
            if target_size > 0:
                slist = torch.randperm(n_s)[:target_size]
                pm[slist] = full_m[slist]
            data_list.append(_make_training_instance(g1, g2, pm, full_m))
    return data_list


# --------------------------------------------------------------------- #
# Solver
# --------------------------------------------------------------------- #


@register_solver("gelato")
class GelatoSolver(NeuralGEDSolver):
    """Gelato solver (Pellizzoni et al., ICLR 2026) — MIT port.

    Autoregressive matching: a GINE link-predictor selects one node pair at
    a time on the merged source+target graph (with the partial matching
    encoded as extra edges); the final matching's true induced edit cost is
    returned. With unit costs the output is a certified GED upper bound.

    Training goes through GEDTrainer (sub-problem link-prediction loss on
    TaGED optimal matchings); an untrained model still yields a valid but
    weak upper bound.

    Args:
        hidden_dim: GINE hidden size (upstream 128).
        num_layers: GINE layers (upstream 5).
        k: Ensemble size of ``batch_ensemble_inference`` (upstream
            evaluation default 32; 1 = plain greedy).
        node_cost / edge_cost: Edit cost weights of the matching cost
            (upstream 1.0 / 1.0).
        num_node_labels / num_edge_labels: One-hot alphabet sizes
            (upstream ``nomap`` fixed alphabets 120 / 6; the +2 source /
            target tags and +1 matching-edge channel are added internally).
            Keep the defaults to load upstream checkpoints.
        instances_per_pair: Sub-problems sampled per training pair
            (upstream 40); consumed by GEDTrainer.
        label_map: Optional label -> index mapping for string node labels
            (integer labels use the identity by default).
        device: Torch device.
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        num_layers: int = 5,
        k: int = 32,
        node_cost: float = 1.0,
        edge_cost: float = 1.0,
        num_node_labels: int = 120,
        num_edge_labels: int = 6,
        instances_per_pair: int = 40,
        label_map: dict | None = None,
        device: str = "cpu",
    ) -> None:
        super().__init__()
        self.k = k
        self.node_cost = node_cost
        self.edge_cost = edge_cost
        self.num_node_labels = num_node_labels
        self.num_edge_labels = num_edge_labels
        self.instances_per_pair = instances_per_pair
        self.label_map = label_map
        self.device = torch.device(device)
        self.target_mode = "raw"

        self.core = LinkGNN(
            num_node_labels + 2,
            num_edge_labels + 1,
            hidden_dim,
            num_layers,
            node_cost,
            edge_cost,
        )
        self.to(self.device)
        self.eval()

    # -- tensor plumbing ------------------------------------------------ #

    def nx_to_data(self, g, label_map: dict | None = None) -> Data:
        """networkx.Graph -> gelato Data (one-hot labels, bidirectional
        edge list without self-loops, unlabeled edges in slot 0)."""
        label_map = label_map if label_map is not None else self.label_map
        nodes = sorted(g.nodes())
        n = len(nodes)
        x = torch.zeros(n, self.num_node_labels)
        node_to_idx = {node: i for i, node in enumerate(nodes)}
        for i, node in enumerate(nodes):
            label = g.nodes[node].get("label", 0)
            idx = resolve_label(label, self.num_node_labels, label_map)
            if 0 <= idx < self.num_node_labels:
                x[i, idx] = 1.0

        edges = []
        for u, v in g.edges():
            ui, vi = node_to_idx[u], node_to_idx[v]
            if ui == vi:
                continue  # no self-loops in the upstream format
            edges.append([ui, vi])
            edges.append([vi, ui])
        if edges:
            edge_index = torch.tensor(edges, dtype=torch.long).t()
        else:
            edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((edge_index.shape[1], self.num_edge_labels))
        edge_attr[:, 0] = 1.0
        return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)

    @staticmethod
    def _dedup_edge_index(edge_index: torch.Tensor) -> torch.Tensor:
        """Trainer-format edge index (bidirectional + self-loops) -> the
        upstream single-direction, self-loop-free format."""
        if edge_index.numel() == 0:
            return edge_index
        src, dst = edge_index
        keep = src < dst
        return edge_index[:, keep]

    def _features_to_data(
        self, features: torch.Tensor, edge_index: torch.Tensor
    ) -> Data:
        """Trainer-format pair tensors -> gelato Data (pad one-hot to the
        fixed alphabet)."""
        n, d = features.shape
        if d > self.num_node_labels:
            raise ValueError(
                f"feature dim {d} exceeds the node-label alphabet "
                f"({self.num_node_labels})"
            )
        x = torch.zeros(n, self.num_node_labels, device=features.device)
        x[:, :d] = features.float()
        ei = self._dedup_edge_index(edge_index)
        edge_attr = torch.zeros((ei.shape[1], self.num_edge_labels), device=features.device)
        edge_attr[:, 0] = 1.0
        return Data(x=x, edge_index=ei.long(), edge_attr=edge_attr)

    def _infer_cost(self, d1: Data, d2: Data) -> torch.Tensor:
        """Run the ensemble on the (smaller, larger) pair and return the
        matching cost (upper bound)."""
        if d1.x.shape[0] > d2.x.shape[0]:
            d1, d2 = d2, d1  # source = smaller graph (upstream convention)
        n_s = d1.x.shape[0]
        if n_s == 0 or d2.x.shape[0] == 0:
            matching = torch.full((n_s,), -2, dtype=torch.long)
        else:
            matching = self.core.batch_ensemble_inference([d1], [d2], k=self.k)[0]
        return torch.tensor(
            matching_cost(d1, d2, matching, self.node_cost, self.edge_cost),
            dtype=torch.float,
        )

    def forward(self, data: dict):
        """Return ``(cost, cost)`` — the induced matching cost of the
        autoregressively-built matching (used by GEDTrainer evaluation)."""
        d1 = self._features_to_data(data["features_1"], data["edge_index_1"])
        d2 = self._features_to_data(data["features_2"], data["edge_index_2"])
        with torch.no_grad():
            cost = self._infer_cost(d1, d2)
        return cost.view(1), cost.view(1)

    def load_weights(self, path: str) -> None:
        """Load a LinkGNN checkpoint (upstream bare-key or our ``core.``-
        prefixed format — upstream checkpoints load unchanged)."""
        state = torch.load(
            path, map_location=next(self.parameters()).device, weights_only=True
        )
        if not any(k.startswith("core.") for k in state):
            state = {f"core.{k}": v for k, v in state.items()}
        self.load_state_dict(state)
        self.eval()

    def compute(self, g1, g2) -> float:
        if self._both_empty(g1, g2):
            return 0.0
        d1 = self.nx_to_data(g1)
        d2 = self.nx_to_data(g2)
        with torch.no_grad():
            cost = self._infer_cost(d1, d2)
        return float(cost.item())

    def __repr__(self) -> str:
        return (
            f"GelatoSolver(k={self.k}, hidden_dim={self.core.hidden_dim}, "
            f"num_layers={len(self.core.layers)})"
        )
