"""DiffGED: GED via diffusion-based graph matching.

Reference:
    Huang, W., Wang, H., Wen, D., Zhang, W., Zhang, Y., & Lin, X. (2025).
    DiffGED: Computing Graph Edit Distance via Diffusion-based Graph
    Matching. arXiv:2503.18245.

Provenance (blind-review finding DG-02, 2026-12-26): this module closely
follows the authors' repository (piupiupiuu/DiffGED — which ships NO
license) as a renamed semantic transcription adapted to this library's
conventions and data adapter; an earlier claim of a fully independent,
paper-only implementation was incorrect. The deviations from the paper
(the D3PM-uniform Q_t, the reference training loss with negative
subsampling, the posterior final step) are inherited from that reference
code — see docs/verification_report.md, "Wave 1". Credit for the
architecture and hyperparameters belongs to the original authors;
license permission from them is being sought.

Method (as per the paper):

- The node matching matrix between the two graphs is treated as a set of
  BINARY variables (one per candidate node pair, i.e. the full n1 x n2
  cartesian product). A discrete diffusion (D3PM-style, Austin et al.
  2021) corrupts the bits of an optimal matching with a linear noise
  schedule beta: 1e-4 -> 2e-2 over ``T`` steps; the transition matrix of
  each step is Q_t = (1-beta_t) I + (beta_t / 2) 11^T (uniform
  stationary). NOTE (blind-review DG-03): this is the D3PM-uniform
  variant used by the reference code; the paper's Eq. (2) prescribes the
  flip matrix with off-diagonal beta_t instead.
- A GIN + attention-over-candidates network (conditioned on the two
  merged graphs, the noisy bits and the diffusion timestep) is trained
  with BCE-with-logits to denoise the bits back to an optimal matching
  (negatives randomly subsampled as in the reference implementation:
  keep-prob 0.5 + pos/(2*neg); the paper's Alg. 2 states plain BCE).
- Inference runs the reverse categorical diffusion from random bits for
  ``inference_steps`` steps, ``k`` times in parallel (upstream test
  protocol k=100); each sample yields a binary matrix from which a
  complete matching is extracted greedily (repeated argmax with row/
  column masking); the GED is the induced edit cost (feature diffs +
  adjacency diffs, unit costs) minimized over the k samples — a
  certified upper bound, like BP/Gelato.

The "DiffGED-single" variant of the paper (one reverse diffusion +
top-k bipartite matching) coincides with GedGNN + k-best, already
available as ``GEDGNNFullSolver``; this port implements the parallel
DiffGED protocol.

Upstream hyperparameters: hidden dims [128, 64, 32, 32, 32, 32] (6 GIN
layers), T=1000, inference steps 10, Adam lr 1e-3, batch 128 pairs.
"""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Batch, Data
from torch_geometric.nn import GINConv, GraphNorm
from torch_geometric.nn.pool import global_add_pool
from torch_geometric.utils import to_undirected

from ged_lib.solvers import register_solver
from ged_lib.solvers.neural.data_adapter import nx_to_neural_data
from ged_lib.solvers.neural.models import NeuralGEDSolver


# --------------------------------------------------------------------- #
# Diffusion process (D3PM categorical, 2 classes, uniform stationary)
# --------------------------------------------------------------------- #


class _CategoricalDiffusion:
    """Binary diffusion over matching bits with a linear beta schedule."""

    def __init__(self, num_steps: int = 1000, beta_start=1e-4, beta_end=2e-2):
        self.num_steps = num_steps
        beta = np.linspace(beta_start, beta_end, num_steps).reshape((-1, 1, 1))
        eye = np.eye(2).reshape((1, 2, 2))
        ones = np.ones((2, 2)).reshape((1, 2, 2))
        q_steps = (1 - beta) * eye + (beta / 2) * ones  # (T, 2, 2)

        # Q_bar[t] = Q_1 ... Q_t;  Q_bar[0] = I
        q_bar = [np.eye(2)]
        for q in q_steps:
            q_bar.append(q_bar[-1] @ q)
        self.q_bar = np.stack(q_bar, axis=0)  # (T+1, 2, 2), row-stochastic

    def sample(self, x0_onehot: torch.Tensor, t, batch_index: torch.Tensor):
        """Forward corruption: draw x_t ~ q(x_t | x_0) per candidate pair.

        ``t`` is an int array with one timestep per PAIR; ``batch_index``
        maps each candidate pair (row) to its pair index.
        """
        q_bar = torch.from_numpy(self.q_bar[t]).float().to(x0_onehot.device)
        q_bar = q_bar[batch_index]  # (E, 2, 2)
        probs = torch.einsum("ec,ech->eh", x0_onehot, q_bar)  # (E, 2)
        return torch.bernoulli(probs[..., 1].clamp(0, 1))  # (E,)

    def posterior_sample(self, x0_probs, xt, t_from, t_to, batch_index):
        """Reverse step: draw x_{t_to} ~ q(. | x_{t_from}, x0_hat) with a
        soft x0 prediction (D3PM posterior; the Q matrices are symmetric):

            p(j) proportional to  [xt_onehot @ Q_{t_from->t_to}](j)
                                  * [x0_probs @ Q_bar[t_to]](j)
        """
        device = x0_probs.device
        q_bar = self.q_bar
        # Q_{t_from -> t_to} = Q_bar[t_to]^{-1} @ Q_bar[t_from]
        q_step = np.linalg.inv(q_bar[t_to]) @ q_bar[t_from]  # (2, 2)
        q_step = torch.from_numpy(q_step).float().to(device)
        q_bar_to = torch.from_numpy(q_bar[t_to]).float().to(device)

        xt = xt.reshape(-1)  # accept (E,) or (E, 1) bit vectors
        xt_onehot = F.one_hot(xt.long(), num_classes=2).float()
        left = xt_onehot @ q_step.t()  # (E, 2)
        right = x0_probs @ q_bar_to  # (E, 2)
        post = left * right
        post = post / post.sum(dim=-1, keepdim=True).clamp(min=1e-9)
        if t_to > 0:
            return torch.bernoulli(post[..., 1].clamp(0, 1))
        return post[..., 1].clamp(min=0)  # final step: deterministic


class _InferenceSchedule:
    """Maps inference step i to the (t_from, t_to) diffusion interval."""

    def __init__(self, num_steps: int, inference_steps: int):
        self.T = num_steps
        self.inference_T = inference_steps

    def __call__(self, i):
        t1 = self.T - int((i / self.inference_T) * self.T)
        t1 = int(np.clip(t1, 1, self.T))
        t2 = self.T - int(((i + 1) / self.inference_T) * self.T)
        t2 = int(np.clip(t2, 0, self.T - 1))
        return t1, t2


# --------------------------------------------------------------------- #
# Denoiser network
# --------------------------------------------------------------------- #


def _timestep_embedding(timesteps: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal diffusion-timestep embedding (standard DDPM formulation)."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, dtype=torch.float32) / half
    ).to(timesteps.device)
    args = timesteps[:, None].float() * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return emb


class _ScalarEmbeddingSine(nn.Module):
    """Sine/cosine embedding of the scalar noisy-bit value."""

    def __init__(self, num_pos_feats=64, temperature=10000):
        super().__init__()
        self.num_pos_feats = num_pos_feats
        self.temperature = temperature

    def forward(self, x):
        dim_t = torch.arange(self.num_pos_feats, dtype=torch.float32, device=x.device)
        dim_t = self.temperature ** (
            2 * torch.div(dim_t, 2, rounding_mode="trunc") / self.num_pos_feats
        )
        pos_x = (x[:, None] / dim_t).squeeze(1)
        return torch.stack((pos_x[:, 0::2].sin(), pos_x[:, 1::2].cos()), dim=2).flatten(1)


class _AGNN(nn.Module):
    """Attention layer over the candidate-pair ("mapping") edges."""

    def __init__(self, hidden_dim, time_emb_dim, noise_dim):
        super().__init__()
        self.edge_transform = nn.Linear(noise_dim, hidden_dim)
        self.P = nn.Linear(hidden_dim, hidden_dim)
        self.Q = nn.Linear(hidden_dim, hidden_dim)
        self.R = nn.Linear(hidden_dim, hidden_dim)
        self.U = nn.Linear(hidden_dim, hidden_dim)
        self.V = nn.Linear(hidden_dim, hidden_dim)
        self.bn_h = GraphNorm(hidden_dim)
        self.bn_e = GraphNorm(hidden_dim)
        self.time_emb_layer = nn.Sequential(nn.ReLU(), nn.Linear(time_emb_dim, hidden_dim))
        self.out_layer = nn.Sequential(
            nn.LayerNorm(hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim)
        )

    def forward(self, features, mapping_edge_index, noise_emb, time_emb, batch):
        noise_emb = self.edge_transform(noise_emb)
        q_h = self.Q(features)
        r_h = self.R(features)
        gates = torch.sigmoid(
            self.P(noise_emb) + q_h[mapping_edge_index[0]] + r_h[mapping_edge_index[1]]
        )
        v_h = self.V(features)
        aggr = global_add_pool(v_h[mapping_edge_index[1]] * gates, mapping_edge_index[0])
        h = self.U(features) + aggr
        h = self.bn_h(h, batch)
        e = self.bn_e(
            self.P(noise_emb) + q_h[mapping_edge_index[0]] + r_h[mapping_edge_index[1]],
            batch[mapping_edge_index[0]],
        )
        h = F.relu(h)
        e = F.relu(e)
        e = e + self.time_emb_layer(time_emb)[batch[mapping_edge_index[0]]]
        h = features + h
        e = noise_emb + self.out_layer(e)
        return h, e


class _DiffGEDCore(nn.Module):
    """GIN stack + candidate attention + per-candidate logit head."""

    def __init__(self, num_labels: int, hidden_dims=(128, 64, 32, 32, 32, 32)):
        super().__init__()
        self.hidden_dims = hidden_dims
        self.num_layers = len(hidden_dims)
        self.conv_layers = nn.ModuleList()
        self.agnn_layers = nn.ModuleList()
        self.gns = nn.ModuleList()
        for layer in range(self.num_layers):
            in_dim = num_labels if layer == 0 else hidden_dims[layer - 1]
            mlp = nn.Sequential(
                nn.Linear(in_dim, hidden_dims[layer]),
                nn.ReLU(),
                nn.Linear(hidden_dims[layer], hidden_dims[layer]),
            )
            self.conv_layers.append(GINConv(mlp, train_eps=True))
            noise_in = hidden_dims[layer] if layer == 0 else hidden_dims[layer - 1]
            self.agnn_layers.append(
                _AGNN(hidden_dims[layer], hidden_dims[0] // 2, noise_in)
            )
            self.gns.append(GraphNorm(hidden_dims[layer]))

        self.time_embed = nn.Sequential(
            nn.Linear(hidden_dims[0], hidden_dims[0] // 2),
            nn.ReLU(),
            nn.Linear(hidden_dims[0] // 2, hidden_dims[0] // 2),
        )
        self.edge_pos_embed = _ScalarEmbeddingSine(hidden_dims[0])
        self.edge_embed = nn.Linear(hidden_dims[0], hidden_dims[0])
        self.head = nn.Sequential(
            nn.Linear(hidden_dims[-1], hidden_dims[-1] * 2),
            nn.ReLU(),
            nn.Linear(hidden_dims[-1] * 2, hidden_dims[-1]),
            nn.ReLU(),
            nn.Linear(hidden_dims[-1], 1),
        )

    def forward(self, data, noisy_bits, t):
        """``data``: PyG batch of pair graphs (x, edge_index, batch,
        x_indicator, edge_index_mapping). Returns one logit per candidate
        pair (source-graph rows)."""
        batch = data.batch
        pair_indicator = data.x_indicator.squeeze(1)
        is_g2 = pair_indicator == 1

        # per-graph normalization: two "graphs" per pair (g1 nodes, g2 nodes)
        norm_batch = batch * 2
        norm_batch[is_g2] += 1

        # undirected candidate edges for the attention aggregation
        und_idx, und_bits = to_undirected(data.edge_index_mapping, noisy_bits)

        time_emb = self.time_embed(_timestep_embedding(t, self.hidden_dims[0]))
        noise_emb = self.edge_embed(self.edge_pos_embed(und_bits))

        features = data.x
        for layer in range(self.num_layers):
            features = F.relu(
                self.gns[layer](self.conv_layers[layer](features, data.edge_index), batch=norm_batch)
            )
            features, noise_emb = self.agnn_layers[layer](
                features, und_idx, noise_emb, time_emb, batch
            )

        logits = self.head(noise_emb)
        # fold the undirected view back to the source->target candidates
        _, logits = to_undirected(und_idx, logits)
        keep = pair_indicator[und_idx[0]] == 0
        return logits[keep].squeeze(-1)


# --------------------------------------------------------------------- #
# Training loss (BCE with negative subsampling, upstream ratio/factor)
# --------------------------------------------------------------------- #


def _mapping_bce_loss(logits, gt_bits, mapping_batch):
    """BCE-with-logits on candidate bits; per pair, all positives are kept
    plus a random subset of negatives (upstream ``mapping_loss`` semantics:
    negatives kept w.p. 0.5 + pos/(2*neg); everything is kept when positives
    outnumber negatives). Reduced as the sum over pairs of the per-pair mean."""
    loss_fn = nn.BCEWithLogitsLoss(reduction="none")
    element_loss = loss_fn(logits, gt_bits)

    num_pairs = int(mapping_batch.max().item()) + 1
    num_pos = torch.zeros(num_pairs, device=logits.device)
    num_pos.scatter_add_(0, mapping_batch, gt_bits)
    num_all = torch.zeros(num_pairs, device=logits.device)
    num_all.scatter_add_(0, mapping_batch, torch.ones_like(gt_bits))
    num_neg = (num_all - num_pos).clamp(min=1)

    keep_all = num_pos >= num_neg  # positives outnumber negatives
    # upstream: drop-prob p = 1 - (p_base + 0.5*(1 - p_base)) with
    # p_base = pos/neg  ->  keep-prob 1 - p = 0.5 + pos/(2*neg)
    p_base = (num_pos / num_neg).clamp(0, 1)
    keep_prob = p_base + 0.5 * (1 - p_base)
    rand_keep = torch.rand_like(gt_bits) < keep_prob[mapping_batch]
    mask = (gt_bits > 0.5) | rand_keep | keep_all[mapping_batch]

    if mask.sum() == 0:
        return element_loss.mean() * 0.0
    masked = element_loss * mask
    per_pair_sum = torch.zeros(num_pairs, device=logits.device)
    per_pair_sum.scatter_add_(0, mapping_batch, masked)
    per_pair_cnt = torch.zeros(num_pairs, device=logits.device)
    per_pair_cnt.scatter_add_(0, mapping_batch, mask.float())
    return (per_pair_sum / per_pair_cnt.clamp(min=1)).sum()


# --------------------------------------------------------------------- #
# Solver
# --------------------------------------------------------------------- #


@register_solver("diffged")
class DiffGEDSolver(NeuralGEDSolver):
    """DiffGED solver (Huang et al., 2025) — provenance: see module docstring.

    Reverse binary diffusion over the node-matching matrix conditioned on
    the two graphs; ``k`` parallel samples, greedy matching extraction,
    minimum induced edit cost (certified upper bound, unit costs).

    Training via GEDTrainer (TaGED optimal matchings as bit targets,
    per-pair random timesteps, BCE with negative subsampling).

    Args:
        num_labels: One-hot node-label dimension (AIDS: 29).
        hidden_dims: GIN hidden sizes (upstream [128, 64, 32, 32, 32, 32]).
        num_diffusion_steps: Forward steps T (upstream 1000).
        inference_steps: Reverse steps (upstream 10).
        k: Parallel samples at inference (upstream test protocol 100).
        device: Torch device.
    """

    def __init__(
        self,
        num_labels: int = 29,
        hidden_dims=(128, 64, 32, 32, 32, 32),
        num_diffusion_steps: int = 1000,
        inference_steps: int = 10,
        k: int = 100,
        label_map: dict | None = None,
        device: str = "cpu",
    ) -> None:
        super().__init__()
        self.num_labels = max(num_labels, 1)
        self.hidden_dims = tuple(hidden_dims)
        self.inference_steps = inference_steps
        self.k = k
        self.label_map = label_map
        self.device = torch.device(device)
        self.target_mode = "raw"

        self.core = _DiffGEDCore(self.num_labels, self.hidden_dims)
        self.diffusion = _CategoricalDiffusion(num_diffusion_steps)
        self.to(self.device)
        self.eval()

    # -- tensor plumbing ------------------------------------------------ #

    @staticmethod
    def _pair_data(data_dict) -> Data:
        """Trainer pair dict -> merged pair graph with candidate edges."""
        n1, n2 = data_dict["n1"], data_dict["n2"]
        x = torch.cat([data_dict["features_1"], data_dict["features_2"]], dim=0)
        edge_index = torch.cat(
            [data_dict["edge_index_1"], data_dict["edge_index_2"] + n1], dim=1
        )
        x_indicator = torch.cat([torch.zeros(n1, 1), torch.ones(n2, 1)], dim=0)
        # candidates: full n1 x n2 cartesian product (target ids + n1)
        cand = torch.cartesian_prod(
            torch.arange(n1), torch.arange(n2) + n1
        ).t()
        return Data(
            x=x,
            edge_index=edge_index,
            x_indicator=x_indicator,
            edge_index_mapping=cand,
            n=torch.tensor([[n1, n2]]),
        )

    def _training_data(self, data_dict, gt_matrix) -> Data:
        """Pair data + ground-truth bits on the candidate edges."""
        d = self._pair_data(data_dict)
        gt_bits = gt_matrix.flatten().float()
        d.edge_attr_mapping = gt_bits.unsqueeze(-1)
        return d

    def _greedy_matching(self, matrices: torch.Tensor):
        """Greedy complete-matching extraction from binary matrices
        (k, n1, n2): repeated flattened argmax with row/column masking.
        Returns ``(perm, used_rows)`` with perm (k, n1) target indices."""
        k, n1, n2 = matrices.shape
        work = matrices.clone().float()
        used_rows = torch.zeros(k, n1, dtype=torch.bool, device=matrices.device)
        used_cols = torch.zeros(k, n2, dtype=torch.bool, device=matrices.device)
        perm = torch.zeros(k, n1, dtype=torch.long, device=matrices.device)
        for _ in range(min(n1, n2)):
            argmax = work.view(k, -1).argmax(dim=-1)
            rows, cols = argmax // n2, argmax % n2
            arange = torch.arange(k, device=matrices.device)
            perm[arange, rows] = cols
            used_rows[arange, rows] = True
            used_cols[arange, cols] = True
            work[arange, rows, :] = float("-inf")
            work[arange, :, cols] = float("-inf")
        return perm, used_rows

    @staticmethod
    def _dense_adj(edge_index: torch.Tensor, n: int) -> torch.Tensor:
        """Dense directed adjacency without self-loops from a bidirectional
        edge list (each undirected edge counted in both directions)."""
        adj = torch.zeros(n, n, device=edge_index.device)
        keep = edge_index[0] != edge_index[1]
        adj[edge_index[0][keep], edge_index[1][keep]] = 1.0
        return adj

    def _infer_cost(self, data_dict) -> torch.Tensor:
        """Parallel reverse diffusion; min induced GED over k samples."""
        # smaller graph first (the matching extraction assumes n1 <= n2)
        if data_dict["n1"] > data_dict["n2"]:
            swapped = {
                "n1": data_dict["n2"],
                "n2": data_dict["n1"],
                "features_1": data_dict["features_2"],
                "features_2": data_dict["features_1"],
                "edge_index_1": data_dict["edge_index_2"],
                "edge_index_2": data_dict["edge_index_1"],
            }
            if "labels_1" in data_dict:
                swapped["labels_1"], swapped["labels_2"] = (
                    data_dict["labels_2"],
                    data_dict["labels_1"],
                )
                swapped["loops_1"], swapped["loops_2"] = (
                    data_dict["loops_2"],
                    data_dict["loops_1"],
                )
            data_dict = swapped
        n1, n2 = data_dict["n1"], data_dict["n2"]
        if n1 == 0:
            # smaller side empty: insert all nodes and edges of the other
            # (real self-loops, when provided, are counted separately: the
            # adapter's edge list carries one artificial self-loop per node)
            ei = data_dict["edge_index_2"]
            edges = int((ei[0] != ei[1]).sum()) // 2
            loops = len(data_dict.get("loops_2", []))
            return torch.tensor(float(n2 + edges + loops))

        pair = self._pair_data(data_dict).to(self.device)
        batch = Batch.from_data_list([pair for _ in range(self.k)])
        bits = (torch.randn(batch.edge_index_mapping.shape[1], 1, device=self.device) > 0).float()
        schedule = _InferenceSchedule(self.diffusion.num_steps, self.inference_steps)

        t_batch = batch.batch[batch.edge_index_mapping[0]]
        for step in range(self.inference_steps):
            t1, t2 = schedule(step)
            with torch.no_grad():
                logits = self.core(
                    batch, bits, torch.full((self.k,), float(t1), device=self.device)
                )
            probs1 = torch.sigmoid(logits).unsqueeze(-1)
            x0_probs = torch.cat([1 - probs1, probs1], dim=-1)
            bits = self.diffusion.posterior_sample(x0_probs, bits, t1, t2, t_batch).unsqueeze(-1)

        # scatter the final bits into (k, n1, n2) binary matrices
        cand = batch.edge_index_mapping
        local_src = cand[0] - batch.batch[cand[0]] * (n1 + n2)
        local_dst = cand[1] - batch.batch[cand[1]] * (n1 + n2) - n1
        sample_idx = batch.batch[cand[0]]
        matrices = torch.zeros(self.k, n1, n2, device=self.device)
        matrices[sample_idx, local_src, local_dst] = bits.squeeze(-1)

        perm, used_rows = self._greedy_matching(matrices)
        if not bool(used_rows.all()):
            # never expected: the greedy assigns every row; a silent dummy
            # target would double-assign rows and could break the bound
            raise RuntimeError("greedy matching failed to assign every row")

        # node ops: relabels on matched rows + insertions of the n2-n1 extras.
        # Relabels use the RAW node labels when available: one-hot features
        # collapse to all-zero rows for labels missing from label_map, which
        # would silently zero every substitution cost (certified-UB breach,
        # blind-review finding DG-01).
        if "labels_1" in data_dict:
            uniq: dict = {}
            lab1_idx = torch.tensor(
                [uniq.setdefault(lab, len(uniq)) for lab in data_dict["labels_1"]],
                dtype=torch.long,
            )
            lab2_idx = torch.tensor(
                [uniq.setdefault(lab, len(uniq)) for lab in data_dict["labels_2"]],
                dtype=torch.long,
            )
            relabels = (lab1_idx.unsqueeze(0) != lab2_idx[perm]).sum(dim=1)  # (k,)
        else:
            f1 = data_dict["features_1"].to(self.device)
            f2 = data_dict["features_2"].to(self.device)
            relabels = (~(f1 == f2[perm]).all(dim=-1)).sum(dim=1)  # (k,)
        feat_diff = relabels + (n2 - n1)

        # edge ops: non-loop edges from the dense adjacencies (directed
        # counts, hence /2 overall); real self-loops counted separately —
        # the adapter's edge list cannot distinguish them from the artificial
        # per-node GIN self-loops (blind-review finding DG-05).
        a1 = self._dense_adj(data_dict["edge_index_1"].to(self.device), n1)
        a2 = self._dense_adj(data_dict["edge_index_2"].to(self.device), n2)
        m = perm.shape[1]
        a2_mapped = torch.gather(
            a2[perm], 2, perm.unsqueeze(1).expand(-1, m, -1)
        )  # (k, m, m)
        common = (a1.unsqueeze(0) * a2_mapped).sum(dim=(1, 2))
        edge_ops = (a1.sum() + a2.sum() - 2 * common) / 2

        loops1 = data_dict.get("loops_1", [])
        loops2 = data_dict.get("loops_2", [])
        if loops1 or loops2:
            is_loop2 = torch.zeros(n2, dtype=torch.bool, device=perm.device)
            if loops2:
                is_loop2[torch.tensor(loops2, dtype=torch.long, device=perm.device)] = True
            matched_loops = torch.zeros(self.k, dtype=torch.long, device=perm.device)
            if loops1:
                l1 = torch.tensor(loops1, dtype=torch.long, device=perm.device)
                matched_loops = is_loop2[perm[:, l1]].sum(dim=1)  # (k,)
            edge_ops = edge_ops + (len(loops1) - matched_loops) + (
                len(loops2) - matched_loops
            )
        return (feat_diff + edge_ops).min()

    def forward(self, data: dict):
        """Return ``(cost, cost)`` — min induced GED over k diffusion
        samples (used by GEDTrainer evaluation)."""
        with torch.no_grad():
            cost = self._infer_cost(data).cpu()
        return cost.view(1), cost.view(1)

    def compute(self, g1, g2) -> float:
        if self._both_empty(g1, g2):
            return 0.0
        data = nx_to_neural_data(g1, g2, num_labels=self.num_labels, label_map=self.label_map)
        # raw labels / real self-loops for the certified cost: the one-hot
        # features alone cannot be trusted (labels missing from label_map
        # collapse to all-zero rows; the GIN edge lists add artificial
        # self-loops for every node)
        data["labels_1"] = [g1.nodes[u].get("label") for u in sorted(g1.nodes())]
        data["labels_2"] = [g2.nodes[v].get("label") for v in sorted(g2.nodes())]
        data["loops_1"] = [u for u in sorted(g1.nodes()) if g1.has_edge(u, u)]
        data["loops_2"] = [v for v in sorted(g2.nodes()) if g2.has_edge(v, v)]
        with torch.no_grad():
            cost = self._infer_cost(data).cpu()
        return float(cost.item())

    def __repr__(self) -> str:
        return (
            f"DiffGEDSolver(k={self.k}, hidden_dims={self.hidden_dims}, "
            f"T={self.diffusion.num_steps}, steps={self.inference_steps})"
        )
