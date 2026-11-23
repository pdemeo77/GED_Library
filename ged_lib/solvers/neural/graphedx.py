"""GraphEdX: GED with general costs via neural set divergence.

Reference / upstream:
    Jain, E., Roy, I., Meher, S., Chakrabarti, S., & De, A. (2024).
    Graph Edit Distance with General Costs Using Neural Set Divergence.
    NeurIPS 2024. https://github.com/structlearning/GraphEdX (MIT)

Faithful port of the upstream models GRAPHEDX_xor_on_edge (unlabeled) and
GRAPHEDX_xor_on_edge_label (labeled) with the default configuration
(configs/label_symm_configs/aids.yaml + model_configs/*.yaml + the "shallow"
GMN modifier): LAMBDA=1.0, beta=1.0, use_max/use_second_sinkhorn/
use_second_sinkhorn_log/use_h_hp_node=False, use_m_ms_edge=True for the
labeled variant (upstream asserts it) / False for the unlabeled one,
sinkhorn_temp=0.1, noise=0, GMN encoder+propagation with node_state_dim=10,
edge_hidden_sizes=[20], node_hidden_sizes=[10], 5 propagation layers, GRU
node update. The GMN building blocks are vendored from DeepMind's
graph-matching-networks (Apache 2.0) as bundled in the upstream repo.

The model predicts the RAW (unnormalized) GED; ``target_mode`` is "raw".
Upstream trains with a squared hinge loss pushing the output into
[lower_bound, upper_bound]; with lb = ub = true GED this is exactly MSE,
which is what GEDTrainer applies with raw targets.

Our data-adapter edge lists are bidirectional with self-loops (GIN
convention); GraphEdX expects single-direction edges without self-loops
(the propagation layer adds the reverse direction itself and the nC2 edge
machinery uses the upper triangle), so ``forward`` deduplicates.
"""

import torch
import torch.nn as nn
import networkx as nx

from ged_lib.solvers import register_solver
from ged_lib.solvers.neural.data_adapter import nx_to_neural_data
from ged_lib.solvers.neural.models import NeuralGEDSolver


# --------------------------------------------------------------------- #
# Vendored GMN building blocks (DeepMind graph-matching-networks,
# Apache License 2.0; via structlearning/GraphEdX, MIT).
# --------------------------------------------------------------------- #


def _unsorted_segment_sum(data: torch.Tensor, segment_ids: torch.Tensor, num_segments: int):
    """Sum elements grouped by segment id (GMN segment.py)."""
    result = data.new_zeros((num_segments,) + data.shape[1:])
    result.index_add_(0, segment_ids, data)
    return result


class _GMNGraphEncoder(nn.Module):
    """Node-feature MLP encoder (GMN GraphEncoder; no edge MLP upstream)."""

    def __init__(self, node_feature_dim: int, node_hidden_sizes):
        super().__init__()
        layers = [nn.Linear(node_feature_dim, node_hidden_sizes[0])]
        for i in range(1, len(node_hidden_sizes)):
            layers.append(nn.ReLU())
            layers.append(nn.Linear(node_hidden_sizes[i - 1], node_hidden_sizes[i]))
        self.mlp = nn.Sequential(*layers)

    def forward(self, node_features):
        return self.mlp(node_features)


class _GMNGraphPropLayer(nn.Module):
    """GMN graph propagation layer (faithful port of the used options).

    Message net input is [from_state, to_state, edge_feature]; aggregation is
    a segment sum; reverse-direction messages with SHARED parameters
    (reverse_dir_param_different=False in the shallow config); GRU node
    update over [aggregated_messages] (prop_type "embedding").
    """

    def __init__(self, node_state_dim: int, edge_hidden_sizes, node_hidden_sizes):
        super().__init__()
        self.node_state_dim = node_state_dim
        layers = [nn.Linear(edge_hidden_sizes[0] + 1, edge_hidden_sizes[0])]
        for i in range(1, len(edge_hidden_sizes)):
            layers.append(nn.ReLU())
            layers.append(nn.Linear(edge_hidden_sizes[i - 1], edge_hidden_sizes[i]))
        self.message_net = nn.Sequential(*layers)
        self.gru = nn.GRU(node_state_dim * 2, node_state_dim)
        # node_hidden_sizes is unused by the GRU update path (kept for parity)

    def _aggregate(self, node_states, from_idx, to_idx, edge_features, net):
        edge_inputs = torch.cat(
            [node_states[from_idx], node_states[to_idx], edge_features], dim=-1
        )
        return _unsorted_segment_sum(net(edge_inputs), to_idx, node_states.shape[0])

    def forward(self, node_states, from_idx, to_idx, edge_features):
        agg = self._aggregate(node_states, from_idx, to_idx, edge_features, self.message_net)
        rev = self._aggregate(node_states, to_idx, from_idx, edge_features, self.message_net)
        aggregated = agg + rev
        _, new_states = self.gru(
            aggregated.unsqueeze(0), node_states.unsqueeze(0)
        )
        return new_states.squeeze(0)


def _pytorch_sinkhorn_iters(log_alpha, temperature=0.1, num_iters=20):
    """Upstream model_utils.pytorch_sinkhorn_iters (noise_factor=0)."""
    log_alpha = log_alpha / temperature
    batch_size, num_objs, _ = log_alpha.shape
    for _ in range(num_iters):
        log_alpha = log_alpha - torch.logsumexp(log_alpha, dim=2, keepdim=True).view(
            -1, num_objs, 1
        )
        log_alpha = log_alpha - torch.logsumexp(log_alpha, dim=1, keepdim=True).view(
            -1, 1, num_objs
        )
    return torch.exp(log_alpha)


# --------------------------------------------------------------------- #
# GraphEdX model (models/graphedx.py + models/graphedx_label.py)
# --------------------------------------------------------------------- #


class _GraphEdXCore(nn.Module):
    """Shared GraphEdX forward for one pair (batch size 1).

    Defaults follow upstream: use_max=False, no second Sinkhorn,
    use_h_hp_node=False; use_m_ms_edge=True for labeled (upstream assert),
    False for unlabeled.
    """

    def __init__(
        self,
        in_dim: int,
        max_node_set_size: int,
        labeled: bool,
        node_state_dim: int = 10,
        n_prop_layers: int = 5,
        sinkhorn_temp: float = 0.1,
        lambda_node: float = 1.0,
        beta_label: float = 1.0,
    ):
        super().__init__()
        self.labeled = labeled
        self.S = max_node_set_size
        self.sinkhorn_temp = sinkhorn_temp
        self.lambda_node = lambda_node
        self.beta_label = beta_label
        self.n_prop_layers = n_prop_layers
        edge_hidden = 2 * node_state_dim

        self.encoder = _GMNGraphEncoder(in_dim, [node_state_dim])
        self.prop_layer = _GMNGraphPropLayer(
            node_state_dim, [edge_hidden], [node_state_dim]
        )

        self.node_sinkhorn_feature_layers = nn.Sequential(
            nn.Linear(node_state_dim, max_node_set_size),
            nn.ReLU(),
            nn.Linear(max_node_set_size, max_node_set_size),
        )

        sd = torch.ones(max_node_set_size, max_node_set_size).triu(1).nonzero()
        self.register_buffer("source_list", sd[:, 0])
        self.register_buffer("destination_list", sd[:, 1])
        n_c2 = sd.shape[0]
        esd = torch.ones(n_c2, n_c2).nonzero()
        self.register_buffer("edge_source_idx", esd[:, 0])
        self.register_buffer("edge_dest_idx", esd[:, 1])

        self.lrl_network = nn.Sequential(
            nn.Linear(edge_hidden + 1, edge_hidden),
            nn.ReLU(),
            nn.Linear(edge_hidden, edge_hidden),
        )

        if labeled:
            # graph_size_to_mask_map: column-0 indicator per node count
            # (upstream get_node_indicator returns .long())
            mask = torch.zeros(max_node_set_size + 1, max_node_set_size, dtype=torch.bool)
            for k in range(max_node_set_size + 1):
                mask[k, :k] = True
            self.register_buffer("size_indicator", mask)

    def _pad(self, features: torch.Tensor, n: int) -> torch.Tensor:
        return nn.functional.pad(features, (0, 0, 0, self.S - n))

    def _nC2_edge_embeddings(self, H, adj):
        source = H[:, self.source_list, :]
        destination = H[:, self.destination_list, :]
        edge_emb = adj[:, self.source_list, self.destination_list].unsqueeze(-1)
        forward_batch = torch.cat((source, destination, edge_emb), dim=-1)
        backward_batch = torch.cat((destination, source, edge_emb), dim=-1)
        return self.lrl_network(forward_batch) + self.lrl_network(backward_batch)

    def forward(
        self,
        node_states_pair: torch.Tensor,
        from_idx: torch.Tensor,
        to_idx: torch.Tensor,
        edge_features: torch.Tensor,
        n1: int,
        n2: int,
        adj1: torch.Tensor,
        adj2: torch.Tensor,
        labels1: torch.Tensor,
        labels2: torch.Tensor,
    ) -> torch.Tensor:
        """node_states_pair: (n1+n2, in_dim) encoded features are computed here."""
        x = self.encoder(node_states_pair)
        for _ in range(self.n_prop_layers):
            x = self.prop_layer(x, from_idx, to_idx, edge_features)

        h1 = self._pad(x[:n1], n1).unsqueeze(0)  # (1, S, d)
        h2 = self._pad(x[n1:], n2).unsqueeze(0)

        tq = self.node_sinkhorn_feature_layers(h1)
        tc = self.node_sinkhorn_feature_layers(h2)
        node_plan = _pytorch_sinkhorn_iters(
            -torch.cdist(tq, tc, p=1), self.sinkhorn_temp
        )  # (1, S, S)

        e1 = self._nC2_edge_embeddings(h1, adj1.unsqueeze(0))
        e2 = self._nC2_edge_embeddings(h2, adj2.unsqueeze(0))

        sd = torch.stack(
            [self.source_list, self.destination_list], dim=-1
        )  # nC2 x 2
        lookup = torch.cat(
            (sd[self.edge_source_idx], sd[self.edge_dest_idx]), dim=-1
        )  # (nC2^2, 4)
        straight = (
            node_plan[:, lookup[:, 0], lookup[:, 2]]
            * node_plan[:, lookup[:, 1], lookup[:, 3]]
        )
        cross = (
            node_plan[:, lookup[:, 0], lookup[:, 3]]
            * node_plan[:, lookup[:, 1], lookup[:, 2]]
        )
        n_c2 = self.source_list.shape[0]
        edge_plan = (straight + cross).reshape(1, n_c2, n_c2)

        alpha1 = adj1[self.source_list, self.destination_list].long()
        alpha2 = adj2[self.source_list, self.destination_list].long()
        pairwise_xor = (alpha1[:, None] ^ alpha2[None, :]).unsqueeze(0).float()

        if self.labeled:
            edge_align = (
                torch.cdist(e1, e2, p=1) * edge_plan * pairwise_xor
            ).sum(dim=(-1, -2))
        else:
            edge_align = torch.abs(
                alpha1.unsqueeze(-1).unsqueeze(0) * e1 - edge_plan @ (alpha2.unsqueeze(-1).unsqueeze(0) * e2)
            ).sum(dim=(-1, -2))

        node_align = torch.abs(h1 - node_plan @ h2).sum(dim=(-1, -2))

        out = edge_align + self.lambda_node * node_align
        if self.labeled:
            l1 = self._pad(labels1, n1).unsqueeze(0)
            l2 = self._pad(labels2, n2).unsqueeze(0)
            ind1 = self.size_indicator[n1].unsqueeze(0)
            ind2 = self.size_indicator[n2].unsqueeze(0)
            indicator = (ind1[:, :, None] & ind2[:, None, :]).float()
            label_align = 0.5 * (
                torch.cdist(l1, l2, p=1) * node_plan * indicator
            ).sum(dim=(-1, -2))
            out = out + self.beta_label * label_align
        return out


# --------------------------------------------------------------------- #
# Solver
# --------------------------------------------------------------------- #


@register_solver("graphedx")
class GraphEdXSolver(NeuralGEDSolver):
    """GraphEdX solver (Jain et al., NeurIPS 2024) — MIT port.

    Predicts the raw GED via neural set divergence with Sinkhorn transport
    plans (node plan + nC2 edge plan over the XOR edge indicator). Requires
    training via GEDTrainer (target_mode "raw"); an untrained model outputs
    uncalibrated values.

    Args:
        num_labels: Number of node label classes (0/1 = unlabeled variant).
        max_node_set_size: Padded node set size S (upstream AIDS: 20). Must
            be at least the largest graph to be compared.
        node_state_dim: GMN node state dim (upstream shallow: 10).
        n_prop_layers: Propagation steps (upstream: 5).
        device: Torch device.
    """

    def __init__(
        self,
        num_labels: int = 29,
        max_node_set_size: int = 20,
        node_state_dim: int = 10,
        n_prop_layers: int = 5,
        device: str = "cpu",
    ) -> None:
        super().__init__()
        self.num_labels = max(num_labels, 1)
        self.labeled = num_labels > 0
        self.device = torch.device(device)
        self.target_mode = "raw"
        self.max_node_set_size = max_node_set_size

        self.core = _GraphEdXCore(
            in_dim=self.num_labels,
            max_node_set_size=max_node_set_size,
            labeled=self.labeled,
            node_state_dim=node_state_dim,
            n_prop_layers=n_prop_layers,
        )
        self.to(self.device)
        self.eval()

    # -- tensor plumbing ------------------------------------------------ #

    @staticmethod
    def _dedup_edges(edge_index: torch.Tensor, offset: int):
        """Single-direction edge lists without self-loops, offset applied."""
        if edge_index.numel() == 0:
            return torch.zeros(0, dtype=torch.long), torch.zeros(0, dtype=torch.long)
        src, dst = edge_index[0], edge_index[1]
        keep = src < dst
        return (src[keep] + offset), (dst[keep] + offset)

    @staticmethod
    def _dense_adj(edge_index: torch.Tensor, n: int, S: int, device) -> torch.Tensor:
        adj = torch.zeros(S, S, device=device)
        if edge_index.numel() > 0:
            src, dst = edge_index[0], edge_index[1]
            keep = src < dst
            adj[src[keep], dst[keep]] = 1.0
            adj[dst[keep], src[keep]] = 1.0
        return adj

    def _forward_data(self, data: dict) -> torch.Tensor:
        n1, n2 = data["n1"], data["n2"]
        f1, f2 = data["features_1"], data["features_2"]
        from1, to1 = self._dedup_edges(data["edge_index_1"], 0)
        from2, to2 = self._dedup_edges(data["edge_index_2"], n1)
        from_idx = torch.cat([from1, from2])
        to_idx = torch.cat([to1, to2])
        edge_features = torch.ones(
            from_idx.shape[0], 1, device=f1.device, dtype=f1.dtype
        )
        nodes = torch.cat([f1, f2]).to(f1.dtype)
        adj1 = self._dense_adj(data["edge_index_1"], n1, self.max_node_set_size, f1.device)
        adj2 = self._dense_adj(data["edge_index_2"], n2, self.max_node_set_size, f1.device)
        labels1 = f1 if self.labeled else torch.empty(0, device=f1.device)
        labels2 = f2 if self.labeled else torch.empty(0, device=f1.device)
        return self.core(
            nodes, from_idx, to_idx, edge_features, n1, n2, adj1, adj2, labels1, labels2
        )

    def forward(self, data: dict):
        """Return ``(prediction, prediction)`` — both the raw GED estimate.

        GEDTrainer compares ``output[0]`` with the (raw) target and uses
        ``output[1]`` as the GED in original scale for MAE; with
        target_mode "raw" the two coincide.
        """
        out = self._forward_data(data)
        return out.view(1), out.view(1)

    def compute(self, g1: nx.Graph, g2: nx.Graph) -> float:
        if self._both_empty(g1, g2):
            return 0.0
        data = nx_to_neural_data(
            g1,
            g2,
            num_labels=self.num_labels if self.labeled else 0,
            target_mode="raw",
            device=self.device,
        )
        if g1.number_of_nodes() > self.max_node_set_size or (
            g2.number_of_nodes() > self.max_node_set_size
        ):
            raise ValueError(
                f"graph larger than max_node_set_size={self.max_node_set_size}"
            )
        with torch.no_grad():
            out = self._forward_data(data)
        return float(out.item())

    def __repr__(self) -> str:
        return (
            f"GraphEdXSolver(num_labels={self.num_labels}, "
            f"max_node_set_size={self.max_node_set_size})"
        )
