"""Tests for GED_Library core modules."""

import networkx as nx
import numpy as np
import pytest


class TestCostModel:
    def test_default_sub_same_label(self):
        from ged_lib.cost import CostModel

        cm = CostModel()
        g = nx.Graph()
        g.add_node(0, label="C")
        g.add_node(1, label="C")
        assert cm.node_sub_cost(g, g, 0, 1) == 0.0

    def test_default_sub_diff_label(self):
        from ged_lib.cost import CostModel

        cm = CostModel()
        g1 = nx.Graph()
        g1.add_node(0, label="C")
        g2 = nx.Graph()
        g2.add_node(0, label="N")
        assert cm.node_sub_cost(g1, g2, 0, 0) == 1.0

    def test_float_sub_costs_accepted(self):
        """Float substitution costs must work as documented (regression: raised TypeError)."""
        from ged_lib.cost import CostModel

        cm = CostModel(node_sub_cost=0.5, edge_sub_cost=0.25)
        g1 = nx.Graph()
        g1.add_node(0, label="C")
        g1.add_node(1, label="C")
        g1.add_edge(0, 1)
        g2 = nx.Graph()
        g2.add_node(0, label="N")
        g2.add_node(1, label="N")
        g2.add_edge(0, 1)
        assert cm.node_sub_cost(g1, g2, 0, 0) == 0.5
        assert cm.edge_sub_cost(g1, g2, (0, 1), (0, 1)) == 0.25

    def test_unit_cost(self):
        from ged_lib.cost import UnitCostModel

        cm = UnitCostModel()
        g1 = nx.Graph()
        g1.add_node(0, label="C")
        g2 = nx.Graph()
        g2.add_node(0, label="C")
        assert cm.node_sub_cost(g1, g2, 0, 0) == 1.0


class TestGraphIO:
    def test_csv_row_to_graph(self):
        from ged_lib.graph import csv_row_to_graph

        g = csv_row_to_graph("[[0, 1], [1, 2]]", ["C", "N", "O"])
        assert g.number_of_nodes() == 3
        assert g.number_of_edges() == 2
        assert g.nodes[0]["label"] == "C"

    def test_csv_row_unlabeled(self):
        from ged_lib.graph import csv_row_to_graph

        g = csv_row_to_graph("[[0, 1], [1, 2]]")
        assert g.number_of_edges() == 2

    def test_nx_to_tensors(self):
        from ged_lib.graph import nx_to_tensors

        g = nx.Graph()
        g.add_node(0, label="C")
        g.add_node(1, label="N")
        g.add_edge(0, 1)
        t = nx_to_tensors(g)
        assert t["n"] == 2
        assert t["m"] == 1
        assert t["adj"].shape == (2, 2)
        assert t["has_labels"] is True


class TestDatasetLoader:
    def test_load_aids(self):
        from ged_lib import load_dataset

        graphs, gt = load_dataset("AIDS")
        assert len(graphs) > 0
        assert len(gt) > 0
        g = list(graphs.values())[0]
        assert isinstance(g, nx.Graph)

    def test_load_linux(self):
        from ged_lib import load_dataset

        graphs, gt = load_dataset("Linux")
        assert len(graphs) > 0

    def test_unknown_dataset(self):
        from ged_lib import load_dataset

        with pytest.raises(ValueError):
            load_dataset("UNKNOWN")


class TestHungarianSolver:
    def test_identical_graphs(self):
        from ged_lib import HungarianSolver

        g = nx.Graph()
        g.add_node(0)
        g.add_node(1)
        solver = HungarianSolver()
        assert solver.compute(g, g) == 0.0

    def test_empty_graphs(self):
        from ged_lib import HungarianSolver

        g1 = nx.Graph()
        g2 = nx.Graph()
        solver = HungarianSolver()
        assert solver.compute(g1, g2) == 0.0

    def test_labeled_graphs(self):
        from ged_lib import HungarianSolver

        g1 = nx.Graph()
        g1.add_node(0, label="C")
        g1.add_node(1, label="N")
        g1.add_edge(0, 1)
        g2 = nx.Graph()
        g2.add_node(0, label="C")
        g2.add_node(1, label="O")
        g2.add_edge(0, 1)
        solver = HungarianSolver()
        ged = solver.compute(g1, g2)
        assert ged > 0.0

    def test_pairwise(self):
        from ged_lib import HungarianSolver

        g1 = nx.Graph()
        g1.add_node(0)
        g1.add_node(1)
        g2 = nx.Graph()
        g2.add_node(0)
        g2.add_node(1)
        g3 = nx.Graph()
        g3.add_node(0)
        solver = HungarianSolver()
        D = solver.compute_pairwise([g1, g2, g3])
        assert D.shape == (3, 3)
        assert D[0, 1] == 0.0
        assert D[0, 0] == 0.0
        assert D[0, 2] > 0.0


class TestGEDGWSolver:
    def test_identical_graphs(self):
        from ged_lib import GEDGWSolver

        g = nx.Graph()
        g.add_edge(0, 1)
        solver = GEDGWSolver()
        assert solver.compute(g, g) == pytest.approx(0.0, abs=1e-6)

    def test_different_structure(self):
        from ged_lib import GEDGWSolver

        g1 = nx.Graph()
        g1.add_edge(0, 1)
        g2 = nx.Graph()
        g2.add_node(0)
        g2.add_node(1)
        solver = GEDGWSolver()
        ged = solver.compute(g1, g2)
        assert ged > 0.0


class TestEvaluation:
    def test_evaluation_result(self):
        from ged_lib.evaluation.metrics import EvaluationResult

        r = EvaluationResult(solver_name="test", dataset_name="AIDS", mae=0.5)
        d = r.to_dict()
        assert d["mae"] == 0.5
        assert "solver=" in str(r)


class TestSolverRegistry:
    def test_list_solvers(self):
        from ged_lib import list_solvers

        solvers = list_solvers()
        assert "hungarian" in solvers
        assert "gedgw" in solvers

    def test_solver_names(self):
        from ged_lib import list_solvers

        solvers = list_solvers()
        for name, cls in solvers.items():
            assert hasattr(cls, "compute")


class TestLabelEncoding:
    """Tests that verify label features are correctly encoded (§1.1 regression)."""

    def test_aids_label_features_not_all_zeros(self):
        """One-hot features for AIDS graphs must not be all-zeros (§1.1)."""
        import torch

        from ged_lib import load_dataset
        from ged_lib.solvers.neural.data_adapter import (
            nx_to_neural_data,
            get_num_labels,
            get_label_map,
        )

        graphs, _ = load_dataset("AIDS")
        num_labels = get_num_labels(graphs, "AIDS")
        label_map = get_label_map("AIDS")

        g = list(graphs.values())[0]
        data = nx_to_neural_data(
            g, g, num_labels=num_labels, device=torch.device("cpu"), label_map=label_map
        )
        features = data["features_1"]
        assert features.shape[1] == 29
        assert features.sum().item() > 0, "One-hot features should not be all-zeros"
        # Each node should have exactly one one-hot bit set
        assert torch.allclose(features.sum(dim=1), torch.ones(features.shape[0]))

    def test_label_map_loads_correctly(self):
        from ged_lib.solvers.neural.data_adapter import get_label_map

        lm = get_label_map("AIDS")
        assert lm is not None
        assert len(lm) == 29
        assert lm["C"] == 4
        assert lm["N"] == 14
        assert lm["O"] == 16

    def test_resolve_label_with_map(self):
        from ged_lib.solvers.neural.data_adapter import resolve_label

        lm = {"C": 4, "N": 14}
        assert resolve_label("C", 29, lm) == 4
        assert resolve_label("N", 29, lm) == 14
        assert resolve_label("X", 29, lm) == -1

    def test_resolve_label_without_map(self):
        from ged_lib.solvers.neural.data_adapter import resolve_label

        assert resolve_label("C", 29, None) == -1
        assert resolve_label(4, 29, None) == 4
        assert resolve_label(99, 29, None) == -1

    def test_nx_to_tensors_with_label_map(self):
        from ged_lib.graph import nx_to_tensors

        g = nx.Graph()
        g.add_node(0, label="C")
        g.add_node(1, label="N")
        g.add_edge(0, 1)
        label_map = {"C": 4, "N": 14}
        t = nx_to_tensors(g, num_labels=29, label_map=label_map)
        assert t["features"].shape == (2, 29)
        assert t["features"][0, 4] == 1.0  # C -> index 4
        assert t["features"][1, 14] == 1.0  # N -> index 14
        assert t["features"].sum() == 2.0


class TestNeuralSolvers:
    """Smoke tests: forward pass on tiny graphs for all neural solvers."""

    @staticmethod
    def _make_pair(solver_class, num_labels=2, device="cpu", **kwargs):
        """Build a tiny 2-3 node graph pair and run compute()."""

        g1 = nx.Graph()
        g1.add_node(0, label=0)
        g1.add_node(1, label=1)
        g1.add_edge(0, 1)

        g2 = nx.Graph()
        g2.add_node(0, label=0)
        g2.add_node(1, label=1)
        g2.add_node(2, label=0)
        g2.add_edge(0, 1)
        g2.add_edge(1, 2)

        solver = solver_class(num_labels=num_labels, device=device, **kwargs)
        ged = solver.compute(g1, g2)
        return ged

    def test_gediot_smoke(self):
        from ged_lib import GEDIOTSolver

        ged = self._make_pair(GEDIOTSolver)
        assert isinstance(ged, float)
        assert ged >= 0

    def test_gedgnn_smoke(self):
        from ged_lib import GedGNNSolver

        ged = self._make_pair(GedGNNSolver)
        assert isinstance(ged, float)

    def test_simgnn_smoke(self):
        from ged_lib import SimGNNSolver

        ged = self._make_pair(SimGNNSolver)
        assert isinstance(ged, float)

    def test_tagsim_smoke(self):
        from ged_lib import TaGSimSolver

        ged = self._make_pair(TaGSimSolver)
        assert isinstance(ged, float)

    def test_gpn_smoke(self):
        from ged_lib import GPNSolver

        ged = self._make_pair(GPNSolver)
        assert isinstance(ged, float)

    def test_egsc_smoke(self):
        from ged_lib import EGSCSolver

        ged = self._make_pair(EGSCSolver)
        assert isinstance(ged, float)

    def test_greed_smoke(self):
        from ged_lib import GREEDSolver

        ged = self._make_pair(GREEDSolver)
        assert isinstance(ged, float)

    def test_gedgnn_full_smoke(self):
        from ged_lib import GEDGNNFullSolver

        ged = self._make_pair(GEDGNNFullSolver)
        assert isinstance(ged, float)

    def test_grasp_smoke(self):
        from ged_lib import GraspSolver

        ged = self._make_pair(GraspSolver)
        assert isinstance(ged, float)


class TestKBestMatchingFixes:
    """Regression tests for the GedGNN-Full k-best post-processing fixes.

    Covers verification_report.md statements S1-S3 plus the reviewer's
    additional findings (unlabeled node term, weight-matrix scaling).
    """

    @staticmethod
    def _path_vs_triangle():
        """g1: path 0-1-2 (2 edges), g2: triangle (3 edges); distinct labels.

        Adjacencies include self-loops exactly like production edge_index.
        True GED of the identity mapping = 1 (one edge insertion).
        """
        import torch

        A1 = torch.eye(3)
        A1[0, 1] = A1[1, 0] = 1.0
        A1[1, 2] = A1[2, 1] = 1.0
        A2 = torch.ones(3, 3)
        f = torch.eye(3)
        return A1, A2, f, f

    def test_root_lb_is_unconstrained(self):
        """Root lower bound must be the full-space bound (|E1-E2| + label term),
        not the best matching's own GED (which disabled the whole search)."""

        from ged_lib.solvers.neural.kbest_matching import _GedLowerBound

        A1, A2, f1, f2 = self._path_vs_triangle()
        lb = _GedLowerBound(A1, A2, f1, f2)
        # |E1 - E2| = 1; label sums identical -> 0; unconstrained space
        assert lb.compute([], []) == pytest.approx(1.0)

    def test_full_mapping_edge_term(self):
        """GED of the identity mapping must be 1.0 (one edge insertion).

        The old total-edge-count formula returned 1.5 (the reviewer's
        synthetic case): it added |E1-E2|/2 even for full mappings.
        """
        from ged_lib.solvers.neural.kbest_matching import _GedLowerBound

        A1, A2, f1, f2 = self._path_vs_triangle()
        lb = _GedLowerBound(A1, A2, f1, f2)
        assert lb.compute([], [0, 1, 2]) == pytest.approx(1.0)

    def test_unlabeled_node_term(self):
        """Unlabeled graphs: node term must be |n2-n1| (upstream branch),
        not the constant-feature intersection that gave 2*(n2-n1)."""
        import torch

        from ged_lib.solvers.neural.kbest_matching import _GedLowerBound

        A1 = torch.ones(2, 2)  # edge 0-1 + self-loops
        A2 = torch.zeros(3, 3)
        A2[0, 0] = A2[1, 1] = A2[2, 2] = 1.0
        A2[0, 1] = A2[1, 0] = 1.0  # edge 0-1, node 2 isolated
        f1 = torch.full((2, 1), 2.0)
        f2 = torch.full((3, 1), 2.0)
        lb = _GedLowerBound(A1, A2, f1, f2)
        assert lb.compute([0], [1]) == pytest.approx(1.0)

    def test_kbest_expands_and_finds_optimum(self):
        """With weights forcing a bad first matching, the search must expand
        (k > 1) and discover the identity matching with GED 1."""
        import torch

        from ged_lib.solvers.neural.kbest_matching import KBestMSolver

        A1 = torch.ones(2, 2)  # g1: edge 0-1 + loops
        A2 = torch.zeros(3, 3)
        for i in range(3):
            A2[i, i] = 1.0
        A2[0, 1] = A2[1, 0] = 1.0  # g2: edge 0-1 + isolated node 2

        f1 = torch.zeros(2, 3)
        f1[0, 0] = f1[1, 1] = 1.0  # labels a, b
        f2 = torch.eye(3)  # labels a, b, c

        # Best full matching (max weight) = {0->2, 1->0} (GED 5); the optimum
        # identity {0->0, 1->1} (GED 1) must be reached by k-best expansion.
        W = torch.tensor([[1.0, 1.0, 10.0], [10.0, 1.0, 1.0]])
        solver = KBestMSolver(W, A1, A2, f1, f2)
        solver.solve(k=10)
        assert solver.k > 1, "k-best search never expanded (dead code regression)"
        assert solver.min_ged == pytest.approx(1.0)

    def test_weight_matrix_softmax_scaled(self, monkeypatch):
        """The matrix handed to KBestMSolver must be round(softmax*1e9+1):
        positive integers (raw logits break the max-weight search)."""
        import torch

        import ged_lib.solvers.neural.gedgnn_full as gedgnn_full_mod

        captured = {}

        class _Capture:
            def __init__(self, weight, *args, **kwargs):
                captured["weight"] = weight
                raise RuntimeError("capture and stop")

        monkeypatch.setattr(gedgnn_full_mod, "KBestMSolver", _Capture)
        solver = gedgnn_full_mod.GEDGNNFullSolver(num_labels=2)
        g1 = nx.Graph()
        g1.add_node(0, label=0)
        g1.add_node(1, label=1)
        g1.add_edge(0, 1)
        g2 = nx.Graph()
        g2.add_node(0, label=0)
        g2.add_node(1, label=1)
        g2.add_node(2, label=0)
        g2.add_edge(0, 1)
        result = solver.compute(g1, g2)  # falls back to the neural GED
        assert isinstance(result, float) and result >= 0.0
        w = captured["weight"]
        assert w.min().item() >= 1.0
        assert torch.equal(w, w.round())


class TestTrainerMappingLoss:
    """GEDTrainer with TaGED mapping/component losses (upstream regimes)."""

    @staticmethod
    def _synthetic_taged(trainer):
        """Build a synthetic TaGED dict consistent with trainer.train_pairs."""
        taged = {}
        for id1, id2, ged in trainer.train_pairs:
            n1 = trainer.graphs[id1].number_of_nodes()
            n2 = trainer.graphs[id2].number_of_nodes()
            small, big = min(n1, n2), max(n1, n2)
            # one valid matching: identity on the first `small` big-nodes
            matchings = [list(range(small))]
            taged[(id1, id2)] = (ged, 1.0, 0.0, 0.0, matchings)
        return taged

    def _tiny_trainer(self, model, tmp_path, mapping_loss=None):
        from ged_lib.solvers.neural.trainer import GEDTrainer

        return GEDTrainer(
            model,
            dataset_name="AIDS",
            num_epochs=1,
            batch_size=8,
            max_pairs=16,
            save_dir=str(tmp_path / "ckpts"),
            mapping_loss=mapping_loss,
        )

    def test_mapping_loss_gediot(self, tmp_path):
        import torch

        from ged_lib import GEDIOTSolver

        torch.manual_seed(0)
        trainer = self._tiny_trainer(GEDIOTSolver(num_labels=29), tmp_path)
        trainer._taged = self._synthetic_taged(trainer)
        trainer.mapping_loss = True
        history = trainer.train()
        assert len(history["train_loss"]) == 1
        assert history["train_loss"][0] == history["train_loss"][0]  # finite
        assert trainer.used_mapping_loss, "mapping loss term was never applied"

    def test_mapping_loss_gedgnn_weight_regime(self, tmp_path):
        import torch

        from ged_lib import GedGNNSolver

        torch.manual_seed(0)
        trainer = self._tiny_trainer(GedGNNSolver(num_labels=29), tmp_path)
        trainer._taged = self._synthetic_taged(trainer)
        trainer.mapping_loss = True
        trainer.train()
        assert trainer.used_mapping_loss

    def test_component_loss_tagsim(self, tmp_path):
        import torch

        from ged_lib import TaGSimSolver

        torch.manual_seed(0)
        trainer = self._tiny_trainer(TaGSimSolver(num_labels=29), tmp_path)
        trainer._taged = self._synthetic_taged(trainer)
        trainer.mapping_loss = True
        trainer.train()
        assert trainer.used_component_loss, "TaGSim component loss was never applied"

    def test_no_taged_falls_back_to_mse(self, tmp_path):
        import torch

        from ged_lib import GEDIOTSolver

        torch.manual_seed(0)
        trainer = self._tiny_trainer(GEDIOTSolver(num_labels=29), tmp_path)
        trainer._taged = None
        trainer.mapping_loss = False
        trainer.train()
        assert not trainer.used_mapping_loss and not trainer.used_component_loss

    def test_real_taged_end_to_end(self, tmp_path):
        """End-to-end with the real downloaded TaGED.json (skipped if absent)."""
        from pathlib import Path

        import torch

        from ged_lib import GedGNNSolver

        taged_path = Path(__file__).resolve().parent.parent / "True_GED" / "AIDS" / "TaGED.json"
        if not taged_path.exists():
            pytest.skip("TaGED.json not downloaded (scripts/download_taged.py)")

        torch.manual_seed(0)
        trainer = self._tiny_trainer(GedGNNSolver(num_labels=29), tmp_path)
        assert trainer._taged is not None and len(trainer._taged) > 200_000
        assert trainer.mapping_loss is True
        trainer.train()
        assert trainer.used_mapping_loss


class TestHEDSolver:
    """Tests for the HED solver (Fischer et al. 2015, priba port)."""

    def test_identical_graphs_zero(self):
        from ged_lib import HEDSolver

        g = nx.Graph()
        g.add_node(0, label="C")
        g.add_node(1, label="C")
        g.add_edge(0, 1)
        assert HEDSolver().compute(g, g) == pytest.approx(0.0)

    def test_symmetry(self):
        import random

        from ged_lib import HEDSolver

        random.seed(0)
        g1 = nx.gnp_random_graph(5, 0.4, seed=1)
        g2 = nx.gnp_random_graph(6, 0.4, seed=2)
        for n in g1.nodes():
            g1.nodes[n]["label"] = random.choice(["C", "N"])
        for n in g2.nodes():
            g2.nodes[n]["label"] = random.choice(["C", "N"])
        s = HEDSolver()
        assert s.compute(g1, g2) == pytest.approx(s.compute(g2, g1), abs=1e-9)

    def test_empty_vs_graph_costs_nodes_plus_edges(self):
        from ged_lib import HEDSolver

        g = nx.Graph()
        g.add_nodes_from(range(3))
        g.add_edge(0, 1)
        g.add_edge(1, 2)
        # unit costs: 3 nodes + 2 edges (each node pays half its incident edges)
        assert HEDSolver().compute(g, nx.Graph()) == pytest.approx(5.0)

    def test_lower_bound_property_vs_networkx(self):
        """HED is a lower-bound style approximation: HED <= exact GED."""
        import random

        from ged_lib import HEDSolver

        from networkx.algorithms.similarity import graph_edit_distance

        random.seed(42)
        solver = HEDSolver()
        for _ in range(3):
            g1 = nx.gnp_random_graph(4, 0.5, seed=random.randint(0, 999))
            g2 = nx.gnp_random_graph(5, 0.5, seed=random.randint(0, 999))
            for n in g1.nodes():
                g1.nodes[n]["label"] = random.choice(["A", "B"])
            for n in g2.nodes():
                g2.nodes[n]["label"] = random.choice(["A", "B"])
            exact = graph_edit_distance(g1, g2)
            assert exact is not None
            assert solver.compute(g1, g2) <= exact + 1e-9

    def test_registered(self):
        from ged_lib import list_solvers

        assert "hed" in list_solvers()


class TestTaGEDLoader:
    """Tests for the TaGED (mapping-augmented ground truth) loader."""

    @staticmethod
    def _write_taged(tmp_path, entries):
        import json

        folder = tmp_path / "AIDS"
        folder.mkdir()
        (folder / "TaGED.json").write_text(json.dumps(entries), encoding="utf-8")
        return folder.parent

    def test_load_taged(self, tmp_path):
        from ged_lib.dataset.loader import load_taged

        root = self._write_taged(
            tmp_path,
            [
                # one matching [0, 1]: small-graph node 0 -> 0, node 1 -> 1
                [8116, 559, 1, 1, 0, 0, [[0, 1]]],
                # TWO matchings: [2, 0] and [1, 0] (each length n_small)
                [8116, 5726, 3, 1, 1, 1, [[2, 0], [1, 0]]],
            ],
        )
        taged = load_taged("aids", root=str(root))
        assert set(taged) == {(8116, 559), (8116, 5726)}
        ged, nc, in_, ie, matchings = taged[(8116, 559)]
        assert (ged, nc, in_, ie) == (1.0, 1.0, 0.0, 0.0)
        assert matchings == [[0, 1]]
        assert taged[(8116, 5726)][4] == [[2, 0], [1, 0]]

    def test_load_taged_missing_raises(self, tmp_path):
        from ged_lib.dataset.loader import load_taged

        with pytest.raises(FileNotFoundError, match="download_taged"):
            load_taged("AIDS", root=str(tmp_path))

    def test_lookup_both_orders_stored_orientation(self):
        from ged_lib.dataset.loader import taged_lookup

        # stored (small=1, big=2): two matchings, small-graph orientation
        taged = {(1, 2): (3.0, 1.0, 1.0, 1.0, [[0, 1], [1, 0]])}
        _, _, _, _, m = taged_lookup(taged, 1, 2)
        assert m == [[0, 1], [1, 0]]
        # reversed query: same entry, same stored orientation
        assert taged_lookup(taged, 2, 1) == taged_lookup(taged, 1, 2)
        assert taged_lookup(taged, 7, 8) is None

    def test_taged_mapping_matrix_union(self):
        import numpy as np

        from ged_lib.dataset.loader import taged_mapping_matrix

        # matchings [0,1] -> (0,0),(1,1); [1,0] -> (0,1),(1,0)
        matchings = [[0, 1], [1, 0]]
        # g1 is the smaller side (n1=2, n2=3): direct orientation
        m = taged_mapping_matrix(matchings, 2, 3)
        assert m.shape == (2, 3)
        assert np.array_equal(m, np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0]]))
        # g2 is the smaller side (n1=3, n2=2): transposed orientation
        m_t = taged_mapping_matrix(matchings, 3, 2)
        assert m_t.shape == (3, 2)
        assert np.array_equal(m_t, np.array([[1.0, 1.0], [1.0, 1.0], [0.0, 0.0]]))


class TestUpstreamAlignmentFixes:
    """Regression tests for the design-alignment fixes (NEXT_STEPS §1B)."""

    def test_gedgnn_uses_plain_gin_encoder(self):
        from ged_lib import GedGNNSolver
        from ged_lib.solvers.neural.models import _PlainGINEncoder

        s = GedGNNSolver(num_labels=4)
        assert isinstance(s.gin, _PlainGINEncoder)
        assert not hasattr(s.gin, "mlp"), "multi-scale MLP belongs to GEDIOT only"

    def test_gediot_keeps_multiscale_encoder(self):
        from ged_lib import GEDIOTSolver

        s = GEDIOTSolver(num_labels=4)
        assert hasattr(s.gin, "mlp"), "GEDIOT keeps the multi-scale encoder"

    def test_gedgnn_full_uses_plain_encoder(self):
        from ged_lib import GEDGNNFullSolver
        from ged_lib.solvers.neural.models import _PlainGINEncoder

        s = GEDGNNFullSolver(num_labels=4)
        assert isinstance(s.gin, _PlainGINEncoder)

    def test_simgnn_single_bottleneck_head(self):
        from ged_lib import SimGNNSolver

        s = SimGNNSolver(num_labels=4)
        assert not hasattr(s, "fc2") and not hasattr(s, "fc3")
        assert s.fc1.out_features == 16
        assert s.scoring.in_features == 16

    def test_gpn_upstream_defaults(self):
        from ged_lib import GPNSolver

        s = GPNSolver(num_labels=4)
        assert s.target_mode == "linear"
        assert s.fc1.out_features == 16  # bottleneck (16,)
        assert s.conv1.nn[0].out_features == 128  # filters (128, 64, 32)

    def test_gediot_upstream_defaults(self):
        from ged_lib import GEDIOTSolver

        s = GEDIOTSolver(num_labels=4)
        assert s.fc1.out_features == 16  # bottleneck (16, 8, 4)
        assert s.gin.conv1.nn[0].out_features == 128  # filters (128, 64, 32)

    def test_tensor_network_bias_xavier(self):
        import torch

        from ged_lib.solvers.neural.layers import TensorNetworkModule

        torch.manual_seed(0)
        tn = TensorNetworkModule(8, 16)
        assert (tn.bias != 0).any(), "bias must be xavier-initialized, not zeros"

    def test_gedgw_union_label_encoding(self):
        from ged_lib.solvers.gedgw import _get_label_features, _union_label_map

        g1 = nx.Graph()
        g1.add_node(0, label="B")
        g2 = nx.Graph()
        g2.add_node(0, label="A")
        g2.add_node(1, label="B")
        m = _union_label_map(g1, g2)
        f1 = _get_label_features(g1, label_to_idx=m)
        f2 = _get_label_features(g2, label_to_idx=m)
        # "B" must sit in the SAME column in both matrices (the old per-graph
        # encoding put it in column 0 of f1 and column 1 of f2)
        assert f1.shape[1] == f2.shape[1]
        assert f1[0, m["B"]] == 1.0
        assert f2[1, m["B"]] == 1.0


class TestGraspFixes:
    """Regression tests for the Grasp fidelity fixes (verification_report.md S5)."""

    @staticmethod
    def _path_edge_index():
        """Path 0-1-2, direction-duplicated + self-loops (production format)."""
        import torch

        return torch.tensor(
            [[0, 1, 1, 2, 0, 1, 2], [1, 0, 2, 1, 0, 1, 2]], dtype=torch.long
        )

    def test_degree_excludes_self_loops(self):
        """Degrees must equal the undirected degree (self-loops skipped, one
        count per direction pair); the old version added the self-loop (+1)."""
        import torch

        from ged_lib import GraspSolver

        s = GraspSolver(num_labels=2, filters=8)
        deg = s._compute_degree(self._path_edge_index(), 3)
        assert torch.equal(deg, torch.tensor([[1.0], [2.0], [1.0]]))

    def test_final_mlp_input_width(self):
        """Final MLP input = raw features + 6 level outputs (degree NOT in)."""
        from ged_lib import GraspSolver

        s = GraspSolver(num_labels=4, filters=8)
        assert s.mlp[0].in_features == 4 + 6 * 8

    def test_pattern_features_are_raw_conv_outputs(self):
        """Level features feeding pattern matrices must be raw conv outputs
        (the old code applied ReLU, and dropout, before both concat and patterns)."""
        import torch

        from ged_lib import GraspSolver

        torch.manual_seed(0)
        s = GraspSolver(num_labels=2, filters=8)
        s.train()
        features = torch.eye(2)
        edge_index = torch.tensor([[0, 1, 0, 1], [1, 0, 0, 1]], dtype=torch.long)
        _, _, x1, *_ = s._conv_pass(edge_index, features)
        assert (x1 < 0).any(), "level features must be raw conv outputs, not post-ReLU"

    def test_dropout_zero_deterministic_training(self):
        """dropout=0.0 must make the conv pass deterministic in train mode."""
        import torch

        from ged_lib import GraspSolver

        torch.manual_seed(0)
        s = GraspSolver(num_labels=2, filters=8, dropout=0.0)
        s.train()
        features = torch.eye(2)
        edge_index = torch.tensor([[0, 1, 0, 1], [1, 0, 0, 1]], dtype=torch.long)
        out_a = s._conv_pass(edge_index, features)[0]
        out_b = s._conv_pass(edge_index, features)[0]
        assert torch.equal(out_a, out_b)


class TestEGSCFixes:
    """Regression tests for the EGSC fidelity fix (verification_report.md S4)."""

    def test_se_tensor_network_head_depth(self):
        """The SE tensor-network head must match upstream fc1: exactly two
        Linear layers (the fc0 block is dead code upstream)."""
        import torch

        from ged_lib.solvers.neural.egsc import _SETensorNetwork

        dim = 16
        mod = _SETensorNetwork(dim)
        linears = [m for m in mod.fc_out if isinstance(m, torch.nn.Linear)]
        assert len(linears) == 2
        assert linears[0].in_features == 2 * dim
        assert linears[0].out_features == 2 * dim
        assert linears[1].out_features == dim // 2
        emb1 = torch.randn(dim, 1)  # graph-level embeddings (dim, 1)
        emb2 = torch.randn(dim, 1)
        out = mod(emb1, emb2)
        assert out.shape == (1, dim // 2)


class TestNeuralEmptyGraphGuard:
    """Regression test for the P1 fix: neural solvers on two empty graphs.

    Previously this hit a division-by-zero (avg_v == 0) and/or a BatchNorm
    error on 0 samples. It must now return 0.0.
    """

    def test_empty_graphs_gediot(self):
        import networkx as nx

        from ged_lib import GEDIOTSolver

        g = nx.Graph()
        solver = GEDIOTSolver(num_labels=2)
        assert solver.compute(g, g) == 0.0

    def test_empty_graphs_greed_exp_mode(self):
        import networkx as nx

        from ged_lib import GREEDSolver

        g = nx.Graph()
        solver = GREEDSolver(num_labels=2)  # default target_mode="exp"
        assert solver.compute(g, g) == 0.0

    def test_empty_graphs_grasp(self):
        import networkx as nx

        from ged_lib import GraspSolver

        g = nx.Graph()
        solver = GraspSolver(num_labels=2)
        assert solver.compute(g, g) == 0.0


class TestSetSeed:
    def test_set_seed_reproducibility(self):
        from ged_lib import set_seed

        set_seed(123)
        import numpy as np

        a = np.random.rand(5)
        set_seed(123)
        b = np.random.rand(5)
        np.testing.assert_array_equal(a, b)


class TestSolverRepr:
    def test_hungarian_repr(self):
        from ged_lib import HungarianSolver

        solver = HungarianSolver()
        r = repr(solver)
        assert "HungarianSolver" in r

    def test_gediot_repr(self):
        from ged_lib import GEDIOTSolver

        solver = GEDIOTSolver(num_labels=2)
        r = repr(solver)
        assert "GEDIOTSolver" in r


class TestIsolatedNodes:
    """Regression test for §3.1 — isolated nodes preserved in unlabeled graphs."""

    def test_unlabeled_graph_preserves_isolated_nodes(self):
        from ged_lib.graph import csv_row_to_graph

        # Edge list references nodes 0, 1, 2; node 3 is isolated (max_id=2, no issue)
        # Edge list references 0, 2 but not 1; node 1 is isolated
        g = csv_row_to_graph("[[0, 2]]")
        # With the fix, all nodes in [0, max_id=2] should be present
        assert g.number_of_nodes() == 3
        assert 0 in g.nodes()
        assert 1 in g.nodes()
        assert 2 in g.nodes()


class TestHungarianEdgeCost:
    """Regression test for §1.2 — edge substitution cost should be 0.0."""

    def test_edge_sub_cost_is_zero(self):
        from ged_lib.cost import CostModel

        cm = CostModel()
        g = nx.Graph()
        g.add_edge(0, 1)
        assert cm._default_edge_sub_cost(g, g, (0, 1), (0, 1)) == 0.0

    def test_identical_unlabeled_graphs_zero_ged(self):
        from ged_lib import HungarianSolver

        g = nx.Graph()
        g.add_node(0)
        g.add_node(1)
        g.add_edge(0, 1)
        solver = HungarianSolver()
        assert solver.compute(g, g) == 0.0


class TestGEDSFSolver:
    """Smoke tests for GED-SF solvers (Frank-Wolfe + ML regression)."""

    @staticmethod
    def _make_training_data(n_pairs=25):
        """Create tiny labeled graph pairs for training."""
        rng = np.random.RandomState(42)
        graphs = {}
        pairs = []

        # Create 10 small graphs
        for gid in range(10):
            g = nx.Graph()
            n_nodes = rng.randint(3, 6)
            labels = ["C", "N", "O", "S"]
            for i in range(n_nodes):
                g.add_node(i, label=labels[rng.randint(0, len(labels))])
            # Add a few edges
            for i in range(n_nodes - 1):
                if rng.rand() > 0.3:
                    g.add_edge(i, i + 1)
            graphs[gid] = g

        # Create pairs with synthetic GED (edge difference)
        for _ in range(n_pairs):
            id1, id2 = rng.choice(10, size=2, replace=False)
            g1, g2 = graphs[int(id1)], graphs[int(id2)]
            # Synthetic GED: |E1| + |E2| - 2*|intersection|
            e1 = set(g1.edges())
            e2 = set(g2.edges())
            ged = float(len(e1.symmetric_difference(e2)))
            pairs.append((int(id1), int(id2), ged))

        return graphs, pairs

    def test_gedsf_linear_smoke(self):
        """GEDSFSolver(linear) can fit and predict on tiny graphs."""
        from ged_lib import GEDSFSolver

        if GEDSFSolver is None:
            pytest.skip("GEDSFSolver requires scikit-learn")

        graphs, pairs = self._make_training_data()
        solver = GEDSFSolver(
            formulation="linear",
            mu_range=(0.1, 0.5),
            max_iter_fw=10,
            max_graph_size=20,
        )
        solver.fit(graphs, pairs)

        g1, g2 = graphs[0], graphs[1]
        result = solver.compute(g1, g2)
        assert isinstance(result, float)
        assert result >= 0

    def test_gedsf_quadratic_smoke(self):
        """GEDSFSolver(quadratic) can fit and predict on tiny graphs."""
        from ged_lib import GEDSFSolver

        if GEDSFSolver is None:
            pytest.skip("GEDSFSolver requires scikit-learn")

        graphs, pairs = self._make_training_data()
        solver = GEDSFSolver(
            formulation="quadratic",
            mu_range=(0.1, 0.5),
            max_iter_fw=10,
            max_graph_size=20,
        )
        solver.fit(graphs, pairs)

        g1, g2 = graphs[0], graphs[1]
        result = solver.compute(g1, g2)
        assert isinstance(result, float)
        assert result >= 0

    def test_gedsf_repr(self):
        from ged_lib import GEDSFSolver

        if GEDSFSolver is None:
            pytest.skip("GEDSFSolver requires scikit-learn")

        solver = GEDSFSolver(formulation="linear")
        r = repr(solver)
        assert "GEDSFSolver" in r
        assert "unfitted" in r


class TestSession14Fixes:
    """Regression tests covering session-14 bug fixes."""

    # ------------------------------------------------------------------ #
    # 4.1  metrics.py — .statistic fix                                    #
    # ------------------------------------------------------------------ #

    def test_evaluate_solver_returns_spearman(self):
        """evaluate_solver must return numeric spearman_r/kendall_tau without AttributeError."""
        from ged_lib.base import GEDSolver
        from ged_lib.evaluation.metrics import evaluate_solver

        class _ConstantSolver(GEDSolver):
            name = "constant"

            def compute(self, g1, g2):
                return 1.0

        graphs = {}
        gt = []
        for i in range(6):
            g = nx.Graph()
            g.add_node(0)
            g.add_node(1)
            graphs[i] = g
        for i in range(5):
            gt.append((i, i + 1, float(i + 1)))

        solver = _ConstantSolver()
        result = evaluate_solver(solver, graphs, gt, dataset_name="test")
        assert isinstance(result.spearman_r, float)
        assert isinstance(result.kendall_tau, float)

    # ------------------------------------------------------------------ #
    # 4.2  GED-SF smoke + pre-fit guard                                   #
    # ------------------------------------------------------------------ #

    def test_gedsf_compute_before_fit_raises(self):
        """compute() on an unfitted GEDSFSolver must raise RuntimeError."""
        from ged_lib import GEDSFSolver

        solver = GEDSFSolver()
        g = nx.path_graph(3)
        with pytest.raises(RuntimeError):
            solver.compute(g, g)

    def test_gedsf_fit_and_compute_tiny(self):
        """fit() + compute() on 4 tiny synthetic graphs returns a non-negative float."""
        from ged_lib import GEDSFSolver

        rng = np.random.RandomState(0)
        graphs = {}
        for gid in range(4):
            g = nx.Graph()
            for i in range(3):
                g.add_node(i)
            g.add_edge(0, 1)
            if gid % 2 == 0:
                g.add_edge(1, 2)
            graphs[gid] = g

        pairs = [(0, 1, 1.0), (0, 2, 0.0), (1, 3, 1.0),
                 (2, 3, 1.0), (0, 3, 0.0), (1, 2, 1.0),
                 (0, 1, 1.0), (2, 3, 1.0), (1, 3, 1.0),
                 (0, 2, 0.0), (0, 3, 0.0), (1, 2, 1.0),
                 (0, 1, 1.0), (2, 3, 1.0), (0, 3, 0.0),
                 (1, 2, 1.0), (0, 2, 0.0), (1, 3, 1.0),
                 (0, 1, 1.0), (2, 3, 1.0)]

        solver = GEDSFSolver(
            formulation="linear",
            mu_range=(0.1, 0.5),
            max_iter_fw=10,
            max_graph_size=20,
        )
        solver.fit(graphs, pairs)
        result = solver.compute(graphs[0], graphs[1])
        assert isinstance(result, float)
        assert result >= 0.0

    # ------------------------------------------------------------------ #
    # 4.3  GEDGWSolver label regression                                   #
    # ------------------------------------------------------------------ #

    def test_gedgw_labeled_consistent_features(self):
        """GEDGWSolver(dataset_name='AIDS') produces stable results for labeled graphs."""
        from ged_lib import GEDGWSolver

        g1 = nx.Graph()
        g1.add_node(0, label="C")
        g1.add_node(1, label="N")
        g1.add_edge(0, 1)

        g2 = nx.Graph()
        g2.add_node(0, label="C")
        g2.add_node(1, label="O")
        g2.add_node(2, label="N")
        g2.add_edge(0, 1)
        g2.add_edge(1, 2)

        solver = GEDGWSolver(dataset_name="AIDS")
        r1 = solver.compute(g1, g2)
        r2 = solver.compute(g1, g2)
        assert isinstance(r1, float)
        assert r1 == pytest.approx(r2, rel=1e-6), "Result should be deterministic"


class TestFGWAlignSolver:
    """Tests for FGWAlignSolver (Phase 3 — Session 15)."""

    def test_identical_graphs(self):
        """FGWAlign on identical small graphs should return ~0."""
        from ged_lib.solvers.fgwalign import FGWAlignSolver

        g = nx.Graph()
        g.add_node(0)
        g.add_node(1)
        g.add_edge(0, 1)
        solver = FGWAlignSolver(patience=1, topk=1)
        result = solver.compute(g, g)
        assert result == pytest.approx(0.0, abs=1.0)

    def test_different_structure(self):
        """FGWAlign should return > 0 for structurally different graphs."""
        from ged_lib.solvers.fgwalign import FGWAlignSolver

        g1 = nx.Graph()
        g1.add_node(0)
        g1.add_node(1)
        g1.add_edge(0, 1)

        g2 = nx.Graph()
        g2.add_node(0)
        g2.add_node(1)
        # No edge in g2

        solver = FGWAlignSolver(patience=1, topk=1)
        result = solver.compute(g1, g2)
        assert result > 0.0

    def test_labeled_aids_deterministic(self):
        """FGWAlignSolver with AIDS label map should be deterministic at patience=1."""
        from ged_lib.solvers.fgwalign import FGWAlignSolver

        g1 = nx.Graph()
        g1.add_node(0, label="C")
        g1.add_node(1, label="N")
        g1.add_edge(0, 1)

        g2 = nx.Graph()
        g2.add_node(0, label="C")
        g2.add_node(1, label="O")
        g2.add_node(2, label="N")
        g2.add_edge(0, 1)
        g2.add_edge(1, 2)

        solver = FGWAlignSolver(dataset_name="AIDS", patience=1, topk=1)
        r1 = solver.compute(g1, g2)
        r2 = solver.compute(g1, g2)
        assert r1 == r2, "Single-trial result should be fully deterministic"

    def test_solver_registered(self):
        """FGWAlignSolver must be registered under the key 'fgwalign'."""
        from ged_lib import list_solvers

        assert "fgwalign" in list_solvers()

    @staticmethod
    def _two_node_graph():
        g = nx.Graph()
        g.add_node(0)
        g.add_node(1)
        g.add_edge(0, 1)
        return g

    def test_early_exit_on_stops_at_lower_bound(self):
        """Default (exit-on, official behavior): stops at the first optimum.

        On identical 2-node graphs min_ged = 0 = simple_LB after trial 1, so
        only the first trial's projections are evaluated (EM4 truncation).
        """
        from ged_lib.solvers.fgwalign import FGWAlignSolver

        g = self._two_node_graph()
        solver = FGWAlignSolver(patience=3, topk=2)  # early_exit=True by default
        ged, candidates = solver.compute_with_candidates(g, g)
        assert ged == pytest.approx(0.0)
        assert len(candidates) == 2  # one trial (topk=2), then early exit

    def test_early_exit_off_collects_full_projection_budget(self):
        """exit-off (EM4 coverage protocol): exactly patience x topk projections."""
        from ged_lib.solvers.fgwalign import FGWAlignSolver

        g = self._two_node_graph()
        solver = FGWAlignSolver(patience=3, topk=2, early_exit=False)
        ged, candidates = solver.compute_with_candidates(g, g)
        assert ged == pytest.approx(0.0)
        assert len(candidates) == 6  # 3 trials x 2 projections, no early stop
        for pre_ged, matching in candidates:
            assert pre_ged >= 0
            assert matching.shape == (2, 2)

    def test_early_exit_default_is_true(self):
        """The default must preserve the official early-exit behavior."""
        from ged_lib.solvers.fgwalign import FGWAlignSolver

        assert FGWAlignSolver().early_exit is True


class TestFORISolver:
    """Tests for the FORI solver (D'Ascenzo et al., PVLDB 2025, exact ILP)."""

    def test_identical_graphs_zero(self):
        from ged_lib import FORISolver

        g = nx.Graph([(0, 1), (1, 2), (2, 3)])
        assert FORISolver().compute(g, g) == pytest.approx(0.0)

    def test_empty_graphs(self):
        from ged_lib import FORISolver

        s = FORISolver()
        empty = nx.Graph()
        assert s.compute(empty, empty) == pytest.approx(0.0)
        # 3 nodes + 2 edges, unit costs
        g = nx.path_graph(3)
        assert s.compute(empty, g) == pytest.approx(5.0)
        assert s.compute(g, empty) == pytest.approx(5.0)

    def test_known_values_unit_costs(self):
        from ged_lib import FORISolver

        s = FORISolver()
        # isolated nodes only: |5 - 3| node insertions
        a = nx.Graph()
        a.add_nodes_from(range(3))
        b = nx.Graph()
        b.add_nodes_from(range(5))
        assert s.compute(a, b) == pytest.approx(2.0)
        # P4 vs P3: delete one leaf node and its edge
        assert s.compute(nx.path_graph(4), nx.path_graph(3)) == pytest.approx(2.0)

    def test_self_loop_extension(self):
        from ged_lib import FORISolver

        loop = nx.Graph()
        loop.add_edge(0, 0)
        plain = nx.Graph()
        plain.add_node(0)
        # delete the self-loop, keep the node
        assert FORISolver().compute(loop, plain) == pytest.approx(1.0)

    def test_symmetry(self):
        from ged_lib import FORISolver

        g1 = nx.gnp_random_graph(5, 0.4, seed=1)
        g2 = nx.gnp_random_graph(6, 0.4, seed=2)
        s = FORISolver()
        assert s.compute(g1, g2) == pytest.approx(s.compute(g2, g1), abs=1e-9)

    def test_exact_matches_networkx_unlabeled(self):
        """FORI is exact: must equal networkx GED (unit ins/del, free subst)."""
        import random

        from networkx.algorithms.similarity import graph_edit_distance

        from ged_lib import FORISolver

        random.seed(3)
        s = FORISolver()
        for _ in range(4):
            g1 = nx.gnp_random_graph(random.randint(3, 6), 0.5, seed=random.randint(0, 999))
            g2 = nx.gnp_random_graph(random.randint(3, 6), 0.5, seed=random.randint(0, 999))
            exact = graph_edit_distance(
                g1, g2,
                node_subst_cost=lambda a, b: 0.0,
                edge_subst_cost=lambda a, b: 0.0,
            )
            assert s.compute(g1, g2) == pytest.approx(exact)

    def test_exact_matches_networkx_labeled(self):
        """Labeled variant: node substitution 0 iff labels match (default CostModel)."""
        import random

        from networkx.algorithms.similarity import graph_edit_distance

        from ged_lib import FORISolver

        random.seed(4)
        s = FORISolver()
        for _ in range(4):
            g1 = nx.gnp_random_graph(random.randint(3, 6), 0.5, seed=random.randint(0, 999))
            g2 = nx.gnp_random_graph(random.randint(3, 6), 0.5, seed=random.randint(0, 999))
            for n in g1:
                g1.nodes[n]["label"] = random.choice(["C", "N"])
            for n in g2:
                g2.nodes[n]["label"] = random.choice(["C", "N"])
            exact = graph_edit_distance(
                g1, g2, node_match=lambda a, b: a.get("label") == b.get("label")
            )
            assert s.compute(g1, g2) == pytest.approx(exact)

    def test_solver_registered(self):
        from ged_lib import list_solvers

        assert "fori" in list_solvers()

    def test_exact_matches_taged_aids(self):
        """Real-data check: FORI must equal the TaGED certified-optimal GED.

        Skipped when TaGED.json has not been downloaded
        (scripts/download_taged.py). Same convention as the trainer tests.
        """
        from pathlib import Path

        from ged_lib import FORISolver, load_dataset
        from ged_lib.dataset.loader import load_taged, taged_lookup

        taged_path = Path(__file__).resolve().parent.parent / "True_GED" / "AIDS" / "TaGED.json"
        if not taged_path.exists():
            pytest.skip("TaGED.json not downloaded (scripts/download_taged.py)")

        graphs, pairs = load_dataset("AIDS")
        taged = load_taged("AIDS")
        s = FORISolver()
        checked = 0
        for i1, i2, _ in pairs:
            if checked >= 40:
                break
            if i1 not in graphs or i2 not in graphs:
                continue
            entry = taged_lookup(taged, i1, i2)
            if entry is None:
                continue
            if graphs[i1].number_of_nodes() > 8 or graphs[i2].number_of_nodes() > 8:
                continue
            assert s.compute(graphs[i1], graphs[i2]) == pytest.approx(entry[0])
            checked += 1
        assert checked >= 10, "expected at least 10 small AIDS pairs with TaGED ground truth"

    def test_self_loop_nonleading_index(self):
        """Loop variables are positional: self-loops on non-leading node
        indices must not crash (blind-review F1: IndexError before)."""
        from ged_lib import FORISolver

        s = FORISolver()
        # loop on node 1 of g1 and node 0 of g2: one loop variable each,
        # but node index 1 exceeds the loop-variable block size
        g1 = nx.Graph()
        g1.add_nodes_from([0, 1])
        g1.add_edge(1, 1)
        g2 = nx.Graph()
        g2.add_node(0)
        g2.add_edge(0, 0)
        # map 1 -> 0 (loop kept), delete node 0
        assert s.compute(g1, g2) == pytest.approx(1.0)
        # loop on node 2 of a P3 vs loop on node 0: isomorphic up to
        # relabeling -> 0
        a = nx.Graph([(0, 1), (1, 2)])
        a.add_edge(2, 2)
        b = nx.Graph([(0, 1), (1, 2)])
        b.add_edge(0, 0)
        assert s.compute(a, b) == pytest.approx(0.0)

    def test_edge_cost_endpoint_order_canonical(self):
        """Both orientations of a g2 edge must share one undirected cost
        (blind-review F2: an order-sensitive edge_sub_cost callable priced
        the two z variables differently and undercut the true GED)."""
        from ged_lib import FORISolver
        from ged_lib.cost import CostModel

        def e_sub(g1, g2, e1, e2):
            la = g1.nodes[e1[0]].get("label")
            lb = g2.nodes[e2[0]].get("label")
            return 0.0 if la == lb else 1.0

        g1 = nx.Graph()
        g1.add_nodes_from([(0, {"label": "C"}), (1, {"label": "N"})])
        g1.add_edge(0, 1)
        g2 = nx.Graph()
        g2.add_nodes_from([(0, {"label": "N"}), (1, {"label": "C"})])
        g2.add_edge(0, 1)
        # the swap mapping is label-consistent, but the edge substitution is
        # priced via the canonical (min, max) orientation: 1, not the free
        # reversed-arc variant that the pre-fix ILP could exploit
        solver = FORISolver(cost_model=CostModel(edge_sub_cost=e_sub))
        assert solver.compute(g1, g2) == pytest.approx(1.0)


class TestAppBMaoSolver:
    """Tests for the App-BMao solver (Xu & Chang 2025, Algorithm 2)."""

    def test_identical_graphs_zero(self):
        from ged_lib import AppBMaoSolver

        g = nx.Graph([(0, 1), (1, 2), (2, 3)])
        for n in g:
            g.nodes[n]["label"] = "C"
        assert AppBMaoSolver(t=5).compute(g, g) == pytest.approx(0.0)

    def test_empty_graphs(self):
        from ged_lib import AppBMaoSolver

        s = AppBMaoSolver()
        empty = nx.Graph()
        g = nx.path_graph(3)
        assert s.compute(empty, empty) == pytest.approx(0.0)
        # insert 3 nodes + 2 edges
        assert s.compute(empty, g) == pytest.approx(5.0)
        assert s.compute(g, empty) == pytest.approx(5.0)

    def test_symmetry(self):
        from ged_lib import AppBMaoSolver

        g1 = nx.gnp_random_graph(6, 0.4, seed=1)
        g2 = nx.gnp_random_graph(8, 0.4, seed=2)
        s = AppBMaoSolver(t=10)
        assert s.compute(g1, g2) == pytest.approx(s.compute(g2, g1), abs=1e-9)

    def test_upper_bound_vs_exact_oracle(self):
        """App-BMao returns an upper bound of the exact GED (FORI oracle).

        Includes cross-alphabet labels: the two graphs draw labels from
        DIFFERENT pools, the case that exposed the per-graph label-coding
        bug (same class as the GEDGW label-encoding fix).
        """
        import random

        from ged_lib import AppBMaoSolver, FORISolver

        rng = random.Random(11)
        exact, app = FORISolver(), AppBMaoSolver(t=30)
        for _ in range(6):
            g1 = nx.gnp_random_graph(rng.randint(3, 7), 0.5, seed=rng.randint(0, 999))
            g2 = nx.gnp_random_graph(rng.randint(3, 7), 0.5, seed=rng.randint(0, 999))
            for n in g1:
                g1.nodes[n]["label"] = rng.choice(["Cl", "Li", "Na"])
            for n in g2:
                g2.nodes[n]["label"] = rng.choice(["F", "Li", "K"])
            assert app.compute(g1, g2) >= exact.compute(g1, g2) - 1e-9

    def test_monotone_non_increasing_in_t(self):
        """Lemma 5.2: larger t never increases the estimate."""
        from ged_lib import AppBMaoSolver

        g1 = nx.gnp_random_graph(9, 0.35, seed=3)
        g2 = nx.gnp_random_graph(10, 0.35, seed=4)
        vals = [AppBMaoSolver(t=t).compute(g1, g2) for t in (1, 3, 10, 30, 100)]
        assert all(vals[i] >= vals[i + 1] - 1e-9 for i in range(len(vals) - 1))

    def test_converges_to_exact_for_large_t(self):
        """With a generous budget App-BMao reaches the exact GED."""
        import random

        from ged_lib import AppBMaoSolver, FORISolver

        rng = random.Random(12)
        exact, app = FORISolver(), AppBMaoSolver(t=2000)
        for _ in range(3):
            g1 = nx.gnp_random_graph(rng.randint(4, 7), 0.5, seed=rng.randint(0, 999))
            g2 = nx.gnp_random_graph(rng.randint(4, 7), 0.5, seed=rng.randint(0, 999))
            for g in (g1, g2):
                for n in g:
                    g.nodes[n]["label"] = rng.choice(["C", "N"])
            assert app.compute(g1, g2) == pytest.approx(exact.compute(g1, g2))

    def test_leaf_states_never_enter_s(self):
        """Full mappings are evaluated at generation and must not consume
        the t budget / beam slots (blind-review ABM-01: for |V(g)| > |V(q)|
        the skipped leaves wasted iterations — this witness returned 9 at
        t=3 before the fix, exact is 8)."""
        from ged_lib import AppBMaoSolver

        q = nx.Graph()
        q.add_nodes_from([(0, {"label": "B"}), (1, {"label": "A"})])
        g = nx.Graph()
        g.add_nodes_from(
            [
                (0, {"label": "C"}),
                (1, {"label": "B"}),
                (2, {"label": "A"}),
                (3, {"label": "B"}),
                (4, {"label": "B"}),
            ]
        )
        g.add_edges_from([(1, 2), (1, 3), (2, 3), (2, 4), (3, 4)])
        assert AppBMaoSolver(t=3).compute(q, g) == pytest.approx(8.0)

    def test_t_must_be_positive(self):
        from ged_lib import AppBMaoSolver

        with pytest.raises(ValueError):
            AppBMaoSolver(t=0)
        with pytest.raises(ValueError):
            AppBMaoSolver(t=-3)

    def test_solver_registered(self):
        from ged_lib import list_solvers

        assert "appbmao" in list_solvers()


class TestBPSolver:
    """Tests for the faithful Riesen-Bunke BP solver (certified upper bound)."""

    def test_identical_graphs_zero(self):
        from ged_lib import BPSolver

        g = nx.Graph([(0, 1), (1, 2), (2, 3)])
        assert BPSolver().compute(g, g) == pytest.approx(0.0)

    def test_empty_graphs(self):
        from ged_lib import BPSolver

        s = BPSolver()
        empty = nx.Graph()
        g = nx.path_graph(3)
        assert s.compute(empty, empty) == pytest.approx(0.0)
        assert s.compute(empty, g) == pytest.approx(5.0)
        assert s.compute(g, empty) == pytest.approx(5.0)

    def test_both_orientations_are_upper_bounds(self):
        """BP is order-dependent among LAP ties, but every orientation is a
        valid upper bound (exact GED 7.0 for this pair; BP gives 17/13)."""
        from ged_lib import BPSolver, FORISolver

        g1 = nx.gnp_random_graph(6, 0.4, seed=1)
        g2 = nx.gnp_random_graph(8, 0.4, seed=2)
        s, exact = BPSolver(), FORISolver()
        ex = exact.compute(g1, g2)
        assert s.compute(g1, g2) >= ex - 1e-9
        assert s.compute(g2, g1) >= ex - 1e-9

    def test_upper_bound_vs_exact_oracle(self):
        """BP recomputes the true induced edit cost: must be >= exact GED.

        This is the property HungarianSolver lacks (its matrix-sum estimate
        can fall below the exact GED).
        """
        import random

        from ged_lib import BPSolver, FORISolver

        rng = random.Random(21)
        bp, exact = BPSolver(), FORISolver()
        for _ in range(8):
            g1 = nx.gnp_random_graph(rng.randint(3, 7), 0.5, seed=rng.randint(0, 999))
            g2 = nx.gnp_random_graph(rng.randint(3, 7), 0.5, seed=rng.randint(0, 999))
            for g in (g1, g2):
                for n in g:
                    g.nodes[n]["label"] = rng.choice(["C", "N"])
            assert bp.compute(g1, g2) >= exact.compute(g1, g2) - 1e-9

    def test_solver_registered(self):
        from ged_lib import list_solvers

        assert "bp" in list_solvers()


class TestSDTEDSolver:
    """Tests for the SDTED solver (Bause et al., ECML PKDD 2024)."""

    def test_identical_graphs_zero(self):
        from ged_lib import SDTEDSolver

        g = nx.Graph([(0, 1), (1, 2), (2, 0), (2, 3)])
        for n in g:
            g.nodes[n]["label"] = "C"
        assert SDTEDSolver().compute(g, g) == pytest.approx(0.0)

    def test_empty_graphs(self):
        from ged_lib import SDTEDSolver

        s = SDTEDSolver()
        empty = nx.Graph()
        g = nx.path_graph(3)
        assert s.compute(empty, empty) == pytest.approx(0.0)
        assert s.compute(empty, g) == pytest.approx(5.0)
        assert s.compute(g, empty) == pytest.approx(5.0)

    def test_upper_bound_vs_exact_oracle(self):
        """SDTED derives a real edit path: must be >= exact GED (FORI)."""
        import random

        from ged_lib import FORISolver, SDTEDSolver

        rng = random.Random(31)
        exact, sdt = FORISolver(), SDTEDSolver()
        for _ in range(6):
            g1 = nx.gnp_random_graph(rng.randint(3, 7), 0.5, seed=rng.randint(0, 999))
            g2 = nx.gnp_random_graph(rng.randint(3, 7), 0.5, seed=rng.randint(0, 999))
            for g in (g1, g2):
                for n in g:
                    g.nodes[n]["label"] = rng.choice(["C", "N"])
            assert sdt.compute(g1, g2) >= exact.compute(g1, g2) - 1e-9

    @pytest.mark.parametrize(
        "kwargs", [{"height": 1}, {"k": 1}, {"w": 0.5}, {"height": 3, "k": 1, "w": 0.5}]
    )
    def test_configurations_upper_bound(self, kwargs):
        """The bound property holds across parameter configurations."""
        import random

        from ged_lib import FORISolver, SDTEDSolver

        rng = random.Random(32)
        exact, sdt = FORISolver(), SDTEDSolver(**kwargs)
        for _ in range(3):
            g1 = nx.gnp_random_graph(rng.randint(3, 7), 0.5, seed=rng.randint(0, 999))
            g2 = nx.gnp_random_graph(rng.randint(3, 7), 0.5, seed=rng.randint(0, 999))
            for g in (g1, g2):
                for n in g:
                    g.nodes[n]["label"] = rng.choice(["C", "N"])
            assert sdt.compute(g1, g2) >= exact.compute(g1, g2) - 1e-9

    def test_disconnected_graph(self):
        """Neighborhood trees live in the root's component (BFS stops)."""
        from ged_lib import FORISolver, SDTEDSolver

        g1 = nx.Graph()
        g1.add_nodes_from(range(4))
        g1.add_edge(0, 1)
        g2 = nx.Graph()
        g2.add_nodes_from(range(4))
        g2.add_edge(0, 1)
        g2.add_edge(2, 3)
        sdt, exact = SDTEDSolver(), FORISolver()
        # one edge insertion; SDTED finds the optimum here
        assert sdt.compute(g1, g2) == pytest.approx(1.0)
        assert sdt.compute(g1, g2) >= exact.compute(g1, g2) - 1e-9

    def test_memo_key_includes_depth(self):
        """The cached SDTED value depends on the absolute depth (lam=w**i,
        deletion costs at depth+1), so the memo key must include it —
        otherwise every w != 1 (incl. the paper's w=0.5) can return stale
        values from another depth (blind-review F1)."""
        from ged_lib import SDTEDSolver

        a = nx.Graph()
        nx.add_path(a, [0, 1, 2, 3, 4])
        a.add_nodes_from([(i, {"label": "a"}) for i in range(5)])
        b = nx.Graph()
        nx.add_path(b, [0, 1, 2, 3, 4])
        b.add_nodes_from([(i, {"label": "b"}) for i in range(5)])
        sol = SDTEDSolver(height=4, k=0, w=0.5)
        trees1, trees2, sdted, _ = sol._sdted_engine(a, b)
        v0 = sdted(trees1[0], trees2[0], 0)
        v5 = sdted(trees1[0], trees2[0], 5)
        assert v5 == pytest.approx(0.5**5 * v0)

    def test_label_encoding_no_type_collisions(self):
        """Canonical encodings use repr(): None vs "None" and 1 vs "1" must
        not collide into the e1 == e2 zero shortcut (blind-review F4)."""
        from ged_lib import SDTEDSolver

        a = nx.Graph()
        a.add_nodes_from([(0, {"label": None}), (1, {"label": "x"})])
        a.add_edge(0, 1)
        b = nx.Graph()
        b.add_nodes_from([(0, {"label": "None"}), (1, {"label": "x"})])
        b.add_edge(0, 1)
        sol = SDTEDSolver(height=2, k=0, w=1.0)
        trees1, trees2, sdted, _ = sol._sdted_engine(a, b)
        # root labels differ (None != "None"): one weighted relabel at depth 0
        assert sdted(trees1[0], trees2[0], 0) == pytest.approx(1.0)

    def test_invalid_parameters_raise(self):
        from ged_lib import SDTEDSolver

        with pytest.raises(ValueError):
            SDTEDSolver(height=-1)
        with pytest.raises(ValueError):
            SDTEDSolver(k=-1)
        with pytest.raises(ValueError):
            SDTEDSolver(w=0.0)

    def test_solver_registered(self):
        from ged_lib import list_solvers

        assert "sdted" in list_solvers()


class TestGraphEdXSolver:
    """Tests for the GraphEdX solver (Jain et al., NeurIPS 2024, MIT port)."""

    def test_compute_returns_float(self):
        import torch

        from ged_lib.solvers.neural.graphedx import GraphEdXSolver

        torch.manual_seed(0)
        s = GraphEdXSolver(num_labels=2, max_node_set_size=8)
        g1 = nx.Graph([(0, 1), (1, 2)])
        g2 = nx.Graph([(0, 1), (1, 2), (2, 3)])
        for g in (g1, g2):
            for n in g:
                g.nodes[n]["label"] = "C" if n % 2 == 0 else "N"
        out = s.compute(g1, g2)
        assert isinstance(out, float) and out == out  # finite

    def test_forward_tuple_and_gradients(self):
        import torch

        from ged_lib.solvers.neural.data_adapter import nx_to_neural_data
        from ged_lib.solvers.neural.graphedx import GraphEdXSolver

        torch.manual_seed(0)
        s = GraphEdXSolver(num_labels=2, max_node_set_size=8)
        g1 = nx.path_graph(3)
        g2 = nx.path_graph(4)
        for g in (g1, g2):
            for n in g:
                g.nodes[n]["label"] = "C" if n % 2 == 0 else "N"
        data = nx_to_neural_data(g1, g2, num_labels=2, target_mode="raw")
        out = s(data)
        assert isinstance(out, tuple) and out[0].shape == (1,) and out[1].shape == (1,)
        loss = (out[0] - 2.0) ** 2
        loss.backward()
        grads = [
            p for p in s.parameters() if p.grad is not None and p.grad.abs().sum() > 0
        ]
        assert len(grads) > 0

    def test_unlabeled_variant(self):
        import torch

        from ged_lib.solvers.neural.graphedx import GraphEdXSolver

        torch.manual_seed(0)
        s = GraphEdXSolver(num_labels=0, max_node_set_size=8)
        assert s.compute(nx.path_graph(4), nx.path_graph(3)) == s.compute(
            nx.path_graph(4), nx.path_graph(3)
        )  # deterministic at eval

    def test_oversize_graph_raises(self):
        from ged_lib.solvers.neural.graphedx import GraphEdXSolver

        s = GraphEdXSolver(num_labels=0, max_node_set_size=4)
        with pytest.raises(ValueError, match="max_node_set_size"):
            s.compute(nx.path_graph(5), nx.path_graph(3))

    def test_learns_toward_true_ged(self):
        """Quick learnability check on a handful of synthetic pairs."""
        import random

        import torch

        from ged_lib import FORISolver
        from ged_lib.solvers.neural.data_adapter import nx_to_neural_data
        from ged_lib.solvers.neural.graphedx import GraphEdXSolver

        torch.manual_seed(0)
        s = GraphEdXSolver(num_labels=2, max_node_set_size=8)
        fori = FORISolver()
        pairs = []
        for seed in range(6):
            rng = random.Random(seed)
            a = nx.gnp_random_graph(rng.randint(3, 6), 0.5, seed=seed)
            b = nx.gnp_random_graph(rng.randint(3, 6), 0.5, seed=seed + 50)
            for g in (a, b):
                for n in g:
                    g.nodes[n]["label"] = rng.choice(["C", "N"])
            pairs.append((a, b, fori.compute(a, b)))
        opt = torch.optim.Adam(s.parameters(), lr=1e-3)
        s.train()
        for _ in range(200):
            opt.zero_grad()
            loss = 0.0
            for a, b, ged in pairs:
                d = nx_to_neural_data(a, b, num_labels=2, target_mode="raw")
                loss = loss + (s(d)[0] - ged) ** 2
            loss.backward()
            opt.step()
        s.eval()
        mae = sum(abs(s.compute(a, b) - g) for a, b, g in pairs) / len(pairs)
        assert mae < 3.0, f"model failed to learn (MAE {mae:.2f})"

    def test_trainer_raw_target_integration(self, tmp_path):
        """GEDTrainer must train GraphEdX with target_mode 'raw'."""
        import torch

        from ged_lib.solvers.neural.graphedx import GraphEdXSolver
        from ged_lib.solvers.neural.trainer import GEDTrainer

        torch.manual_seed(0)
        trainer = GEDTrainer(
            GraphEdXSolver(num_labels=29, max_node_set_size=20),
            dataset_name="AIDS",
            num_epochs=1,
            batch_size=8,
            max_pairs=8,
            save_dir=str(tmp_path / "ckpts"),
            mapping_loss=False,
        )
        # raw target branch: target equals the unnormalized true GED
        data = trainer._pack_pair(*trainer.train_pairs[0])
        assert data["target"].item() == trainer.train_pairs[0][2]
        history = trainer.train()
        assert len(history["train_loss"]) == 1
        assert history["train_loss"][0] == history["train_loss"][0]  # finite

    def test_solver_registered(self):
        from ged_lib import list_solvers

        assert "graphedx" in list_solvers()


class TestGelatoSolver:
    """Tests for the Gelato solver (Pellizzoni et al., ICLR 2026, MIT port)."""

    @staticmethod
    def _solver(**kw):
        from ged_lib.solvers.neural.gelato import GelatoSolver

        kw.setdefault("hidden_dim", 32)
        kw.setdefault("num_layers", 2)
        return GelatoSolver(**kw)

    def test_compute_float_and_upper_bound(self):
        """Induced matching cost of a complete matching bounds exact GED."""
        import random
        import torch

        from ged_lib import FORISolver

        torch.manual_seed(0)
        s = self._solver(k=2)
        fori = FORISolver()
        rng = random.Random(1)
        for _ in range(4):
            a = nx.gnp_random_graph(rng.randint(3, 5), 0.5, seed=rng.randint(0, 999))
            b = nx.gnp_random_graph(rng.randint(3, 5), 0.5, seed=rng.randint(0, 999))
            for g in (a, b):
                for n in g:
                    g.nodes[n]["label"] = n % 3
            assert s.compute(a, b) >= fori.compute(a, b) - 1e-9
        assert s.compute(nx.path_graph(3), nx.path_graph(4)) >= 0.0

    def test_simple_inference_complete_matching(self):
        import torch

        torch.manual_seed(0)
        s = self._solver(k=1)
        m = s.core.simple_inference(s.nx_to_data(nx.path_graph(4)), s.nx_to_data(nx.path_graph(5)))
        assert m.shape == (4,)
        assert (m >= 0).all()
        assert len(set(m.tolist())) == 4 and set(m.tolist()) <= set(range(5))

    def test_forward_tuple(self):
        """Dict interface used by GEDTrainer evaluation."""
        import torch

        from ged_lib.solvers.neural.data_adapter import nx_to_neural_data

        torch.manual_seed(0)
        s = self._solver(k=1)
        a, b = nx.path_graph(3), nx.path_graph(4)
        for g in (a, b):
            for n in g:
                g.nodes[n]["label"] = "C"
        data = nx_to_neural_data(a, b, num_labels=29, label_map={"C": 4}, target_mode="raw")
        out = s(data)
        assert isinstance(out, tuple) and out[0].shape == (1,) and out[1].shape == (1,)
        assert out[0].item() >= 0.0

    def test_training_instance_structure(self):
        import torch

        from ged_lib.solvers.neural.gelato import build_gelato_training_instances

        torch.manual_seed(0)
        s = self._solver()
        a = nx.Graph([(0, 1), (1, 2)])
        b = nx.Graph([(0, 1), (1, 2), (2, 3)])
        for g in (a, b):
            for n in g:
                g.nodes[n]["label"] = 0
        full = torch.tensor([0, 1, 2])
        inst = build_gelato_training_instances(
            [(s.nx_to_data(a), s.nx_to_data(b), full)], num_instances_per_pair=3
        )
        assert len(inst) == 3
        d = inst[0]  # first instance = empty partial matching -> all pairs positive
        assert d.x.dtype == torch.int8
        assert (d.edge_label == 1).sum() == 3
        assert d.edge_label_index.shape[1] >= 3  # negatives may also exist
        assert (d.edge_label_index[0] < 3).all() and (d.edge_label_index[1] >= 3).all()

    def test_link_forward_and_gradients(self):
        import torch
        import torch.nn.functional as F
        from torch_geometric.data import Batch

        from ged_lib.solvers.neural.gelato import build_gelato_training_instances

        torch.manual_seed(0)
        s = self._solver()
        s.train()
        a = nx.Graph([(0, 1), (1, 2)])
        b = nx.Graph([(0, 1), (1, 2), (2, 3)])
        for g in (a, b):
            for n in g:
                g.nodes[n]["label"] = 0
        full = torch.tensor([0, 1, 2])
        inst = build_gelato_training_instances(
            [(s.nx_to_data(a), s.nx_to_data(b), full)], num_instances_per_pair=2
        )
        batch = Batch.from_data_list(inst)
        logits = s.core(batch)
        loss = F.binary_cross_entropy_with_logits(logits, batch.edge_label.float())
        loss.backward()
        grads = [p for p in s.core.parameters() if p.grad is not None and p.grad.abs().sum() > 0]
        assert len(grads) > 0

    def test_learns_toward_true_ged(self):
        """Sub-problem link training on synthetic pairs with optimal
        matchings must improve compute() toward the exact GED (FORI)."""
        import random

        import torch
        import torch.nn.functional as F

        from ged_lib import FORISolver
        from ged_lib.solvers.neural.gelato import build_gelato_training_instances

        torch.manual_seed(0)
        s = self._solver(k=1)
        fori = FORISolver()
        rng = random.Random(3)
        items, pairs = [], []
        for seed in range(5):
            g = nx.gnp_random_graph(rng.randint(4, 6), 0.5, seed=seed)
            nodes = sorted(g.nodes())
            for n in g:
                g.nodes[n]["label"] = n % 2
            # identical pair: identity matching is optimal (GED 0)
            items.append((s.nx_to_data(g), s.nx_to_data(g.copy()), torch.arange(len(nodes))))
            pairs.append((g, g.copy()))
            # delete one node: identity on the survivors is optimal
            k = nodes[-1]
            gd = g.copy()
            gd.remove_node(k)
            surv = [n for n in sorted(gd.nodes())]
            full = torch.tensor(surv)  # survivor i-th -> same node in g
            items.append((s.nx_to_data(gd), s.nx_to_data(g.copy()), full))
            pairs.append((gd, g.copy()))
        instances = build_gelato_training_instances(items, num_instances_per_pair=6)
        opt = torch.optim.Adam(s.core.parameters(), lr=1e-3)
        s.train()
        from torch_geometric.data import Batch

        for _ in range(120):
            perm = torch.randperm(len(instances))[:32]
            batch = Batch.from_data_list([instances[i] for i in perm.tolist()])
            opt.zero_grad()
            logits = s.core(batch)
            y = batch.edge_label.float()
            pos_weight = (y == 0).sum() / (y == 1).sum().clamp(min=1)
            loss = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight)
            loss.backward()
            opt.step()
        s.eval()
        mae = sum(abs(s.compute(a, b) - fori.compute(a, b)) for a, b in pairs) / len(pairs)
        assert mae < 3.0, f"model failed to learn (MAE {mae:.2f})"

    def test_trainer_link_integration(self, tmp_path):
        """GEDTrainer delegates Gelato to the sub-problem link protocol
        (synthetic TaGED, like TestTrainerMappingLoss — CI-safe)."""
        import torch

        from ged_lib.solvers.neural.trainer import GEDTrainer

        torch.manual_seed(0)
        trainer = GEDTrainer(
            self._solver(k=1, instances_per_pair=3),
            dataset_name="AIDS",
            num_epochs=1,
            batch_size=8,
            max_pairs=4,
            save_dir=str(tmp_path / "ckpts"),
            mapping_loss=False,
        )
        taged = {}
        for id1, id2, ged in trainer.train_pairs:
            n1 = trainer.graphs[id1].number_of_nodes()
            n2 = trainer.graphs[id2].number_of_nodes()
            taged[(id1, id2)] = (ged, 1.0, 0.0, 0.0, [list(range(min(n1, n2)))])
        trainer._taged = taged
        history = trainer.train()
        assert len(history["train_loss"]) == 1
        assert history["train_loss"][0] == history["train_loss"][0]  # finite

    def test_trainer_requires_taged(self, tmp_path):
        from ged_lib.solvers.neural.trainer import GEDTrainer

        trainer = GEDTrainer(
            self._solver(),
            dataset_name="AIDS",
            num_epochs=1,
            max_pairs=2,
            save_dir=str(tmp_path / "ckpts"),
            mapping_loss=False,
        )
        trainer._taged = None  # may exist locally; force the missing case
        with pytest.raises(ValueError, match="TaGED"):
            trainer.train()

    def test_solver_registered(self):
        from ged_lib import list_solvers

        assert "gelato" in list_solvers()


class TestDiffGEDSolver:
    """Tests for the DiffGED solver (Huang et al. 2025; provenance in module)."""

    @staticmethod
    def _solver(**kw):
        from ged_lib.solvers.neural.diffged import DiffGEDSolver

        kw.setdefault("hidden_dims", (32, 32))
        kw.setdefault("inference_steps", 5)
        kw.setdefault("k", 8)
        return DiffGEDSolver(**kw)

    def test_compute_float_and_upper_bound(self):
        """Min induced edit cost over k samples bounds exact GED."""
        import random

        import torch

        from ged_lib import FORISolver

        torch.manual_seed(0)
        s = self._solver(num_labels=3)
        fori = FORISolver()
        rng = random.Random(1)
        for _ in range(3):
            a = nx.gnp_random_graph(rng.randint(3, 5), 0.5, seed=rng.randint(0, 999))
            b = nx.gnp_random_graph(rng.randint(3, 5), 0.5, seed=rng.randint(0, 999))
            for g in (a, b):
                for n in g:
                    g.nodes[n]["label"] = n % 3
            assert s.compute(a, b) >= fori.compute(a, b) - 1e-9
        s_unlabeled = self._solver(num_labels=1)
        assert s_unlabeled.compute(nx.path_graph(3), nx.path_graph(4)) >= 0.0

    def test_diffusion_schedule_sanity(self):
        import numpy as np

        from ged_lib.solvers.neural.diffged import _CategoricalDiffusion, _InferenceSchedule

        d = _CategoricalDiffusion(50)
        assert d.q_bar.shape == (51, 2, 2)
        assert np.allclose(d.q_bar[0], np.eye(2))
        assert np.allclose(d.q_bar.sum(-1), 1.0)  # row-stochastic
        sched = _InferenceSchedule(1000, 10)
        t1, t2 = sched(0)
        assert t1 == 1000 and t2 == 900
        t1, t2 = sched(9)
        assert t1 >= 1 and t2 == 0

    def test_forward_tuple(self):
        import torch

        from ged_lib.solvers.neural.data_adapter import nx_to_neural_data

        torch.manual_seed(0)
        s = self._solver(num_labels=29)
        a, b = nx.path_graph(3), nx.path_graph(4)
        for g in (a, b):
            for n in g:
                g.nodes[n]["label"] = "C"
        data = nx_to_neural_data(a, b, num_labels=29, label_map={"C": 4}, target_mode="raw")
        out = s(data)
        assert isinstance(out, tuple) and out[0].shape == (1,)
        assert out[0].item() >= 0.0

    def test_training_gradients(self):
        import torch
        import torch.nn.functional as F
        from torch_geometric.data import Batch

        from ged_lib.solvers.neural.diffged import _mapping_bce_loss

        torch.manual_seed(0)
        s = self._solver(num_labels=3)
        s.train()
        a = nx.Graph([(0, 1), (1, 2)])
        b = nx.Graph([(0, 1), (1, 2), (2, 3)])
        for g in (a, b):
            for n in g:
                g.nodes[n]["label"] = 0
        from ged_lib.solvers.neural.data_adapter import nx_to_neural_data

        d = nx_to_neural_data(a, b, num_labels=3)
        gt = torch.zeros(3, 4)
        gt[torch.arange(3), torch.arange(3)] = 1.0
        batch = Batch.from_data_list([s._training_data(d, gt)])
        gt_bits = batch.edge_attr_mapping.squeeze(-1)
        mapping_batch = batch.batch[batch.edge_index_mapping[0]]
        t = np.array([100])
        noisy = s.diffusion.sample(F.one_hot(gt_bits.long(), 2).float(), t, mapping_batch.cpu())
        logits = s.core(batch, noisy.unsqueeze(-1), torch.tensor([100.0]))
        loss = _mapping_bce_loss(logits, gt_bits, mapping_batch)
        loss.backward()
        grads = [p for p in s.core.parameters() if p.grad is not None and p.grad.abs().sum() > 0]
        assert len(grads) > 0
        assert loss.item() == loss.item()  # finite

    def test_learns_toward_true_ged(self):
        """Diffusion training on identity pairs must drive compute() to 0."""
        import random

        import torch
        import torch.nn.functional as F
        from torch_geometric.data import Batch

        from ged_lib.solvers.neural.diffged import _mapping_bce_loss

        torch.manual_seed(0)
        s = self._solver(num_labels=2, k=16)
        rng = random.Random(3)
        pairs = []
        for seed in range(4):
            g = nx.gnp_random_graph(rng.randint(4, 6), 0.5, seed=seed)
            for n in g:
                g.nodes[n]["label"] = n % 2
            pairs.append((g, g.copy()))
        from ged_lib.solvers.neural.data_adapter import nx_to_neural_data

        datas = []
        for a, b in pairs:
            n = a.number_of_nodes()
            d = nx_to_neural_data(a, b, num_labels=2)
            gt = torch.eye(n)
            datas.append(s._training_data(d, gt))
        opt = torch.optim.Adam(s.core.parameters(), lr=1e-3)
        s.train()
        for _ in range(120):
            batch = Batch.from_data_list(datas)
            gt_bits = batch.edge_attr_mapping.squeeze(-1)
            mapping_batch = batch.batch[batch.edge_index_mapping[0]]
            t = np.random.randint(1, s.diffusion.num_steps + 1, len(datas))
            noisy = s.diffusion.sample(
                F.one_hot(gt_bits.long(), 2).float(), t, mapping_batch.cpu()
            )
            logits = s.core(batch, noisy.unsqueeze(-1), torch.from_numpy(t).float())
            loss = _mapping_bce_loss(logits, gt_bits, mapping_batch)
            opt.zero_grad()
            loss.backward()
            opt.step()
        s.eval()
        maes = [s.compute(a, b) for a, b in pairs]
        assert sum(maes) / len(maes) < 2.0, f"failed to learn (MAEs {maes})"

    def test_trainer_diffged_integration(self, tmp_path):
        """GEDTrainer delegates DiffGED to the diffusion branch (synthetic
        TaGED, CI-safe like TestGelatoSolver)."""
        import torch

        from ged_lib.solvers.neural.trainer import GEDTrainer

        torch.manual_seed(0)
        trainer = GEDTrainer(
            self._solver(num_labels=29),
            dataset_name="AIDS",
            num_epochs=1,
            batch_size=8,
            max_pairs=4,
            save_dir=str(tmp_path / "ckpts"),
            mapping_loss=False,
        )
        taged = {}
        for id1, id2, ged in trainer.train_pairs:
            n1 = trainer.graphs[id1].number_of_nodes()
            n2 = trainer.graphs[id2].number_of_nodes()
            taged[(id1, id2)] = (ged, 1.0, 0.0, 0.0, [list(range(min(n1, n2)))])
        trainer._taged = taged
        history = trainer.train()
        assert len(history["train_loss"]) == 1
        assert history["train_loss"][0] == history["train_loss"][0]  # finite

    def test_bound_without_label_map(self):
        """label_map=None must not silently zero substitution costs (blind
        review DG-01: unmapped string labels -> all-zero one-hot rows ->
        compute() returned 0.0 for an exact GED of 3)."""
        import torch

        from ged_lib import FORISolver

        torch.manual_seed(0)
        s = self._solver(num_labels=29)
        a = nx.Graph()
        a.add_nodes_from([(0, {"label": "a"}), (1, {"label": "b"}), (2, {"label": "c"})])
        a.add_edge(0, 1)
        a.add_edge(1, 2)
        b = nx.Graph()
        b.add_nodes_from([(0, {"label": "x"}), (1, {"label": "y"}), (2, {"label": "z"})])
        b.add_edge(0, 1)
        b.add_edge(1, 2)
        exact = FORISolver().compute(a, b)
        assert exact == pytest.approx(3.0)
        assert s.compute(a, b) >= exact - 1e-9

    def test_self_loop_bound(self):
        """Real self-loops count as edges in the induced cost (blind review
        DG-05: loops were dropped from the adjacency -> 2.0, exact 3.0)."""
        import torch

        from ged_lib import FORISolver

        torch.manual_seed(0)
        s = self._solver(num_labels=29)
        a = nx.Graph()
        a.add_nodes_from([(0, {"label": "a"}), (1, {"label": "b"})])
        a.add_edge(0, 1)
        a.add_edge(0, 0)
        b = nx.Graph()
        b.add_nodes_from([(0, {"label": "a"})])
        exact = FORISolver().compute(a, b)
        assert exact == pytest.approx(3.0)
        assert s.compute(a, b) >= exact - 1e-9
        # empty smaller side: the bigger graph's loop is inserted as an edge
        empty = nx.Graph()
        assert s.compute(empty, a) == pytest.approx(4.0)

    def test_solver_registered(self):
        from ged_lib import list_solvers

        assert "diffged" in list_solvers()
