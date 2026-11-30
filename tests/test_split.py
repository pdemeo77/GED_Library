"""Tests for ged_lib.dataset.split — graph-disjoint 60/20/20 split (EM5/EM8)."""

import networkx as nx
import pytest

from ged_lib.dataset.split import (
    PRE_REGISTERED_FRACTIONS,
    PRE_REGISTERED_SEED,
    graph_disjoint_split,
)


def _toy_dataset(n_graphs: int):
    """n isolated nodes as graphs + all pairs with true_ged = 1.0."""
    graphs = {i: nx.Graph() for i in range(n_graphs)}
    for g in graphs.values():
        g.add_node(0)
    gt = [(i, j, 1.0) for i in range(n_graphs) for j in range(i + 1, n_graphs)]
    return graphs, gt


class TestGraphDisjointSplit:
    def test_pre_registered_constants(self):
        assert PRE_REGISTERED_SEED == 20261119
        assert PRE_REGISTERED_FRACTIONS == (0.6, 0.2, 0.2)

    def test_default_matches_pre_registered_seed(self):
        graphs, gt = _toy_dataset(30)
        assert graph_disjoint_split(graphs, gt) == graph_disjoint_split(
            graphs, gt, seed=20261119
        )

    def test_deterministic(self):
        graphs, gt = _toy_dataset(30)
        assert graph_disjoint_split(graphs, gt, seed=7) == graph_disjoint_split(
            graphs, gt, seed=7
        )

    def test_id_partition_60_20_20(self):
        graphs, gt = _toy_dataset(100)
        s = graph_disjoint_split(graphs, gt)
        assert len(s.train_ids) == 60
        assert len(s.val_ids) == 20
        assert len(s.test_ids) == 20
        assert sorted(s.train_ids + s.val_ids + s.test_ids) == sorted(graphs.keys())

    def test_pairs_are_graph_disjoint(self):
        graphs, gt = _toy_dataset(40)
        s = graph_disjoint_split(graphs, gt)
        for ids, pairs in [
            (set(s.train_ids), s.train_pairs),
            (set(s.val_ids), s.val_pairs),
            (set(s.test_ids), s.test_pairs),
        ]:
            for a, b, _ in pairs:
                assert a in ids and b in ids
        # 24/8/8 graphs -> C(24,2)=276, C(8,2)=28, C(8,2)=28; cross-split pairs
        # (e.g. train-test) are dropped, never reassigned.
        assert len(s.train_pairs) == 276
        assert len(s.val_pairs) == 28
        assert len(s.test_pairs) == 28

    def test_duplicate_pairs_keep_last(self):
        graphs, _ = _toy_dataset(10)
        gt = [(0, 1, 5.0), (1, 0, 3.0)]
        s = graph_disjoint_split(graphs, gt)
        all_pairs = s.train_pairs + s.val_pairs + s.test_pairs
        matches = [g for a, b, g in all_pairs if {a, b} == {0, 1}]
        if matches:  # 0 and 1 may fall in different splits
            assert matches == [3.0]

    def test_unknown_graph_id_raises(self):
        graphs, _ = _toy_dataset(10)
        with pytest.raises(ValueError):
            graph_disjoint_split(graphs, [(0, 99, 1.0)])

    def test_invalid_fractions_raise(self):
        graphs, gt = _toy_dataset(10)
        with pytest.raises(ValueError):
            graph_disjoint_split(graphs, gt, fractions=(0.5, 0.5))
        with pytest.raises(ValueError):
            graph_disjoint_split(graphs, gt, fractions=(0.8, 0.3, 0.2))
