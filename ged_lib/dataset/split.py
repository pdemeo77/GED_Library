"""Graph-disjoint train/val/test splits (FGW-GD Stage 1 protocol).

The frozen Stage 1 pre-registration (EM5/EM8, 2026-11-19) requires a
deterministic **graph-disjoint** 60/20/20 split with seed 20261119: graphs are
partitioned first, then a pair is assigned to a split only if BOTH endpoint
graphs belong to that split. No graph (hence no pair) leaks across train,
val and test.

Usage of the splits (per the frozen design):
    - train: fitting of every learned component (including GT matching
      generation for Stage 3);
    - val: hyper-parameter selection only (e.g. the null-model sigma/bandwidth
      sweep);
    - test: the multimodal benchmark and all confirmatory evaluation.

This is NOT the 80/20 pair split of ``scripts/build_train_test_pairs`` in
``scripts/comparison.py``, which is fine for smoke tests but must not be used
for the Stage 1 numbers.
"""

from collections import namedtuple
from collections.abc import Iterable, Mapping, Sequence

import networkx as nx
import numpy as np

#: Pre-registered split seed (EM5, frozen 2026-11-19).
PRE_REGISTERED_SEED = 20261119

#: Pre-registered train/val/test fractions (EM5, frozen 2026-11-19).
PRE_REGISTERED_FRACTIONS = (0.6, 0.2, 0.2)

GraphDisjointSplit = namedtuple(
    "GraphDisjointSplit",
    ["train_pairs", "val_pairs", "test_pairs", "train_ids", "val_ids", "test_ids"],
)
"""Result of :func:`graph_disjoint_split`.

``*_pairs`` are lists of ``(id_1, id_2, true_ged)`` with ``id_1 < id_2``,
sorted lexicographically (deterministic order; shuffle downstream with a
caller-chosen seed if needed). ``*_ids`` are sorted tuples of graph ids.
"""


def graph_disjoint_split(
    graphs: Mapping[int, nx.Graph],
    ground_truth: Iterable[tuple[int, int, float]],
    seed: int = PRE_REGISTERED_SEED,
    fractions: Sequence[float] = PRE_REGISTERED_FRACTIONS,
) -> GraphDisjointSplit:
    """Split a dataset into graph-disjoint train/val/test subsets.

    Deterministic given ``(seed, graphs.keys())``: graph ids are sorted, then
    shuffled with ``np.random.RandomState(seed)`` (legacy generator, stable
    stream across numpy versions). Pairs whose endpoints fall in different
    splits are dropped — that is what makes the split graph-disjoint.

    Args:
        graphs: Mapping of graph id to networkx.Graph.
        ground_truth: Iterable of ``(id_1, id_2, true_ged)`` pairs. Duplicate
            (id_1, id_2) pairs (in either order) keep the last value.
        seed: Shuffle seed. Use the default (20261119) for the Stage 1
            pre-registered results.
        fractions: Train/val/test fractions, positive and summing to 1. The
            test split receives the remainder after floor rounding.

    Returns:
        A :class:`GraphDisjointSplit` namedtuple.

    Raises:
        ValueError: If fractions are invalid or a ground-truth pair references
            a graph id missing from ``graphs``.
    """
    fr = tuple(float(f) for f in fractions)
    if len(fr) != 3 or any(f <= 0 for f in fr) or abs(sum(fr) - 1.0) > 1e-9:
        raise ValueError(f"fractions must be 3 positive values summing to 1, got {fractions}")

    gt_dict: dict[tuple[int, int], float] = {}
    for id1, id2, ged in ground_truth:
        key = (min(id1, id2), max(id1, id2))
        if key[0] not in graphs or key[1] not in graphs:
            raise ValueError(f"ground-truth pair {key} references an unknown graph id")
        gt_dict[key] = float(ged)

    graph_ids = sorted(graphs.keys())
    shuffled = list(graph_ids)
    np.random.RandomState(seed).shuffle(shuffled)

    n = len(shuffled)
    n_train = int(n * fr[0])
    n_val = int(n * fr[1])
    train_ids = sorted(shuffled[:n_train])
    val_ids = sorted(shuffled[n_train : n_train + n_val])
    test_ids = sorted(shuffled[n_train + n_val :])

    def _pairs_within(ids: Sequence[int]) -> list[tuple[int, int, float]]:
        id_set = set(ids)
        pairs = [(a, b, g) for (a, b), g in gt_dict.items() if a in id_set and b in id_set]
        return sorted(pairs)

    return GraphDisjointSplit(
        train_pairs=_pairs_within(train_ids),
        val_pairs=_pairs_within(val_ids),
        test_pairs=_pairs_within(test_ids),
        train_ids=tuple(train_ids),
        val_ids=tuple(val_ids),
        test_ids=tuple(test_ids),
    )
