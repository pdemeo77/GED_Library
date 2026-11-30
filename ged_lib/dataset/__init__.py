"""Dataset loading utilities for GED_Library."""

from ged_lib.dataset.loader import load_dataset
from ged_lib.dataset.split import GraphDisjointSplit, graph_disjoint_split

__all__ = ["GraphDisjointSplit", "graph_disjoint_split", "load_dataset"]
