"""SDTED: GED upper bound via compressed neighborhood trees.

Reference:
    Bause, F., Permann, C., & Kriege, N. M. (2024).
    Approximating the Graph Edit Distance with Compact Neighborhood
    Representations. ECML PKDD 2024 (arXiv:2312.04123).

Independent implementation from the paper (the authors' Java code at
frareba/NeighborhoodTrees has no license; GED-EXP is AGPL-3.0).

Method: each vertex is represented by a compressed k-redundant neighborhood
tree (cNT, Algorithm 2): a BFS-structured rooted tree of height at most
``height`` in which an original vertex may reappear only within ``k`` levels
of its first occurrence (k=0 gives the shortest-path tree), with same-level
duplicates merged. Vertex pairs are compared with the structure and depth
preserving tree edit distance (SDTED, Algorithm 1): a one-to-one,
ancestor-closed mapping in which nodes only map to nodes at the same depth;
computed bottom-up as root cost plus an optimal assignment between children,
with edit costs of nodes at depth i weighted by ``w**i``. The SDTED values
form the substitution entries of a Riesen-Bunke style square cost matrix
(deletion/insertion entries = weighted tree sizes); the assignment induces
an edit path whose true cost — recomputed exactly as in BPSolver — is a
certified upper bound of the GED (paper Sec. 4.5).

Subtree results are cached by canonical encoding (paper Sec. 4.4).
Edges are treated as unlabeled.
"""

import networkx as nx
import numpy as np
from scipy.optimize import linear_sum_assignment

from ged_lib.solvers.bp import BPSolver
from ged_lib.solvers import register_solver


class _TNode:
    """Neighborhood-tree node: label, original vertex, children."""

    __slots__ = ("label", "orig", "children")

    def __init__(self, label, orig):
        self.label = label
        self.orig = orig
        self.children = []


@register_solver("sdted")
class SDTEDSolver(BPSolver):
    """Bipartite matching GED upper bound with neighborhood-tree costs.

    Args:
        height: Maximum neighborhood tree height (paper: 10; accuracy
            saturates at small heights for most graphs).
        k: Redundancy of the neighborhood tree: an original vertex may
            reappear within k levels of its first occurrence (0 = NT
            shortest-path tree, 1 = 1-NT).
        w: Level weight: edit costs of nodes at depth i are scaled by w**i
            (default 1.0 = unweighted; the paper's experiments use w=0.5).
    """

    def __init__(self, height: int = 10, k: int = 0, w: float = 1.0) -> None:
        super().__init__(cost_model=None)
        if height < 0:
            raise ValueError(f"height must be >= 0, got {height!r}")
        if k < 0:
            raise ValueError(f"k must be >= 0, got {k!r}")
        if w <= 0:
            raise ValueError(f"w must be > 0, got {w!r}")
        self.height = height
        self.k = k
        self.w = w

    # ------------------------------------------------------------------ #
    # neighborhood trees (Algorithm 2)
    # ------------------------------------------------------------------ #

    def _build_tree(self, g: nx.Graph, root) -> _TNode:
        """Compressed k-redundant neighborhood tree of ``root`` (Alg. 2)."""
        first_depth = {root: 0}
        root_node = _TNode(g.nodes[root].get("label", None), root)
        frontier = [root_node]
        for level in range(1, self.height + 1):
            found: dict = {}
            new_frontier = []
            for node in frontier:
                for u in g.neighbors(node.orig):
                    if u not in first_depth:
                        first_depth[u] = level
                    if first_depth[u] + self.k >= level:
                        if u not in found:
                            child = _TNode(g.nodes[u].get("label", None), u)
                            found[u] = child
                            new_frontier.append(child)
                        node.children.append(found[u])
            frontier = new_frontier
            if not frontier:
                break
        return root_node

    # ------------------------------------------------------------------ #
    # SDTED (Algorithm 1) with canonical-encoding cache (Sec. 4.4)
    # ------------------------------------------------------------------ #

    def _sdted_engine(self, g1: nx.Graph, g2: nx.Graph):
        """Build all neighborhood trees and return the cached SDTED machinery.

        Returns a function ``pair_cost(tree_a, tree_b)`` computing the SDTED
        between two finalized trees, plus deletion costs per tree.
        """
        memo: dict = {}
        base_weight_cache: dict = {}

        def finalize(node: _TNode):
            """(label, children_tuple) with children sorted by encoding."""
            if node.children:
                children = tuple(
                    sorted((finalize(c) for c in node.children), key=encoding)
                )
            else:
                children = ()
            return (node.label, children)

        def encoding(tree) -> str:
            """Canonical string encoding (isomorphic subtrees share keys).
            repr() keeps distinct label objects distinct (None vs "None",
            1 vs "1" would collide under str())."""
            label, children = tree
            if not children:
                return f"({label!r})"
            return f"({label!r}{''.join(encoding(c) for c in children)})"

        def node_cost(l1, l2, lam):
            return lam * (0.0 if l1 == l2 else 1.0)

        def base_weight(tree) -> float:
            """Weighted node count of the subtree, rooted at local depth 0.

            The deletion cost of a subtree starting at absolute depth d is
            ``w**d * base_weight(tree)``.
            """
            key = encoding(tree)
            if key not in base_weight_cache:
                _, children = tree
                base_weight_cache[key] = 1.0 + self.w * sum(base_weight(c) for c in children)
            return base_weight_cache[key]

        def del_cost(tree, depth) -> float:
            """Weighted node-deletion cost of the subtree at ``depth``."""
            return self.w**depth * base_weight(tree)

        def sdted(t1, t2, depth) -> float:
            e1, e2 = encoding(t1), encoding(t2)
            if e1 == e2:
                return 0.0
            # the cached value depends on the absolute depth (lam = w**depth,
            # subtree deletion costs at depth+1), so the key must include it
            # (blind-review finding F1: without depth the memo returned
            # stale values for every w != 1, incl. the paper's w=0.5)
            key = (e1, e2, depth)
            if key in memo:
                return memo[key]
            lam = self.w**depth
            total = node_cost(t1[0], t2[0], lam)
            c1, c2 = t1[1], t2[1]
            if c1 and c2:
                cost = np.empty((len(c1), len(c2)))
                for i, a in enumerate(c1):
                    for j, b in enumerate(c2):
                        cost[i, j] = sdted(a, b, depth + 1)
                r, c = linear_sum_assignment(cost)
                total += cost[r, c].sum()
                unmatched_rows = set(range(len(c1))) - set(r.tolist())
                unmatched_cols = set(range(len(c2))) - set(c.tolist())
                total += sum(del_cost(c1[i], depth + 1) for i in unmatched_rows)
                total += sum(del_cost(c2[j], depth + 1) for j in unmatched_cols)
            elif c1:
                total += sum(del_cost(a, depth + 1) for a in c1)
            elif c2:
                total += sum(del_cost(b, depth + 1) for b in c2)
            memo[key] = total
            return total

        trees1 = {v: finalize(self._build_tree(g1, v)) for v in g1.nodes()}
        trees2 = {v: finalize(self._build_tree(g2, v)) for v in g2.nodes()}
        return trees1, trees2, sdted, del_cost

    # ------------------------------------------------------------------ #
    # BGM assembly (Sec. 4.5) — same flow as BPSolver, different matrix
    # ------------------------------------------------------------------ #

    def _build_cost_matrix(self, g1, g2, nodes1, nodes2, node_map1, node_map2):
        n1, n2 = len(nodes1), len(nodes2)
        dim = n1 + n2
        trees1, trees2, sdted, del_cost = self._sdted_engine(g1, g2)

        C = np.zeros((dim, dim), dtype=np.float64)
        for i, u in enumerate(nodes1):
            for j, v in enumerate(nodes2):
                C[i, j] = sdted(trees1[u], trees2[v], 0)
            for j in range(n2, dim):
                C[i, j] = del_cost(trees1[u], 0)
        for i in range(n1, dim):
            for j, v in enumerate(nodes2):
                C[i, j] = del_cost(trees2[v], 0)
        return C

    def __repr__(self) -> str:
        return f"SDTEDSolver(height={self.height}, k={self.k}, w={self.w})"
