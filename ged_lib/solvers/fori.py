"""FORI: exact Graph Edit Distance via ILP with edge orientations.

Reference:
    D'Ascenzo, M. D., Meffert, J., Mutzel, P., & Rossi, A. (2025).
    Enhancing Graph Edit Distance Computation: Stronger and
    Orientation-based ILP Formulations. Proc. VLDB Endowment 18(11).

Implements the (FORI) formulation of Fig. 3 (constraints 5a-5g) solved with
``scipy.optimize.milp`` (HiGHS branch-and-bound). The formulation starts from
(F2) of Lerouge et al. with reduced substitution costs
``c_bar = c_sub - c_del - c_ins`` and the constant ``K`` (delete-everything /
insert-everything baseline), then replaces the edge-assignment variables with
orientation-aware ``z`` variables: each edge of ``g1`` is oriented ``(i, j)``
with ``i < j``, each edge of ``g2`` becomes two arcs, so topological linkage
needs only a single ``x`` variable per constraint (5c)-(5e).

Self-loops (not covered by the paper) are handled as a small extension: a
self-loop of ``g1`` can only substitute a self-loop of ``g2`` on the matched
node, via ``z_loop[i,k] <= x[i,k]``.

Exact solver: meaningful for small graphs only (variable count is
``|V1|*|V2| + 2*|E1|*|E2|`` plus ``|L1|*|L2|`` loop variables). HiGHS
proves optimality with ``mip_rel_gap=0``; its absolute gap tolerance
(``mip_abs_gap``, default 1e-6, not exposed by scipy.optimize.milp)
still applies — harmless for integer cost models.
"""

import networkx as nx
import numpy as np
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp

from ged_lib.base import GEDSolver
from ged_lib.cost import CostModel
from ged_lib.solvers import register_solver


@register_solver("fori")
class FORISolver(GEDSolver):
    """Exact GED via the FORI integer linear program (D'Ascenzo et al. 2025).

    Args:
        cost_model: CostModel instance defining edit costs.
        time_limit: Optional HiGHS time limit in seconds. When the limit is
            hit without a proven optimum, ``compute`` raises RuntimeError.
    """

    def __init__(self, cost_model: CostModel = None, time_limit: float = None) -> None:
        super().__init__(cost_model)
        self.time_limit = time_limit

    def compute(self, g1: nx.Graph, g2: nx.Graph) -> float:
        """Compute the exact Graph Edit Distance between g1 and g2.

        Args:
            g1: First graph.
            g2: Second graph.

        Returns:
            Exact Graph Edit Distance.
        """
        nodes1 = sorted(g1.nodes())
        nodes2 = sorted(g2.nodes())
        n1, n2 = len(nodes1), len(nodes2)
        cm = self.cost_model

        # Constant K: delete every node/edge of g1, insert every node/edge of g2.
        k_node_del = sum(cm.node_del_cost(g1, u) for u in nodes1)
        k_node_ins = sum(cm.node_ins_cost(g2, v) for v in nodes2)
        k_edge_del = sum(cm.edge_del_cost(g1, e) for e in g1.edges())
        k_edge_ins = sum(cm.edge_ins_cost(g2, e) for e in g2.edges())
        k_const = k_node_del + k_node_ins + k_edge_del + k_edge_ins

        if n1 == 0 and n2 == 0:
            return 0.0
        if n1 == 0 or n2 == 0:
            # No assignment variables possible: the answer is exactly K.
            return float(k_const)

        idx1 = {u: i for i, u in enumerate(nodes1)}
        idx2 = {v: k for k, v in enumerate(nodes2)}

        # Arcs of g1: oriented (i, j) with i < j (index order); loops separate.
        arcs1 = sorted(
            (min(idx1[u], idx1[v]), max(idx1[u], idx1[v]))
            for u, v in g1.edges()
            if u != v
        )
        loops1 = sorted(idx1[u] for u, v in g1.edges() if u == v)
        # Arcs of g2: both orientations per non-loop edge; a loop is the single
        # arc (k, k).
        loops2 = sorted(idx2[u] for u, v in g2.edges() if u == v)
        arcs2 = sorted(
            (min(idx2[u], idx2[v]), max(idx2[u], idx2[v]))
            for u, v in g2.edges()
            if u != v
        )
        arcs2 = sorted(arcs2 + [(b, a) for a, b in arcs2] + [(k, k) for k in loops2])
        n_a1, n_a2 = len(arcs1), len(arcs2)
        rev2 = {(ll, kk): b for b, (kk, ll) in enumerate(arcs2) if kk != ll}

        m1, m2 = len(loops1), len(loops2)
        n_x = n1 * n2
        n_z = n_a1 * n_a2
        n_var = n_x + n_z + m1 * m2

        def x_idx(i: int, k: int) -> int:
            return i * n2 + k

        def z_idx(a: int, b: int) -> int:
            return n_x + a * n_a2 + b

        def zloop_idx(i: int, k: int) -> int:
            return n_x + n_z + i * m2 + k

        # Objective: reduced costs c_bar (constant K added after solving).
        obj = np.zeros(n_var)
        for i, u in enumerate(nodes1):
            for k, v in enumerate(nodes2):
                obj[x_idx(i, k)] = (
                    cm.node_sub_cost(g1, g2, u, v)
                    - cm.node_del_cost(g1, u)
                    - cm.node_ins_cost(g2, v)
                )
        for a, (i, j) in enumerate(arcs1):
            e1 = (nodes1[i], nodes1[j])
            for b, (kk, ll) in enumerate(arcs2):
                # both orientations of the same g2 edge must share the
                # undirected substitution cost, so the endpoints passed to
                # CostModel are canonicalized (an order-sensitive callable
                # would otherwise price the two z variables differently)
                e2 = (nodes2[min(kk, ll)], nodes2[max(kk, ll)])
                obj[z_idx(a, b)] = (
                    cm.edge_sub_cost(g1, g2, e1, e2)
                    - cm.edge_del_cost(g1, e1)
                    - cm.edge_ins_cost(g2, e2)
                )
        for ii, i in enumerate(loops1):
            e1 = (nodes1[i], nodes1[i])
            for kk, k in enumerate(loops2):
                e2 = (nodes2[k], nodes2[k])
                # loop variables are indexed by their POSITION in
                # loops1/loops2, not by node index (out-of-bounds otherwise)
                obj[zloop_idx(ii, kk)] = (
                    cm.edge_sub_cost(g1, g2, e1, e2)
                    - cm.edge_del_cost(g1, e1)
                    - cm.edge_ins_cost(g2, e2)
                )

        # Constraints 5a-5e (+ loop linkage), all as (LHS <= ub).
        rows: list[list[tuple[int, float]]] = []
        ubs: list[float] = []

        def add_row(entries: list[tuple[int, float]], ub: float) -> None:
            rows.append(entries)
            ubs.append(ub)

        # (5a) each node of g1 maps to at most one node of g2
        for i in range(n1):
            add_row([(x_idx(i, k), 1.0) for k in range(n2)], 1.0)
        # (5b) each node of g2 is the image of at most one node of g1
        for k in range(n2):
            add_row([(x_idx(i, k), 1.0) for i in range(n1)], 1.0)
        # (5c) sum_{l in delta+ (k)} z[ij, kl] - x[i, k] <= 0
        for a, (i, _j) in enumerate(arcs1):
            for k in range(n2):
                entries = [
                    (z_idx(a, b), 1.0) for b, (kk, _ll) in enumerate(arcs2) if kk == k
                ]
                entries.append((x_idx(i, k), -1.0))
                add_row(entries, 0.0)
        # (5d) sum_{l in delta- (k)} z[ij, lk] - x[j, k] <= 0
        for a, (_i, j) in enumerate(arcs1):
            for k in range(n2):
                entries = [
                    (z_idx(a, b), 1.0) for b, (_kk, ll) in enumerate(arcs2) if ll == k
                ]
                entries.append((x_idx(j, k), -1.0))
                add_row(entries, 0.0)
        # (5e) sum_{(i,j) in delta+ (i)} z[ij, kl] + sum_{(j,i) in delta- (i)}
        #      z[ji, lk] - x[i, k] <= 0
        for i in range(n1):
            out_arcs = [(a, arcs1[a][1]) for a in range(n_a1) if arcs1[a][0] == i]
            in_arcs = [(a, arcs1[a][0]) for a in range(n_a1) if arcs1[a][1] == i]
            for b, (kk, ll) in enumerate(arcs2):
                entries: list[tuple[int, float]] = [(z_idx(a, b), 1.0) for a, _ in out_arcs]
                b_rev = rev2.get((kk, ll))
                if b_rev is not None:
                    entries += [(z_idx(a, b_rev), 1.0) for a, _ in in_arcs]
                entries.append((x_idx(i, kk), -1.0))
                add_row(entries, 0.0)
        # Loop extension: a self-loop of g1 can only map to a self-loop of g2
        # on the matched node.
        for ii, i in enumerate(loops1):
            for kk, k in enumerate(loops2):
                add_row([(zloop_idx(ii, kk), 1.0), (x_idx(i, k), -1.0)], 0.0)

        r_ind, c_ind, vals = [], [], []
        for r, entries in enumerate(rows):
            for c, v in entries:
                r_ind.append(r)
                c_ind.append(c)
                vals.append(v)
        a_mat = sparse.coo_matrix(
            (vals, (r_ind, c_ind)), shape=(len(rows), n_var)
        ).tocsr()
        constraints = LinearConstraint(a_mat, -np.inf, np.array(ubs))

        # mip_rel_gap=0 forces HiGHS to prove optimality: the default (1e-4)
        # would allow returning a solution up to 0.01% above the optimum,
        # which would break the EXACT guarantee.
        options: dict = {"mip_rel_gap": 0.0}
        if self.time_limit is not None:
            options["time_limit"] = self.time_limit
        res = milp(
            c=obj,
            constraints=constraints,
            integrality=np.ones(n_var),
            bounds=Bounds(0.0, 1.0),
            options=options,
        )
        if res.status != 0 or res.x is None:
            raise RuntimeError(f"FORI ILP did not reach optimality: {res.message}")
        return float(res.fun + k_const)

    def __repr__(self) -> str:
        return f"FORISolver(time_limit={self.time_limit})"
