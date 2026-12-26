"""App-BMao: anytime A* heuristic for GED estimation.

References:
    Xu, M., & Chang, L. (2025).
    Graph Edit Distance Estimation: A New Heuristic and A Holistic Evaluation
    of Learning-based Methods. Proc. ACM Manag. Data 3(3), Article 167
    (Algorithm 2 — App-BMao, Equation 20).

    Chang, L., Feng, X., Yao, K., Qin, L., & Zhang, W. (2023).
    Accelerating Graph Similarity Search via Efficient GED Computation.
    IEEE Trans. Knowl. Data Eng. 35(5), 4485-4498
    (anchor-aware branch match lower bound lbBMa, Equations 5-7).

Independent implementation from the papers (the GED-EXP reference code is
AGPL-3.0, incompatible with this MIT library; the matching order follows the
original MIT-licensed Graph_Edit_Distance ``compute_mapping_order`` semantics
and was re-derived from the TKDE paper's description of the
frequency-aware connected order, not copied).

Algorithm: best-first traversal of the node-mapping search tree, visiting at
most ``t`` partial mappings. For each visited mapping ``f`` a cost matrix of
anchor-aware branch costs ``lambda_f`` (Eq. 20 == TKDE Eq. 5) is built over
the unmapped vertices and solved as a linear assignment problem; each
solution completes ``f`` into a full mapping whose editorial cost is an
upper-bound candidate. Children extend ``f`` by the next vertex of the
matching order, keyed by the lbBMa lower bound. The candidate set ``S`` is
capped at ``t`` entries (largest lower bound evicted). Unit edit costs
(vertex relabel 0/1 by label, vertex/edge insert/delete 1, edge insert 1) as
in both papers; ``t`` grows -> result non-increasing (Lemma 5.2), and with
``t`` large enough it equals the exact GED (Lemma 5.3 / AStar-BMao).
Edges are treated as unlabeled (present/absent), matching the library's
datasets.
"""

import heapq
import itertools
import math
from collections import Counter

import networkx as nx
import numpy as np
from scipy.optimize import linear_sum_assignment

from ged_lib.base import GEDSolver
from ged_lib.solvers import register_solver

_BIG = 10**9


@register_solver("appbmao")
class AppBMaoSolver(GEDSolver):
    """Anytime A* GED heuristic (App-BMao, Xu & Chang 2025).

    Args:
        t: Search budget — at most ``t`` partial mappings are visited and the
            candidate set is capped at ``t`` entries. Larger ``t`` gives
            results that are non-increasing towards the exact GED. The
            reference implementation defaults to 30.
    """

    def __init__(self, t: int = 30) -> None:
        super().__init__(cost_model=None)
        if t < 1:
            raise ValueError(f"t must be a positive integer, got {t!r}")
        self.t = t

    # ------------------------------------------------------------------ #
    # data preparation
    # ------------------------------------------------------------------ #

    @staticmethod
    def _prepare(
        g: nx.Graph, codes: dict
    ) -> tuple[np.ndarray, np.ndarray, int, int]:
        """Sorted-node label codes, boolean adjacency, |V|, |E|.

        ``codes`` must be shared between both graphs of the pair (union of
        label sets) so that label comparisons across the pair are meaningful.
        """
        nodes = sorted(g.nodes())
        n = len(nodes)
        labels = np.array(
            [codes[g.nodes[v].get("label", None)] for v in nodes], dtype=np.int64
        )
        adj = np.zeros((n, n), dtype=bool)
        pos = {v: i for i, v in enumerate(nodes)}
        for u, v in g.edges():
            iu, iv = pos[u], pos[v]
            adj[iu, iv] = True
            adj[iv, iu] = True
        m = int(adj.sum()) // 2
        return labels, adj, n, m

    @staticmethod
    def _matching_order(
        q_labels: np.ndarray,
        q_adj: np.ndarray,
        g_labels: np.ndarray,
    ) -> list[int]:
        """Frequency-aware connected matching order of V(q).

        Root = q vertex maximizing label rarity (vertex term; the edge-label
        rarity term of the C++ reference vanishes for unlabeled edges), then
        grow connected: popping u adds its untouched neighbors' vertex-label
        rarity to their weights; ties break on the smaller vertex id (our
        deterministic choice; the C++ reference heap orders by weight only).
        """
        q_n = len(q_labels)
        g_n = len(g_labels)
        vfreq = Counter(g_labels.tolist())
        rarity = np.array([1.0 - vfreq[lab] / g_n for lab in q_labels])

        root = int(np.argmax(rarity))
        weights = {v: 0.0 for v in range(q_n)}
        weights[root] = float(rarity[root])
        # heapq is a min-heap: store (-weight, vertex)
        heap = [(-weights[v], v) for v in range(q_n)]
        heapq.heapify(heap)
        in_heap = [True] * q_n

        order = []
        while heap:
            _, u = heapq.heappop(heap)
            if not in_heap[u]:
                continue
            in_heap[u] = False
            order.append(u)
            for w in np.nonzero(q_adj[u])[0]:
                if not in_heap[w]:
                    continue
                if weights[w] == 0.0:  # untouched: vertex term once
                    weights[w] += float(rarity[w])
                heapq.heappush(heap, (-weights[w], int(w)))

        return order

    # ------------------------------------------------------------------ #
    # cost accounting (unit costs)
    # ------------------------------------------------------------------ #

    @staticmethod
    def _tri_sum(adj: np.ndarray) -> int:
        """Number of undirected edges of a symmetric boolean adjacency."""
        return int(adj.sum()) // 2

    def _editorial_cost(
        self,
        full: np.ndarray,
        q_labels: np.ndarray,
        q_adj: np.ndarray,
        g_labels: np.ndarray,
        g_adj: np.ndarray,
        g_n: int,
        g_m: int,
    ) -> int:
        """edc of a full mapping (one image per q vertex): Eq. 5 accounting.

        vertex relabels + vertex insertions + q_m + g_m - 2*matched edges
        (deletions/relabels + insertions, unlabeled edges).
        """
        q_n = len(full)
        relabels = int(np.sum(q_labels != g_labels[full]))
        matched = q_adj & g_adj[np.ix_(full, full)]
        matched_m = self._tri_sum(matched)
        return relabels + (g_n - q_n) + self._tri_sum(q_adj) + g_m - 2 * matched_m

    def _mapped_cost(
        self,
        prefix: tuple[int, ...],
        order: list[int],
        q_labels: np.ndarray,
        q_adj: np.ndarray,
        g_labels: np.ndarray,
        g_adj: np.ndarray,
    ) -> int:
        """mc_f = edc_f(q_f, g_f): editorial cost restricted to mapped vertices."""
        lvl = len(prefix)
        if lvl == 0:
            return 0
        mq = order[:lvl]
        img = np.array(prefix)
        relabels = int(np.sum(q_labels[mq] != g_labels[img]))
        q_mf = self._tri_sum(q_adj[np.ix_(mq, mq)])
        g_mf = self._tri_sum(g_adj[np.ix_(img, img)])
        matched = self._tri_sum(q_adj[np.ix_(mq, mq)] & g_adj[np.ix_(img, img)])
        return relabels + q_mf + g_mf - 2 * matched

    # ------------------------------------------------------------------ #
    # App-BMao (Algorithm 2)
    # ------------------------------------------------------------------ #

    def compute(self, g1: nx.Graph, g2: nx.Graph) -> float:
        """Estimate GED between g1 and g2 (upper bound; exact for large t)."""
        if g1.number_of_nodes() == 0 and g2.number_of_nodes() == 0:
            return 0.0
        # q = smaller graph (Algorithm 2 input contract)
        if g1.number_of_nodes() > g2.number_of_nodes():
            q, g = g2, g1
        else:
            q, g = g1, g2
        if q.number_of_nodes() == 0:
            # insert everything of g
            return float(g.number_of_nodes() + g.number_of_edges())

        # union label coding across the pair (same lesson as the GEDGW fix)
        all_labels = sorted(
            {
                d.get("label", None)
                for g_ in (q, g)
                for _, d in g_.nodes(data=True)
            },
            key=repr,
        )
        codes = {lab: i for i, lab in enumerate(all_labels)}
        q_labels, q_adj, q_n, q_m = self._prepare(q, codes)
        g_labels, g_adj, g_n, g_m = self._prepare(g, codes)
        order = self._matching_order(q_labels, q_adj, g_labels)

        tie = itertools.count()
        s: list[tuple[float, int, tuple[int, ...]]] = [(0.0, next(tie), ())]
        best = math.inf

        for _ in range(self.t):
            if not s:
                break
            lb, _, prefix = heapq.heappop(s)
            lvl = len(prefix)
            if lvl == q_n:
                continue  # full mapping: evaluated when generated
            mc = self._mapped_cost(prefix, order, q_labels, q_adj, g_labels, g_adj)
            if mc >= best:
                continue

            rows = order[lvl:]
            mapped_img = np.array(prefix, dtype=np.int64)
            unmapped_g = np.array(
                [u for u in range(g_n) if u not in set(prefix)], dtype=np.int64
            )
            lam2 = self._cost_matrix(
                rows,
                unmapped_g,
                np.asarray(order[:lvl], dtype=np.int64),
                mapped_img,
                q_labels,
                q_adj,
                g_labels,
                g_adj,
            )

            for _j in range(len(unmapped_g)):
                r_ind, c_ind = linear_sum_assignment(lam2)
                full = np.empty(q_n, dtype=np.int64)
                full[order[:lvl]] = mapped_img
                full[rows] = unmapped_g[c_ind]
                cost = self._editorial_cost(
                    full, q_labels, q_adj, g_labels, g_adj, g_n, g_m
                )
                if cost < best:
                    best = cost

                u_star = int(c_ind[0])
                lb_child = mc + lam2[r_ind, c_ind].sum() / 2.0
                if lb_child >= best:
                    break
                if lvl + 1 < q_n:
                    # only PARTIAL mappings enter S: leaf states are already
                    # evaluated for ``best`` above and would only waste
                    # t-budget iterations and beam slots on the pop/skip
                    # path (blind-review finding ABM-01: fixed-t estimates
                    # were worse than Algorithm 2's for |V(g)| > |V(q)|)
                    heapq.heappush(
                        s, (lb_child, next(tie), prefix + (int(unmapped_g[u_star]),))
                    )
                    if len(s) > self.t:
                        # evict the largest lower bound (ties: most recent)
                        worst = max(s, key=lambda e: (e[0], e[1]))
                        s.remove(worst)
                        heapq.heapify(s)
                lam2[0, u_star] = _BIG

        return float(best)

    @staticmethod
    def _cost_matrix(
        rows: list[int],
        cols: np.ndarray,
        mapped_q: np.ndarray,
        mapped_img: np.ndarray,
        q_labels: np.ndarray,
        q_adj: np.ndarray,
        g_labels: np.ndarray,
        g_adj: np.ndarray,
    ) -> np.ndarray:
        """Doubled anchor-aware branch costs 2*lambda_f (Eq. 20 / TKDE Eq. 5).

        2*lambda(v, u) = 2*1[l(v)!=l(u)] + |deg_un(v) - deg_un(u)|
                         + 2 * sum_{v' mapped} 1[edge(v,v') != edge(u,f(v'))]
        with unlabeled edges (Υ of all-ones multisets = degree difference).
        """
        rows_arr = np.asarray(rows, dtype=np.int64)
        n_r, n_c = len(rows_arr), len(cols)

        term_v = 2 * (q_labels[rows_arr][:, None] != g_labels[cols][None, :]).astype(
            np.int64
        )

        deg_un_q = q_adj[np.ix_(rows_arr, rows_arr)].sum(axis=1)
        deg_un_g = g_adj[np.ix_(cols, cols)].sum(axis=1)
        term_y = np.abs(deg_un_q[:, None] - deg_un_g[None, :])

        if len(mapped_img) == 0:
            term_x = np.zeros((n_r, n_c), dtype=np.int64)
        else:
            a = q_adj[np.ix_(rows_arr, mapped_q)]  # (r, lvl): q edges to mapped
            b = g_adj[np.ix_(cols, mapped_img)]  # (c, lvl): g edges to images
            term_x = 2 * (a[:, None, :] != b[None, :, :]).sum(axis=2)

        return term_v + term_y + term_x

    def __repr__(self) -> str:
        return f"AppBMaoSolver(t={self.t})"
