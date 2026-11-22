"""BP: bipartite matching GED upper bound (Riesen & Bunke, 2009).

Reference:
    Riesen, K., & Bunke, H. (2009).
    Approximate graph edit distance computation by means of bipartite graph
    matching. Image and Vision Computing, 27(7), 950-959.

Two-step scheme, faithful to the paper:
1. Build the (n1+n2) x (n1+n2) cost matrix from local substructures (node
   substitution costs augmented with an edge-edit estimate from the incident
   neighborhoods — the same matrix as :class:`HungarianSolver`) and solve it
   with the Hungarian algorithm, obtaining a complete node assignment
   (substitutions, deletions, insertions).
2. Recompute the TRUE cost of the edit path induced by that assignment
   (node substitutions/deletions/insertions plus the actual edge
   edits between substituted node pairs) via the CostModel.

Step 2 is what makes the result a certified upper bound of the exact GED:
every complete assignment induces a valid edit script whose cost is at least
ged(g1, g2). :class:`HungarianSolver` instead returns the raw assignment
cost of step 1's matrix, a heuristic estimate that is NOT guaranteed to be
an upper bound (see docs/verification_report.md and the property tests).

The result may depend on the argument order: the LAP objective is symmetric
but the chosen assignment among ties need not be, and different assignments
induce different true costs. Both orientations are valid upper bounds.
"""

import networkx as nx

from ged_lib.cost import CostModel
from ged_lib.solvers.hungarian import HungarianSolver
from ged_lib.solvers import register_solver


@register_solver("bp")
class BPSolver(HungarianSolver):
    """Certified-upper-bound bipartite matching heuristic (Riesen-Bunke).

    Shares the cost-matrix construction with :class:`HungarianSolver`;
    differs in recomputing the true edit cost of the induced assignment.

    Args:
        cost_model: CostModel instance defining edit costs.
    """

    def __init__(self, cost_model: CostModel = None) -> None:
        super().__init__(cost_model)

    def compute(self, g1: nx.Graph, g2: nx.Graph) -> float:
        """Compute a GED upper bound via bipartite matching + exact costing."""
        n1 = g1.number_of_nodes()
        n2 = g2.number_of_nodes()

        if n1 == 0 and n2 == 0:
            return 0.0

        nodes1 = sorted(g1.nodes())
        nodes2 = sorted(g2.nodes())
        node_map1 = {node: i for i, node in enumerate(nodes1)}
        node_map2 = {node: i for i, node in enumerate(nodes2)}

        cost_matrix = self._build_cost_matrix(g1, g2, nodes1, nodes2, node_map1, node_map2)
        row_ind, col_ind = self._solve(cost_matrix)

        # Decode the assignment into a partial node mapping.
        mapping: dict = {}
        for i, j in zip(row_ind, col_ind):
            if i < n1 and j < n2:
                mapping[nodes1[i]] = nodes2[j]

        return float(self._induced_edit_cost(g1, g2, mapping))

    @staticmethod
    def _solve(cost_matrix):
        from scipy.optimize import linear_sum_assignment

        return linear_sum_assignment(cost_matrix)

    def _induced_edit_cost(
        self, g1: nx.Graph, g2: nx.Graph, mapping: dict
    ) -> float:
        """True cost of the edit path induced by the node assignment.

        Substituted nodes keep their node substitution cost; unmatched g1
        nodes are deleted; unmatched g2 nodes inserted. Edges follow the
        node mapping: an edge of g1 between two substituted nodes whose
        image edge exists is substituted (preserved at edge_sub cost),
        otherwise deleted; g2 edges not covered by substituted pairs are
        inserted.
        """
        cm = self.cost_model
        cost = 0.0

        for u in g1.nodes():
            if u in mapping:
                cost += cm.node_sub_cost(g1, g2, u, mapping[u])
            else:
                cost += cm.node_del_cost(g1, u)
        image = set(mapping.values())
        for v in g2.nodes():
            if v not in image:
                cost += cm.node_ins_cost(g2, v)

        mapped_g2_edges = set()
        for a, b in g1.edges():
            fa, fb = mapping.get(a), mapping.get(b)
            if fa is not None and fb is not None and g2.has_edge(fa, fb):
                cost += cm.edge_sub_cost(g1, g2, (a, b), (fa, fb))
                mapped_g2_edges.add(tuple(sorted((fa, fb))))
            else:
                cost += cm.edge_del_cost(g1, (a, b))
        for c, d in g2.edges():
            if tuple(sorted((c, d))) not in mapped_g2_edges:
                cost += cm.edge_ins_cost(g2, (c, d))

        return cost

    def __repr__(self) -> str:
        return f"BPSolver(cost_model={self.cost_model!r})"
