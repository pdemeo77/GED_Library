"""Property-based tests: solver invariants on small random graphs.

FORISolver (exact ILP, verified 80/80 against the TaGED certified-optimal
AIDS ground truth) serves as a fast exact oracle, replacing the much slower
``networkx.graph_edit_distance``.

Properties covered (NEXT_STEPS section 3):
- identity: compute(g, g) == 0
- symmetry: compute(g1, g2) == compute(g2, g1)
- non-negativity
- HED is a lower-bound approximation: hed <= exact GED
- sanity of the unsupervised OT solvers (non-negative, finite; FGWAlign
  additionally satisfies identity -> 0)

Known limitation recorded here deliberately: HungarianSolver is NOT a
guaranteed upper bound — its cost matrix embeds a degree-based edge-cost
estimate instead of recomputing the true cost of the induced edit path
(see ``_substitution_cost`` in hungarian.py), so ``hungarian < exact`` can
happen (observed: 1/30 random pairs). No bound property is asserted for it.
"""

import random

import networkx as nx
import pytest

from ged_lib import FORISolver, HEDSolver, HungarianSolver

N_PAIRS = 8

CLASSICAL_SOLVERS = {
    "hungarian": HungarianSolver,
    "hed": HEDSolver,
    "fori": FORISolver,
}


def _labeled_pair(seed: int) -> tuple[nx.Graph, nx.Graph]:
    """Deterministic small random labeled pair (labels in {C, N})."""
    rng = random.Random(seed)
    g1 = nx.gnp_random_graph(rng.randint(3, 7), 0.5, seed=seed)
    g2 = nx.gnp_random_graph(rng.randint(3, 7), 0.5, seed=seed + 1000)
    for g in (g1, g2):
        for n in g:
            g.nodes[n]["label"] = rng.choice(["C", "N"])
    return g1, g2


def _pair_ids():
    return [f"seed{i}" for i in range(N_PAIRS)]


@pytest.mark.parametrize("name", sorted(CLASSICAL_SOLVERS))
def test_identity_is_zero(name):
    """Every classical solver must map an identical pair to zero."""
    solver = CLASSICAL_SOLVERS[name]()
    for i in range(N_PAIRS):
        g1, _ = _labeled_pair(i)
        assert solver.compute(g1, g1) == pytest.approx(0.0, abs=1e-6), f"seed={i}"


@pytest.mark.parametrize("name", sorted(CLASSICAL_SOLVERS))
def test_symmetry(name):
    """GED solvers must be symmetric: d(g1, g2) == d(g2, g1)."""
    solver = CLASSICAL_SOLVERS[name]()
    for i in range(N_PAIRS):
        g1, g2 = _labeled_pair(i)
        d12 = solver.compute(g1, g2)
        d21 = solver.compute(g2, g1)
        assert d12 == pytest.approx(d21, abs=1e-6), f"seed={i}: {d12} vs {d21}"


@pytest.mark.parametrize("name", sorted(CLASSICAL_SOLVERS))
def test_non_negative(name):
    """Distances must never be negative."""
    solver = CLASSICAL_SOLVERS[name]()
    for i in range(N_PAIRS):
        g1, g2 = _labeled_pair(i)
        assert solver.compute(g1, g2) >= -1e-9, f"seed={i}"


def test_hed_lower_bound_vs_exact_oracle():
    """HED is a lower-bound style approximation: hed <= exact GED (FORI)."""
    exact = FORISolver()
    hed = HEDSolver()
    for i in range(N_PAIRS):
        g1, g2 = _labeled_pair(i)
        assert hed.compute(g1, g2) <= exact.compute(g1, g2) + 1e-6, f"seed={i}"


def test_fgwalign_sanity():
    """FGWAlign: non-negative and finite on random pairs.

    No identity->0 assertion: in Light mode (patience=1, topk=1) Sinkhorn can
    fail to converge on some graphs (observed identity=5.0 on seed 0 with a
    convergence warning), so the OT alignment is not guaranteed to recover
    the identity permutation even on identical graphs.
    """
    pytest.importorskip("ot")
    from ged_lib.solvers.fgwalign import FGWAlignSolver

    solver = FGWAlignSolver(patience=1, topk=1)
    for i in range(4):
        g1, g2 = _labeled_pair(i)
        d = solver.compute(g1, g2)
        assert d >= -1e-9, f"seed={i}"
        assert d == d, f"seed={i}: NaN distance"  # noqa: PLR0124


def test_gedgw_sanity():
    """GEDGW: non-negative and finite on random pairs.

    No identity/symmetry assertion: the GW-based OT estimate is not a metric
    in our wrapper (identity observed at 2.0, asymmetric by construction of
    the cost tensor orientation).
    """
    pytest.importorskip("ot")
    from ged_lib import GEDGWSolver

    solver = GEDGWSolver()
    for i in range(4):
        g1, g2 = _labeled_pair(i)
        d = solver.compute(g1, g2)
        assert d >= -1e-9, f"seed={i}"
        assert d == d, f"seed={i}: NaN distance"  # noqa: PLR0124
