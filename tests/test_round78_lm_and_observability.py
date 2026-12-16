"""Higher-order electrical dependencies and sparse damped-Newton regressions."""
import numpy as np
import pytest
from scipy.sparse import block_diag, csr_matrix, eye, vstack, hstack, diags

from lfcore.solver_common import run_sparse_lm_fallback
from secore.ac_se import ACStateEstimator
from secore.dc_se import DCStateEstimator
from secore.hybrid_se import HybridStateEstimator
from secore.se_math import observability_rank_details
from test_se_consistency import SE_PARAMS, _generate_ac_case, _generate_dc_case, _generate_hybrid_case


def estimator(tmp_path, domain):
    if domain == "hybrid":
        est = HybridStateEstimator(*_generate_hybrid_case(4, 4, tmp_path), parameters=SE_PARAMS)
    elif domain == "ac":
        est = ACStateEstimator(*_generate_ac_case(4, tmp_path), parameters=SE_PARAMS)
    else:
        est = DCStateEstimator(*_generate_dc_case(4, tmp_path), parameters=SE_PARAMS)
    est.prepare()
    return est


# The third row is the sum of the first two. No pair is proportional.
TRIPLE = np.array([[1., 2., 0.], [0., 3., 1.], [1., 5., 1.]])


@pytest.mark.parametrize("domain", ["ac", "dc", "hybrid"])
@pytest.mark.parametrize("gram", [False, True])
@pytest.mark.parametrize("size", [3, 4])
def test_higher_order_ambiguity_and_restoring_row(tmp_path, domain, gram, size):
    est = estimator(tmp_path, domain)
    n, m = est.n_state, len(est.active_measurements)
    if size == 3:
        core = TRIPLE.copy()
    else:
        # Rank three. The last equation equals row 1 minus row 2 plus row 3.
        core = np.array([[1., 1., 2., 0.], [1., 2., 1., 3.], [0., 1., 1., 2.], [0., 0., 2., -1.]])
    for extra, expected in ((0., n-1), (0.1, n)):
        a = core.copy()
        a[-1, -1] += extra
        h = block_diag((a, eye(n-size)), format="csr")
        h = vstack((h, csr_matrix((m-n, n))), format="csr")
        result = est.observability_analysis(H=h, normal_matrix=h.T @ h if gram else None)
        assert result.rank == expected
        assert result.deficiency == n - expected
        assert result.observable == (expected == n)
        if expected != n:
            assert result.weak_states
            assert not result.structural_certified


@pytest.mark.parametrize("scale", [1., 1e-8, 1e8])
def test_many_dependent_groups_with_shared_reference(scale):
    # Each triple has one null direction. The common reference has its own meter.
    n = 512
    blocks = block_diag([TRIPLE] * n, format="csr")
    h = vstack((hstack((blocks, np.ones((3*n, 1)))), eye(1, 3*n+1, k=3*n)), format="csr")
    h = h @ diags(np.tile([1., scale, 1.], n).tolist()+[1.])
    rank, missing, _, weak = observability_rank_details(h, 3*n+1)
    assert (rank, missing) == (2*n+1, n)
    assert weak and all(0 <= i < 3*n for i, _ in weak)


def test_damped_sparse_step_stays_accurate_with_unbalanced_columns():
    n = 1024
    # The unscaled equations must be satisfied despite disparate sensitivities.
    mat = diags(np.tile([1e-5, 1e3], n//2), format="csr")
    exact = np.linspace(-0.25, 0.25, n)
    b = mat @ exact
    ok, x, _, norm, _ = run_sparse_lm_fallback(
        np.zeros(n), lambda y: mat @ y - b, lambda y: mat, tol=1e-10, max_iter=25,
    )
    assert ok and norm < 1e-10
    np.testing.assert_allclose(mat @ x, b, atol=1e-10, rtol=0)


@pytest.mark.parametrize("shared, expected", [([1., 1., 1.], 256), ([1., 2., 3.], 257)])
def test_connected_dependencies_without_reference_meter(shared, expected):
    # In the second case the extra column is itself in the column space.
    blocks = block_diag([TRIPLE] * 256, format="csr")
    h = hstack((blocks, np.tile(shared, 256)[:, None]), format="csr")
    rank, deficit, _, weak = observability_rank_details(h, h.shape[1])
    assert (rank, deficit) == (h.shape[1] - expected, expected)
    assert len(weak) >= deficit


def test_linked_dependent_rows_and_independent_restoration():
    # Mix consecutive triples by an invertible row operation around a ring.
    n = 512
    blocks = block_diag([TRIPLE] * n, format="csr")
    change = csr_matrix((np.ones(n), (np.arange(0, 3*n, 3), np.roll(np.arange(1, 3*n, 3), 1))),
                        shape=blocks.shape)
    h = blocks + change @ blocks
    extra = eye(3*n, format="csr")[::3]
    order = np.random.default_rng(91).permutation(3*n)
    for k in (0, 193, n):
        jac = vstack((h, extra[:k]), format="csr")[:, order]
        rank, deficit, _, _ = observability_rank_details(jac, 3*n)
        assert (rank, deficit) == (2*n+k, n-k)


def test_ring_reference_and_missing_column_score():
    unit = eye(512, format="csr")
    ring = unit - unit[np.roll(np.arange(512), 1)]
    assert observability_rank_details(ring, 512)[:2] == (511, 1)
    assert observability_rank_details(vstack((ring, unit[0])), 512)[:2] == (512, 0)
    rank, deficit, _, weak = observability_rank_details(unit[1:], 512)
    assert (rank, deficit, weak) == (511, 1, [(0, 1.)])


def test_reject_removing_last_independent_meter():
    from types import SimpleNamespace
    from secore.se_bdr_engine import check_electric_removal_singularity

    h = csr_matrix(np.vstack((TRIPLE, [0., 0., 1.])))
    trial = SimpleNamespace(H=h, converged=False)
    for drop in [0, 3]:
        active = np.arange(4) != drop
        rejected = check_electric_removal_singularity(
            trial, trial, n_state=3, n_base=4, active_mask=active, masked_weights=active.astype(float),
        )
        assert rejected == (drop == 3)


def test_inaccurate_symmetric_solve_retries_with_pivoting(monkeypatch):
    import lfcore.solver_common as solver
    from types import SimpleNamespace

    original = solver.splu
    calls = []

    def factor(a, **options):
        calls.append(options.get("diag_pivot_thresh"))
        if calls[-1] == 0.0:
            return SimpleNamespace(solve=lambda b: b * 0.99)
        return original(a, **options)

    monkeypatch.setattr(solver, "splu", factor)
    rhs = np.arange(512, dtype=float)
    x = solver._solve_damped_normal(eye(512, format="csc"), rhs)
    np.testing.assert_allclose(x, rhs)
    assert calls == [0., None]


@pytest.mark.parametrize("sparse", [True, False])
@pytest.mark.parametrize("rowscale", [[1., 1., 1.], [1e-8, 1e8, 1.]])
def test_gram_roundoff_and_measurement_units(sparse, rowscale):
    for offset, expected in [(0., 2), (.1, 3)]:
        h = TRIPLE.copy()
        h[-1, -1] += offset
        h *= np.asarray(rowscale)[:, None]
        if sparse:
            h = csr_matrix(h)
        for gram in (None, h.T @ h):
            rank, deficit, _, _ = observability_rank_details(h, 3, normal_matrix=gram)
            assert (rank, deficit) == (expected, 3-expected)


def test_positive_cached_diagonal_cannot_hide_a_dependency():
    h = csr_matrix(TRIPLE)
    assert observability_rank_details(h, 3, normal_factor_diag=np.ones(3))[:2] == (2, 1)
