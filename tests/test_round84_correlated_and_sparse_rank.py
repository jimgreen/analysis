"""Ordering-independent sparse rank and explicit local measurement error models."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.sparse import csr_matrix, vstack
from scipy.sparse.csgraph import reverse_cuthill_mckee

from secore.se_math import observability_rank_details
from secore.se_uncertainty import linearized_uncertainty
from test_round82_boundary_transfer_noise import noisy_design


def scrambled(h):
    rng = np.random.default_rng(84)
    p = rng.permutation(h.shape[1])
    rows = rng.permutation(h.shape[0])
    return h[rows][:, p], p, rows


def mesh(n, eps):
    # Each pair has two local equations with determinant eps. Cross-links
    # are redundant sums on a random graph, so the rank is known exactly.
    rng = np.random.default_rng(842)
    h = csr_matrix((np.ones(2*n), (np.repeat(np.arange(n), 2), np.arange(2*n))), shape=(n, 2*n))
    weak = h.copy()
    weak.data[1::2] += eps
    links = csr_matrix((np.ones(4*n), (np.repeat(np.arange(n), 4), rng.integers(n, size=4*n))),
                       shape=(n, n))
    return vstack([h, weak, links @ h], format="csr")


@pytest.mark.parametrize("eps", [1.e-8, 1.e-10, 0.])
def test_rank_survives_row_and_column_permutations(eps):
    h, w, _, x = noisy_design(256, eps, 1.e-4)
    a, p, rows = scrambled(h)
    n = len(x)
    assert observability_rank_details(a, n)[:2] == ((n, 0) if eps else (512, 256))
    if eps:
        original = linearized_uncertainty(h, w, x, noise_scale=1.e-4)
        ids = [0, 123, 599, n-1]
        moved = linearized_uncertainty(a, w[rows], x[p], states=ids, noise_scale=1.e-4)
        assert moved.rank == n and moved.status == "weak"
        np.testing.assert_allclose(moved.std_error, original.std_error[p[ids]], rtol=1.e-4)
        # Weighting before vs. after the sparse product differs by absolute roundoff.
        np.testing.assert_allclose(moved.response, np.linalg.norm(np.sqrt(w[rows])*(a @ moved.direction)),
                                   atol=1e-15)


def test_row_shuffle_keeps_actual_qr_factor():
    from secore.se_band_qr import band_qr
    h = noisy_design(256, 1.e-10, 1.e-4)[0]
    rows = np.random.default_rng(842).permutation(h.shape[0])
    a = h[rows]
    result = band_qr(a)
    assert result is not None
    r, _ = result
    assert np.max(abs((r.T @ r - a.T @ a).data), initial=0.) < 1.e-12


@pytest.mark.parametrize("eps", [1.e-8, 1.e-10, 0.])
def test_nonbanded_graph_rank_needs_an_independent_certificate(eps):
    h, _, _ = scrambled(mesh(512, eps))
    q = reverse_cuthill_mckee((h.T @ h).tocsr(), symmetric_mode=True)
    a = h[:, q]
    a.sort_indices()
    assert max(a.indices[a.indptr[1:]-1]-a.indices[a.indptr[:-1]]) > 48
    assert observability_rank_details(h, 1024)[:2] == ((1024, 0) if eps else (512, 512))


def review(h, y, **options):
    from secore.se_reliability import review_linearized
    h = csr_matrix(h, dtype=float)
    x = np.asarray(options.pop("x", np.zeros(h.shape[1])))
    return review_linearized(h, options.pop("weight", np.ones(h.shape[0])), x,
                             np.asarray(y)-h @ x, noise_scale=options.pop("noise_scale", 1.), **options)


def test_correlated_errors_with_heterogeneous_weights_and_known_bias():
    h = np.array([[1., 0.], [0., 1.], [1., 1.], [2., -1.]])
    w = np.array([4., 1., 9., 2.])
    bias = np.array([.2, -.3, 0., 0.])
    y = np.array([1., 2., 3.1, .2]) + bias
    corr = np.eye(4)
    corr[0, 2] = corr[2, 0] = .85
    cov = .01*corr/np.sqrt(np.outer(w, w))
    g = h.T @ np.linalg.solve(cov, h)
    expected = np.linalg.solve(g, h.T @ np.linalg.solve(cov, y-bias))
    original = np.array([15., -2.])
    report = review(h, y, x=original, weight=w, noise_scale=.1, known_bias=bias,
                    correlations=[([2, 0], [[1., .85], [.85, 1.]])])
    np.testing.assert_allclose(report.fit.x, expected, rtol=1e-12)
    np.testing.assert_allclose(report.fit.uncertainty.std_error, np.sqrt(np.diag(np.linalg.inv(g))))
    np.testing.assert_array_equal(original, [15., -2.])


def test_removed_row_is_marginalized_before_whitening():
    report = review([[1.], [1.], [1.]], [1., np.inf, 2.], weight=[1., 0., 1.],
                    correlations=[([0, 1, 2], [[1., .8, .9], [.8, 1., .8], [.9, .8, 1.]])])
    assert report.fit.x[0] == pytest.approx(1.5)
    assert report.fit.uncertainty.std_error[0] == pytest.approx(np.sqrt(.95))


@pytest.mark.parametrize("corr", [
    [([0, 1], [[1., 1.], [1., 1.]])],
    [([0, 1], [[1., .7], [.8, 1.]])],
    [([0, 1], [[2., .1], [.1, 1.]])],
    [([0, 0], np.eye(2))],
    [([0, 1], np.eye(2)), ([1, 2], np.eye(2))],
    [([0, 3], np.eye(2))],
])
def test_invalid_correlations_are_not_silently_replaced(corr):
    with pytest.raises(ValueError):
        review([[1.], [1.], [1.]], [1., 2., 3.], correlations=corr)


def test_identifiable_common_offset_and_unidentifiable_offset():
    h = np.ones((4, 1))
    fit = review(h, [1.3, 1.3, 1., 1.], bias_design=[[1.], [1.], [0.], [0.]]).fit
    assert fit.x[0] == pytest.approx(1.)
    assert fit.offsets[0] == pytest.approx(.3)
    assert fit.uncertainty.std_error[0] == pytest.approx(np.sqrt(.5))
    bad = review(h, [1.3]*4, bias_design=h).fit
    assert bad.x is None and bad.status == "unobservable"


def test_explicit_prior_regularizes_only_selected_states():
    h = np.array([[1., 1.], [2., 2.]])
    r = review(h, [3., 6.], prior_mean=[1., 50.], prior_std=[.1, np.inf])
    assert r.data_rank == 1 and r.prior_count == 1
    np.testing.assert_allclose(r.fit.x, [1., 2.])
    np.testing.assert_allclose(r.fit.uncertainty.std_error, [.1, np.sqrt(.21)])
    assert review(h, [3., 6.]).fit.x is None


def test_pseudo_effect_and_uncertainty_when_data_are_insufficient():
    h = [[1., 0.], [1., 0.], [1., 0.], [0., 1.]]
    r = review(h, [0., 0., 1., 3.], weight=[1., 1., 1.e6, 4.],
               pseudo_mask=[False, False, True, True])
    assert r.pseudo_count == 2 and r.without_pseudo.x is None
    assert r.fit.x[0] > .9999 and r.data_rank == 1
    np.testing.assert_allclose(r.pseudo_variance_reduction, [1.-2/1000002., 1.])
    assert np.isnan(r.pseudo_shift).all()


def test_result_review_exposes_pseudo_shift_and_can_deweight():
    from secore.se_reliability import review_estimate
    from model.meas_model import MEAS_STATUS_NORMAL, MEAS_STATUS_PSEUDO, MEAS_STATUS_REMOVED

    table = SimpleNamespace(valid=np.ones(4, dtype=bool), weight=np.array([1., 1., 1.e6, 1.e9]),
                            status_code=np.array([MEAS_STATUS_NORMAL, MEAS_STATUS_NORMAL,
                                                  MEAS_STATUS_PSEUDO, MEAS_STATUS_REMOVED]))
    result = SimpleNamespace(converged=True, measurement_table=table, H=csr_matrix(np.ones((4, 1))),
                             x=np.array([1.]), residual=np.array([-1., -1., 0., np.nan]))
    a = review_estimate(result, noise_scale=1.)
    b = review_estimate(result, noise_scale=1., pseudo_scale=1000.)
    assert a.pseudo_shift[0] == pytest.approx(1.e6/(1.e6+2.))
    assert b.fit.x[0] == pytest.approx(1./3.)
    assert b.without_pseudo.x[0] == pytest.approx(0.)
    assert a.pseudo_count == 1
    assert table.weight[2] == 1.e6 and result.x[0] == 1.


def test_sparse_prior_solution_matches_independent_bounded_problem():
    h, w, y, _ = noisy_design(128, 1.e-10, 1.e-4)
    n = h.shape[1]
    x0 = np.tile([2., -1., 1.], 128)
    r = review(h, y, x=x0, weight=w, noise_scale=.01, prior_mean=np.zeros(n), prior_std=.2)
    g = (h.T @ h.multiply(w[:, None])).toarray() + (.01/.2)**2 * np.eye(n)
    expected = np.linalg.solve(g, h.T @ (w*y))
    np.testing.assert_allclose(r.fit.x, expected, atol=1e-8)
    np.testing.assert_allclose(r.fit.uncertainty.std_error,
                               .01*np.sqrt(np.diag(np.linalg.inv(g))), rtol=1.e-8)


@pytest.mark.parametrize("eps, tol", [(1.e-8, 1.e-6), (1.e-10, 1.e-4)])
def test_sparse_weak_refit_resolves_consistent_data_after_permutation(eps, tol):
    h, w, y, t = noisy_design(128, eps, 0.)
    a, p, rows = scrambled(h)
    result = review(a, y[rows], weight=w[rows], noise_scale=1.e-4, states=[300, 42])
    assert result.fit.status == "weak"
    np.testing.assert_allclose(result.fit.x, t[p], atol=tol, rtol=0.)
    u = result.fit.uncertainty
    np.testing.assert_allclose((u.lower+u.upper)*.5, result.fit.x[[300, 42]], atol=1.e-9)


def test_failed_refit_does_not_claim_precision(monkeypatch):
    import secore.se_reliability as sr
    monkeypatch.setattr(sr, "_correction", lambda *args: None)
    fit = review([[1.], [1.]], [1., 1.]).fit
    assert fit.status == "unresolved" and fit.x is None
    assert not fit.uncertainty.within_precision(100.).any()


def test_all_rows_inactive_with_only_prior_and_confounded_offset():
    a = review([[1.]], [np.nan], weight=[0.], prior_mean=5., prior_std=.2)
    assert a.data_rank == 0 and a.fit.x[0] == pytest.approx(5.)
    assert a.fit.uncertainty.std_error[0] == pytest.approx(.2)
    b = review([[1.], [1.]], [2., 2.], bias_design=[[1.], [1.]], prior_mean=1., prior_std=.2)
    assert b.data_rank == 1 and b.fit.uncertainty.rank == 2
    np.testing.assert_allclose(b.fit.x, [1.])
    np.testing.assert_allclose(b.fit.offsets, [1.])


@pytest.mark.parametrize("options", [
    dict(noise_scale=0.), dict(pseudo_scale=-1.), dict(weight=[np.nan]),
    dict(known_bias=[np.inf]), dict(prior_std=1.), dict(prior_mean=0., prior_std=0.),
    dict(bias_design=[[1.]], states=[1]), dict(pseudo_mask=[True, False]),
])
def test_bad_refit_options_raise(options):
    with pytest.raises(ValueError):
        review([[1.]], [1.], **options)


@pytest.mark.parametrize("eps", [0., 1.e-8])
def test_disjoint_local_constraints_certify_before_global_factorization(eps, monkeypatch):
    import secore.se_math as sm
    h, _, _ = scrambled(mesh(512, eps))

    def expensive(*args, **kwargs):
        pytest.fail("local rows and original columns suffice for this rank")

    monkeypatch.setattr(sm, "_normal_observability_rank", expensive)
    assert sm.observability_rank_details(h, 1024)[:2] == ((1024, 0) if eps else (512, 512))


def test_a_cross_link_breaks_a_local_dependence():
    h = mesh(512, 0.)
    # Each local sum is fixed. One long equation now distinguishes a single pair.
    extra = csr_matrix(([1., 1., 1.], ([0]*3, [0, 1, 2])), shape=(1, 1024))
    a, _, _ = scrambled(vstack([h, extra], format="csr"))
    assert observability_rank_details(a, 1024)[:2] == (513, 511)


def test_short_three_state_groups_do_not_need_a_global_factorization(monkeypatch):
    import secore.se_math as sm
    from scipy.sparse import eye, kron
    block = [[1., 1., 1.], [1., 2., 1.], [1., 1., 2.]]
    local = kron(eye(200), block, format="csr")
    h, _, _ = scrambled(vstack([local, csr_matrix(np.ones((1, 600)))], format="csr"))
    monkeypatch.setattr(sm, "_normal_observability_rank", lambda *a, **k: pytest.fail("global factor"))
    assert sm.observability_rank_details(h, 600)[:2] == (600, 0)

@pytest.mark.parametrize("eps", [1.e-8, 0.])
def test_overlapping_short_groups_require_residual_certificate(eps):
    from secore.se_band_qr import disjoint_row_rank, local_left_inverse_certifies
    # These extra short rows share columns across the original local groups.
    h = mesh(512, eps)
    links = csr_matrix(([1., 1., 1., 1.], ([0, 0, 1, 1], [0, 10, 1, 11])), shape=(2, 1024))
    a, _, _ = scrambled(vstack([h, links], format="csr"))
    assert disjoint_row_rank(a) is None
    assert local_left_inverse_certifies(a) is bool(eps)
    assert observability_rank_details(a, 1024)[:2] == ((1024, 0) if eps else (513, 511))


def test_sparse_selected_refit_keeps_weak_but_unique_solution():
    from scipy.sparse import diags
    # A long chain of differences, one reference, and one wide measurement.
    n = 2304
    h = diags([np.ones(n), -np.ones(n-1)], [0, -1], shape=(n, n))
    tie = csr_matrix((np.ones(64), (np.zeros(64, dtype=int), np.arange(64))), shape=(1, n))
    a = vstack([h, tie], format="csr")
    truth = np.random.default_rng(84).normal(size=n)
    r = review(a, a @ truth, states=[0, 2, 2050])
    assert r.fit.uncertainty.method == "sparse_selected"
    assert r.fit.x is not None
    np.testing.assert_allclose(r.fit.x, truth, atol=1.e-8, rtol=0.)


def test_report_separates_data_prior_and_pseudo_contributions():
    q = review([[1.], [1.]], [0., 2.], weight=[4., 4.], pseudo_mask=[False, True],
               prior_mean=1., prior_std=.5, x=[100.])
    assert q.data_only.x[0] == pytest.approx(0., abs=1.e-12)
    assert q.without_pseudo.x[0] == pytest.approx(.5)
    assert q.fit.x[0] == pytest.approx(1.)
    assert q.prior_variance_reduction[0] == pytest.approx(.5)
    assert q.pseudo_variance_reduction[0] == pytest.approx(1./3.)
    assert q.pseudo_shift[0] == pytest.approx(.5)
