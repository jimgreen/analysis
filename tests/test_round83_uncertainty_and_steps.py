"""Noise sensitivity, state intervals, and narrow-band rank certification."""
from statistics import NormalDist

import numpy as np
import pytest
from scipy.sparse import csr_matrix, diags, eye
from scipy.stats import t

from secore.se_math import observability_rank_details
from test_round82_boundary_transfer_noise import noisy_design


def diagnose(h, w, x, **kwargs):
    from secore.se_uncertainty import linearized_uncertainty
    return linearized_uncertainty(h, w, x, **kwargs)


@pytest.mark.parametrize("eps", [1.e-8, 1.e-10])
def test_linked_weak_blocks_have_no_missing_directions(eps):
    h, w, y, truth = noisy_design(256, eps, 1e-4)
    # Each block has a nonzero third pivot. The state mixing is invertible.
    assert observability_rank_details(h, h.shape[1])[:2] == (768, 0)
    report = diagnose(h, w, truth, noise_scale=1e-4)
    assert report.rank == 768 and report.status == "weak"
    assert np.linalg.norm(report.direction) == pytest.approx(1.)
    assert np.linalg.norm(np.sqrt(w)*(h @ report.direction)) == pytest.approx(report.response)
    assert report.response < 3.*eps
    assert np.min(report.std_error) > 100.
    assert np.isfinite(report.std_error).all()


def test_actual_rank_loss_remains_unobservable():
    h, w, _, x = noisy_design(256, 0., 1.e-4)
    assert observability_rank_details(h, 768)[:2] == (512, 256)
    r = diagnose(h, w, x, noise_scale=1.)
    assert r.status == "unresolved" and not np.isfinite(r.std_error).any()


def test_known_noise_intervals_include_units_and_ignore_zero_weights():
    h = csr_matrix([[1., 0.], [1., 0.], [0., 2.], [1., 2.]])
    x = np.array([.7, -.1])
    r = diagnose(h, [1., 3., 4., 0.], x, noise_scale=.2)
    assert r.rank == 2 and r.dof == 1 and r.status == "ok"
    np.testing.assert_allclose(r.std_error, [.1, .05])
    np.testing.assert_allclose(r.upper-x, NormalDist().inv_cdf(.975)*r.std_error)
    np.testing.assert_allclose(r.lower, 2*x-r.upper)


def test_fitted_noise_uses_positive_rows_and_student_interval():
    h = csr_matrix(np.ones((4, 1)))
    r = diagnose(h, [1., 1., 1., 0.], [2.], residual=[-1., 0., 1., np.nan], confidence=.9)
    assert r.noise_scale == pytest.approx(1.) and r.dof == 2
    assert r.upper[0] == pytest.approx(2.+t.ppf(.95, 2)/np.sqrt(3.))
    for h, residual in ((eye(1), [0.]), (csr_matrix([[1.], [1.]]), [0., 0.])):
        q = diagnose(h, np.ones(len(residual)), [2.], residual=residual)
        assert q.status == "scale_unknown" and np.isnan(q.std_error).all()


def test_dependent_states_do_not_get_finite_intervals_from_pseudoinverse():
    h = csr_matrix([[1., 1., 0.], [0., 0., 2.]])
    r = diagnose(h, [1., 1.], [2., 3., 4.], noise_scale=.1)
    assert r.rank == 2 and r.status == "unobservable"
    assert np.isposinf(r.upper[:2]).all() and np.isneginf(r.lower[:2]).all()
    assert r.std_error[2] == pytest.approx(.05)
    assert np.linalg.norm(h @ r.direction) < 1.e-12


def test_selected_intervals_for_banded_and_general_sparse_design():
    from scipy.sparse import vstack
    n = 357
    x = np.arange(n)*.01
    line = diags([np.ones(n), -.9*np.ones(n-1)], [0, 1])
    for h in (line, vstack([line, np.ones((1, n))], format="csr")):
        ids = [212, 0, 356, 53]
        r = diagnose(h, np.ones(h.shape[0]), x, states=ids, noise_scale=.1)
        expected = .1*np.sqrt(np.diag(np.linalg.inv((h.T @ h).toarray()))[ids])
        assert r.status == "ok" and list(r.indices) == ids
        np.testing.assert_allclose(r.std_error, expected, rtol=1e-9)
        np.testing.assert_allclose(.5*(r.lower+r.upper), x[ids], atol=1e-14)


@pytest.mark.parametrize("options", [{"confidence": 1.}, {"confidence": -1.}, {"noise_scale": 0.},
                                     {"states": [1]}, {"states": [.4]}, {"noise_scale": np.nan}])
def test_invalid_interval_settings_fail_explicitly(options):
    with pytest.raises(ValueError):
        diagnose(eye(1), [1.], [0.], **options)


@pytest.mark.parametrize("domain", ["ac", "dc", "hybrid"])
def test_result_adapter_uses_final_jacobian_and_weights(tmp_path, domain):
    from secore.se_uncertainty import estimate_uncertainty
    from secore.hybrid_se import HybridStateEstimator
    import test_se_consistency as cases

    files = {"ac": cases._generate_ac_case, "dc": cases._generate_dc_case,
             "hybrid": lambda n, p: cases._generate_hybrid_case(n, n, p)}[domain](4, tmp_path)
    estimator = HybridStateEstimator(*files, parameters=cases.SE_PARAMS)
    result = estimator.estimate()
    r = estimate_uncertainty(result, noise_scale=.02)
    jac = result.H.toarray()
    weights = result.measurement_table.weight
    expected = .02*np.sqrt(np.diag(np.linalg.inv(jac.T @ (weights[:, None]*jac))))
    np.testing.assert_allclose(r.std_error, expected, rtol=2e-7)
    result.converged = False
    with pytest.raises(ValueError):
        estimate_uncertainty(result, noise_scale=.02)


def test_automatic_step_grows_on_a_gentle_branch_and_respects_explicit_cap(tmp_path):
    from lfcore.continuation import trace_ac_continuation
    from test_round79_ac_continuation import case, PARAMS

    a, b = case(tmp_path, .1), case(tmp_path, .15)
    limited = trace_ac_continuation(a, b, parameters=PARAMS, max_step=.08, max_steps=5)
    assert limited.status == "step_limit"
    auto = trace_ac_continuation(a, b, parameters=PARAMS, max_steps=5)
    assert auto.status == "target"
    exact = np.sqrt((1.+np.sqrt(1.-.15**2))/2.)
    assert auto.solution.x[1] == pytest.approx(exact, abs=1.e-9)
    assert max(np.diff([p.fraction for p in limited.points])) <= .08 + 1e-8


@pytest.mark.parametrize("p", [.999999999, 1., 1.000000001, 1.2])
def test_automatic_step_brackets_or_reaches_first_turn(tmp_path, p):
    from lfcore.continuation import trace_ac_continuation
    from test_round79_ac_continuation import case, PARAMS

    a, b = case(tmp_path, .5), case(tmp_path, p)
    r = trace_ac_continuation(a, b, parameters=PARAMS)
    if p > 1.:
        assert r.status == "fold" and r.solution is None
        assert r.peak.fraction == pytest.approx(.5/(p-.5), rel=0., abs=3e-12)
    else:
        assert r.status == "target"
        assert r.solution.x[1] == pytest.approx(np.sqrt((1.+np.sqrt(1.-p*p))/2.), abs=1e-6)


def test_small_positive_weight_has_wide_but_finite_interval():
    r = diagnose(eye(2), [1., 1e-34], [0., 0.], noise_scale=.1)
    assert r.rank == 2 and r.status == "weak"
    np.testing.assert_allclose(r.std_error, [.1, 1.e16])
    np.testing.assert_array_equal(r.within_precision([.2, 1.]), [True, False])
    with pytest.raises(ValueError):
        r.within_precision(-1.)


def test_precision_check_never_accepts_unknown_scale():
    r = diagnose(eye(2), [1., 1.], [0., 0.], residual=[0., 0.])
    assert not r.within_precision(1e9).any()


def test_zero_weight_or_invalid_rows_cannot_supply_confidence():
    from types import SimpleNamespace
    from model.meas_model import MEAS_STATUS_NORMAL, MEAS_STATUS_PSEUDO, MEAS_STATUS_REMOVED
    from secore.se_uncertainty import estimate_uncertainty

    table = SimpleNamespace(valid=np.array([True, True, False, True]),
                            weight=np.array([1., 3., 1.e8, 1.e10]),
                            status_code=np.array([MEAS_STATUS_NORMAL, MEAS_STATUS_PSEUDO,
                                                  MEAS_STATUS_NORMAL, MEAS_STATUS_REMOVED]))
    result = SimpleNamespace(converged=True, measurement_table=table, H=csr_matrix(np.ones((4, 1))),
                             x=np.array([1.]), residual=np.zeros(4))
    r = estimate_uncertainty(result, noise_scale=1.)
    assert r.pseudo_count == 1 and r.std_error[0] == pytest.approx(.5)


def test_precision_does_not_subtract_rounded_endpoints():
    r = diagnose(eye(1), [1.], [1e16], noise_scale=.1)
    assert not r.within_precision(.01)[0]
    assert r.half_width[0] == pytest.approx(.19599639845)


def test_no_active_measurements_cannot_constrain_any_state():
    r = diagnose(eye(2), [0., 0.], [1., 2.], noise_scale=1.)
    assert r.rank == 0 and r.status == "unobservable"
    assert not r.within_precision(1e100).any()
