"""Local loadability, transfer of converter controls and noisy WLS verification."""
import numpy as np
import pytest
from scipy.sparse import csr_matrix, diags, eye, kron

from lfcore.continuation import trace_ac_continuation
from mcpcore.service import _default_lf_parameters
from secore.se_math import NormalEquationSolver, refine_weighted_step
from test_round79_ac_continuation import case
from test_round81_hybrid_and_wls import check_solution, follow, pair


@pytest.mark.parametrize("step", [.04, .08, .24, .46, .5])
@pytest.mark.parametrize("offset", [-1e-9, 0., 1e-10, 1e-9])
def test_small_residual_does_not_prove_feasibility_beyond_fold(tmp_path, step, offset):
    # V^4 - V^2 + P^2/4 = 0. The discriminant becomes negative for P > 1.
    p = 1. + offset
    r = trace_ac_continuation(case(tmp_path, .5), case(tmp_path, p),
                              parameters=_default_lf_parameters(), max_step=step)
    if offset > 0:
        assert r.status == "fold" and r.solution is None
        assert r.peak.fraction == pytest.approx(.5 / (p-.5), rel=0., abs=3e-12)
    else:
        assert r.status == "target" and r.solution.converged
        high = np.sqrt((1.+np.sqrt(1.-p*p))/2.)
        assert r.solution.x[1] == pytest.approx(high, rel=0., abs=1e-6)


def test_reverse_initial_limits_keep_more_restrictive_dc_terminal(tmp_path):
    start, end = pair(tmp_path, {"p_ac_max": .06, "p_dc_min": -.04})
    r = follow(end, start, enforce_converter_limits=True)
    _, pa, qa = check_solution(r)
    assert (pa, qa) == pytest.approx((.005, .001))
    assert r.events[-1].action == "release"
    assert r.events[-1].quantity == "p_dc"


def test_changing_losses_transfer_control_in_both_directions(tmp_path):
    start, end = pair(tmp_path, {"p_ac_max": .04, "p_dc_min": -.03998})
    up = follow(start, end, enforce_converter_limits=True)
    down = follow(end, start, enforce_converter_limits=True)
    pd, pa, _ = check_solution(up)
    assert pa == pytest.approx(.04) and pd >= -.03998
    assert check_solution(down)[1] == pytest.approx(.005)
    assert up.events[0].quantity == "p_dc"
    hit, = [e for e in up.events if e.action == "transfer"]
    release, = [e for e in down.events if e.action == "transfer"]
    assert hit.quantity == "p_ac" and release.quantity == "p_dc"
    assert hit.fraction + release.fraction == pytest.approx(1., abs=5e-6)


@pytest.mark.parametrize("reverse", [False, True])
def test_constraints_that_require_negative_losses_cannot_transfer(tmp_path, reverse):
    a, b = pair(tmp_path, {"p_ac_max": .04, "p_dc_max": -.05})
    if reverse:
        a, b = b, a
    r = follow(a, b, enforce_converter_limits=True)
    assert r.status == "incompatible_limits" and r.solution is None


def noisy_design(n, eps, noise):
    block = csr_matrix([[1., 2., 0.], [0., 3., 1.], [1., 5., 1.+eps], [1., 5., 1.-eps]])
    h = (kron(eye(n), block, format="csr")
         @ (eye(3*n) + diags([.125], [-1], shape=(3*n, 3*n)))).tocsr()
    expected = np.tile([.5, -.2, .33], n)
    w = np.tile([2., 4., 1., 8.], n)
    # Rows 3 and 4 sum to twice the first two rows. The added noise is
    # W-orthogonal to the whole column space, including across blocks.
    y = h @ expected + noise * np.tile([-2., -2., 1., 1.], n)/w
    return h, w, y, expected


@pytest.mark.parametrize("n", [1, 1024])
@pytest.mark.parametrize("eps,tolerance", [(1.e-6, 1.e-5), (1.e-8, .035)])
def test_noisy_weak_directions_with_known_weighted_minimum(n, eps, tolerance):
    h, w, y, expected = noisy_design(n, eps, 1e-4)
    step, _ = NormalEquationSolver().solve(h.T @ h.multiply(w[:, None]), h.T @ (w*y),
                                           return_factor_diag=False)
    fixed = refine_weighted_step(h, w, y, step)
    assert max(abs(fixed-expected)) < tolerance
    assert np.linalg.norm(np.sqrt(w)*(h@fixed-y)) <= np.linalg.norm(np.sqrt(w)*(h@step-y))


def test_noisy_full_rank_optimum_rejected_trial_and_zero_weight():
    h, w, y, expected = noisy_design(1, 1e-8, 1e-4)
    assert refine_weighted_step(h, w, y, expected) is expected
    start = np.array([.2, -.1, .4])
    assert refine_weighted_step(h, w, y, start, reject=lambda v: True) is start
    assert refine_weighted_step(h, 0.*w, y, start) is start


def test_reactive_control_can_restore_joint_active_power_feasibility(tmp_path):
    # Both P bounds leave 1.9e-5 p.u. for losses. This is sufficient at
    # Q=0.005 but insufficient at the unclamped Q=0.04.
    a, b = pair(tmp_path, {"p_ac_max": .04, "p_dc_max": -.039981, "q_ac_max": .005})
    limited = follow(b, b, enforce_converter_limits=True)
    pd, pa, qa = check_solution(limited)
    assert pa == pytest.approx(.04)
    assert pd <= -.039981 and qa == pytest.approx(.005)
    assert {e.quantity for e in limited.events} == {"p_ac", "q_ac"}
    reverse = follow(b, a, enforce_converter_limits=True)
    check_solution(reverse)
    assert reverse.events[-1].action == "release"


def test_gain_check_keeps_unresolved_noise_floor_and_respects_guard():
    h, w, y, _ = noisy_design(1, 1.e-10, 1.e-4)
    step, _ = NormalEquationSolver().solve(h.T @ h.multiply(w[:, None]), h.T @ (w*y),
                                           return_factor_diag=False)
    assert refine_weighted_step(h, w, y, step) is step
    h, w, y, _ = noisy_design(1, 1.e-8, 1.e-4)
    step, _ = NormalEquationSolver().solve(h.T @ h.multiply(w[:, None]), h.T @ (w*y),
                                           return_factor_diag=False)
    assert refine_weighted_step(h, w, y, step, reject=lambda _: True) is step
