"""Coupled continuation, DCAC limit changes and ill-conditioned WLS solves."""
import copy

import numpy as np
import pytest
from scipy.sparse import csr_matrix, eye, kron, vstack

from lfcore.hybrid_lf import DCAC_COLS as C, HybridPowerFlowCalc, _read_lf_network_from_file
from mcpcore.service import _default_lf_parameters
from model.hybrid_array_model import DCAC_AC_CONTROL_CODE as AC, DCAC_DC_CONTROL_CODE as DC
from secore.se_math import NormalEquationSolver
from test_se_consistency import _generate_hybrid_case

PARAMS = _default_lf_parameters().with_overrides(tol=1e-9)


def pair(tmp_path, limits=None):
    model, _ = _generate_hybrid_case(4, 4, tmp_path)
    first = _read_lf_network_from_file(model).ppc
    first["_device_limits"] = {"dcac": {k: np.array([v]) for k, v in (limits or {}).items()}}
    end = copy.deepcopy(first)
    end["dcac"][0, C["p_ac_set"]] = .08
    end["dcac"][0, C["q_ac_set"]] = .04
    return first, end


def follow(first, end, **kwargs):
    from lfcore.hybrid_continuation import trace_hybrid_continuation
    return trace_hybrid_continuation(first, end, parameters=PARAMS, **kwargs)


def check_solution(r):
    assert r.status == "target"
    c = r.solution
    assert c.converged and max(abs(c.get_f(c.x.copy()))) < PARAMS.tol
    pd, pa, qa, idc, iac = c.result["dcac"][0]
    assert pd+pa == pytest.approx(c.dcac_r1[0]*idc**2+c.dcac_r2[0]*iac**2, abs=2e-9)
    return pd, pa, qa


@pytest.mark.parametrize("reverse", [False, True])
def test_two_independent_limits_and_release(tmp_path, reverse):
    first, end = pair(tmp_path, {"p_ac_max": .035, "q_ac_max": .0283})
    originals = [p["dcac"].copy() for p in (first, end)]
    if reverse:
        first, end = end, first
    r = follow(first, end, enforce_converter_limits=True)
    _, pa, qa = check_solution(r)
    assert (pa, qa) == pytest.approx((.005, .001) if reverse else (.035, .0283), abs=1e-8)
    hits = [e for e in r.events if e.action == ("release" if reverse else "limit")]
    assert [e.fraction for e in hits] == pytest.approx([.3, .6] if reverse else [.4, .7], abs=1.e-6)
    assert {e.quantity for e in hits} == {"p_ac", "q_ac"}
    if reverse:
        first, end = end, first
    for p, arr in zip((first, end), originals):
        np.testing.assert_array_equal(p["dcac"], arr)


def test_switch_from_ac_setpoint_to_opposite_terminal_limit(tmp_path):
    first, end = pair(tmp_path, {"p_dc_min": -.045, "q_ac_max": .02})
    r = follow(first, end, enforce_converter_limits=True)
    pd, pa, qa = check_solution(r)
    assert pd == pytest.approx(-.045, abs=1e-8) and .045 < pa < .046
    assert qa == pytest.approx(.02, abs=1e-8)
    assert r.solution.dcac_ctrl_dc_p_mask[0]
    assert [e.quantity for e in r.events] == ["q_ac", "p_dc"]


@pytest.mark.parametrize("quantity", ["i_ac_max", "i_dc_max"])
def test_current_limit_never_publishes_excess_power(tmp_path, quantity):
    first, end = pair(tmp_path, {quantity: .04})
    r = follow(first, end, enforce_converter_limits=True)
    assert r.status == "terminal_limit" and r.solution is None
    assert r.events[-1].quantity == quantity[:-4]
    assert 0. < r.events[-1].fraction < 1.


def test_converter_limits_opt_in_and_budget(tmp_path):
    first, end = pair(tmp_path, {"p_ac_max": .035, "q_ac_max": .0283})
    plain = follow(first, end)
    _, pa, qa = check_solution(plain)
    assert (pa, qa) == pytest.approx((.08, .04))
    assert plain.events == ()
    short = follow(first, end, enforce_converter_limits=True, max_events=1)
    assert short.status == "event_limit" and short.solution is None
    assert follow(first, end, max_steps=1).status == "step_limit"


def test_load_ramp_and_topology_guard(tmp_path):
    first, end = pair(tmp_path)
    end["ac"]["load"][:, 3] *= 1.8
    end["dc"]["load"][:, 3] *= 2.1
    check_solution(follow(first, end))
    end["dc"]["branch"][0, 3] *= 2
    with pytest.raises(ValueError):
        follow(first, end)


def test_voltage_control_switch_with_other_reference(tmp_path):
    first, end = pair(tmp_path, {"p_dc_max": .04})
    for model in (first, end):
        model["dcac"][0, C["dc_control_type"]] = DC["V"]
    first["dcac"][0, C["v_dc_set"]] = 1.02
    end["dcac"][0, C["v_dc_set"]] = 1.018
    r = follow(first, end, enforce_converter_limits=True)
    pd, _, _ = check_solution(r)
    assert pd == pytest.approx(.04, abs=1.e-8)
    assert r.solution.dcac_ctrl_dc_p_mask[0]
    assert r.events[0].quantity == "p_dc"


@pytest.mark.parametrize("repeat", [1, 1024])
@pytest.mark.parametrize("eps", [1e-6, 1e-8, 1e-10])
def test_weak_but_independent_weighted_directions(repeat, eps):
    from secore.se_math import refine_weighted_step

    h = kron(eye(repeat), csr_matrix([[1.,1.], [1.,1.+eps], [1.,1.-eps]]), format="csr")
    answer = np.tile([.5, -.4], repeat)
    r = h @ answer
    step, _ = NormalEquationSolver().solve(h.T @ h, h.T @ r, return_factor_diag=False)
    fixed = refine_weighted_step(h, np.ones(r.size), r, step)
    np.testing.assert_allclose(fixed, answer, atol=3e-6, rtol=0)
    assert np.linalg.norm(h@fixed-r) <= 1e-13 * np.sqrt(repeat)


def test_weighted_refinement_respects_rejections_and_noisy_weights():
    from secore.se_math import refine_weighted_step

    h = csr_matrix([[1.,1.], [1.,1.+1e-8], [1.,1.-1e-8], [7.,-1.]])
    exact = np.array([.5, -.4])
    r = h @ exact
    w = np.array([1e8, 3e8, 2e8, 0.])
    r[3] = np.inf
    start = np.array([.05, .05])
    x = refine_weighted_step(h, w, r, start)
    np.testing.assert_allclose(x, exact, atol=1e-7)
    assert refine_weighted_step(h, w, r, start, reject=lambda v: True) is start
    # Noisy observations retain the weighted minimizer.
    noisy = np.array([1., 3., -7., 4.])
    weights = np.array([1e6, 10., 1., 100.])
    fit = np.linalg.lstsq(np.sqrt(weights[:, None])*h.toarray(), np.sqrt(weights)*noisy, rcond=None)[0]
    assert refine_weighted_step(h, weights, noisy, fit) is fit


def test_only_voltage_reference_must_not_disappear(tmp_path):
    first, end = pair(tmp_path, {"p_dc_min": -.006})
    for model in (first, end):
        model["dc"]["gen"][0, 6] = 0
        model["dcac"][0, C["dc_control_type"]] = DC["V"]
        model["dcac"][0, C["v_dc_set"]] = 1.02
    end["dc"]["load"][:, 2] *= 3
    r = follow(first, end, enforce_converter_limits=True)
    assert r.status == "reference_lost" and r.solution is None
    assert 0. < r.events[-1].fraction < 1.


def test_limits_must_be_consistent_and_fixed(tmp_path):
    first, end = pair(tmp_path, {"p_dc_min": .1, "p_dc_max": .05})
    with pytest.raises(ValueError):
        follow(first, end, enforce_converter_limits=True)
    first["_device_limits"]["dcac"]["p_dc_max"][0] = .5
    end["_device_limits"]["dcac"]["p_dc_max"][0] = .4
    with pytest.raises(ValueError):
        follow(first, end, enforce_converter_limits=True)


def test_simultaneous_limits_one_converter(tmp_path):
    first, end = pair(tmp_path, {"p_ac_max": .035, "q_ac_max": .0166})
    r = follow(first, end, enforce_converter_limits=True)
    _, pa, qa = check_solution(r)
    assert (pa, qa) == pytest.approx((.035, .0166))
    assert [e.fraction for e in r.events] == pytest.approx([.4, .4], abs=1e-6)


def test_reject_incomplete_hybrid_snapshot(tmp_path):
    first, end = pair(tmp_path)
    end["dc"] = None
    with pytest.raises(ValueError):
        follow(first, end)


@pytest.mark.parametrize("bus", [1, 3])
def test_generator_voltage_ramp_hits_converter_bound_at_independent_midpoint(tmp_path, bus):
    from lfcore.hybrid_lf import _build_lf_network_from_hybrid_ppc
    from model.ac_array_model import GEN_COLS

    first, end = pair(tmp_path)
    for p in (first, end):
        p["dcac"][0, C["ac_node"]] = bus
    v = GEN_COLS["v_set"]
    end["ac"]["gen"][0, v] += .08
    mid = copy.deepcopy(first)
    mid["ac"]["gen"][0, v] += .04
    for q in ("p_ac_set", "q_ac_set"):
        mid["dcac"][0, C[q]] = (first["dcac"][0, C[q]] + end["dcac"][0, C[q]]) / 2
    c = HybridPowerFlowCalc(_build_lf_network_from_hybrid_ppc(mid), parameters=PARAMS, result_mode="array")
    assert c.run() == 0
    boundary = c.result["ac"]["bus"][bus-1, 2]
    for p in (first, end):
        p["_device_limits"]["dcac"]["v_ac_max"] = np.array([boundary])
    r = follow(first, end, enforce_converter_limits=True)
    assert r.status == "terminal_limit" and r.solution is None
    assert r.events[0].fraction == pytest.approx(.5, abs=2e-6)
    plain = follow(first, end)
    check_solution(plain)
    assert plain.solution.result["ac"]["bus"][0, 2] == pytest.approx(end["ac"]["gen"][0, v])


@pytest.mark.parametrize("eps,tol", [(1e-6, 2e-8), (1e-8, 2e-7), (1e-10, 1e-5)])
def test_overlapping_higher_order_weak_directions(eps, tol):
    from scipy.sparse import diags
    from secore.se_math import refine_weighted_step

    n = 1024
    block = csr_matrix([[1., 2., 0.], [0., 3., 1.], [1., 5., 1.+eps], [1., 5., 1.-eps]])
    # Third and fourth rows almost equal the sum of the first two.
    # A nonsingular change of coordinates links all blocks into a chain.
    h = (kron(eye(n), block, format="csr")
         @ (eye(3*n) + diags([.125], [-1], shape=(3*n, 3*n)))).tocsr()
    expected = np.tile([.5, -.2, .33], n)
    r = h @ expected
    step, _ = NormalEquationSolver().solve(h.T @ h, h.T @ r, return_factor_diag=False)
    fixed = refine_weighted_step(h, np.ones(r.size), r, step)
    np.testing.assert_allclose(fixed, expected, atol=tol, rtol=0)
    assert np.max(abs(h @ fixed - r)) < 1e-13


def parallel_pair(tmp_path, n):
    first, end = pair(tmp_path)
    for p in (first, end):
        p["dcac"] = np.repeat(p["dcac"], n, axis=0)
        p["dcac"][:, C["idx"]] = np.arange(1, n+1)
        p["dcac_name"] = np.array([f"d{i}" for i in range(n)])
    return first, end


@pytest.mark.parametrize("reverse", [False, True])
def test_parallel_regulator_sharing_and_release(tmp_path, reverse):
    first, end = parallel_pair(tmp_path, 2)
    for p, v in ((first, 1.02), (end, 1.018)):
        p["dcac"][:, C["dc_control_type"]] = DC["V"]
        p["dcac"][:, C["v_dc_set"]] = v
        p["_device_limits"]["dcac"]["p_dc_max"] = np.array([.04, np.nan])
    if reverse:
        first, end = end, first
    r = follow(first, end, enforce_converter_limits=True)
    check_solution(r)
    p1, p2 = r.solution.result["dcac"][:, 0]
    if reverse:
        assert p1 == pytest.approx(p2)
        assert r.events[-1].action == "release"
    else:
        assert p1 == pytest.approx(.04) and p2 > p1
        assert r.events[-1].action == "limit"


def test_simultaneous_converters_share_event_budget(tmp_path):
    n = 64
    first, end = parallel_pair(tmp_path, n)
    for p in (first, end):
        p["dcac"][:, [C["p_ac_set"], C["q_ac_set"]]] /= n
        p["_device_limits"]["dcac"]["p_ac_max"] = np.full(n, .035/n)
    for a, b, budget in ((first, end, 1), (end, first, 2)):
        r = follow(a, b, enforce_converter_limits=True, max_events=budget)
        check_solution(r)
        assert len(r.events) == budget
        assert all(e.rows == tuple(range(n)) for e in r.events)
        assert sum(r.solution.result["dcac"][:, 1]) == pytest.approx(.035 if budget == 1 else .005)


def test_fold_locator_reuses_tangents_and_brackets_the_turn(tmp_path):
    from lfcore.continuation import trace_ac_continuation
    from test_round79_ac_continuation import case

    r = trace_ac_continuation(case(tmp_path, .5), case(tmp_path, 1.2), parameters=PARAMS, max_step=.24)
    assert r.status == "fold" and r.solution is None
    assert r.peak.fraction == pytest.approx(5/7, abs=2e-9)
    assert abs(r.peak.tangent_fraction) < 2e-5
    assert r.points[0].tangent_fraction > 0 > r.points[-1].tangent_fraction
    # Four forward predictors on this analytic branch. The previous fixed
    # bisections required another 18 corrected points near the same maximum.
    assert len(r.points) <= 17


def test_converter_limits_from_model_file(tmp_path):
    model, _ = _generate_hybrid_case(4, 4, tmp_path)
    raw = model.read_text(encoding="utf8")
    raw = raw.replace("v_dc_set run_stat", "v_dc_set run_stat p_ac_max q_ac_max")
    raw = raw.replace("0.0 1\n</DCACConverter>", "0.0 1 0.35 0.06\n</DCACConverter>")
    model.write_text(raw, encoding="utf8")
    a = _read_lf_network_from_file(model).ppc
    result = follow(a, a, enforce_converter_limits=True)
    _, pa, qa = check_solution(result)
    assert (pa, qa) == pytest.approx((.0035, .0006), abs=1.e-9)
    assert [e.fraction for e in result.events] == [0., 0.]


def test_simultaneous_voltage_exits_keep_check_on_last_reference(tmp_path):
    first, end = parallel_pair(tmp_path, 2)
    for p in (first, end):
        p["dc"]["gen"][0, 6] = 0
        p["dcac"][:, C["dc_control_type"]] = DC["V"]
        p["dcac"][:, C["v_dc_set"]] = 1.02
        p["_device_limits"]["dcac"]["p_dc_min"] = np.full(2, -.003)
    end["dc"]["load"][:, 2] *= 3
    result = follow(first, end, enforce_converter_limits=True)
    assert result.status == "reference_lost" and result.solution is None
    assert result.events[-1].rows == (0, 1)


@pytest.mark.parametrize("mode", ["p", "v"])
def test_ac_bound_releases_to_original_dc_command(tmp_path, mode):
    first, end = pair(tmp_path, {"p_ac_max": .04} if mode == "p" else {"p_ac_min": -.05})
    for p, pd, v in ((first, -.005, 1.02), (end, -.08, 1.018)):
        p["dcac"][0, C["ac_control_type"]] = AC["NONE" if mode == "p" else "PQ"]
        p["dcac"][0, C["dc_control_type"]] = DC[mode.upper()]
        p["dcac"][0, C["v_dc_set"]] = v
        p["dcac"][0, C["p_dc_set"]] = pd
    outbound = follow(first, end, enforce_converter_limits=True)
    inbound = follow(end, first, enforce_converter_limits=True)
    assert check_solution(outbound)[1] == pytest.approx(.04 if mode == "p" else -.05)
    check_solution(inbound)
    assert inbound.events[-1].action == "release"
    assert inbound.events[-1].fraction + outbound.events[-1].fraction == pytest.approx(1., abs=3e-6)
    calc = inbound.solution
    assert calc.dcac_ctrl_dc_p_mask[0] if mode == "p" else calc.dcac_ctrl_dc_v_mask[0]
