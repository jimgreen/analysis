"""AC continuation, conditioning and generator reactive-limit regressions."""
import numpy as np
import pytest

from lfcore.ac_lf import ACPowerFlowCalc, CTRL_PQ, CTRL_PV, CTRL_SLACK
from mcpcore.service import _default_lf_parameters
from model.ac_array_model import build_ac_ppc_from_e_file, GEN_COLS, BUS_COLS, LOAD_COLS

PARAMS = _default_lf_parameters().with_overrides(tol=1e-9)
MODEL = """<Model>
@ p_base u_unit p_unit i_unit
# 100 kV MW kA
</Model>
<ACNode>
@ idx name vbase voltage angle isl run_stat
# 1 n1 100 100 0 1 1
# 2 n2 100 100 0 1 1
</ACNode>
<ACBranch>
@ idx name i_node j_node r x b run_stat
# 1 b1 1 2 0 0.5 0 1
</ACBranch>
<ACGenerator>
@ idx name node control_type p_set q_set v_set alpha run_stat
# 1 g1 1 SLACK 0 0 100 1 1
</ACGenerator>
<ACLoad>
@ idx name node pbase pv0 pv1 pv2 qbase qv0 qv1 qv2 run_stat
# 1 l1 2 50 1 0 0 0 1 0 0 1
</ACLoad>
"""


def case(tmp_path, power=.5, pv=None):
    text = MODEL
    if pv is not None:
        text = text.replace("</ACGenerator>", f"# 2 g2 2 PV 0 0 {pv} 1 1\n</ACGenerator>")
    path = tmp_path / "two.e"
    path.write_text(text, encoding="utf8")
    ppc = build_ac_ppc_from_e_file(path)
    ppc["load"][0, LOAD_COLS["pbase"]] = power
    return ppc


def test_follow_fold_against_lossless_two_bus_solution(tmp_path):
    from lfcore.continuation import trace_ac_continuation

    # Q=0, X=0.5, Vslack=1 -> V^4 - V^2 + P^2/4 = 0, fold P=1.
    base, target = case(tmp_path, .5), case(tmp_path, 1.2)
    trace = trace_ac_continuation(base, target, parameters=PARAMS)
    assert trace.status == "fold" and trace.solution is None
    assert trace.peak.fraction == pytest.approx(.5 / .7, abs=2e-7)
    assert trace.peak.min_voltage == pytest.approx(1/np.sqrt(2), abs=1e-4)
    assert trace.peak.rcond_upper < 1e-4
    assert trace.points[0].tangent_fraction > 0 > trace.points[-1].tangent_fraction
    assert max(p.residual for p in trace.points) < PARAMS.tol
    assert target["load"][0, LOAD_COLS["pbase"]] == 1.2


@pytest.mark.parametrize("power", [.3, .5, .95, .99999])
def test_reach_original_target_and_publish_only_verified_solution(tmp_path, power):
    from lfcore.continuation import trace_ac_continuation

    base, target = case(tmp_path), case(tmp_path, power)
    trace = trace_ac_continuation(base, target, parameters=PARAMS)
    assert trace.status == "target" and trace.points[-1].fraction == 1
    calc = trace.solution
    assert calc.converged and calc.normF < PARAMS.tol
    assert np.max(np.abs(calc.get_f(calc.x))) < PARAMS.tol
    expected = np.sqrt((1 + np.sqrt(1-power**2)) / 2)
    assert calc.result["bus"][1, BUS_COLS["voltage"]] == pytest.approx(expected, abs=2e-7)


def test_continuation_budget_is_not_a_fold(tmp_path):
    from lfcore.continuation import trace_ac_continuation

    trace = trace_ac_continuation(case(tmp_path), case(tmp_path, 1.2), parameters=PARAMS, max_steps=1)
    assert trace.status == "step_limit" and trace.solution is None


@pytest.mark.parametrize("table, col", [("branch", 4), ("load", LOAD_COLS["pv1"]), ("gen", GEN_COLS["v_set"])])
def test_continuation_rejects_nonadditive_changes(tmp_path, table, col):
    from lfcore.continuation import trace_ac_continuation

    target = case(tmp_path, .65)
    target[table][0, col] += .01
    with pytest.raises(ValueError):
        trace_ac_continuation(case(tmp_path), target, parameters=PARAMS)


@pytest.mark.parametrize("vset, qbound", [(105, .1), (85, -.1)])
def test_optional_pv_limit_rebuilds_balance_and_preserves_input(tmp_path, vset, qbound):
    from lfcore.reactive_limits import solve_ac_with_q_limits

    ppc = case(tmp_path, pv=vset)
    ppc["_gen_q_min"] = np.array([np.nan, -.1])
    ppc["_gen_q_max"] = np.array([np.nan, .1])
    gen = ppc["gen"].copy()
    raw = ACPowerFlowCalc(ppc, parameters=PARAMS, result_mode="array")
    assert raw.run() == 0 and abs(raw.result["gen"][1, GEN_COLS["q"]]) > .1
    limited = solve_ac_with_q_limits(ppc, parameters=PARAMS)
    assert limited.status == "solved" and limited.limited_rows == (1,)
    sol = limited.solution
    assert sol.result["gen"][1, GEN_COLS["control_type"]] == CTRL_PQ
    assert sol.result["gen"][1, GEN_COLS["q"]] == pytest.approx(qbound)
    assert sol.n_V == 1 and max(abs(sol.get_f(sol.x))) < PARAMS.tol
    assert (sol.result["bus"][1, BUS_COLS["voltage"]] - vset/100) * qbound < 0
    np.testing.assert_array_equal(ppc["gen"], gen)


def test_shared_regulators_use_available_capacity_before_switching(tmp_path):
    from lfcore.reactive_limits import solve_ac_with_q_limits

    ppc = case(tmp_path, pv=105)
    ppc["gen"] = np.vstack([ppc["gen"], ppc["gen"][1]])
    ppc["gen"][2, GEN_COLS["idx"]] = 3
    ppc["_gen_q_max"] = np.array([np.nan, .02, .2])
    ppc["_gen_q_min"] = np.array([np.nan, -.1, -.1])
    ppc["gen"][1, GEN_COLS["q_set"]] = .17
    result = solve_ac_with_q_limits(ppc, parameters=PARAMS)
    assert result.status == "solved" and result.limited_rows == ()
    out = result.solution.result["gen"]
    assert out[1, GEN_COLS["q"]] <= .02 + PARAMS.tol
    assert np.all(out[1:, GEN_COLS["control_type"]] == CTRL_PV)
    ppc["_gen_q_max"][2] = .08
    result = solve_ac_with_q_limits(ppc, parameters=PARAMS)
    assert result.limited_rows == (1, 2)
    np.testing.assert_allclose(result.solution.result["gen"][1:, GEN_COLS["q"]], [.02, .08])


def test_do_not_remove_the_reference_or_assume_limits(tmp_path):
    from lfcore.reactive_limits import solve_ac_with_q_limits

    ppc = case(tmp_path)
    result = solve_ac_with_q_limits(ppc, parameters=PARAMS)
    assert result.status == "solved" and result.limited_rows == ()
    ppc["_gen_q_max"] = np.array([.01])
    result = solve_ac_with_q_limits(ppc, parameters=PARAMS)
    assert result.status == "fixed_limit_violation" and result.solution is None
    assert ppc["gen"][0, GEN_COLS["control_type"]] == CTRL_SLACK


def test_inconsistent_q_bounds_are_not_silently_swapped(tmp_path):
    from lfcore.reactive_limits import solve_ac_with_q_limits

    ppc = case(tmp_path, pv=105)
    ppc["_gen_q_max"] = np.array([np.nan, .1])
    ppc["_gen_q_min"] = np.array([np.nan, .2])
    with pytest.raises(ValueError):
        solve_ac_with_q_limits(ppc, parameters=PARAMS)


@pytest.mark.parametrize("sign", [1., -1.])
def test_out_of_range_start_does_not_hide_available_group_capacity(sign):
    from lfcore.common import allocate_limited_residual

    seed = np.array([.17, 0.]) * sign
    lower = [-.02, -.2]
    upper = [.02, .2]
    for total in (.17, .165, .21, -.15):
        assigned = allocate_limited_residual(seed, total * sign, lower=lower, upper=upper)
        assert assigned.sum() == pytest.approx(total * sign)
        assert np.all(assigned <= upper) and np.all(assigned >= lower)
    np.testing.assert_array_equal(seed, np.array([.17, 0.]) * sign)


def test_singular_jacobian_can_still_have_a_regular_bordered_equation():
    from lfcore.continuation import _bordered_step
    from scipy.sparse import csc_matrix

    result = _bordered_step(csc_matrix([[0.]]), np.ones(1), np.array([1., 0.]), np.array([.2]), .3)
    np.testing.assert_allclose(result, [.3, .2])


def test_when_limits_require_more_passes_no_premature_success(tmp_path):
    from lfcore.reactive_limits import solve_ac_with_q_limits

    ppc = case(tmp_path, pv=105)
    ppc["_gen_q_max"] = np.array([np.nan, .1])
    result = solve_ac_with_q_limits(ppc, parameters=PARAMS, max_passes=1)
    assert result.status == "pass_limit" and result.solution is None


def test_endpoint_exactly_on_fold_and_just_beyond(tmp_path):
    from lfcore.continuation import trace_ac_continuation

    base = case(tmp_path)
    at_fold = trace_ac_continuation(base, case(tmp_path, 1.), parameters=PARAMS)
    assert at_fold.status == "target"
    assert max(abs(at_fold.solution.get_f(at_fold.solution.x))) < PARAMS.tol
    assert at_fold.points[-1].min_voltage == pytest.approx(2**-.5, abs=3e-5)
    beyond = trace_ac_continuation(base, case(tmp_path, 1.0000001), parameters=PARAMS)
    assert beyond.status == "fold" and beyond.solution is None


def test_zero_change_does_not_exhaust_continuation_budget(tmp_path):
    from lfcore.continuation import trace_ac_continuation

    base = case(tmp_path)
    same = trace_ac_continuation(base, base, parameters=PARAMS, max_steps=1)
    assert same.status == "target" and same.solution.converged


def test_offline_generator_ignored_in_limit_switch(tmp_path):
    from lfcore.reactive_limits import solve_ac_with_q_limits

    ppc = case(tmp_path, pv=105)
    ppc["gen"][1, GEN_COLS["run_stat"]] = 0
    ppc["_gen_q_min"] = np.array([np.nan, .2])
    ppc["_gen_q_max"] = np.array([np.nan, .1])
    result = solve_ac_with_q_limits(ppc, parameters=PARAMS)
    assert result.status == "solved" and result.limited_rows == ()
