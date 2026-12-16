"""回归覆盖参考电压重选、潮流输入刷新和失败后的生命周期。"""
import numpy as np
import pytest

from lfcore.ac_lf import ACPowerFlowCalc
from lfcore.dc_lf import DCPowerFlowCalc
from lfcore.hybrid_lf import HybridPowerFlowCalc, _read_lf_network_from_file
from mcpcore.service import _default_lf_parameters, _default_se_parameters
from model.ac_array_model import BRANCH_COLS, BUS_COLS, GEN_COLS, LOAD_COLS, build_ac_ppc_from_e_file
from model.dc_array_model import (
    BRANCH_COLS as DC_BRANCH, GEN_COLS as DC_GEN, LOAD_COLS as DC_LOAD, build_dc_ppc_from_e_file,
)
from secore.ac_se import ACStateEstimator
from secore.dc_se import DCStateEstimator
from secore.hybrid_se import HybridStateEstimator

from test_round71_reference_and_topology import AC, DC, HEADER, solve_ac, write_model
import test_se_consistency as cases


def power_flow(tmp_path, kind, text, *, hybrid=False):
    path = write_model(tmp_path, text)
    if hybrid:
        cls, read = HybridPowerFlowCalc, _read_lf_network_from_file
    elif kind == "ac":
        cls, read = ACPowerFlowCalc, build_ac_ppc_from_e_file
    else:
        cls, read = DCPowerFlowCalc, build_dc_ppc_from_e_file
    calc = cls(read(path), parameters=_default_lf_parameters(), verbose=False, result_mode="array")
    calc.prepare()
    return calc


@pytest.mark.parametrize("kind", ["ac", "dc"])
@pytest.mark.parametrize("hybrid", [False, True])
@pytest.mark.parametrize("where", ["ordinary", "fixed", "offline"])
def test_nonfinite_load_must_not_yield_successful_nan_output(tmp_path, kind, hybrid, where):
    node = 2 if where == "ordinary" else 1
    if kind == "ac":
        model = AC.replace("load_1 2 25.0", f"load_1 {node} nan")
        gen, load = GEN_COLS, LOAD_COLS
    else:
        model = DC.replace("l1 2 5", f"l1 {node} nan")
        gen, load = DC_GEN, DC_LOAD
    if where == "offline":
        model = "\n".join(
            line[:-1] + "0" if ("load_1" in line or " l1 " in line) else line
            for line in model.splitlines()
        ) + "\n"
    try:
        calc = power_flow(tmp_path, kind, model, hybrid=hybrid)
        status = calc.run()
    except (ValueError, RuntimeError):
        if where == "offline":
            raise
        return
    if where == "offline":
        assert status == 0 and calc.converged
    elif status or not calc.converged:
        assert status != 0 and not calc.converged
        return
    result = calc.result[kind] if hybrid else calc.result
    powers = [result["gen"][0, gen["p"]], result["load"][0, load["p"]]]
    assert np.isfinite(powers).all(), (powers, calc.normF)


def reference_estimator(tmp_path, kind, extra_weight, via_hybrid, bad_kv=None, other_voltages=True):
    ac = kind == "ac"
    path = write_model(tmp_path, AC if ac else DC)
    if ac:
        solved = solve_ac(build_ac_ppc_from_e_file(path))
        rows = [
            f"# {i} m{i} ACNode bus_{i} V {10000 if i == 1 else 100} 1 {110 * vm:.10f}"
            for i, vm in enumerate(solved["bus"][:, BUS_COLS["voltage"]], 1)
        ]
        for i, branch in enumerate(solved["branch"], 1):
            for mt, col in (("P_FROM", "i_p"), ("P_TO", "j_p"), ("Q_FROM", "i_q"), ("Q_TO", "j_q")):
                j = len(rows) + 1
                rows.append(f"# {j} m{j} ACBranch br_{i} {mt} 25 1 {100 * branch[BRANCH_COLS[col]]:.12g}")
        extra = f"# 101 m101 ACNode bus_1 V {extra_weight} 1 {bad_kv or 123}"
    else:
        # 两节点直流网络高压根 V2 * (1 - V2) = 0.05 * 0.5。
        v2 = (1.0 + np.sqrt(0.9)) / 2.0
        rows = ["# 1 m1 DCNode n1 V 10000 1 10", f"# 2 m2 DCNode n2 V 100 1 {10*v2:.12f}",
                f"# 3 m3 DCBranch br1 P_FROM 25 1 {5/v2:.12f}", "# 4 m4 DCBranch br1 P_TO 25 1 -5"]
        extra = f"# 101 m101 DCNode n1 V {extra_weight} 1 {bad_kv or 11}"
    if not other_voltages:
        rows = [row for row in rows if " V 100 " not in row]
    if extra_weight:
        rows.append(extra)
    z = path.with_suffix(".meas")
    z.write_text(HEADER + "\n".join(rows) + "\n</Measurement>\n", encoding="utf8")
    cls = HybridStateEstimator if via_hybrid else (ACStateEstimator if ac else DCStateEstimator)
    return cls(path, z, parameters=_default_se_parameters())


def reference_case(tmp_path, kind, extra_weight, via_hybrid):
    ac = kind == "ac"
    estimator = reference_estimator(tmp_path, kind, extra_weight, via_hybrid)
    estimator.run(remove_bad_data=True)
    assert estimator.converged
    result = estimator.estimate_result
    removed = {b.measurement.idx for b in estimator.removed_bad_data}
    row = np.flatnonzero(result.measurement_table.idx == 1)
    assert row.size == 1, removed
    if extra_weight:
        assert 101 not in result.measurement_table.idx
    return removed, float(result.z_est[row[0]]) * (110.0 if ac else 10.0)


@pytest.mark.parametrize("kind,kv", [("ac", 112.0), ("dc", 10.0)])
@pytest.mark.parametrize("via_hybrid", [False, True])
@pytest.mark.parametrize("weight", [0, 2000])
def test_removed_voltage_must_not_still_anchor_solution(tmp_path, kind, kv, via_hybrid, weight):
    removed, estimate = reference_case(tmp_path, kind, weight, via_hybrid)
    assert removed == ({101} if weight else set())
    assert estimate == pytest.approx(kv, abs=1e-5)


@pytest.mark.parametrize("kind", ["ac", "dc"])
@pytest.mark.parametrize("action", ["prepare", "mode_change", "same_mode"])
def test_load_change_should_not_depend_on_result_mode(tmp_path, kind, action):
    ac = kind == "ac"
    calc = power_flow(tmp_path, kind, AC if ac else DC)
    assert calc.run() == 0
    cols = LOAD_COLS if ac else DC_LOAD
    calc.ppc["load"][0, cols["pbase"]] *= 2.0
    if action == "prepare":
        calc.prepare()
    rc = calc.run(result_mode="full" if action == "mode_change" else "array")
    assert rc == 0 and calc.converged
    r = calc.result
    assert r["load"][0, cols["p"]] == pytest.approx(0.50 if ac else 1.0)
    gen, branch = (GEN_COLS, BRANCH_COLS) if ac else (DC_GEN, DC_BRANCH)
    balance = (r["gen"][:, gen["p"]].sum() - r["load"][:, cols["p"]].sum()
               - r["branch"][:, [branch["i_p"], branch["j_p"]]].sum())
    assert abs(balance) < 1e-6


@pytest.mark.parametrize("kind", ["ac", "dc"])
@pytest.mark.parametrize("action", ["flag", "retry"])
def test_failed_prepare_invalidates_old_solution(tmp_path, kind, action):
    ac = kind == "ac"
    calc = power_flow(tmp_path, kind, AC if ac else DC)
    assert calc.run() == 0
    calc.ppc["gen"][0, (GEN_COLS if ac else DC_GEN)["run_stat"]] = 0
    try:
        calc.prepare()
    except (RuntimeError, ValueError):
        pass
    if action == "flag":
        assert not calc.converged, calc.normF
        return
    try:
        rc = calc.run()
    except (RuntimeError, ValueError) as exc:
        # 合理的无电源报错可以接受，半初始化对象的矩阵维数错误不能接受。
        assert "dimension mismatch" not in str(exc)
        return
    if rc == 0:
        assert calc.result["gen"][0, (GEN_COLS if ac else DC_GEN)["p"]] == 0


EXTRA = {
    "load": "",
    "shunt": """<ACShuntCompensator>
@ idx name node control_type g_set b_set q_set v_set run_stat
# 1 sh 2 Q 0.05 0 0 110 1
</ACShuntCompensator>
""",
    "acac": """<ACACConverter>
@ idx name i_node j_node r1 r2 i_control_type j_control_type p_set i_q_set j_q_set i_v_set j_v_set run_stat
# 1 acac1 2 4 0.004 0.004 PQ PQ 1 0.2 -0.2 110 110 1
</ACACConverter>
""",
}


@pytest.mark.parametrize("table", ["load", "shunt", "acac"])
@pytest.mark.parametrize("how", ["offline", "empty"])
def test_reprepared_optional_tables_match_fresh_case(tmp_path, table, how):
    calc = power_flow(tmp_path, "ac", AC + EXTRA[table])
    assert calc.run() == 0
    clean = AC.split("<ACLoad>")[0] if table == "load" else AC
    control = power_flow(tmp_path, "ac", clean)
    assert control.run() == 0
    if how == "offline":
        calc.ppc[table][:, calc.ppc[table + "_cols"]["run_stat"]] = 0
    else:
        for key in (table, table + "_name"):
            if key in calc.ppc:
                calc.ppc[key] = calc.ppc[key][:0].copy()
    calc.prepare()
    assert calc.run() == 0
    np.testing.assert_allclose(calc.result["gen"][:, 8:10], control.result["gen"][:, 8:10], atol=1e-7)


@pytest.mark.parametrize("kind,kv,base,bad", [("ac", 112, 110, 123), ("dc", 10, 10, 11)])
@pytest.mark.parametrize("via_hybrid", [False, True])
def test_reference_refit_does_not_change_next_run_inputs(tmp_path, kind, kv, base, bad, via_hybrid):
    calc = reference_estimator(tmp_path, kind, 2000, via_hybrid)
    clean = reference_estimator(tmp_path, kind, 0, via_hybrid)
    clean.run()
    for mode, remove in (("full", True), ("summary", False), ("array", True)):
        calc.run(result_mode=mode, remove_bad_data=remove)
        r = calc.estimate_result
        assert r.converged and r.observability.observable
        assert r.H.shape == (r.z_est.size, calc.n_state)
        assert (101 in r.measurement_table.idx) == (not remove)
        if remove:
            np.testing.assert_allclose(r.x, clean.estimate_result.x, atol=1e-7)
        else:
            assert r.z_est[0] * base == pytest.approx((5 * kv + bad) / 6)
        if calc.se_result is not None:
            assert calc.se_result.statistics.prefiltered_measurement_count == 0


@pytest.mark.parametrize("kind,bad", [("ac", 129), ("dc", 11.8)])
def test_all_reference_samples_removed_reselects_bus(tmp_path, kind, bad):
    calc = reference_estimator(tmp_path, kind, 10000, True, bad)
    assert 0 in calc._delegate().ref_voltages
    result, removed = calc.estimate_with_bad_data_removal()
    assert result.converged
    assert {item.measurement.idx for item in removed} == {1, 101}
    assert 0 not in calc._delegate().ref_voltages
    assert result.x.size == calc.n_state == result.observability.state_count
    np.testing.assert_allclose(result.z_est[0], result.measurement_table.value[0], atol=1e-7)


@pytest.mark.parametrize("side,node,bad", [("AC", "bus_3", 123), ("DC", "dcbus_3", 112)])
def test_converter_voltage_removal_refreshes_coupled_layout(tmp_path, side, node, bad):
    path, z = cases._generate_hybrid_case(4, 4, tmp_path)
    prefix = f"{side}Node {node} V "
    original = z.read_text(encoding="utf8").replace(prefix + "100.0 ", prefix + "10000.0 ")
    z.write_text(original, encoding="utf8")
    clean = HybridStateEstimator(path, z, parameters=_default_se_parameters())
    clean.run()
    extra = f"# 101 m101 DCACConverter dcac_1 V_{side} 2000 1 {bad}\n"
    z.write_text(original.replace("</Measurement>", extra + "</Measurement>"), encoding="utf8")
    calc = HybridStateEstimator(path, z, parameters=_default_se_parameters())
    attr = f"_{side.lower()}_sub_estimator"
    assert 2 in getattr(calc, attr).ref_voltages
    calc.run(remove_bad_data=True)
    assert calc.converged
    assert [m.measurement.idx for m in calc.removed_bad_data] == [101]
    assert getattr(calc, attr).ref_voltages == getattr(clean, attr).ref_voltages
    np.testing.assert_allclose(calc.estimate_result.x, clean.estimate_result.x, atol=1e-6)


@pytest.mark.parametrize("kind", ["ac", "dc"])
@pytest.mark.parametrize("coupled", [False, True])
def test_unified_load_edit_matches_fresh_run(tmp_path, kind, coupled):
    if coupled:
        path, _ = cases._generate_hybrid_case(4, 4, tmp_path)
    else:
        path = write_model(tmp_path, AC if kind == "ac" else DC)

    def build():
        return HybridPowerFlowCalc(_read_lf_network_from_file(path), parameters=_default_lf_parameters(),
                                   verbose=False, result_mode="array")

    reused, clean = build(), build()
    assert reused.run() == 0
    for calc in (reused, clean):
        side = calc.ac_calc if kind == "ac" else calc.dc_calc
        side.ppc["load"][0, side.ppc["load_cols"]["pbase"]] *= 2
        assert calc.run() == 0 and calc.converged
    for table in ("load", "gen", "bus", "branch"):
        np.testing.assert_allclose(reused.result[kind][table], clean.result[kind][table], atol=1e-8)


@pytest.mark.parametrize("kind", ["ac", "dc"])
@pytest.mark.parametrize("hybrid", [False, True])
def test_reject_invalid_edit_then_recover(tmp_path, kind, hybrid):
    calc = power_flow(tmp_path, kind, AC if kind == "ac" else DC, hybrid=hybrid)
    assert calc.run() == 0
    side = (calc.ac_calc if kind == "ac" else calc.dc_calc) if hybrid else calc
    col = side.ppc["load_cols"]["pbase"]
    previous = side.ppc["load"][0, col]
    side.ppc["load"][0, col] = np.inf
    with np.errstate(invalid="raise"), pytest.raises(ValueError, match="非有限"):
        calc.run(result_mode="summary")
    assert not calc.converged and not side.converged and not calc.result
    side.ppc["load"][0, col] = previous
    assert calc.run(result_mode="array") == 0 and calc.converged


@pytest.mark.parametrize("hybrid", [False, True])
@pytest.mark.parametrize("mode", ["summary", "array", "none"])
def test_finite_slack_load_inputs_can_overflow_on_aggregation(tmp_path, hybrid, mode):
    calc = power_flow(tmp_path, "ac", AC, hybrid=hybrid)
    side = calc.ac_calc if hybrid else calc
    # 两台设备的各自输入均有限，平衡节点有功合计超出浮点范围。
    side.ppc["load"][:2, LOAD_COLS["node"]] = 1
    side.ppc["load"][:2, LOAD_COLS["pbase"]] = 1e308
    with np.errstate(over="ignore", invalid="ignore"), pytest.raises(ValueError, match="非有限"):
        calc.run(result_mode=mode)
    assert not calc.converged and not side.converged


@pytest.mark.parametrize("kind,bad", [("ac", 129), ("dc", 11.8)])
def test_last_voltage_removal_adds_free_state_and_restores_on_reuse(tmp_path, kind, bad):
    calc = reference_estimator(tmp_path, kind, 10000, True, bad, other_voltages=False)
    original_size = calc.n_state
    calc.run(remove_bad_data=True)
    r = calc.estimate_result
    assert r.converged and r.observability.observable
    assert not calc._delegate().ref_voltages
    assert r.x.size == r.H.shape[1] == calc.n_state == r.observability.state_count == original_size + 1
    calc.run(remove_bad_data=False)
    assert calc.converged and calc.n_state == original_size
    assert 0 in calc._delegate().ref_voltages


@pytest.mark.parametrize("kind", ["ac", "dc"])
def test_unified_no_source_prepare_failure_and_repair(tmp_path, kind):
    calc = power_flow(tmp_path, kind, AC if kind == "ac" else DC, hybrid=True)
    assert calc.run() == 0
    side = calc.ac_calc if kind == "ac" else calc.dc_calc
    col = side.ppc["gen_cols"]["run_stat"]
    side.ppc["gen"][0, col] = 0
    for attempt in (calc.prepare, calc.run):
        with pytest.raises((RuntimeError, ValueError), match="平衡节点|没有活节点"):
            attempt()
        assert not calc.converged and not side.converged and not calc.electric_converged
        assert not calc.result and not side.result and np.isinf(calc.normF)
    side.ppc["gen"][0, col] = 1
    assert calc.run() == 0 and side.converged and calc.converged


@pytest.mark.parametrize("kind", ["ac", "dc"])
def test_unified_load_disabled_between_construction_and_prepare(tmp_path, kind):
    path = write_model(tmp_path, AC if kind == "ac" else DC)
    calc = HybridPowerFlowCalc(_read_lf_network_from_file(path), parameters=_default_lf_parameters(),
                               verbose=False, result_mode="array")
    side = calc.ac_calc if kind == "ac" else calc.dc_calc
    side.ppc["load"][:, side.ppc["load_cols"]["run_stat"]] = 0
    assert calc.run() == 0
    r = calc.result[kind]
    gen, branch = (GEN_COLS, BRANCH_COLS) if kind == "ac" else (DC_GEN, DC_BRANCH)
    loss = r["branch"][:, [branch["i_p"], branch["j_p"]]].sum()
    assert r["gen"][:, gen["p"]].sum() == pytest.approx(loss, abs=1e-7)
