"""第 22 轮（R13/R14/R19/R20 跨轮次双工况深度消缺）三维治本重构回归测试。"""

from __future__ import annotations

from pathlib import Path
import numpy as np

from algorithm_parameters import PowerFlowParameters, StateEstimationParameters
from lfcore.hybrid_lf import HybridPowerFlowCalc
from lfcore.steam_lf import SteamPowerFlowCalc
from model.meas_model import Measurement
from model.steam_model import load_steam_network_from_e_file
from secore.hybrid_se import HybridStateEstimator
from secore.steam_se import SteamStateEstimator


LF_PARAMS = PowerFlowParameters(tol=1e-9, max_iter=80, min_voltage=0.1, divergence_threshold=1e6)
SE_PARAMS = StateEstimationParameters(
    tol=1e-6,
    max_iter=200,
    diff_step=1e-6,
    flat_start=True,
    bad_threshold=3.5,
    max_remove=None,
    pseudo_measurement_weight_v=0.1,
    pseudo_measurement_weight_pq=0.01,
    targeted_pseudo_measurement_max=200,
    targeted_pseudo_measurement_redundancy_ratio=0.0,
    targeted_pseudo_measurement_step=10,
    voltage_floor=0.1,
    min_current_voltage=1e-3,
    power_flow_tol=1e-8,
    power_flow_max_iter=80,
    power_flow_min_voltage=0.1,
)


def _write_meas_file(path: Path, meas_list: list[Measurement]) -> None:
    lines = ["<Measurement>", "@ idx name dev_type dev_name meas_type weight valid value status"]
    for m in meas_list:
        lines.append(
            f"# {m.idx} {m.name} {m.device_type} {m.device_name} {m.meas_type} {m.weight} 1 {m.value:.10g} 0"
        )
    lines.append("</Measurement>")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _extract_ac_truth(lf: HybridPowerFlowCalc) -> tuple[np.ndarray, float, float]:
    """由已收敛的 HybridPowerFlowCalc 提取交流节点电压有名值与首条支路首端功率有名值。"""
    ac = lf.ac_calc
    from model.ac_array_model import BUS_COLS
    bus_res = ac.result["bus"][ac.active_bus_rows]
    vm = np.asarray(bus_res[:, BUS_COLS["voltage"]], dtype=np.float64)
    va = np.asarray(bus_res[:, BUS_COLS["angle"]], dtype=np.float64)
    vb = np.asarray(ac.ppc_node_vbase, dtype=np.float64)
    v_complex = vm * np.exp(1j * va)
    bi = int(ac.branch_i[0])
    bj = int(ac.branch_j[0])
    i_from = ac.branch_yff[0] * v_complex[bi] + ac.branch_yft[0] * v_complex[bj]
    s_from = v_complex[bi] * np.conj(i_from) * float(ac.ppc["base"]["p_base"])
    return vm * vb, float(np.real(s_from)), float(np.imag(s_from))


def test_steam_zero_flow_stagnant_node_thermal_balance_gate_and_jacobian(tmp_path: Path):
    """验证蒸汽网零流滞止死端节点的热混合平滑失活门控：残差恒零、解析雅可比有限差分自洽、零误差全可观零误删。"""
    e_file = tmp_path / "steam_stagnant.e"
    e_file.write_text(
        "\n".join(
            [
                "<SteamMedium>",
                "@ heat_capacity reference_temperature reference_enthalpy ambient_enthalpy feedwater_enthalpy flow_factor",
                "# 2.1 250.0 2900.0 180.0 420.0 1.0",
                "</SteamMedium>",
                "<SteamNode>",
                "@ idx name pressure enthalpy run_stat",
                "# 1 sn1 25.0 3060.0 1",
                "# 2 sn2 24.5 2900.0 1",
                "# 3 sn3 24.0 2900.0 1",
                "# 4 sn4 24.5 2780.0 1",
                "</SteamNode>",
                "<SteamSource>",
                "@ idx name node control_type pressure_set flow_set enthalpy_set run_stat",
                "# 1 ssrc 1 PRESSURE 25.0 0.0 3060.0 1",
                "</SteamSource>",
                "<SteamLoad>",
                "@ idx name node flow_set condensate_enthalpy run_stat",
                "# 1 sld2 2 2.0 420.0 1",
                "# 2 sld3 3 2.5 420.0 1",
                "</SteamLoad>",
                "<SteamPipe>",
                "@ idx name i_node j_node conductance heat_loss run_stat",
                "# 1 sp12 1 2 6.0 0.04 1",
                "# 2 sp23 2 3 6.0 0.04 1",
                "# 3 sp24 2 4 5.0 0.04 1",
                "</SteamPipe>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    net_lf = load_steam_network_from_e_file(str(e_file))
    lf = SteamPowerFlowCalc(net_lf, parameters=LF_PARAMS)
    assert lf.run() == 0
    p_true = np.asarray(lf.pressure, dtype=np.float64)
    h_true = np.asarray(lf.enthalpy, dtype=np.float64)
    q_true = np.asarray(lf.edge_flow, dtype=np.float64)
    assert abs(float(q_true[2])) < 1e-9
    assert abs(float(h_true[3] - 2780.0)) < 1e-6

    meas = []
    mid = 1
    for i in range(4):
        meas.append(Measurement(mid, f"mp{i+1}", "SteamNode", f"sn{i+1}", "PRESSURE", 100.0, True, float(p_true[i])))
        mid += 1
        meas.append(Measurement(mid, f"mh{i+1}", "SteamNode", f"sn{i+1}", "ENTHALPY", 4.0, True, float(h_true[i])))
        mid += 1
    for i, nm in enumerate(("sp12", "sp23", "sp24")):
        meas.append(Measurement(mid, f"mq{i+1}", "SteamPipe", nm, "FLOW_FROM", 100.0, True, float(q_true[i])))
        mid += 1

    est = SteamStateEstimator(
        load_steam_network_from_e_file(str(e_file)),
        measurements=meas,
        parameters=SE_PARAMS,
        flat_start=True,
    )
    res, removed = est.estimate_with_bad_data_removal(threshold=3.5)
    assert res.converged
    assert len(removed) == 0
    h_est = res.x[est.base_enthalpy :]
    assert float(np.max(np.abs(h_est - h_true))) < 1e-3

    # 校验 H_BALANCE 解析雅可比在真解处与中心有限差分严格自洽（涵盖活节点与零流滞止死端节点）
    plan = est._get_compiled_meas_plan(est.active_measurements)
    tbal = plan.get("tbal_plan")
    assert tbal is not None and int(tbal["rows"].size) > 0
    x_chk = res.x.copy()
    x_chk[est.base_enthalpy + 1] += 3.5
    H_an = est.jacobian_sparse(x_chk).toarray()
    tb_rows = tbal["rows"]
    eps = 1e-6
    for col in range(est.base_enthalpy, est.state_count):
        xp = x_chk.copy()
        xm = x_chk.copy()
        xp[col] += eps
        xm[col] -= eps
        fd = (est.evaluate(xp)[tb_rows] - est.evaluate(xm)[tb_rows]) / (2.0 * eps)
        assert np.allclose(H_an[tb_rows, col], fd, rtol=1e-4, atol=1e-6)


def test_multi_energy_electric_to_heat_prior_micro_weight_zero_fp(tmp_path: Path):
    """验证多能热耦合 AcE2Heat 在零噪声全可观平启动下：静态假初值先验降为保秩微权，零误删且与潮流一致。"""
    e_file = tmp_path / "ac_heat_e2h.e"
    m_file = tmp_path / "ac_heat_e2h.meas"
    e_file.write_text(
        "\n".join(
            [
                "<Model>",
                "@ name p_base u_unit p_unit i_unit",
                "# case 100.0 kV MW kA",
                "</Model>",
                "<ACNode>",
                "@ idx name vbase v_init a_init v_min v_max island run_stat",
                "# 1 ac1 110.0 112.0 0.0 95.0 125.0 1 1",
                "# 2 ac2 110.0 110.0 0.0 95.0 125.0 1 1",
                "</ACNode>",
                "<ACBranch>",
                "@ idx name i_node j_node r x b run_stat",
                "# 1 br12 1 2 0.005 0.025 0.0 1",
                "</ACBranch>",
                "<ACGenerator>",
                "@ idx name node control_type p_set q_set v_set alpha run_stat",
                "# 1 g1 1 SLACK 0.0 0.0 112.0 1.0 1",
                "</ACGenerator>",
                "<ACLoad>",
                "@ idx name node pbase pv0 pv1 pv2 qbase qv0 qv1 qv2 run_stat",
                "# 1 ld2 2 0.6 1.0 0.0 0.0 0.15 1.0 0.0 0.0 1",
                "</ACLoad>",
                "<HeatMedium>",
                "@ density heat_capacity ambient_temperature temperature flow_factor",
                "# 998.0 4.186 15.0 353.15 1.0",
                "</HeatMedium>",
                "<HeatNode>",
                "@ idx name pressure temperature supply_temperature return_temperature run_stat",
                "# 1 hn1 10.0 80.0 80.0 42.0 1",
                "# 2 hn2 9.5 75.0 75.0 42.0 1",
                "# 3 hn3 9.0 70.0 70.0 42.0 1",
                "</HeatNode>",
                "<HeatSource>",
                "@ idx name node control_type pressure_set flow_set supply_temperature run_stat",
                "# 1 hs1 1 PRESSURE 10.0 0.0 95.0 1",
                "# 2 hs2 2 FLOW 0.0 15.0 85.0 1",
                "</HeatSource>",
                "<HeatLoad>",
                "@ idx name node flow_set return_temperature run_stat",
                "# 1 hl3 3 25.0 55.0 1",
                "</HeatLoad>",
                "<HeatPipe>",
                "@ idx name i_node j_node conductance heat_loss run_stat",
                "# 1 hp12 1 2 40.0 0.02 1",
                "# 2 hp23 2 3 40.0 0.02 1",
                "</HeatPipe>",
                "<AcE2Heat>",
                "@ idx name idx_ac_load_t1 idx_heat_source_t2 control_type e2h_coeff run_stat",
                "# 1 e2h1 1 2 P 0.95 1",
                "</AcE2Heat>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    lf = HybridPowerFlowCalc.from_file_fast(e_file, parameters=LF_PARAMS, verbose=False)
    lf.prepare()
    assert lf.run(result_mode="array") == 0

    ac_v, p_from, q_from = _extract_ac_truth(lf)
    h_lf = lf.fluid_calcs["heat"]
    h_p = np.asarray(h_lf.pressure, dtype=np.float64)
    h_ts = np.asarray(h_lf.supply_temperature, dtype=np.float64)
    h_tr = np.asarray(h_lf.return_temperature, dtype=np.float64)
    h_q = np.asarray(h_lf.edge_flow, dtype=np.float64)

    meas = [
        Measurement(1, "mv1", "ACNode", "ac1", "V", 100.0, True, float(ac_v[0])),
        Measurement(2, "mv2", "ACNode", "ac2", "V", 100.0, True, float(ac_v[1])),
        Measurement(3, "mpf", "ACBranch", "br12", "P_FROM", 25.0, True, p_from),
        Measurement(4, "mqf", "ACBranch", "br12", "Q_FROM", 25.0, True, q_from),
        Measurement(5, "mhp1", "HeatNode", "hn1", "PRESSURE", 100.0, True, float(h_p[0])),
        Measurement(6, "mhp2", "HeatNode", "hn2", "PRESSURE", 100.0, True, float(h_p[1])),
        Measurement(7, "mhp3", "HeatNode", "hn3", "PRESSURE", 100.0, True, float(h_p[2])),
        Measurement(8, "mhts1", "HeatNode", "hn1", "T_SUPPLY", 25.0, True, float(h_ts[0])),
        Measurement(9, "mhts2", "HeatNode", "hn2", "T_SUPPLY", 25.0, True, float(h_ts[1])),
        Measurement(10, "mhts3", "HeatNode", "hn3", "T_SUPPLY", 25.0, True, float(h_ts[2])),
        Measurement(11, "mhtr1", "HeatNode", "hn1", "T_RETURN", 25.0, True, float(h_tr[0])),
        Measurement(12, "mhtr2", "HeatNode", "hn2", "T_RETURN", 25.0, True, float(h_tr[1])),
        Measurement(13, "mhtr3", "HeatNode", "hn3", "T_RETURN", 25.0, True, float(h_tr[2])),
        Measurement(14, "mhq12", "HeatPipe", "hp12", "FLOW_FROM", 25.0, True, float(h_q[0])),
        Measurement(15, "mhq23", "HeatPipe", "hp23", "FLOW_FROM", 25.0, True, float(h_q[1])),
    ]
    _write_meas_file(m_file, meas)

    est = HybridStateEstimator(e_file, m_file, parameters=SE_PARAMS, flat_start=True)
    se_out = est.run(result_mode="summary", remove_bad_data=True, verbose=False)
    assert se_out is not None
    res = est.multi_energy_estimate_result
    assert res.converged
    assert len(est.removed_bad_data or []) == 0
    for plan in est.multi_energy_se_coupling_plans:
        if plan.electric_heat and plan.prior_measurement_row >= 0:
            assert float(est._multi_energy_weight[plan.prior_measurement_row]) <= 1.0e-6
    h_est = est.fluid_estimators["heat"]
    h_sl = est.fluid_state_slices["heat"]
    hx = res.x[h_sl]
    tr_est = hx[h_est.base_temperature : h_est.base_enthalpy][h_est.network.return_temperature_state_by_node]
    assert float(np.max(np.abs(tr_est - h_tr))) < 1e-2


def test_multi_energy_mixed_fluid_high_flow_physical_step_scale_fast_convergence(tmp_path: Path):
    """验证含高通流无源管段的多能混合列式网络借助水力本构物理通流不变量步长尺度快速收敛且零误删。"""
    e_file = tmp_path / "ac_gas_highflow.e"
    m_file = tmp_path / "ac_gas_highflow.meas"
    e_file.write_text(
        "\n".join(
            [
                "<Model>",
                "@ name p_base u_unit p_unit i_unit",
                "# case 100.0 kV MW kA",
                "</Model>",
                "<ACNode>",
                "@ idx name vbase v_init a_init v_min v_max island run_stat",
                "# 1 ac1 110.0 111.0 0.0 95.0 125.0 1 1",
                "# 2 ac2 110.0 110.0 0.0 95.0 125.0 1 1",
                "</ACNode>",
                "<ACBranch>",
                "@ idx name i_node j_node r x b run_stat",
                "# 1 br12 1 2 0.005 0.025 0.0 1",
                "</ACBranch>",
                "<ACGenerator>",
                "@ idx name node control_type p_set q_set v_set alpha run_stat",
                "# 1 g1 1 SLACK 0.0 0.0 111.0 1.0 1",
                "</ACGenerator>",
                "<ACLoad>",
                "@ idx name node pbase pv0 pv1 pv2 qbase qv0 qv1 qv2 run_stat",
                "# 1 ld2 2 5.0 1.0 0.0 0.0 1.5 1.0 0.0 0.0 1",
                "</ACLoad>",
                "<GasMedium>",
                "@ density compressibility molar_mass temperature flow_factor",
                "# 0.8 1.0 0.018 288.15 1.0",
                "</GasMedium>",
                "<GasNode>",
                "@ idx name pressure run_stat",
                "# 1 gn1 20.0 1",
                "# 2 gn2 18.0 1",
                "# 3 gn3 16.0 1",
                "# 4 gn4 19.9 1",
                "# 5 gn5 19.9 1",
                "# 6 gn6 19.9 1",
                "</GasNode>",
                "<GasSource>",
                "@ idx name node control_type pressure_set flow_set alpha flow_min flow_max run_stat",
                "# 1 gs1 1 PRESSURE 20.0 0.0 1.0 0.0 5000.0 1",
                "</GasSource>",
                "<GasLoad>",
                "@ idx name node flow_set run_stat",
                "# 1 gl3 3 1200.0 1",
                "# 2 gl4 4 0.5 1",
                "# 3 gl5 5 0.5 1",
                "# 4 gl6 6 0.5 1",
                "</GasLoad>",
                "<GasPipe>",
                "@ idx name i_node j_node conductance run_stat",
                "# 1 gp12 1 2 150.0 1",
                "# 2 gp23 2 3 150.0 1",
                "# 3 gp14 1 4 2.0 1",
                "# 4 gp15 1 5 2.0 1",
                "# 5 gp16 1 6 2.0 1",
                "</GasPipe>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    lf = HybridPowerFlowCalc.from_file_fast(e_file, parameters=LF_PARAMS, verbose=False)
    lf.prepare()
    assert lf.run(result_mode="array") == 0

    ac_v, p_from, q_from = _extract_ac_truth(lf)
    g_lf = lf.fluid_calcs["gas"]
    g_p = np.asarray(g_lf.pressure, dtype=np.float64)
    g_q = np.asarray(g_lf.edge_flow, dtype=np.float64)

    meas = [
        Measurement(1, "mv1", "ACNode", "ac1", "V", 100.0, True, float(ac_v[0])),
        Measurement(2, "mv2", "ACNode", "ac2", "V", 100.0, True, float(ac_v[1])),
        Measurement(3, "mpf", "ACBranch", "br12", "P_FROM", 25.0, True, p_from),
        Measurement(4, "mqf", "ACBranch", "br12", "Q_FROM", 25.0, True, q_from),
    ]
    mid = 5
    for i in range(6):
        meas.append(Measurement(mid, f"mgp{i+1}", "GasNode", f"gn{i+1}", "PRESSURE", 100.0, True, float(g_p[i])))
        mid += 1
    for i, nm in enumerate(("gp12", "gp23", "gp14", "gp15", "gp16")):
        meas.append(Measurement(mid, f"mgq{i+1}", "GasPipe", nm, "FLOW_FROM", 25.0, True, float(g_q[i])))
        mid += 1
    _write_meas_file(m_file, meas)

    est = HybridStateEstimator(e_file, m_file, parameters=SE_PARAMS, flat_start=True)
    se_out = est.run(result_mode="summary", remove_bad_data=True, verbose=False)
    assert se_out is not None
    res = est.multi_energy_estimate_result
    assert res.converged
    assert len(est.removed_bad_data or []) == 0
    assert res.iterations <= 20
    g_sl = est.fluid_state_slices["gas"]
    g_est = est.fluid_estimators["gas"]
    p_est = np.sqrt(np.maximum(res.x[g_sl][: g_est.n_potential], 0.0))
    assert float(np.max(np.abs(p_est - g_p) / np.maximum(g_p, 1.0))) < 1e-4
