# -*- coding: utf-8 -*-
"""第 24 轮（R15~R18 综合验证）三大治本修复回归单元测试。

覆盖：
1. 定功率电/气制热耦合热源出口供水温度上界不被热网普通节点极值上界反向钳位；
2. 多能求解器全硬等式约束感知阻尼度量（排除 PIPE_LAW 与高权紧零注入行）避免阻尼锁喉与无噪误删；
3. 无阻尼脱困步线搜索回溯微步时，若投影牛顿步与一阶 KKT 梯度仍巨大，严禁虚假宣称收敛。
"""

from __future__ import annotations

from pathlib import Path
import numpy as np

from algorithm_parameters import PowerFlowParameters, StateEstimationParameters
from lfcore.hybrid_lf import HybridPowerFlowCalc
from model.meas_model import Measurement
from secore.hybrid_se import HybridStateEstimator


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
    """提取交流节点电压有名值与首条交流支路首端功率有名值。"""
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


def test_multi_energy_e2heat_coupling_source_temp_not_clamped_by_heat_node_bounds(tmp_path: Path):
    """验证定功率电制热耦合热源出口供水温度高于热网普通节点上界时不被截断，回水温度与潮流真值一致。"""
    e_file = tmp_path / "ac_heat_high_source_temp.e"
    m_file = tmp_path / "ac_heat_high_source_temp.meas"
    # 定功率电负荷 10 MW、热网支路流量 15 kg/s，且主管从 95°C 主源补入 45 kg/s 在 hn2 混合：
    # 耦合热源出口供水温度 ≈ 55 + 10000*0.95/(4.186*15) ≈ 206°C（远超普通节点上界 ~118.8°C），
    # 而混合后的节点 hn2 供水温度 ≈ (45*95 + 15*206)/60 ≈ 117°C（仍在热网节点上界内），精确复现 U115 物理场景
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
                "# 1 br12 1 2 0.004 0.020 0.0 1",
                "</ACBranch>",
                "<ACGenerator>",
                "@ idx name node control_type p_set q_set v_set alpha run_stat",
                "# 1 g1 1 SLACK 0.0 0.0 112.0 1.0 1",
                "</ACGenerator>",
                "<ACLoad>",
                "@ idx name node pbase pv0 pv1 pv2 qbase qv0 qv1 qv2 run_stat",
                "# 1 ld2 2 4.5 1.0 0.0 0.0 1.0 1.0 0.0 0.0 1",
                "</ACLoad>",
                "<HeatMedium>",
                "@ density heat_capacity ambient_temperature temperature flow_factor",
                "# 998.0 4.186 15.0 353.15 1.0",
                "</HeatMedium>",
                "<HeatNode>",
                "@ idx name pressure temperature supply_temperature return_temperature run_stat",
                "# 1 hn1 10.0 95.0 95.0 55.0 1",
                "# 2 hn2 9.5 90.0 90.0 55.0 1",
                "# 3 hn3 9.0 85.0 85.0 55.0 1",
                "</HeatNode>",
                "<HeatSource>",
                "@ idx name node control_type pressure_set flow_set supply_temperature run_stat",
                "# 1 hs1 1 PRESSURE 10.0 0.0 95.0 1",
                "# 2 hs2 2 FLOW 0.0 15.0 90.0 1",
                "</HeatSource>",
                "<HeatLoad>",
                "@ idx name node flow_set return_temperature run_stat",
                "# 1 hl3 3 60.0 55.0 1",
                "</HeatLoad>",
                "<HeatPipe>",
                "@ idx name i_node j_node conductance heat_loss run_stat",
                "# 1 hp12 1 2 80.0 0.01 1",
                "# 2 hp23 2 3 80.0 0.01 1",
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
        Measurement(11, "mhtr1", "HeatNode", "hn1", "T_RETURN", 16.0, True, float(h_tr[0])),
        Measurement(12, "mhtr2", "HeatNode", "hn2", "T_RETURN", 16.0, True, float(h_tr[1])),
        Measurement(13, "mhtr3", "HeatNode", "hn3", "T_RETURN", 16.0, True, float(h_tr[2])),
        Measurement(14, "mhq12", "HeatPipe", "hp12", "FLOW_FROM", 25.0, True, float(h_q[0])),
        Measurement(15, "mhq23", "HeatPipe", "hp23", "FLOW_FROM", 25.0, True, float(h_q[1])),
    ]
    _write_meas_file(m_file, meas)

    est = HybridStateEstimator(e_file, m_file, parameters=SE_PARAMS, flat_start=True)
    est.prepare()
    # 耦合热源出口温度上界必须至少保留 280°C 物理上界，不可被热网内部节点上界压缩
    _, cpl_hi = est._multi_energy_coupling_temp_bounds
    assert cpl_hi >= 280.0

    se_out = est.run(result_mode="summary", remove_bad_data=True, verbose=False)
    assert se_out is not None
    res = est.multi_energy_estimate_result
    assert res.converged
    assert len(est.removed_bad_data or []) == 0

    h_est = est.fluid_estimators["heat"]
    h_sl = est.fluid_state_slices["heat"]
    hx = res.x[h_sl]
    tr_est = hx[h_est.base_temperature : h_est.base_enthalpy][h_est.network.return_temperature_state_by_node]
    ts_est = hx[h_est.base_temperature : h_est.base_enthalpy][h_est.network.supply_temperature_state_by_node]
    assert float(np.max(np.abs(tr_est - h_tr))) < 1e-2
    assert float(np.max(np.abs(ts_est - h_ts))) < 1e-2


def test_multi_energy_hard_eq_aware_damping_avoids_lockup_under_lm_damping(tmp_path: Path):
    """验证含高权零注入与混合流体 PIPE_LAW 的多能网络在带 LM 阻尼启动时不被硬等式罚权锁喉，零误删高精度收敛。"""
    e_file = tmp_path / "ac_steam_damped.e"
    m_file = tmp_path / "ac_steam_damped.meas"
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
                "# 3 ac3 110.0 109.0 0.0 95.0 125.0 1 1",
                "</ACNode>",
                "<ACBranch>",
                "@ idx name i_node j_node r x b run_stat",
                "# 1 br12 1 2 0.004 0.022 0.0 1",
                "# 2 br23 2 3 0.005 0.025 0.0 1",
                "</ACBranch>",
                "<ACGenerator>",
                "@ idx name node control_type p_set q_set v_set alpha run_stat",
                "# 1 g1 1 SLACK 0.0 0.0 112.0 1.0 1",
                "</ACGenerator>",
                "<ACLoad>",
                "@ idx name node pbase pv0 pv1 pv2 qbase qv0 qv1 qv2 run_stat",
                "# 1 ld3 3 12.0 1.0 0.0 0.0 3.0 1.0 0.0 0.0 1",
                "</ACLoad>",
                "<SteamMedium>",
                "@ heat_capacity reference_temperature reference_enthalpy ambient_enthalpy feedwater_enthalpy flow_factor",
                "# 2.1 250.0 2900.0 180.0 420.0 1.0",
                "</SteamMedium>",
                "<SteamNode>",
                "@ idx name pressure enthalpy run_stat",
                "# 1 sn1 25.0 3060.0 1",
                "# 2 sn2 23.0 2950.0 1",
                "# 3 sn3 21.0 2900.0 1",
                "# 4 sn4 19.0 2850.0 1",
                "</SteamNode>",
                "<SteamSource>",
                "@ idx name node control_type pressure_set flow_set enthalpy_set run_stat",
                "# 1 ssrc 1 PRESSURE 25.0 0.0 3060.0 1",
                "</SteamSource>",
                "<SteamLoad>",
                "@ idx name node flow_set condensate_enthalpy run_stat",
                "# 1 sld4 4 85.0 420.0 1",
                "</SteamLoad>",
                "<SteamPipe>",
                "@ idx name i_node j_node conductance heat_loss run_stat",
                "# 1 sp12 1 2 22.0 0.03 1",
                "# 2 sp23 2 3 22.0 0.03 1",
                "# 3 sp34 3 4 22.0 0.03 1",
                "</SteamPipe>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    lf = HybridPowerFlowCalc.from_file_fast(e_file, parameters=LF_PARAMS, verbose=False)
    lf.prepare()
    assert lf.run(result_mode="array") == 0

    ac_v, p_from, q_from = _extract_ac_truth(lf)
    s_lf = lf.fluid_calcs["steam"]
    s_p = np.asarray(s_lf.pressure, dtype=np.float64)
    s_h = np.asarray(s_lf.enthalpy, dtype=np.float64)
    s_q = np.asarray(s_lf.edge_flow, dtype=np.float64)

    meas = [
        Measurement(1, "mv1", "ACNode", "ac1", "V", 100.0, True, float(ac_v[0])),
        Measurement(2, "mv2", "ACNode", "ac2", "V", 100.0, True, float(ac_v[1])),
        Measurement(3, "mv3", "ACNode", "ac3", "V", 100.0, True, float(ac_v[2])),
        Measurement(4, "mpf", "ACBranch", "br12", "P_FROM", 25.0, True, p_from),
        Measurement(5, "mqf", "ACBranch", "br12", "Q_FROM", 25.0, True, q_from),
    ]
    mid = 6
    for i in range(4):
        meas.append(Measurement(mid, f"msp{i+1}", "SteamNode", f"sn{i+1}", "PRESSURE", 100.0, True, float(s_p[i])))
        mid += 1
        meas.append(Measurement(mid, f"msh{i+1}", "SteamNode", f"sn{i+1}", "ENTHALPY", 4.0, True, float(s_h[i])))
        mid += 1
    for i, nm in enumerate(("sp12", "sp23", "sp34")):
        meas.append(Measurement(mid, f"msq{i+1}", "SteamPipe", nm, "FLOW_FROM", 25.0, True, float(s_q[i])))
        mid += 1
    _write_meas_file(m_file, meas)

    est = HybridStateEstimator(e_file, m_file, parameters=SE_PARAMS, flat_start=True)
    est.prepare()
    # 故意以显著初始 LM 阻尼启动，验证硬等式（AC/Steam 零注入 + PIPE_LAW）不把软模态锁死在假收敛点
    res_damped = est._estimate_multi_energy(
        x0=None,
        _hint_lm_damping=0.05,
        _max_iter_cap=40,
        _skip_terminal_alm=True,
        _allow_bdr_inexact_stop=True,
    )
    assert res_damped.converged
    assert res_damped.iterations <= 35
    assert float(res_damped.objective) < 1e-2

    # 完整平启动 + BDR 零误删、真值精确一致
    est2 = HybridStateEstimator(e_file, m_file, parameters=SE_PARAMS, flat_start=True)
    se_out = est2.run(result_mode="summary", remove_bad_data=True, verbose=False)
    assert se_out is not None
    assert est2.multi_energy_estimate_result.converged
    assert len(est2.removed_bad_data or []) == 0
    s_sl = est2.fluid_state_slices["steam"]
    s_est = est2.fluid_estimators["steam"]
    p_est = np.sqrt(np.maximum(est2.multi_energy_estimate_result.x[s_sl][: s_est.n_potential], 0.0))
    assert float(np.max(np.abs(p_est - s_p) / np.maximum(s_p, 1.0))) < 1e-4


def test_aat_solver_auto_scale_false_preserves_constraint_aware_damping_metric():
    """验证调用方显式完成约束感知阻尼度量缩放并传 auto_scale=False 时，AAt 求解器严禁二次 Jacobi 约分抵消。"""
    from scipy.sparse import csc_matrix
    from secore.se_math import CholmodAAtNormalEquationSolver

    # 构造 3 维系统：x0、x1 受硬约束 x0 - x1 = 0（w=1e8），x2 为普通量测（对角 1.0），
    # 经约束感知缩放后法方程对角为 [1e8+1, 1e8, 1.0]（对角跨度 1e8 > 5e7）
    A_scaled = csc_matrix(
        np.array(
            [
                [1.0, 1.0e4, 0.0],
                [0.0, -1.0e4, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
    )
    rhs = np.array([10.0, 0.0, 2.0], dtype=np.float64)
    beta = 0.01

    solver = CholmodAAtNormalEquationSolver(assume_fixed_pattern=False)
    dx_keep, _ = solver.solve(A_scaled, rhs, return_factor_diag=False, damping=beta, auto_scale=False)
    assert not solver._last_factor_scaled
    # 精确解：(A A^T + beta I) dx = rhs，沿软模态 (1, 1, 0) 真实阻尼为 2*beta=0.02，故 x0≈x1≈10/1.02=9.8039
    assert abs(float(dx_keep[0]) - 10.0 / 1.02) < 1e-3
    assert abs(float(dx_keep[1]) - 10.0 / 1.02) < 1e-3

    # 对照 auto_scale=True（二次约分）：会把 (x0, x1) 软模态阻尼放大 1e8 倍，直接将步长锁死到 ~1e-5
    dx_double, _ = solver.solve(A_scaled, rhs, return_factor_diag=False, damping=beta, auto_scale=True)
    assert solver._last_factor_scaled
    assert abs(float(dx_double[0])) < 1e-4


def test_multi_energy_blind_zero_injection_gas_node_damping_stability(tmp_path: Path):
    """验证含 50% 盲区无压力测点零注入气网节点与坏数据的多能网络在带阻尼求解时，不发生盲区阻尼塌缩或零注入撕裂。"""
    e_file = tmp_path / "me_blind_gas.e"
    m_file = tmp_path / "me_blind_gas.meas"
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
                "# 2 gn2 19.0 1",
                "# 3 gn3 18.0 1",
                "# 4 gn4 17.0 1",
                "</GasNode>",
                "<GasSource>",
                "@ idx name node control_type pressure_set flow_set alpha flow_min flow_max run_stat",
                "# 1 gs1 1 PRESSURE 20.0 0.0 1.0 0.0 5000.0 1",
                "</GasSource>",
                "<GasLoad>",
                "@ idx name node flow_set run_stat",
                "# 1 gl4 4 80.0 1",
                "</GasLoad>",
                "<GasPipe>",
                "@ idx name i_node j_node conductance run_stat",
                "# 1 gp12 1 2 25.0 1",
                "# 2 gp23 2 3 25.0 1",
                "# 3 gp34 3 4 25.0 1",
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

    # 故意缺省中间零注入节点 gn2、gn3 的压力量测与 gp23 流量量测，并在 gp12 上注入 1 条显著粗差
    meas = [
        Measurement(1, "mv1", "ACNode", "ac1", "V", 100.0, True, float(ac_v[0])),
        Measurement(2, "mv2", "ACNode", "ac2", "V", 100.0, True, float(ac_v[1])),
        Measurement(3, "mpf", "ACBranch", "br12", "P_FROM", 25.0, True, p_from),
        Measurement(4, "mqf", "ACBranch", "br12", "Q_FROM", 25.0, True, q_from),
        Measurement(5, "mgp1", "GasNode", "gn1", "PRESSURE", 100.0, True, float(g_p[0])),
        Measurement(6, "mgp4", "GasNode", "gn4", "PRESSURE", 100.0, True, float(g_p[3])),
        Measurement(7, "mgq12", "GasPipe", "gp12", "FLOW_FROM", 25.0, True, float(g_q[0]) * 2.2),
        Measurement(8, "mgq34", "GasPipe", "gp34", "FLOW_FROM", 25.0, True, float(g_q[2])),
    ]
    _write_meas_file(m_file, meas)

    est = HybridStateEstimator(e_file, m_file, parameters=SE_PARAMS, flat_start=True)
    se_out = est.run(result_mode="summary", remove_bad_data=True, verbose=False)
    assert se_out is not None
    res = est.multi_energy_estimate_result
    assert res.converged
    removed_names = {it.measurement.device_name for it in (est.removed_bad_data or [])}
    assert "gp12" in removed_names
    assert len(est.removed_bad_data or []) == 1
    g_sl = est.fluid_state_slices["gas"]
    g_est = est.fluid_estimators["gas"]
    p_est = np.sqrt(np.maximum(res.x[g_sl][: g_est.n_potential], 0.0))
    assert float(np.max(np.abs(p_est - g_p) / np.maximum(g_p, 1.0))) < 1e-3


def test_steam_micro_flow_heat_loss_regularization_matches_power_flow_and_zero_fp(tmp_path: Path):
    """验证蒸汽网微流支路（q ~ 1e-5 kg/s, loss = 2e-6）热损正则化与潮流一致，残差不畸变且无噪平启动零误删。"""
    from lfcore.steam_lf import SteamPowerFlowCalc, load_steam_network_from_e_file
    from secore.steam_se import SteamStateEstimator

    e_file = tmp_path / "steam_micro_flow.e"
    e_file.write_text(
        "\n".join(
            [
                "<SteamMedium>",
                "@ heat_capacity reference_temperature reference_enthalpy ambient_enthalpy feedwater_enthalpy flow_factor",
                "# 2.1 250.0 2900.0 180.0 420.0 1.0",
                "</SteamMedium>",
                "<SteamNode>",
                "@ idx name pressure enthalpy run_stat",
                "# 1 sn1 25.0 3022.76 1",
                "# 2 sn2 24.999999 2800.0 1",
                "# 3 sn3 24.5 2900.0 1",
                "</SteamNode>",
                "<SteamSource>",
                "@ idx name node control_type pressure_set flow_set enthalpy_set run_stat",
                "# 1 ssrc 1 PRESSURE 25.0 0.0 3022.76 1",
                "</SteamSource>",
                "<SteamLoad>",
                "@ idx name node flow_set condensate_enthalpy run_stat",
                "# 1 sld2 2 1.0e-5 420.0 1",
                "# 2 sld3 3 5.0 420.0 1",
                "</SteamLoad>",
                "<SteamPipe>",
                "@ idx name i_node j_node conductance heat_loss run_stat",
                "# 1 sp12 1 2 0.005 2.0e-6 1",
                "# 2 sp13 1 3 10.0 0.02 1",
                "</SteamPipe>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    lf = SteamPowerFlowCalc(load_steam_network_from_e_file(str(e_file)), parameters=LF_PARAMS)
    assert lf.run() == 0
    p_true = np.asarray(lf.pressure, dtype=np.float64)
    h_true = np.asarray(lf.enthalpy, dtype=np.float64)
    q_true = np.asarray(lf.edge_flow, dtype=np.float64)
    assert 5.0e-6 <= float(q_true[0]) <= 2.0e-5

    meas = []
    mid = 1
    for i in range(3):
        meas.append(Measurement(mid, f"mp{i+1}", "SteamNode", f"sn{i+1}", "PRESSURE", 100.0, True, float(p_true[i])))
        mid += 1
        meas.append(Measurement(mid, f"mh{i+1}", "SteamNode", f"sn{i+1}", "ENTHALPY", 16.0, True, float(h_true[i])))
        mid += 1
    for i, nm in enumerate(("sp12", "sp13")):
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
    assert float(np.max(np.abs(h_est - h_true))) < 0.05

    # 潮流真值点上 H_BALANCE 模型失配应远低于 1 kJ/kg（修复前 m_reg=1e-4 时高达 +252 kJ/kg）
    x_true = est.initial_state(flat_start=False)
    x_true[: est.n_potential] = p_true * p_true
    if est._mixed_active():
        x_true[est.base_passive_flow : est.base_supply_temperature] = q_true
    x_true[est.base_enthalpy :] = h_true
    plan = est._get_compiled_meas_plan(est.active_measurements)
    tbal = plan.get("tbal_plan")
    assert tbal is not None and int(tbal["rows"].size) > 0
    tb_rows = tbal["rows"]
    z_true_eval = est.evaluate(x_true)
    assert float(np.max(np.abs(z_true_eval[tb_rows]))) < 1.0

    # 校验微流区解析雅可比与中心有限差分严格自洽
    x_chk = x_true.copy()
    x_chk[est.base_enthalpy + 1] += 2.0
    H_an = est.jacobian_sparse(x_chk).toarray()
    eps = 1.0e-6
    for col in range(est.base_enthalpy, est.state_count):
        xp = x_chk.copy()
        xm = x_chk.copy()
        xp[col] += eps
        xm[col] -= eps
        fd = (est.evaluate(xp)[tb_rows] - est.evaluate(xm)[tb_rows]) / (2.0 * eps)
        assert np.allclose(H_an[tb_rows, col], fd, rtol=1e-4, atol=1e-5)


def test_mixed_flow_step_local_frozen_mask_and_hysteresis_no_cliff(tmp_path: Path):
    """验证高刚度混合列式支路在 d_pu = 10000 刀刃边缘步内严格冻结、步间具迟滞带，杜绝线搜索 C^-1 跳崖。"""
    from lfcore.gas_lf import load_gas_network_from_e_file
    from secore.gas_se import GasStateEstimator

    e_file = tmp_path / "gas_knife.e"
    e_file.write_text(
        "\n".join(
            [
                "<GasMedium>",
                "@ density compressibility molar_mass temperature flow_factor",
                "# 0.8 1.0 0.018 288.15 1.0",
                "</GasMedium>",
                "<GasNode>",
                "@ idx name pressure run_stat",
                "# 1 gn1 30.0 1",
                "# 2 gn2 29.99 1",
                "# 3 gn3 29.50 1",
                "</GasNode>",
                "<GasSource>",
                "@ idx name node control_type pressure_set flow_set alpha flow_min flow_max run_stat",
                "# 1 gs1 1 PRESSURE 30.0 0.0 1.0 0.0 5000.0 1",
                "</GasSource>",
                "<GasLoad>",
                "@ idx name node flow_set run_stat",
                "# 1 gl3 3 1.0 1",
                "</GasLoad>",
                "<GasPipe>",
                "@ idx name i_node j_node conductance run_stat",
                "# 1 gp12 1 2 500.0 1",
                "# 2 gp23 2 3 20.0 1",
                "</GasPipe>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    meas = [
        Measurement(1, "mp1", "GasNode", "gn1", "PRESSURE", 100.0, True, 30.0),
        Measurement(2, "mp3", "GasNode", "gn3", "PRESSURE", 100.0, True, 29.50),
        Measurement(3, "mq12", "GasPipe", "gp12", "FLOW_FROM", 100.0, True, 10.0),
        Measurement(4, "mq23", "GasPipe", "gp23", "FLOW_FROM", 100.0, True, 10.0),
    ]
    est = GasStateEstimator(
        load_gas_network_from_e_file(str(e_file)),
        measurements=meas,
        parameters=SE_PARAMS,
        flat_start=True,
    )
    est.estimate()
    assert est._mixed_active()
    pi_b, _ = est._pipe_law_parameters()
    f_b = est._pipe_flow_base()
    c = float(est.network.edge_conductance[0])
    # 精确构造 d_pu 恰高于 PIPE_LAW_RESTORE_MAX_STIFFNESS_PU 刀刃的势能差
    max_stiff = float(est.PIPE_LAW_RESTORE_MAX_STIFFNESS_PU)
    d_knife = (0.5 * c * pi_b / (f_b * (max_stiff * 1.0001))) ** 2
    x0 = est.initial_state(flat_start=False)
    x0[0] = 900.0
    x0[1] = 900.0 - d_knife
    x0[est.base_passive_flow] = -200.0  # 与经典流量 q_cl 显著背离

    # 1) 步首建立单向防跳崖锁：d_pu > max_stiff 且本构撕裂显著 -> 加入 _pipe_law_cliff_guard
    est._frozen_restore_mask = None
    est._pipe_law_cliff_guard = None
    est._update_pipe_law_restore_mask(x0)
    assert est._pipe_law_cliff_guard is not None
    assert bool(est._pipe_law_cliff_guard[0])

    # 2) 步内线搜索试探点跨过 d_pu = max_stiff 刀刃：防跳崖锁阻止硬切 True，流量绝不跳崖覆写
    d_cross = (0.5 * c * pi_b / (f_b * (max_stiff * 0.999))) ** 2
    x_cand = x0.copy()
    x_cand[1] = 900.0 - d_cross
    x_tied = est._apply_state_ties(x_cand.copy())
    assert abs(float(x_tied[est.base_passive_flow]) - (-200.0)) < 1e-12
    _, fl_cand, _ = est._flow_state_arrays(x_tied, need_derivative=False)
    assert abs(float(fl_cand[0]) - (-200.0)) < 1e-12

    # 3) 步间本构一致门控：本构未闭合时即便 d_pu 降至 0.8*max_stiff 仍留在防跳崖锁内；本构闭合后自动解锁切回 True
    d_safe = (0.5 * c * pi_b / (f_b * (max_stiff * 0.8))) ** 2
    x_safe = x0.copy()
    x_safe[1] = 900.0 - d_safe
    est._update_pipe_law_restore_mask(x_safe)
    assert est._pipe_law_cliff_guard is not None and bool(est._pipe_law_cliff_guard[0])

    q_cl_safe, d_cl_safe = est._classic_passive_flow_and_deriv(x_safe[: est.n_potential])
    x_safe[est.base_passive_flow] = float(q_cl_safe[0])
    est._update_pipe_law_restore_mask(x_safe)
    assert est._pipe_law_cliff_guard is None or not bool(est._pipe_law_cliff_guard[0])
    assert bool(est._pipe_law_restore_mask(q_cl_safe, d_cl_safe)[0])


def test_terminal_alm_projection_recomputes_baseline_under_frozen_mask(tmp_path: Path):
    """验证终端 ALM 投影在冻结混合列式恢复掩码后强制重算基线 ze0，不被旧缓存 res.z_est 干扰导致拒步。"""
    from lfcore.gas_lf import GasPowerFlowCalc, load_gas_network_from_e_file
    from secore.gas_se import GasStateEstimator

    e_file = tmp_path / "gas_alm_ze0.e"
    e_file.write_text(
        "\n".join(
            [
                "<GasMedium>",
                "@ density compressibility molar_mass temperature flow_factor",
                "# 0.8 1.0 0.018 288.15 1.0",
                "</GasMedium>",
                "<GasNode>",
                "@ idx name pressure run_stat",
                "# 1 gn1 25.0 1",
                "# 2 gn2 24.0 1",
                "# 3 gn3 23.0 1",
                "</GasNode>",
                "<GasSource>",
                "@ idx name node control_type pressure_set flow_set alpha flow_min flow_max run_stat",
                "# 1 gs1 1 PRESSURE 25.0 0.0 1.0 0.0 5000.0 1",
                "</GasSource>",
                "<GasLoad>",
                "@ idx name node flow_set run_stat",
                "# 1 gl3 3 40.0 1",
                "</GasLoad>",
                "<GasPipe>",
                "@ idx name i_node j_node conductance run_stat",
                "# 1 gp12 1 2 15.0 1",
                "# 2 gp23 2 3 15.0 1",
                "</GasPipe>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    lf = GasPowerFlowCalc(load_gas_network_from_e_file(str(e_file)), parameters=LF_PARAMS)
    assert lf.run() == 0
    p_true = np.asarray(lf.pressure, dtype=np.float64)
    q_true = np.asarray(lf.edge_flow, dtype=np.float64)
    meas = [
        Measurement(1, "mp1", "GasNode", "gn1", "PRESSURE", 100.0, True, float(p_true[0])),
        Measurement(2, "mp3", "GasNode", "gn3", "PRESSURE", 100.0, True, float(p_true[2])),
        Measurement(3, "mq12", "GasPipe", "gp12", "FLOW_FROM", 25.0, True, float(q_true[0])),
        Measurement(4, "mq23", "GasPipe", "gp23", "FLOW_FROM", 25.0, True, float(q_true[1])),
    ]
    est = GasStateEstimator(
        load_gas_network_from_e_file(str(e_file)),
        measurements=meas,
        parameters=SE_PARAMS,
        flat_start=True,
    )
    res = est.estimate()
    assert res.converged
    # 故意构造一个中间零注入略失衡且携带陈旧错配 z_est 缓存的状态，验证终端 ALM 能重算真实基线并闭合零注入
    res_dirty = res
    x_bad = res.x.copy()
    x_bad[1] += 2.5
    res_dirty.x = x_bad
    res_dirty.z_est = np.zeros_like(res.z_est)  # 注入陈旧错误缓存
    est._frozen_restore_mask = None
    res_proj = est._apply_terminal_conservation_projection(res_dirty)
    plan = est._get_compiled_meas_plan(est.active_measurements)
    zi_rows = np.asarray(plan.get("zi_rows", ()), dtype=np.int64)
    assert zi_rows.size > 0
    z_fin = est.evaluate(res_proj.x)
    assert float(np.max(np.abs(z_fin[zi_rows]))) < 1.0e-4


def test_alm_filter_excludes_nominal_high_weight_pipe_law_rows():
    """验证 ALM 滤子 real_obj_mask 排除名义权重 1e8 的 PIPE_LAW 软约束虚拟行，避免误杀有效零注入闭合步。"""
    from scipy.sparse import csc_matrix
    from secore.se_math import run_equilibrated_alm_manifold_projection

    # 2 状态 (x0, x1)，3 行：
    # row 0: 真实量测 x0 = 1.0 (w = 100.0)
    # row 1: 名义高权虚拟行 (w = 1e8)，当 x1 移动闭合等式时产生较大标称加权增量
    # row 2: 零注入等式 x0 - x1 = 0 (w = 2.5e5)
    H_const = csc_matrix(np.array([[1.0, 0.0], [0.0, 1.0], [1.0, -1.0]], dtype=np.float64))
    z_target = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    w_base = np.array([100.0, 1.0e8, 2.5e5], dtype=np.float64)

    def _eval(xv: np.ndarray):
        ze = np.asarray(H_const @ xv, dtype=np.float64).ravel()
        return ze, z_target - ze

    x0 = np.array([1.0, 0.0], dtype=np.float64)
    ze0, r0 = _eval(x0)
    x_p, _, r_p, did_p, fin_err = run_equilibrated_alm_manifold_projection(
        x0,
        ze0,
        r0,
        w_base,
        np.array([2], dtype=np.int64),
        evaluate_fn=_eval,
        jacobian_fn=lambda _xv: H_const,
        tol_eq=1.0e-6,
        gamma=5.0e3,
        max_outer=4,
        max_inner=3,
    )
    assert did_p
    assert fin_err < 1.0e-4
    assert abs(float(x_p[0] - x_p[1])) < 1.0e-4
    assert abs(float(r_p[2])) < 1.0e-4




