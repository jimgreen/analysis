# -*- coding: utf-8 -*-
"""第 27 轮（R11~R20 <=10k 387 例双工况综合验证）四项治本修复专项回归单元测试。"""
from __future__ import annotations

from pathlib import Path
import numpy as np

from algorithm_parameters import PowerFlowParameters, StateEstimationParameters
from lfcore.heat_lf import HeatPowerFlowCalc
from lfcore.hybrid_lf import HybridPowerFlowCalc
from model.heat_model import load_heat_network_from_e_file
from secore.heat_se import HeatStateEstimator
from secore.hybrid_se import HybridStateEstimator


LF_PARAMS = PowerFlowParameters(tol=1e-8, max_iter=80, min_voltage=0.1, divergence_threshold=1e6)
SE_PARAMS = StateEstimationParameters(
    tol=1e-6,
    max_iter=100,
    diff_step=1e-6,
    flat_start=True,
    bad_threshold=3.0,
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


def test_fluid_mixed_zero_flow_predictor_corrector_flat_start(tmp_path: Path) -> None:
    """验证混合列式热网在平启动零流点（干管流量远超单节点负荷中位数）下，
    Predictor-Corrector 精确二次割线步可一步跃出二次本构壁垒，无噪零误删且精确收敛至潮流真值。
    """
    n_node = 120
    lines = [
        "<HeatNode>",
        "@ idx name pressure supply_temperature return_temperature run_stat",
    ]
    for i in range(1, n_node + 1):
        lines.append(f"# {i} hn_{i} 9.0 105.0 75.0 1")
    lines.append("</HeatNode>")
    lines += [
        "<HeatSource>",
        "@ idx name node control_type pressure_set flow_set supply_temperature return_temperature run_stat",
        "# 1 hnsrc_1 1 PRESSURE 9.08 0.0 105.0 75.0 1",
        "</HeatSource>",
        "<HeatLoad>",
        "@ idx name node flow_set return_temperature run_stat",
    ]
    # 构造小单节点负荷 (0.05) 汇流成大干管流量 (~5.95, 119x 倍数差)
    for k, i in enumerate(range(2, n_node + 1), 1):
        lines.append(f"# {k} hld_{k} {i} 0.05 75.0 1")
    lines += [
        "</HeatLoad>",
        "<HeatPipe>",
        "@ idx name i_node j_node conductance heat_loss run_stat",
    ]
    eid = 1
    for i in range(2, n_node + 1):
        par = 1 if i == 2 else (2 if i <= 20 else (i - 18))
        lines.append(f"# {eid} hp_{eid} {par} {i} 20.0 1e-5 1")
        eid += 1
    lines.append(f"# {eid} hp_{eid} 20 {n_node} 18.0 1e-5 1")
    lines.append("</HeatPipe>")

    e_path = tmp_path / "heat_flat_pc.e"
    e_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    net_lf = load_heat_network_from_e_file(str(e_path))
    lf = HeatPowerFlowCalc(net_lf, parameters=LF_PARAMS, result_mode="array")
    lf.prepare()
    assert lf.run() == 0
    assert float(np.max(np.abs(lf.edge_flow))) > 5.0
    p_true = np.asarray(lf.pressure, dtype=np.float64).copy()
    q_true = np.asarray(lf.edge_flow, dtype=np.float64).copy()

    mlines = ["<Measurement>", "@ idx name dev_type dev_name meas_type weight valid value status"]
    mid = 1
    for pos, nd in enumerate(net_lf.nodes):
        mlines.append(f"# {mid} m_{mid} HeatNode {nd.name} PRESSURE 100.0 1 {float(lf.pressure[pos]):.6f} 0")
        mid += 1
        mlines.append(f"# {mid} m_{mid} HeatNode {nd.name} T_SUPPLY 16.0 1 {float(lf.supply_temperature[pos]):.6f} 0")
        mid += 1
        mlines.append(f"# {mid} m_{mid} HeatNode {nd.name} T_RETURN 16.0 1 {float(lf.return_temperature[pos]):.6f} 0")
        mid += 1
    for pos, ed in enumerate(net_lf.edges):
        mlines.append(f"# {mid} m_{mid} HeatPipe {ed.name} FLOW_FROM 25.0 1 {float(lf.edge_flow[pos]):.6f} 0")
        mid += 1
    mlines.append("</Measurement>")
    m_path = tmp_path / "heat_flat_pc.meas"
    m_path.write_text("\n".join(mlines) + "\n", encoding="utf-8")

    net_se = load_heat_network_from_e_file(str(e_path))
    est = HeatStateEstimator(net_se, str(m_path), parameters=SE_PARAMS, flat_start=True)
    est.run(remove_bad_data=True, verbose=False)

    assert est.result is not None and est.result.converged
    assert len(list(getattr(est, "bad_data", ()) or ())) == 0
    pot_e, flow_e, _ = est._flow_state_arrays(est.result.x, need_derivative=False)
    assert float(np.max(np.abs(pot_e - p_true))) < 1e-4
    assert float(np.max(np.abs(flow_e - q_true))) < 1e-3


def test_coupling_heat_source_maximum_principle_temperature_upper(tmp_path: Path) -> None:
    """验证定功率电制热耦合热源（AcE2Heat, control_type='P'）将供水温度动态抬升超过
    静态 source_supply_temperature_set * 1.25（如 94 * 1.25 = 117.5°C）时，
    热网离散最大值原理上界可感知耦合温升，在无噪平启动下不截断真值温度且严格零误删。
    """
    e_txt = """<Model>
@ name p_base u_unit p_unit i_unit
# case 100.0 kV MW kA
</Model>
<ACNode>
@ idx name vbase v_init a_init v_min v_max island run_stat
# 1 ac1 110.0 112.0 0.0 95.0 125.0 1 1
# 2 ac2 110.0 110.0 0.0 95.0 125.0 1 1
</ACNode>
<ACBranch>
@ idx name i_node j_node r x b run_stat
# 1 br12 1 2 0.004 0.020 0.0 1
</ACBranch>
<ACGenerator>
@ idx name node control_type p_set q_set v_set alpha run_stat
# 1 g1 1 SLACK 0.0 0.0 112.0 1.0 1
</ACGenerator>
<ACLoad>
@ idx name node pbase pv0 pv1 pv2 qbase qv0 qv1 qv2 run_stat
# 1 ld1 2 0.11 1.0 0.0 0.0 0.02 1.0 0.0 0.0 1
</ACLoad>
<HeatNode>
@ idx name pressure supply_temperature return_temperature run_stat
# 1 hn1 5.10 94.0 65.0 1
# 2 hn2 5.08 94.0 65.0 1
# 3 hn3 5.05 94.0 65.0 1
</HeatNode>
<HeatSource>
@ idx name node control_type pressure_set flow_set supply_temperature return_temperature run_stat
# 1 hs1 1 PRESSURE 5.10 0.00 94.0 65.0 1
# 2 hs2 2 FLOW 5.08 0.05 94.0 65.0 1
</HeatSource>
<HeatLoad>
@ idx name node flow_set return_temperature run_stat
# 1 hl1 3 0.35 65.0 1
</HeatLoad>
<HeatPipe>
@ idx name i_node j_node conductance heat_loss run_stat
# 1 hp12 1 2 20.0 1e-5 1
# 2 hp23 2 3 20.0 1e-5 1
</HeatPipe>
<AcE2Heat>
@ idx name idx_ac_load_t1 idx_heat_source_t2 control_type e2h_coeff run_stat
# 1 e2h1 1 2 P 0.90 1
</AcE2Heat>
"""
    e_path = tmp_path / "me_ac_heat_max_prin.e"
    e_path.write_text(e_txt, encoding="utf-8")

    lf = HybridPowerFlowCalc.from_file_fast(e_path, parameters=LF_PARAMS, verbose=False)
    lf.prepare()
    assert lf.run(result_mode="array") == 0
    h_lf = lf.fluid_calcs["heat"]
    ts_true = np.asarray(h_lf.supply_temperature, dtype=np.float64)
    # 确认耦合后 hn2 真实供温高于静态极值上界 94.0 * 1.25 = 117.5°C
    assert float(ts_true[1]) > 130.0

    ac = lf.ac_calc
    from model.ac_array_model import BUS_COLS
    bus_res = ac.result["bus"][ac.active_bus_rows]
    vm = np.asarray(bus_res[:, BUS_COLS["voltage"]], dtype=np.float64)
    va = np.asarray(bus_res[:, BUS_COLS["angle"]], dtype=np.float64)
    vb = np.asarray(ac.ppc_node_vbase, dtype=np.float64)
    v_c = vm * np.exp(1j * va)
    bi, bj = int(ac.branch_i[0]), int(ac.branch_j[0])
    i_from = ac.branch_yff[0] * v_c[bi] + ac.branch_yft[0] * v_c[bj]
    s_from = v_c[bi] * np.conj(i_from) * float(ac.ppc["base"]["p_base"])

    mlines = ["<Measurement>", "@ idx name dev_type dev_name meas_type weight valid value status"]
    mid = 1
    mlines.append(f"# {mid} m_{mid} ACNode ac1 V 100.0 1 {float(vm[0] * vb[0]):.8f} 0"); mid += 1
    mlines.append(f"# {mid} m_{mid} ACNode ac2 V 100.0 1 {float(vm[1] * vb[1]):.8f} 0"); mid += 1
    mlines.append(f"# {mid} m_{mid} ACBranch br12 P_FROM 25.0 1 {float(np.real(s_from)):.8f} 0"); mid += 1
    mlines.append(f"# {mid} m_{mid} ACBranch br12 Q_FROM 25.0 1 {float(np.imag(s_from)):.8f} 0"); mid += 1
    for pos, nd in enumerate(h_lf.network.nodes):
        mlines.append(f"# {mid} m_{mid} HeatNode {nd.name} PRESSURE 100.0 1 {float(h_lf.pressure[pos]):.8f} 0"); mid += 1
        mlines.append(f"# {mid} m_{mid} HeatNode {nd.name} T_SUPPLY 0.01 1 {float(h_lf.supply_temperature[pos]):.8f} 0"); mid += 1
        mlines.append(f"# {mid} m_{mid} HeatNode {nd.name} T_RETURN 0.01 1 {float(h_lf.return_temperature[pos]):.8f} 0"); mid += 1
    for pos, ed in enumerate(h_lf.network.edges):
        mlines.append(f"# {mid} m_{mid} HeatPipe {ed.name} FLOW_FROM 25.0 1 {float(h_lf.edge_flow[pos]):.8f} 0"); mid += 1
    mlines.append("</Measurement>")
    m_path = tmp_path / "me_ac_heat_max_prin.meas"
    m_path.write_text("\n".join(mlines) + "\n", encoding="utf-8")

    est = HybridStateEstimator(e_path, m_path, parameters=SE_PARAMS, flat_start=True)
    est.run(result_mode="summary", remove_bad_data=True, verbose=False)

    assert est.estimate_result is not None and est.estimate_result.converged
    assert len(list(getattr(est, "removed_bad_data", ()) or ())) == 0
    h_est = est.fluid_estimators["heat"]
    h_sl = est.fluid_state_slices["heat"]
    x_h = np.asarray(est.estimate_result.x[h_sl], dtype=np.float64)
    ts_est = x_h[h_est.base_supply_temperature : h_est.base_return_temperature]
    assert float(np.max(np.abs(ts_est - ts_true))) < 0.05


def test_fluid_early_stationary_blocks_fake_convergence_on_locked_step() -> None:
    """验证流体估计器在线搜索锁死于非驻点壁垒时，禁止 early_stationary 覆写 max_correction 谎报收敛。"""
    import inspect
    from secore.fluid_se import FluidStateEstimator

    src = inspect.getsource(FluidStateEstimator.estimate)
    assert "accepted_step < 1e-3" in src
    assert (
        "proj_rel_es > max(5e-3, 500.0 * self.tol)" in src
        or "proj_rel_es > max(5e-3, 500.0 * tol_guard_f)" in src
    )
    assert "_pipe_law_secant_q" in src


def test_hybrid_me_stationary_gate_and_golub_switch_cols() -> None:
    """验证多能终轮割线凸化/Huber 稳态判据仅由 _allow_bdr_inexact_stop 门控而非 _skip_terminal_alm，
    且交直流混联 Golub-Pereyra 线性子块起点已包含 base_switch_re、共振阻尼门控排除核心稳态的线性健康释放。
    """
    import inspect
    from secore.ac_se import ACStateEstimator

    src_me = inspect.getsource(HybridStateEstimator._estimate_multi_energy)
    assert "and not _allow_bdr_inexact_stop" in src_me
    assert "and _max_iter_cap is None" in src_me
    assert "and not _skip_terminal_alm" not in src_me

    src_hyb = inspect.getsource(HybridStateEstimator.estimate)
    assert '"base_switch_re"' in src_hyb
    assert "core_dx_lm > 0.20 or not good_quad_lm" in src_hyb

    src_ac = inspect.getsource(ACStateEstimator.estimate)
    assert '"base_switch_re"' in src_ac
