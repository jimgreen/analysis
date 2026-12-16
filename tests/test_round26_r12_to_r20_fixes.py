# -*- coding: utf-8 -*-
"""第 26 轮（R12/13/14/19/20 五轮综合验证）三项治本修复回归单元测试。

覆盖：
1. 定功率电制热耦合热源出口温升超过 325°C 时不被人为截断，无噪全可观平启动与潮流精确一致；
2. 逐约束自适应增罚 + 单调进展延展 ALM 投影可压制高权软本构反拉，将高初始违背度零注入精确闭合至 <= 1e-5；
3. 交直流混联未收敛掩蔽态在退出 BDR 前自动收敛恢复并重入 BDR，根治强粗差全量漏删。
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix

from algorithm_parameters import PowerFlowParameters, StateEstimationParameters
from lfcore.hybrid_lf import HybridPowerFlowCalc
from model.meas_model import Measurement
from secore.hybrid_se import HybridStateEstimator
from secore.se_math import run_equilibrated_alm_manifold_projection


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
    from model.ac_array_model import BUS_COLS

    ac = lf.ac_calc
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


def test_e2heat_high_temp_rise_above_325C_matches_power_flow_exactly(tmp_path: Path):
    """验证定功率电制热出口理论温度超过 325°C（约 400°C）时不被盒约束钳位，无噪平启动回水温度零偏差。"""
    e_file = tmp_path / "ac_heat_gt325C.e"
    m_file = tmp_path / "ac_heat_gt325C.meas"
    # 定功率电负荷 1.6 MW, 效率 0.9 -> Q = 1440 kW; 耦合小支路流量 1.0 kg/s -> dT = 1440/4.186 = 344°C
    # 回水约 55°C -> 出口理论温度约 399°C > 旧硬上界 325°C；主源 59 kg/s @ 95°C 混入后节点供水约 100°C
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
                "# 1 ld2 2 1.6 1.0 0.0 0.0 0.3 1.0 0.0 0.0 1",
                "</ACLoad>",
                "<HeatMedium>",
                "@ density heat_capacity ambient_temperature temperature flow_factor",
                "# 998.0 4.186 15.0 353.15 1.0",
                "</HeatMedium>",
                "<HeatNode>",
                "@ idx name pressure temperature supply_temperature return_temperature run_stat",
                "# 1 hn1 10.0 95.0 95.0 55.0 1",
                "# 2 hn2 9.5 92.0 92.0 55.0 1",
                "# 3 hn3 9.0 88.0 88.0 55.0 1",
                "</HeatNode>",
                "<HeatSource>",
                "@ idx name node control_type pressure_set flow_set supply_temperature run_stat",
                "# 1 hs1 1 PRESSURE 10.0 0.0 95.0 1",
                "# 2 hs2 2 FLOW 0.0 1.0 95.0 1",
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
                "# 1 e2h1 1 2 P 0.90 1",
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
        Measurement(11, "mhtr1", "HeatNode", "hn1", "T_RETURN", 14.8, True, float(h_tr[0])),
        Measurement(12, "mhtr2", "HeatNode", "hn2", "T_RETURN", 14.8, True, float(h_tr[1])),
        Measurement(13, "mhtr3", "HeatNode", "hn3", "T_RETURN", 14.8, True, float(h_tr[2])),
        Measurement(14, "mhq12", "HeatPipe", "hp12", "FLOW_FROM", 25.0, True, float(h_q[0])),
        Measurement(15, "mhq23", "HeatPipe", "hp23", "FLOW_FROM", 25.0, True, float(h_q[1])),
    ]
    _write_meas_file(m_file, meas)

    est = HybridStateEstimator(e_file, m_file, parameters=SE_PARAMS, flat_start=True)
    est.prepare()
    _, cpl_hi = est._multi_energy_coupling_temp_bounds
    assert cpl_hi >= 500.0

    se_out = est.run(result_mode="summary", remove_bad_data=True, verbose=False)
    assert se_out is not None
    res = est.multi_energy_estimate_result
    assert res.converged
    assert len(est.removed_bad_data or []) == 0

    h_est = est.fluid_estimators["heat"]
    h_sl = est.fluid_state_slices["heat"]
    hx = res.x[h_sl]
    tr_est = hx[h_est.base_temperature : h_est.base_enthalpy][h_est.network.return_temperature_state_by_node]
    ts_est = hx[h_est.base_temperature : h_est.base_enthalpy][: len(h_est.network.nodes)]
    assert float(np.max(np.abs(tr_est - h_tr))) < 1e-3
    assert float(np.max(np.abs(ts_est - h_ts))) < 1e-3
    cpl_sl = est.multi_energy_coupling_state_slice
    assert float(res.x[cpl_sl.start]) > 380.0


def test_alm_per_constraint_adaptive_penalty_overcomes_high_weight_soft_pipe_law():
    """验证逐约束自适应增罚 + 单调进展延展 ALM 可克服名义 1e8 软本构反拉，精确闭合零注入等式。"""
    # 模拟混合列式压力-流量串联链：x = [p1, p2, q1, q2]
    # 含名义权重 1e8 的软本构行（耦合压差与极小流量导数）以及 1e5 级流量零注入等式 q1 - q2 = 0，
    # 且初始违背度高达 120.0（受单步 trust_radius_pu=0.35 约束需要超过基础 max_outer=4 步才能完全闭合）。
    z_meas = np.array([100.0, 99.9, 0.0, 0.0, 0.0], dtype=np.float64)
    w_base = np.array([10.0, 10.0, 1.0e8, 1.0e8, 5.0e4], dtype=np.float64)
    eq_rows = np.array([4], dtype=np.int64)
    state_scales = np.array([100.0, 100.0, 50.0, 50.0], dtype=np.float64)

    def eval_fn(x: np.ndarray):
        p1, p2, q1, q2 = float(x[0]), float(x[1]), float(x[2]), float(x[3])
        # 两段弱非线性软本构行 + 严格流量零注入行
        r_pipe1 = (p1 - p2) - 1.0e-5 * abs(q1) * q1 - 0.1
        r_pipe2 = (p2 - 99.8) - 1.0e-5 * abs(q2) * q2 - 0.1
        z_est = np.array([p1, p2, r_pipe1, r_pipe2, q1 - q2], dtype=np.float64)
        return z_est, z_meas - z_est

    def jac_fn(x: np.ndarray):
        q1, q2 = float(x[2]), float(x[3])
        H = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [1.0, -1.0, -2.0e-5 * abs(q1), 0.0],
                [0.0, 1.0, 0.0, -2.0e-5 * abs(q2)],
                [0.0, 0.0, 1.0, -1.0],
            ],
            dtype=np.float64,
        )
        return csr_matrix(H)

    x0 = np.array([100.0, 99.9, 120.0, 0.0], dtype=np.float64)
    ze0, r0 = eval_fn(x0)
    x_out, _, r_out, updated, eq_after = run_equilibrated_alm_manifold_projection(
        x0,
        ze0,
        r0,
        w_base,
        eq_rows,
        evaluate_fn=eval_fn,
        jacobian_fn=jac_fn,
        state_scales=state_scales,
        tol_eq=1.0e-6,
        gamma=5000.0,
        max_outer=4,
        max_inner=2,
        trust_radius_pu=0.35,
    )
    assert updated
    assert abs(float(r_out[4])) < 1.0e-5
    assert eq_after < 1.0e-5
    assert np.all(np.isfinite(x_out))


def test_hybrid_unconverged_bdr_recovery_reenters_bdr(tmp_path: Path, monkeypatch):
    """验证交直流混联在前期未收敛态返回空候选时，退出 BDR 前触发无截断恢复收敛并重入 BDR 剔除强粗差。"""
    e_file = tmp_path / "hyb_bdr_recovery.e"
    m_file = tmp_path / "hyb_bdr_recovery.meas"
    e_file.write_text(
        "\n".join(
            [
                "<Model>",
                "@ name p_base u_unit p_unit i_unit",
                "# case 100.0 kV MW kA",
                "</Model>",
                "<ACNode>",
                "@ idx name vbase v_init a_init v_min v_max island run_stat",
                "# 1 ac1 110.0 112.0 0.0 90.0 130.0 1 1",
                "# 2 ac2 110.0 110.0 0.0 90.0 130.0 1 1",
                "# 3 ac3 110.0 110.0 0.0 90.0 130.0 1 1",
                "</ACNode>",
                "<ACBranch>",
                "@ idx name i_node j_node r x b run_stat",
                "# 1 br12 1 2 0.005 0.025 0.0 1",
                "# 2 br23 2 3 0.005 0.025 0.0 1",
                "# 3 br13 1 3 0.008 0.035 0.0 1",
                "</ACBranch>",
                "<ACGenerator>",
                "@ idx name node control_type p_set q_set v_set alpha run_stat",
                "# 1 g1 1 SLACK 0.0 0.0 112.0 1.0 1",
                "</ACGenerator>",
                "<ACLoad>",
                "@ idx name node pbase pv0 pv1 pv2 qbase qv0 qv1 qv2 run_stat",
                "# 1 ld3 3 25.0 1.0 0.0 0.0 8.0 1.0 0.0 0.0 1",
                "</ACLoad>",
                "<DCNode>",
                "@ idx name vbase v_init v_min v_max island run_stat",
                "# 1 dc1 200.0 200.0 160.0 240.0 1 1",
                "# 2 dc2 200.0 198.0 160.0 240.0 1 1",
                "</DCNode>",
                "<DCBranch>",
                "@ idx name i_node j_node r run_stat",
                "# 1 dbr12 1 2 0.015 1",
                "</DCBranch>",
                "<DCLoad>",
                "@ idx name node pbase pv0 pv1 pv2 run_stat",
                "# 1 dld2 2 12.0 1.0 0.0 0.0 1",
                "</DCLoad>",
                "<DCACConverter>",
                "@ idx name ac_node dc_node r1 r2 ac_control_type dc_control_type p_ac_set p_dc_set q_ac_set v_ac_set v_dc_set run_stat",
                "# 1 vsc1 2 1 0.005 0.005 PQ V 0.0 0.0 0.0 110.0 200.0 1",
                "</DCACConverter>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    lf = HybridPowerFlowCalc.from_file_fast(e_file, parameters=LF_PARAMS, verbose=False)
    lf.prepare()
    assert lf.run(result_mode="array") == 0

    ac = lf.ac_calc
    dc = lf.dc_calc
    from model.ac_array_model import BUS_COLS
    bus_res = ac.result["bus"][ac.active_bus_rows]
    ac_v = np.asarray(bus_res[:, BUS_COLS["voltage"]], dtype=np.float64) * np.asarray(ac.ppc_node_vbase, dtype=np.float64)
    dc_vm = np.asarray(dc.result["bus"][:, 2], dtype=np.float64)
    dc_v = dc_vm * np.asarray(dc.result["bus"][:, 1], dtype=np.float64)
    vc = np.asarray(bus_res[:, BUS_COLS["voltage"]], dtype=np.float64) * np.exp(1j * np.asarray(bus_res[:, BUS_COLS["angle"]], dtype=np.float64))
    s_base = float(ac.ppc["base"]["p_base"])

    meas: list[Measurement] = [
        Measurement(1, "mv_ac1", "ACNode", "ac1", "V", 100.0, True, float(ac_v[0])),
        Measurement(2, "mv_ac2", "ACNode", "ac2", "V", 100.0, True, float(ac_v[1])),
        Measurement(3, "mv_ac3", "ACNode", "ac3", "V", 100.0, True, float(ac_v[2])),
        Measurement(4, "mv_dc1", "DCNode", "dc1", "V", 100.0, True, float(dc_v[0])),
        Measurement(5, "mv_dc2", "DCNode", "dc2", "V", 100.0, True, float(dc_v[1])),
    ]
    mid = 6
    for k, bname in enumerate(("br12", "br23", "br13")):
        bi, bj = int(ac.branch_i[k]), int(ac.branch_j[k])
        i_f = ac.branch_yff[k] * vc[bi] + ac.branch_yft[k] * vc[bj]
        i_t = ac.branch_ytf[k] * vc[bi] + ac.branch_ytt[k] * vc[bj]
        s_f = vc[bi] * np.conj(i_f) * s_base
        s_t = vc[bj] * np.conj(i_t) * s_base
        # 在 br12 首端有功功率上注入显性强粗差 (+40 MW，权重 1000 对应 sigma=3.16 MW -> >10 sigma)
        p_f_val = float(np.real(s_f)) + (40.0 if bname == "br12" else 0.0)
        meas.append(Measurement(mid, f"mp_f_{bname}", "ACBranch", bname, "P_FROM", 1000.0, True, p_f_val))
        mid += 1
        meas.append(Measurement(mid, f"mq_f_{bname}", "ACBranch", bname, "Q_FROM", 1000.0, True, float(np.imag(s_f))))
        mid += 1
        meas.append(Measurement(mid, f"mp_t_{bname}", "ACBranch", bname, "P_TO", 1000.0, True, float(np.real(s_t))))
        mid += 1
        meas.append(Measurement(mid, f"mq_t_{bname}", "ACBranch", bname, "Q_TO", 1000.0, True, float(np.imag(s_t))))
        mid += 1
    dc_p12 = float(dc_vm[0] * (dc_vm[0] - dc_vm[1]) / 0.015 * s_base)
    dc_p21 = float(dc_vm[1] * (dc_vm[1] - dc_vm[0]) / 0.015 * s_base)
    meas.append(Measurement(mid, "mdp_f", "DCBranch", "dbr12", "P_FROM", 1000.0, True, dc_p12))
    meas.append(Measurement(mid + 1, "mdp_t", "DCBranch", "dbr12", "P_TO", 1000.0, True, dc_p21))
    _write_meas_file(m_file, meas)

    est = HybridStateEstimator(e_file, m_file, parameters=SE_PARAMS, flat_start=True)
    est.prepare()

    # 模拟前 2 次带截断求解未收敛（复现 cap=28 与 cap=36 均未收敛且未收敛态掩蔽坏数据的场景），第 3 次无截断恢复收敛
    orig_estimate = est.estimate
    orig_identify = est.identify_bad_data
    est_calls = {"n": 0}

    def _masked_first_estimate(*args, **kwargs):
        res = orig_estimate(*args, **kwargs)
        est_calls["n"] += 1
        if est_calls["n"] <= 2:
            res.converged = False
            res._iter_capped = True
        return res

    def _masked_unconv_identify(res, threshold=None):
        if not bool(getattr(res, "converged", False)):
            n_r = int(res.residual.size) if res.residual is not None else 0
            return [], np.zeros(n_r, dtype=np.float64)
        return orig_identify(res, threshold)

    monkeypatch.setattr(est, "estimate", _masked_first_estimate)
    monkeypatch.setattr(est, "identify_bad_data", _masked_unconv_identify)

    se_out = est.run(result_mode="summary", remove_bad_data=True, verbose=False)
    assert se_out is not None
    assert est.estimate_result.converged
    rem_ids = {int(it.measurement.idx) for it in (est.removed_bad_data or [])}
    assert 6 in rem_ids
    assert est_calls["n"] >= 3


def test_alm_trust_region_anti_windup_prevents_zero_crossing_overshoot():
    """验证信赖域截断爬行期 ALM 对偶抗饱和（Anti-Windup）避免历史乘子蓄积引发跨零反向过冲。"""
    # 初始违背度高达 250.0，state_scales=10.0、trust_radius_pu=0.35 限制每内步最大位移 3.5，
    # 必须经历多轮外步截断爬行后才跨越零点，复现 U030 30k 气网的对偶积分饱和场景。
    z_meas = np.array([10.0, 0.0], dtype=np.float64)
    w_base = np.array([1.0, 2.5e5], dtype=np.float64)
    eq_rows = np.array([1], dtype=np.int64)
    state_scales = np.array([10.0, 10.0], dtype=np.float64)

    def eval_fn(x: np.ndarray):
        z_est = np.array([float(x[0]), float(x[0] - x[1])], dtype=np.float64)
        return z_est, z_meas - z_est

    def jac_fn(_x: np.ndarray):
        return csr_matrix(np.array([[1.0, 0.0], [1.0, -1.0]], dtype=np.float64))

    x0 = np.array([260.0, 10.0], dtype=np.float64)
    ze0, r0 = eval_fn(x0)
    x_out, _, r_out, updated, eq_after = run_equilibrated_alm_manifold_projection(
        x0,
        ze0,
        r0,
        w_base,
        eq_rows,
        evaluate_fn=eval_fn,
        jacobian_fn=jac_fn,
        state_scales=state_scales,
        tol_eq=1.0e-6,
        gamma=5000.0,
        max_outer=6,
        max_inner=4,
        trust_radius_pu=0.35,
    )
    assert updated
    assert abs(float(r_out[1])) < 1.0e-6
    assert eq_after < 1.0e-6
    assert np.all(np.isfinite(x_out))

