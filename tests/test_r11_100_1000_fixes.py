"""第十一轮（100~1000 节点异构退化模型压测）三维代码完善专项回归测试。"""

from __future__ import annotations

from pathlib import Path
import numpy as np

from algorithm_parameters import (
    PowerFlowParameters,
    StateEstimationParameters,
    resolve_adaptive_bad_data_caps,
    resolve_severe_bad_data_burst_caps,
)
from lfcore.heat_lf import HeatPowerFlowCalc
from lfcore.steam_lf import SteamPowerFlowCalc
from lfcore.dc_lf import DCPowerFlowCalc
from lfcore.ac_lf import ACPowerFlowCalc
from lfcore.hybrid_lf import HybridPowerFlowCalc
from model.heat_model import load_heat_network_from_e_file
from model.steam_model import load_steam_network_from_e_file
from model.meas_model import (
    MEAS_STATUS_PSEUDO,
    Measurement,
)
from secore.ac_se import ACStateEstimator
from secore.dc_se import DCStateEstimator
from secore.heat_se import HeatStateEstimator
from secore.steam_se import SteamStateEstimator
from secore.se_math import (
    compute_adaptive_bad_threshold,
    compute_normalized_residuals_for_bad_data,
)

LF_PARAMS = PowerFlowParameters(tol=1e-9, max_iter=60, min_voltage=0.1, divergence_threshold=1e6)
SE_BASE = StateEstimationParameters(
    tol=1e-6,
    max_iter=50,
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
    power_flow_max_iter=50,
    power_flow_min_voltage=0.1,
)


def test_thermal_and_steam_upwind_mixing_jacobian_and_node_only_bdr(tmp_path: Path):
    """验证热网/蒸汽网节点迎风混合守恒流形的解析雅可比精度，以及仅靠节点测点识别温度/比焓粗差并恢复盲区真值。"""
    # 1. 热网 6 节点树状/汇流网络（仅配置节点压力、节点供/回水温与管道流量，无任何 TS_FROM/TO 冗余边测点）
    heat_e = tmp_path / "heat6.e"
    heat_e.write_text(
        "\n".join(
            [
                "<HeatMedium>",
                "@ density heat_capacity ambient_temperature temperature flow_factor",
                "# 998.0 4.186 15.0 353.15 1.0",
                "</HeatMedium>",
                "<HeatNode>",
                "@ idx name pressure temperature supply_temperature return_temperature run_stat",
                "# 1 hn1 12.0 95.0 95.0 55.0 1",
                "# 2 hn2 11.8 60.0 60.0 40.0 1",
                "# 3 hn3 11.5 60.0 60.0 40.0 1",
                "# 4 hn4 11.2 60.0 60.0 40.0 1",
                "# 5 hn5 11.0 60.0 60.0 40.0 1",
                "# 6 hn6 10.8 60.0 60.0 40.0 1",
                "</HeatNode>",
                "<HeatSource>",
                "@ idx name node control_type pressure_set flow_set supply_temperature run_stat",
                "# 1 hsrc 1 PRESSURE 12.0 0.0 95.0 1",
                "</HeatSource>",
                "<HeatLoad>",
                "@ idx name node flow_set return_temperature run_stat",
                "# 1 hld5 5 1.2 52.0 1",
                "# 2 hld6 6 1.0 50.0 1",
                "</HeatLoad>",
                "<HeatPipe>",
                "@ idx name i_node j_node conductance heat_loss run_stat",
                "# 1 hp12 1 2 4.0 0.02 1",
                "# 2 hp23 2 3 4.0 0.02 1",
                "# 3 hp34 3 4 4.0 0.02 1",
                "# 4 hp45 4 5 3.5 0.02 1",
                "# 5 hp46 4 6 3.5 0.02 1",
                "</HeatPipe>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    net_lf = load_heat_network_from_e_file(str(heat_e))
    lf = HeatPowerFlowCalc(net_lf, parameters=LF_PARAMS)
    assert lf.run() == 0
    ts_true = np.asarray(lf.supply_temperature, dtype=np.float64).copy()
    tr_true = np.asarray(lf.return_temperature, dtype=np.float64).copy()
    p_true = np.asarray(lf.pressure, dtype=np.float64).copy()
    q_true = np.asarray(lf.edge_flow, dtype=np.float64).copy()

    # 构造测点：节点 3 供水温度注入极端粗差(+85°C)，节点 6 供水温度设为盲区(不给测点，模型初值偏置为 60°C)
    meas = []
    mid = 1
    for idx_n in range(6):
        meas.append(Measurement(mid, f"mp{idx_n+1}", "HeatNode", f"hn{idx_n+1}", "PRESSURE", 100.0, True, float(p_true[idx_n])))
        mid += 1
    for idx_e in range(5):
        meas.append(Measurement(mid, f"mq{idx_e+1}", "HeatPipe", f"hp{['12','23','34','45','46'][idx_e]}", "FLOW_FROM", 100.0, True, float(q_true[idx_e])))
        mid += 1
    bad_ts_mid = -1
    for idx_n in range(5):  # 节点 6 盲区无 T_SUPPLY 测点
        val_ts = float(ts_true[idx_n]) + (85.0 if idx_n == 2 else 0.0)
        if idx_n == 2:
            bad_ts_mid = mid
        meas.append(Measurement(mid, f"mts{idx_n+1}", "HeatNode", f"hn{idx_n+1}", "T_SUPPLY", 25.0, True, val_ts))
        mid += 1
    for idx_n in range(6):
        meas.append(Measurement(mid, f"mtr{idx_n+1}", "HeatNode", f"hn{idx_n+1}", "T_RETURN", 25.0, True, float(tr_true[idx_n])))
        mid += 1

    net_se = load_heat_network_from_e_file(str(heat_e))
    est = HeatStateEstimator(
        net_se,
        measurements=meas,
        parameters=SE_BASE.with_overrides(tol=1e-7, max_iter=60, bad_threshold=3.5),
        flat_start=True,
    )
    obs = est.analyze_observability(add_pseudo=True)
    assert obs.observable

    # 校验含 TS_BALANCE / TR_BALANCE 后的解析雅可比与中心有限差分严格一致
    x_chk = est.initial_state(flat_start=False).copy()
    x_chk[:6] = np.linspace(150.0, 110.0, 6)  # 确保正流量态各管道迎风活跃
    H_an = est.jacobian_sparse(x_chk).toarray()
    eps = 1e-6
    for c in range(est.state_count):
        xp, xm = x_chk.copy(), x_chk.copy()
        xp[c] += eps
        xm[c] -= eps
        fd = (est.evaluate(xp) - est.evaluate(xm)) / (2.0 * eps)
        assert np.allclose(H_an[:, c], fd, rtol=1e-4, atol=1e-5), f"Heat mixing jacobian mismatch at col {c}"

    # 验证节点 3 的 T_SUPPLY 粗差被精准检出，且盲区节点 6 的供水温度恢复至真值 1°C 以内（而非初值 60°C）
    res, removed = est.estimate_with_bad_data_removal(threshold=3.5)
    assert res.converged
    rem_ids = {int(it.measurement.idx) for it in removed}
    assert bad_ts_mid in rem_ids
    ts_est = res.x[est.base_temperature : est.base_enthalpy][net_se.supply_temperature_state_by_node]
    assert abs(float(ts_est[2] - ts_true[2])) < 0.5
    assert abs(float(ts_est[5] - ts_true[5])) < 0.5

    # 2. 蒸汽网 5 节点串联分叉网络（仅配置节点 ENTHALPY 与管道流量，检验 H_BALANCE 粗差识别与盲区恢复）
    steam_e = tmp_path / "steam5.e"
    steam_e.write_text(
        "\n".join(
            [
                "<SteamMedium>",
                "@ heat_capacity reference_temperature reference_enthalpy ambient_enthalpy feedwater_enthalpy flow_factor",
                "# 2.1 250.0 2900.0 180.0 420.0 1.0",
                "</SteamMedium>",
                "<SteamNode>",
                "@ idx name pressure enthalpy run_stat",
                "# 1 sn1 25.0 3050.0 1",
                "# 2 sn2 24.5 2600.0 1",
                "# 3 sn3 24.0 2600.0 1",
                "# 4 sn4 23.5 2600.0 1",
                "# 5 sn5 23.0 2600.0 1",
                "</SteamNode>",
                "<SteamSource>",
                "@ idx name node control_type pressure_set flow_set enthalpy_set run_stat",
                "# 1 ssrc 1 PRESSURE 25.0 0.0 3050.0 1",
                "</SteamSource>",
                "<SteamLoad>",
                "@ idx name node flow_set condensate_enthalpy run_stat",
                "# 1 sld4 4 3.0 420.0 1",
                "# 2 sld5 5 2.5 420.0 1",
                "</SteamLoad>",
                "<SteamPipe>",
                "@ idx name i_node j_node conductance heat_loss run_stat",
                "# 1 sp12 1 2 6.0 0.05 1",
                "# 2 sp23 2 3 6.0 0.05 1",
                "# 3 sp34 3 4 5.0 0.05 1",
                "# 4 sp35 3 5 5.0 0.05 1",
                "</SteamPipe>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    s_net_lf = load_steam_network_from_e_file(str(steam_e))
    s_lf = SteamPowerFlowCalc(s_net_lf, parameters=LF_PARAMS)
    assert s_lf.run() == 0
    h_true = np.asarray(s_lf.enthalpy, dtype=np.float64).copy()
    sp_true = np.asarray(s_lf.pressure, dtype=np.float64).copy()
    sq_true = np.asarray(s_lf.edge_flow, dtype=np.float64).copy()

    s_meas = []
    smid = 1
    for i in range(5):
        s_meas.append(Measurement(smid, f"sp{i+1}", "SteamNode", f"sn{i+1}", "PRESSURE", 100.0, True, float(sp_true[i])))
        smid += 1
    for i, nm in enumerate(("sp12", "sp23", "sp34", "sp35")):
        s_meas.append(Measurement(smid, f"sq{i+1}", "SteamPipe", nm, "FLOW_FROM", 100.0, True, float(sq_true[i])))
        smid += 1
    bad_h_mid = -1
    for i in range(4):  # sn5 盲区不给 ENTHALPY 测点（初值偏置在 2600）
        vh = float(h_true[i]) + (950.0 if i == 1 else 0.0)
        if i == 1:
            bad_h_mid = smid
        s_meas.append(Measurement(smid, f"sh{i+1}", "SteamNode", f"sn{i+1}", "ENTHALPY", 4.0, True, vh))
        smid += 1

    s_est = SteamStateEstimator(
        load_steam_network_from_e_file(str(steam_e)),
        measurements=s_meas,
        parameters=SE_BASE.with_overrides(tol=1e-7, max_iter=60, bad_threshold=3.5),
        flat_start=True,
    )
    s_res, s_rem = s_est.estimate_with_bad_data_removal(threshold=3.5)
    assert s_res.converged
    assert bad_h_mid in {int(it.measurement.idx) for it in s_rem}
    h_est = s_res.x[s_est.base_enthalpy :]
    assert abs(float(h_est[1] - h_true[1])) < 5.0
    assert abs(float(h_est[4] - h_true[4])) < 5.0


def test_centered_common_mode_threshold_and_quasi_critical_soft_floor():
    """验证势类组共模偏移不会导致 5 倍病态门限膨胀，且准临界弱冗余带不会出现百倍假阳性放大。"""
    rng = np.random.default_rng(20261129)
    n = 60
    res = 40.0 + rng.normal(0.0, 1.0, size=n)
    res[0] = 55.0
    w = np.ones(n, dtype=np.float64)
    norm = np.abs(res)
    g_ids = np.ones(n, dtype=np.int64)

    _, row_thr_old = compute_adaptive_bad_threshold(
        3.0, n, normalized=norm, weights=w, group_ids=g_ids, min_bucket_size=8
    )
    _, row_thr_new = compute_adaptive_bad_threshold(
        3.0, n, normalized=norm, weights=w, residual=res, group_ids=g_ids, min_bucket_size=8
    )
    assert row_thr_old is not None and row_thr_new is not None
    assert float(row_thr_old[0]) > 150.0
    assert 41.0 <= float(row_thr_new[0]) <= 50.0
    assert norm[0] > row_thr_new[0]
    assert int(np.count_nonzero(norm[1:] > row_thr_new[1:])) == 0

    w_qc = np.array([100.0, 100.0], dtype=np.float64)
    R_qc = 1.0 / w_qc
    lev_qc = np.array([R_qc[0] * (1.0 - 2.0e-4), R_qc[1] * 0.5], dtype=np.float64)
    res_qc = np.array([0.08, 0.08], dtype=np.float64)
    norm_qc, crit_qc = compute_normalized_residuals_for_bad_data(res_qc, w_qc, lev_qc)
    assert not bool(crit_qc[0])
    assert float(norm_qc[0]) < 8.0


def test_burst_caps_preserve_legacy_contract_and_internal_pseudo_protected(tmp_path: Path):
    """验证既有 resolve_adaptive_bad_data_caps 契约不变、突发配额生效，且内部合成伪量测在 BDR 中受保护。"""
    assert resolve_adaptive_bad_data_caps(100) == (12, 2)
    assert resolve_adaptive_bad_data_caps(2000) == (240, 30)
    assert resolve_severe_bad_data_burst_caps(1000) == (240, 50)
    assert resolve_severe_bad_data_burst_caps(1000, max_remove=15, max_remove_per_round=3) == (15, 3)

    ac_e = tmp_path / "ac4.e"
    ac_e.write_text(
        "\n".join(
            [
                "<Model>",
                "@ name p_base u_unit p_unit i_unit",
                "# case 100.0 kV MW kA",
                "</Model>",
                "<ACNode>",
                "@ idx name vbase v_init a_init v_min v_max island run_stat",
                "# 1 b1 110.0 110.0 0.0 95.0 125.0 1 1",
                "# 2 b2 110.0 110.0 0.0 95.0 125.0 1 1",
                "# 3 b3 110.0 110.0 0.0 95.0 125.0 1 1",
                "</ACNode>",
                "<ACBranch>",
                "@ idx name i_node j_node r x b run_stat",
                "# 1 br12 1 2 0.005 0.02 0.0 1",
                "# 2 br23 2 3 0.005 0.02 0.0 1",
                "</ACBranch>",
                "<ACGenerator>",
                "@ idx name node control_type p_set q_set v_set alpha run_stat",
                "# 1 g1 1 SLACK 0.0 0.0 112.0 1.0 1",
                "</ACGenerator>",
                "<ACLoad>",
                "@ idx name node pbase pv0 pv1 pv2 qbase qv0 qv1 qv2 run_stat",
                "# 1 ld2 2 15.0 1.0 0.0 0.0 5.0 1.0 0.0 0.0 1",
                "# 2 ld3 3 12.0 1.0 0.0 0.0 4.0 1.0 0.0 0.0 1",
                "</ACLoad>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    lf = ACPowerFlowCalc.from_file_fast(ac_e, parameters=LF_PARAMS)
    lf.prepare()
    assert lf.run() == 0
    ac_m = tmp_path / "ac4.meas"
    ac_m.write_text(
        "\n".join(
            [
                "<Measurement>",
                "@ idx name dev_type dev_name meas_type weight valid value status",
                "# 1 m1 ACNode b1 V 400.0 1 112.0 0",
                "# 2 m2 ACBranch br12 P_FROM 100.0 1 27.2 0",
                "# 3 m3 ACBranch br12 Q_FROM 100.0 1 9.1 0",
                "# 4 ext_ps ACNode b2 V 100.0 1 115.0 0",
                "</Measurement>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    est = ACStateEstimator(ac_e, ac_m, parameters=SE_BASE, flat_start=True)
    est.prepare()
    tbl = est._common_measurement_plan_table(est._active_measurement_plan_tables_ref()).table
    idx_arr = np.asarray(tbl.idx, dtype=np.int64)
    ext_pos = np.flatnonzero(idx_arr == 4)
    assert ext_pos.size == 1
    tbl.status_code[int(ext_pos[0])] = MEAS_STATUS_PSEUDO
    prot = est._bad_data_protected_mask(tbl)
    st_arr = np.asarray(tbl.status_code, dtype=np.int16)
    assert not bool(prot[int(ext_pos[0])])
    int_pseudo_pos = np.flatnonzero((st_arr == MEAS_STATUS_PSEUDO) & (idx_arr > 4))
    assert int_pseudo_pos.size >= 2
    assert np.all(prot[int_pseudo_pos])


def test_dc_closed_breaker_zero_injection_convergence_and_no_fake_alm_convergence(tmp_path: Path):
    """验证含闭合断路器零注入导流的直流网稳定收敛，且 max_iter=1 未收敛态不会被终末 ALM 篡改为 converged=True。"""
    dc_e = tmp_path / "dc_brk.e"
    dc_e.write_text(
        "\n".join(
            [
                "<Model>",
                "@ name p_base u_unit p_unit i_unit",
                "# dc_case 100.0 kV MW kA",
                "</Model>",
                "<DCNode>",
                "@ idx name vbase v_init v_min v_max island run_stat",
                "# 1 d1 400.0 400.0 340.0 460.0 1 1",
                "# 2 d2 400.0 400.0 340.0 460.0 1 1",
                "# 3 d3 400.0 400.0 340.0 460.0 1 1",
                "# 4 d4 400.0 400.0 340.0 460.0 1 1",
                "</DCNode>",
                "<DCBranch>",
                "@ idx name i_node j_node r run_stat",
                "# 1 dbr12 1 2 0.0005 1",
                "# 2 dbr34 3 4 0.0040 1",
                "</DCBranch>",
                "<DCBreak>",
                "@ idx name i_node j_node status run_stat",
                "# 1 dbk23 2 3 1 1",
                "</DCBreak>",
                "<DCGenerator>",
                "@ idx name node control_type p_set v_set alpha run_stat",
                "# 1 dg1 1 V 0.0 408.0 1.0 1",
                "</DCGenerator>",
                "<DCLoad>",
                "@ idx name node pbase pv0 pv1 pv2 run_stat",
                "# 1 dld4 4 85.0 1.0 0.0 0.0 1",
                "</DCLoad>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    lf = DCPowerFlowCalc.from_file_fast(dc_e, parameters=LF_PARAMS, result_mode="full")
    lf.prepare()
    assert lf.run() == 0
    v_bus = lf.result["bus"]
    dc_m = tmp_path / "dc_brk.meas"
    dc_m.write_text(
        "\n".join(
            [
                "<Measurement>",
                "@ idx name dev_type dev_name meas_type weight valid value status",
                f"# 1 m1 DCNode d1 V 400.0 1 {float(v_bus[0, 2]):.5f} 0",
                f"# 2 m2 DCNode d4 V 400.0 1 {float(v_bus[3, 2]):.5f} 0",
                "# 3 m3 DCLoad dld4 P_LOAD 100.0 1 85.0 0",
                "</Measurement>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    est_ok = DCStateEstimator(dc_e, dc_m, parameters=SE_BASE, flat_start=True)
    res_ok, _ = est_ok.estimate_with_bad_data_removal()
    assert res_ok.converged

    heat_e = tmp_path / "h_zi.e"
    heat_e.write_text(
        "\n".join(
            [
                "<HeatMedium>",
                "@ density heat_capacity ambient_temperature temperature flow_factor",
                "# 998.0 4.186 20.0 353.15 1.0",
                "</HeatMedium>",
                "<HeatNode>",
                "@ idx name pressure temperature supply_temperature return_temperature run_stat",
                "# 1 n1 10.0 90.0 90.0 65.0 1",
                "# 2 n2 9.5 89.0 89.0 64.0 1",
                "# 3 n3 9.0 88.0 88.0 63.0 1",
                "</HeatNode>",
                "<HeatSource>",
                "@ idx name node control_type pressure_set flow_set supply_temperature run_stat",
                "# 1 s1 1 PRESSURE 10.0 0.0 90.0 1",
                "</HeatSource>",
                "<HeatLoad>",
                "@ idx name node flow_set return_temperature run_stat",
                "# 1 l3 3 2.5 60.0 1",
                "</HeatLoad>",
                "<HeatPipe>",
                "@ idx name i_node j_node conductance heat_loss run_stat",
                "# 1 p12 1 2 2.0 0.01 1",
                "# 2 p23 2 3 2.0 0.01 1",
                "</HeatPipe>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    h_net = load_heat_network_from_e_file(str(heat_e))
    h_meas = [
        Measurement(1, "p1", "HeatNode", "n1", "PRESSURE", 100.0, True, 12.5),
        Measurement(2, "p3", "HeatNode", "n3", "PRESSURE", 100.0, True, 6.2),
        Measurement(3, "q1", "HeatPipe", "p12", "FLOW_FROM", 100.0, True, 3.8),
        Measurement(4, "ts1", "HeatNode", "n1", "T_SUPPLY", 50.0, True, 92.0),
        Measurement(5, "tr3", "HeatNode", "n3", "T_RETURN", 50.0, True, 60.0),
    ]
    h_est_1 = HeatStateEstimator(
        h_net,
        measurements=h_meas,
        parameters=SE_BASE.with_overrides(tol=1e-10, max_iter=1),
        flat_start=True,
    )
    res_1 = h_est_1.estimate()
    assert not res_1.converged


def test_multi_energy_lf_heat_varpro_and_steam_kw_divergence_alignment(tmp_path: Path):
    """验证多能潮流：大功率蒸汽耦合初值 >1e6 kW 不误判第 1 步发散并稳定收敛。"""
    me_steam_e = tmp_path / "me_steam.e"
    me_steam_e.write_text(
        "\n".join(
            [
                "<Model>",
                "@ name p_base u_unit p_unit i_unit",
                "# case 100.0 kV MW kA",
                "</Model>",
                "<ACNode>",
                "@ idx name vbase v_init a_init v_min v_max island run_stat",
                "# 1 b1 110.0 110.0 0.0 95.0 125.0 1 1",
                "# 2 b2 110.0 110.0 0.0 95.0 125.0 1 1",
                "</ACNode>",
                "<ACBranch>",
                "@ idx name i_node j_node r x b run_stat",
                "# 1 br12 1 2 0.002 0.015 0.0 1",
                "</ACBranch>",
                "<ACGenerator>",
                "@ idx name node control_type p_set q_set v_set alpha run_stat",
                "# 1 g1 1 SLACK 0.0 0.0 112.0 1.0 1",
                "</ACGenerator>",
                "<ACLoad>",
                "@ idx name node pbase pv0 pv1 pv2 qbase qv0 qv1 qv2 run_stat",
                "# 1 ld2 2 10.0 1.0 0.0 0.0 2.0 1.0 0.0 0.0 1",
                "</ACLoad>",
                "<SteamMedium>",
                "@ heat_capacity reference_temperature reference_enthalpy ambient_enthalpy feedwater_enthalpy flow_factor",
                "# 2.1 250.0 2900.0 180.0 420.0 1.0",
                "</SteamMedium>",
                "<SteamNode>",
                "@ idx name pressure enthalpy run_stat",
                "# 1 sn1 30.0 3100.0 1",
                "# 2 sn2 28.0 1800.0 1",
                "</SteamNode>",
                "<SteamSource>",
                "@ idx name node control_type pressure_set flow_set enthalpy_set run_stat",
                "# 1 ssrc 1 PRESSURE 30.0 0.0 3100.0 1",
                "</SteamSource>",
                "<SteamLoad>",
                "@ idx name node flow_set condensate_enthalpy run_stat",
                "# 1 sld2 2 1400.0 420.0 1",
                "</SteamLoad>",
                "<SteamPipe>",
                "@ idx name i_node j_node conductance heat_loss run_stat",
                "# 1 sp12 1 2 600.0 0.01 1",
                "</SteamPipe>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    calc = HybridPowerFlowCalc.from_file_fast(
        me_steam_e,
        parameters=PowerFlowParameters(tol=1e-8, max_iter=50, min_voltage=0.1, divergence_threshold=1e6),
        verbose=False,
    )
    calc.prepare()
    assert calc.run(result_mode="array") == 0
    assert calc.converged


def test_smooth_shrinkage_regularized_residual_properties():
    """验证平滑收缩正则化残差在全杠杆域连续单调、满足严格上下界不等式，且高冗余区保真、准临界区有界无折角。"""
    from secore.se_math import (
        DEFAULT_RESIDUAL_SHRINKAGE_GAMMA,
        compute_regularized_residuals_for_bad_data,
    )

    h_grid = np.linspace(0.0, 0.9998, 200)
    w = np.full(h_grid.size, 100.0, dtype=np.float64)
    R_diag = 1.0 / w
    lev = h_grid * R_diag
    res = np.full(h_grid.size, 0.25, dtype=np.float64)

    r_reg, crit = compute_regularized_residuals_for_bad_data(res, w, lev)
    assert not np.any(crit)

    # 1. 全非临界杠杆域严格连续单调递增（无 max 分段折角平台）
    diffs = np.diff(r_reg)
    assert np.all(diffs > 0.0)

    # 2. 严格双边不等式：sqrt(w)*|r| <= r_reg <= |r| / sqrt(gamma * R_ii)
    lb = np.sqrt(w) * np.abs(res)
    ub = np.abs(res) / np.sqrt(DEFAULT_RESIDUAL_SHRINKAGE_GAMMA * R_diag)
    assert np.all(r_reg >= lb - 1e-12)
    assert np.all(r_reg <= ub + 1e-12)

    # 3. 高冗余区（h_ii <= 0.5）与经典标准化残差偏差 < 1.5%
    hi_red = h_grid <= 0.5
    r_classic = np.sqrt(w[hi_red]) * np.abs(res[hi_red]) / np.sqrt(1.0 - h_grid[hi_red])
    rel_gap = np.abs(r_reg[hi_red] - r_classic) / r_classic
    assert float(np.max(rel_gap)) < 0.015


def test_multi_energy_causal_decoupling_and_coupling_temp_bounds(tmp_path: Path):
    """验证多能电热耦合：微流热源下耦合出口温度受物理盒界保护不爆炸，受控负荷列非 1e-6 海绵锚定且收敛稳健。"""
    from secore.hybrid_se import HybridStateEstimator

    me_eh_e = tmp_path / "me_e2h.e"
    me_eh_e.write_text(
        "\n".join(
            [
                "<Model>",
                "@ name p_base u_unit p_unit i_unit",
                "# case 100.0 kV MW kA",
                "</Model>",
                "<ACNode>",
                "@ idx name vbase v_init a_init v_min v_max island run_stat",
                "# 1 b1 110.0 110.0 0.0 95.0 125.0 1 1",
                "# 2 b2 110.0 110.0 0.0 95.0 125.0 1 1",
                "# 3 b3 110.0 110.0 0.0 95.0 125.0 1 1",
                "</ACNode>",
                "<ACBranch>",
                "@ idx name i_node j_node r x b run_stat",
                "# 1 br12 1 2 0.003 0.018 0.0 1",
                "# 2 br23 2 3 0.003 0.018 0.0 1",
                "</ACBranch>",
                "<ACGenerator>",
                "@ idx name node control_type p_set q_set v_set alpha run_stat",
                "# 1 g1 1 SLACK 0.0 0.0 112.0 1.0 1",
                "</ACGenerator>",
                "<ACLoad>",
                "@ idx name node pbase pv0 pv1 pv2 qbase qv0 qv1 qv2 run_stat",
                "# 1 ld3 3 8.0 1.0 0.0 0.0 2.0 1.0 0.0 0.0 1",
                "</ACLoad>",
                "<HeatMedium>",
                "@ density heat_capacity ambient_temperature temperature flow_factor",
                "# 998.0 4.186 15.0 353.15 1.0",
                "</HeatMedium>",
                "<HeatNode>",
                "@ idx name pressure temperature supply_temperature return_temperature run_stat",
                "# 1 hn1 8.0 85.0 85.0 55.0 1",
                "# 2 hn2 7.5 84.0 84.0 54.0 1",
                "# 3 hn3 7.0 83.0 83.0 53.0 1",
                "</HeatNode>",
                "<HeatSource>",
                "@ idx name node control_type pressure_set flow_set supply_temperature run_stat",
                "# 1 hs1 1 PRESSURE 8.0 0.0 95.0 1",
                "# 2 hs2 2 FLOW 0.0 0.002 90.0 1",
                "</HeatSource>",
                "<HeatLoad>",
                "@ idx name node flow_set return_temperature run_stat",
                "# 1 hl3 3 1.2 50.0 1",
                "</HeatLoad>",
                "<HeatPipe>",
                "@ idx name i_node j_node conductance heat_loss run_stat",
                "# 1 hp12 1 2 1.8 0.005 1",
                "# 2 hp23 2 3 1.8 0.005 1",
                "</HeatPipe>",
                "<AcE2Heat>",
                "@ idx name idx_ac_load_t1 idx_heat_source_t2 control_type e2h_coeff run_stat",
                "# 1 e2h_1 1 2 P 0.90 1",
                "</AcE2Heat>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    lf = HybridPowerFlowCalc.from_file_fast(me_eh_e, parameters=LF_PARAMS, verbose=False)
    lf.prepare()
    assert lf.run(result_mode="array") == 0

    me_eh_m = tmp_path / "me_e2h.meas"
    me_eh_m.write_text(
        "\n".join(
            [
                "<Measurement>",
                "@ idx name dev_type dev_name meas_type weight valid value status",
                "# 1 m1 ACNode b1 V 100.0 1 112.0 0",
                "# 2 m2 ACNode b3 V 100.0 1 109.8 0",
                "# 3 m3 ACBranch br12 P_FROM 50.0 1 8.05 0",
                "# 4 m4 ACBranch br12 Q_FROM 50.0 1 2.02 0",
                "# 5 m5 ACLoad ld3 P_LOAD 50.0 1 8.0 0",
                "# 6 m6 HeatNode hn1 PRESSURE 100.0 1 8.0 0",
                "# 7 m7 HeatNode hn3 PRESSURE 100.0 1 7.5 0",
                "# 8 m8 HeatNode hn1 T_SUPPLY 25.0 1 95.0 0",
                "# 9 m9 HeatNode hn3 T_RETURN 25.0 1 50.0 0",
                "</Measurement>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    est = HybridStateEstimator(me_eh_e, me_eh_m, parameters=SE_BASE, flat_start=True)
    se_res = est.run(result_mode="summary", remove_bad_data=True, verbose=False)
    assert se_res is not None
    assert est.estimate_result.converged
    assert est._multi_energy_coupling_temp_cols.size == 1
    cpl_t_val = float(est.estimate_result.x[int(est._multi_energy_coupling_temp_cols[0])])
    assert -40.0 <= cpl_t_val <= 350.0


def test_large_scale_quantile_batch_gate_prevents_single_spike_starvation():
    """验证超大规模高发粗差下单一极端孤峰不会饿死其他独立分区的并发清扫，而小网仍维持严格 0.20*lead 护栏。"""
    from scipy.sparse import eye as sp_eye
    from secore.se_math import select_independent_bad_data_batch

    # 1. 大规模（n_cols = 2200 >= 2000, n_cand = 64 >= 32）：1 个 900 孤峰 + 63 个 40~50 独立粗差
    H_big = sp_eye(2200, format="csr")
    cand_rows_big = [i * 10 for i in range(64)]
    cand_norms_big = [900.0] + [50.0 - 0.1 * i for i in range(63)]
    sel_big = select_independent_bad_data_batch(
        H_big,
        cand_rows_big,
        cand_norms_big,
        3.0,
        min_batch_norm=3.0,
        max_batch=32,
        min_hops=2,
    )
    assert len(sel_big) == 32

    # 2. 小规模（n_cols = 100 < 2000）：同样存在 900 孤峰时严格维持 0.20*lead = 180 护栏，仅选榜首 [0]
    H_small = sp_eye(100, format="csr")
    cand_rows_sm = list(range(40))
    cand_norms_sm = [900.0] + [50.0] * 39
    sel_sm = select_independent_bad_data_batch(
        H_small,
        cand_rows_sm,
        cand_norms_sm,
        3.0,
        min_batch_norm=3.0,
        max_batch=16,
        min_hops=2,
    )
    assert sel_sm == [0]


def test_heat_zero_flow_c1_anchor_and_hybrid_lf_state_label(tmp_path: Path):
    """验证带辐射盲端零流支路与偏置初值的多能耦合热网 C^1 连续收敛，且 _global_state_label 不抛 AttributeError。"""
    me_rad_e = tmp_path / "me_rad_heat.e"
    me_rad_e.write_text(
        "\n".join(
            [
                "<Model>",
                "@ name p_base u_unit p_unit i_unit",
                "# case 100.0 kV MW kA",
                "</Model>",
                "<ACNode>",
                "@ idx name vbase v_init a_init v_min v_max island run_stat",
                "# 1 b1 110.0 110.0 0.0 95.0 125.0 1 1",
                "# 2 b2 110.0 110.0 0.0 95.0 125.0 1 1",
                "</ACNode>",
                "<ACBranch>",
                "@ idx name i_node j_node r x b run_stat",
                "# 1 br12 1 2 0.003 0.015 0.0 1",
                "</ACBranch>",
                "<ACGenerator>",
                "@ idx name node control_type p_set q_set v_set alpha run_stat",
                "# 1 g1 1 SLACK 0.0 0.0 112.0 1.0 1",
                "</ACGenerator>",
                "<ACLoad>",
                "@ idx name node pbase pv0 pv1 pv2 qbase qv0 qv1 qv2 run_stat",
                "# 1 ld2 2 5.0 1.0 0.0 0.0 1.0 1.0 0.0 0.0 1",
                "</ACLoad>",
                "<HeatMedium>",
                "@ density heat_capacity ambient_temperature temperature flow_factor",
                "# 998.0 4.186 20.0 353.15 1.0",
                "</HeatMedium>",
                "<HeatNode>",
                "@ idx name pressure temperature supply_temperature return_temperature run_stat",
                "# 1 hn1 10.0 95.0 95.0 55.0 1",
                "# 2 hn2 9.2 86.0 86.0 50.0 1",
                "# 3 hn3_dead 9.1999999999 86.0 86.0 48.0 1",
                "</HeatNode>",
                "<HeatSource>",
                "@ idx name node control_type pressure_set flow_set supply_temperature run_stat",
                "# 1 hs1 1 PRESSURE 10.0 0.0 95.0 1",
                "# 2 hs2 2 FLOW 0.0 0.01 90.0 1",
                "</HeatSource>",
                "<HeatLoad>",
                "@ idx name node flow_set return_temperature run_stat",
                "# 1 hl2 2 1.5 50.0 1",
                "</HeatLoad>",
                "<HeatPipe>",
                "@ idx name i_node j_node conductance heat_loss run_stat",
                "# 1 hp12 1 2 2.5 0.02 1",
                "# 2 hp23_dead 2 3 0.5 0.25 1",
                "</HeatPipe>",
                "<AcE2Heat>",
                "@ idx name idx_ac_load_t1 idx_heat_source_t2 control_type e2h_coeff run_stat",
                "# 1 e2h_1 1 2 P 0.90 1",
                "</AcE2Heat>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    hc = HybridPowerFlowCalc.from_file_fast(
        me_rad_e,
        parameters=PowerFlowParameters(tol=1e-6, max_iter=40, min_voltage=0.1, divergence_threshold=1e6),
        verbose=False,
    )
    hc.prepare()
    # 验证全局状态列标签涵盖电侧、热网压力势能、温度及耦合列且无 AttributeError
    labels = [hc._global_state_label(c) for c in range(hc.total_vars)]
    assert any("pressure_potential" in lb for lb in labels)
    assert any("temperature" in lb for lb in labels)
    assert hc.run(result_mode="array") == 0
    assert hc.converged
    # 辐射盲端节点 hn3_dead 流量为 0，应精确收敛回其初始供/回水温度 (86.0 / 48.0)
    fc = hc.fluid_calcs["heat"]
    assert abs(float(fc.edge_flow[1])) < 1e-8
    assert abs(float(fc.supply_temperature[2]) - 86.0) < 1e-4
    assert abs(float(fc.return_temperature[2]) - 48.0) < 1e-4


def test_matroid_basis_preserving_batch_rank_filter():
    """验证单度临界行分离与横截拟阵基保持筛选：单次扫描剔除中间桥测点与低优临界对冲突，不退化为前缀截断。"""
    from scipy.sparse import csr_matrix
    from secore.se_math import (
        check_active_structural_full_rank,
        compute_active_column_degrees,
        filter_batch_preserving_structural_rank,
        partition_single_degree_critical_rows,
    )

    # 构造 6 列满秩系统（共 12 行）：
    # - 行 0, 1: 支撑列 0（冗余）
    # - 行 2: 唯一支撑列 1（单度临界行）
    # - 行 3: 连接列 0 与列 2；行 4: 连接列 2 与列 3；行 5, 6: 支撑列 3（因此删除行 3 仍满秩，但行 4 在缺列 2 替代时若删去将断秩？此处令行 4 为列 2 的桥测点：再给列 2 一条配对行 11 连接列 2 与列 0，使列 2 度数=2 但若同时删 3,4,11 才掉秩；另设列 4 仅由行 7(col 0,4) 与行 8(col 4,0) 形成临界对；列 5 有行 9,10 冗余）
    # 更直接构造非单度全局桥测点：列 1,2 形成 2 列子块，仅有 2 条行支撑它（行 2:[1,2], 行 3:[1,2] -> 秩1不够；改为行 2:[0,1], 行 3:[1,2], 行 4:[0,0]）：
    # 令列 1 度数=2（行 2:[0,1], 行 3:[1,2]），列 2 度数=2（行 3:[1,2], 行 4:[2,0]），但列 1+列 2 只有行 2,3,4 共 3 条边连接到列 0，若列 0 自身无独立行（仅靠行 2,4），则 {0,1,2} 共 3 列恰由 {行 2, 行 3, 行 4} 3 条行唯一支撑（每列度数均为 2，无单度列，但 3 条行全都是全局临界桥！）
    rows_data = [
        [1.0, 1.0, 0.0, 0.0, 0.0, 0.0],  # r0: 桥 (col 0,1)
        [0.0, 1.0, 1.0, 0.0, 0.0, 0.0],  # r1: 桥 (col 1,2)
        [1.0, 0.0, 1.0, 0.0, 0.0, 0.0],  # r2: 桥 (col 0,2) -> det([[1,1,0],[0,1,1],[1,0,1]]) = 2 != 0, 3行支撑3列且每列度数=2！
        [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],  # r3: col 3 冗余 1 (粗差)
        [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],  # r4: col 3 正常保留
        [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],  # r5: col 4 临界对高优粗差
        [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],  # r6: col 4 临界对低优候选
        [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],  # r7: col 5 单度临界行
        [0.0, 0.0, 0.0, 1.0, 1.0, 0.0],  # r8: 额外冗余粗差
    ]
    H = csr_matrix(np.asarray(rows_data, dtype=np.float64))
    mask = np.ones(9, dtype=bool)
    w = np.ones(9, dtype=np.float64)
    col_deg = compute_active_column_degrees(H, mask, w)

    # 候选序列：r7(单度排第0), r3(粗差), r0(非单度桥排中间!), r5(临界对高优), r8(粗差), r6(临界对低优)
    raw_cands = [7, 3, 0, 5, 8, 6]
    u_pos, sd_pos = partition_single_degree_critical_rows(H, raw_cands, col_deg)
    assert [raw_cands[i] for i in sd_pos] == [7]
    cands = [raw_cands[i] for i in u_pos]
    assert cands == [3, 0, 5, 8, 6]

    safe_pos, perm_crit_pos = filter_batch_preserving_structural_rank(
        H, mask, w, cands, baseline_col_deg=col_deg
    )
    safe_rows = [cands[i] for i in safe_pos]
    perm_rows = [cands[i] for i in perm_crit_pos]
    # 非单度桥 r0 被精准保留且识别为永久临界桥；临界对 (r5, r6) 优先放行高显著度 r5 而保留低显著度 r6；r3, r8 全部放行
    assert 0 not in safe_rows
    assert 0 in perm_rows
    assert safe_rows == [3, 5, 8]
    mask_after = mask.copy()
    w_after = w.copy()
    mask_after[safe_rows] = False
    w_after[safe_rows] = 0.0
    assert check_active_structural_full_rank(H, mask_after, w_after, baseline_col_deg=col_deg)


def test_hybrid_iter_cap_never_false_converges(tmp_path: Path):
    """验证交直流混联状态估计在 _max_iter_cap 人工截断且步长未达容差时，绝不会被事后 KKT 核验谎报为 converged=True。"""
    from secore.hybrid_se import HybridStateEstimator

    hyb_e = tmp_path / "hyb_cap.e"
    hyb_e.write_text(
        "\n".join(
            [
                "<Model>",
                "@ name p_base u_unit p_unit i_unit",
                "# case 100.0 kV MW kA",
                "</Model>",
                "<ACNode>",
                "@ idx name vbase v_init a_init v_min v_max island run_stat",
                "# 1 b1 110.0 110.0 0.0 95.0 125.0 1 1",
                "# 2 b2 110.0 110.0 0.0 95.0 125.0 1 1",
                "</ACNode>",
                "<ACBranch>",
                "@ idx name i_node j_node r x b run_stat",
                "# 1 br12 1 2 0.002 0.015 0.0 1",
                "</ACBranch>",
                "<ACGenerator>",
                "@ idx name node control_type p_set q_set v_set alpha run_stat",
                "# 1 g1 1 SLACK 0.0 0.0 112.0 1.0 1",
                "</ACGenerator>",
                "<ACLoad>",
                "@ idx name node pbase pv0 pv1 pv2 qbase qv0 qv1 qv2 run_stat",
                "# 1 ld2 2 25.0 1.0 0.0 0.0 8.0 1.0 0.0 0.0 1",
                "</ACLoad>",
                "<DCNode>",
                "@ idx name vbase v_init v_min v_max island run_stat",
                "# 1 d1 400.0 400.0 340.0 460.0 1 1",
                "# 2 d2 400.0 400.0 340.0 460.0 1 1",
                "</DCNode>",
                "<DCBranch>",
                "@ idx name i_node j_node r run_stat",
                "# 1 dbr12 1 2 0.0002 1",
                "</DCBranch>",
                "<DCGenerator>",
                "@ idx name node control_type p_set v_set alpha run_stat",
                "# 1 dg1 1 V 0.0 405.0 1.0 1",
                "</DCGenerator>",
                "<DCLoad>",
                "@ idx name node pbase pv0 pv1 pv2 run_stat",
                "# 1 dld2 2 30.0 1.0 0.0 0.0 1",
                "</DCLoad>",
                "<DCACConverter>",
                "@ idx name ac_node dc_node r1 r2 ac_control_type dc_control_type p_ac_set p_dc_set q_ac_set v_ac_set v_dc_set run_stat",
                "# 1 c1 2 2 0.004 0.004 PQ NONE 0.20 0.0 0.05 0.0 0.0 1",
                "</DCACConverter>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    lf = HybridPowerFlowCalc.from_file_fast(hyb_e, parameters=LF_PARAMS, verbose=False)
    lf.prepare()
    assert lf.run(result_mode="array") == 0

    hyb_m = tmp_path / "hyb_cap.meas"
    hyb_m.write_text(
        "\n".join(
            [
                "<Measurement>",
                "@ idx name dev_type dev_name meas_type weight valid value status",
                "# 1 m1 ACNode b1 V 400.0 1 112.0 0",
                "# 2 m2 ACBranch br12 P_FROM 100.0 1 45.2 0",
                "# 3 m3 ACBranch br12 Q_FROM 100.0 1 13.5 0",
                "# 4 m4 DCNode d1 V 400.0 1 405.0 0",
                "# 5 m5 DCBranch dbr12 P_FROM 100.0 1 10.0 0",
                "# 6 m6 DCACConverter c1 P_AC 100.0 1 20.0 0",
                "# 7 m7 DCACConverter c1 Q_AC 100.0 1 5.0 0",
                "</Measurement>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    est = HybridStateEstimator(hyb_e, hyb_m, parameters=SE_BASE.with_overrides(tol=1e-8), flat_start=True)
    est.prepare()
    obs = est.observability_analysis()
    assert obs.observable
    res_cap = est.estimate(observability=obs, _max_iter_cap=1)
    assert not res_cap.converged
    assert bool(getattr(res_cap, "_iter_capped", False))
    res_full = est.estimate(observability=obs)
    assert res_full.converged



