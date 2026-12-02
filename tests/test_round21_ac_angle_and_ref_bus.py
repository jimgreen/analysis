# -*- coding: utf-8 -*-
"""第 21 轮回归测试：交流相角屏蔽、禁生相角伪量测、电压参考节点相角恒为 0 及流体本构预过滤/同伦。

覆盖：
1. 交流电力系统所有相角量测（.meas 文件路径与内存 Measurement 对象路径，无论预过滤开关是否开启）一律不参与潮流种子与状态估计；
2. 盲区可观测性恢复与冗余伪量测生成严禁产生任何相角伪量测（含历史失效相角行复苏防护）；
3. 单岛、多岛及交直流混合网络中，所有选定的定电压参考母线同时作为相角零点，其相角初值、估计值与写回值恒精确为 0.0；
4. 流体无源管段物理容量上限预过滤精准拦截超物理可达势差极限的巨型支路流量粗差；
5. 流体混合列式在仅靠节点压力与零注入锚定的盲支路链平启动下快速展开沿程压降并精确收敛。
"""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import algorithm_parameters
from model.ac_array_model import BUS_COLS
from model.meas_model import Measurement
from model.meas_type import AC_ANGLE_MEAS_TYPE_NAMES, MEAS_TYPE_AC_ANGLE_IGNORED
from model.steam_model import load_steam_network_from_e_file
from secore.ac_se import ACStateEstimator
from secore.hybrid_se import HybridStateEstimator
from secore.meas_prefilter import REASON_DEVICE_LIMIT_EXCEEDED, REASON_UNSUPPORTED_ANGLE
from secore.steam_se import SteamStateEstimator


SE_PARAMS = algorithm_parameters.StateEstimationParameters(
    tol=1e-6,
    max_iter=60,
    diff_step=1e-6,
    flat_start=True,
    bad_threshold=3.5,
    max_remove=10,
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


def _write_two_island_ac_case(tmp_path: Path):
    """构造含 2 个独立活动交流岛（每岛 3 母线）且非首母线携带密集端口电压量测的测试算例。"""
    e_lines = [
        "<Model>",
        "@ p_base u_unit p_unit i_unit",
        "# 100.0 kV MW kA",
        "</Model>",
        "<ACNode>",
        "@ idx name vbase voltage angle isl run_stat",
        # 岛 1：初始相角故意带非零偏置 +0.25 rad
        "# 1 bus_1 110.0 112.2 0.25 1 1",
        "# 2 bus_2 110.0 111.1 0.22 1 1",
        "# 3 bus_3 110.0 110.0 0.19 1 1",
        # 岛 2：初始相角故意带非零偏置 -0.40 rad
        "# 4 bus_4 110.0 113.3 -0.40 2 1",
        "# 5 bus_5 110.0 112.2 -0.43 2 1",
        "# 6 bus_6 110.0 111.1 -0.46 2 1",
        "</ACNode>",
        "<ACBranch>",
        "@ idx name i_node j_node r x b run_stat",
        "# 1 br_1_2 1 2 0.01 0.05 0.0 1",
        "# 2 br_2_3 2 3 0.01 0.05 0.0 1",
        "# 3 br_1_3 1 3 0.02 0.08 0.0 1",
        "# 4 br_4_5 4 5 0.01 0.05 0.0 1",
        "# 5 br_5_6 5 6 0.01 0.05 0.0 1",
        "# 6 br_4_6 4 6 0.02 0.08 0.0 1",
        "</ACBranch>",
        "<ACGenerator>",
        "@ idx name node control_type p_set q_set v_set alpha run_stat",
        "# 1 gen_1 1 SLACK 50.0 15.0 112.2 1.0 1",
        "# 2 gen_4 4 SLACK 40.0 10.0 113.3 1.0 1",
        "</ACGenerator>",
        "<ACLoad>",
        "@ idx name node pbase pv0 pv1 pv2 qbase qv0 qv1 qv2 run_stat",
        "# 1 ld_2 2 1.0 25.0 0.0 0.0 1.0 8.0 0.0 0.0 1",
        "# 2 ld_3 3 1.0 24.0 0.0 0.0 1.0 7.0 0.0 0.0 1",
        "# 3 ld_5 5 1.0 20.0 0.0 0.0 1.0 5.0 0.0 0.0 1",
        "# 4 ld_6 6 1.0 19.0 0.0 0.0 1.0 5.0 0.0 0.0 1",
        "</ACLoad>",
    ]
    e_file = tmp_path / "two_isl.e"
    e_file.write_text("\n".join(e_lines) + "\n", encoding="utf-8")

    # 故意让岛 1 的 bus_3（通过 V + V_TO*2）与岛 2 的 bus_6（通过 V + V_TO*2）拥有最多有效电压测点，
    # 验证非传统 1 号/4 号平衡机的定电压参考母线当选后，其相角估计值恒精确等于 0.0
    meas_lines = [
        "<Measurement>",
        "@ idx name dev_type dev_name meas_type weight valid value",
        "# 1 m1 ACNode bus_1 V 100.0 1 112.2",
        "# 2 m2 ACNode bus_3 V 100.0 1 110.0",
        "# 3 m3 ACBranch br_2_3 V_TO 100.0 1 110.0",
        "# 4 m4 ACBranch br_1_3 V_TO 100.0 1 110.0",
        "# 5 m5 ACBranch br_1_2 P_FROM 50.0 1 25.5",
        "# 6 m6 ACBranch br_1_2 Q_FROM 50.0 1 8.2",
        "# 7 m7 ACBranch br_2_3 P_FROM 50.0 1 0.5",
        "# 8 m8 ACBranch br_2_3 Q_FROM 50.0 1 0.2",
        "# 9 m9 ACBranch br_1_3 P_FROM 50.0 1 24.1",
        "# 10 m10 ACBranch br_1_3 Q_FROM 50.0 1 7.1",
        "# 11 m11 ACLoad ld_2 P_LOAD 50.0 1 25.0",
        "# 12 m12 ACLoad ld_2 Q_LOAD 50.0 1 8.0",
        "# 13 m13 ACLoad ld_3 P_LOAD 50.0 1 24.0",
        "# 14 m14 ACLoad ld_3 Q_LOAD 50.0 1 7.0",
        "# 15 m15 ACNode bus_4 V 100.0 1 113.3",
        "# 16 m16 ACNode bus_6 V 100.0 1 111.1",
        "# 17 m17 ACBranch br_5_6 V_TO 100.0 1 111.1",
        "# 18 m18 ACBranch br_4_6 V_TO 100.0 1 111.1",
        "# 19 m19 ACBranch br_4_5 P_FROM 50.0 1 20.3",
        "# 20 m20 ACBranch br_4_5 Q_FROM 50.0 1 5.1",
        "# 21 m21 ACBranch br_5_6 P_FROM 50.0 1 0.3",
        "# 22 m22 ACBranch br_5_6 Q_FROM 50.0 1 0.1",
        "# 23 m23 ACBranch br_4_6 P_FROM 50.0 1 19.1",
        "# 24 m24 ACBranch br_4_6 Q_FROM 50.0 1 5.1",
        "# 25 m25 ACLoad ld_5 P_LOAD 50.0 1 20.0",
        "# 26 m26 ACLoad ld_5 Q_LOAD 50.0 1 5.0",
        "# 27 m27 ACLoad ld_6 P_LOAD 50.0 1 19.0",
        "# 28 m28 ACLoad ld_6 Q_LOAD 50.0 1 5.0",
        "</Measurement>",
    ]
    m_clean = tmp_path / "two_isl_clean.meas"
    m_clean.write_text("\n".join(meas_lines) + "\n", encoding="utf-8")
    return e_file, m_clean, meas_lines


def test_ac_angle_measurements_ignored_and_voltage_ref_angle_always_zero(tmp_path: Path):
    """验证相角量测全链路不参与估计（含关闭预过滤场景），且所有电压参考节点的相角恒为 0.0。"""
    e_file, m_clean, clean_lines = _write_two_island_ac_case(tmp_path)

    # 注入多种命名的极端离群相角量测（若哪怕一条混入估计或种子都会剧烈破坏结果）
    angle_injections = [
        "# 101 ang1 ACNode bus_1 ANGLE 10000.0 1 999.0",
        "# 102 ang2 ACNode bus_2 THETA 10000.0 1 -888.0",
        "# 103 ang3 ACNode bus_3 VA 10000.0 1 777.0",
        "# 104 ang4 ACBranch br_1_2 ANGLE_FROM 10000.0 1 -666.0",
        "# 105 ang5 ACBranch br_4_5 THETA_TO 10000.0 1 555.0",
        "# 106 ang6 ACNode bus_5 V_ANGLE 10000.0 1 -444.0",
    ]
    m_with_ang = tmp_path / "two_isl_with_ang.meas"
    m_with_ang.write_text(
        "\n".join(clean_lines[:-1] + angle_injections + ["</Measurement>"]) + "\n",
        encoding="utf-8",
    )

    # 即使将 enable_measurement_prefilter 设为 False，相角量测也必须被无条件屏蔽
    params_no_pf = replace(SE_PARAMS, flat_start=False, enable_measurement_prefilter=False)
    est_clean = ACStateEstimator(e_file, m_clean, parameters=params_no_pf, flat_start=False)
    res_clean = est_clean.estimate()
    assert res_clean.converged

    est_ang = ACStateEstimator(e_file, m_with_ang, parameters=params_no_pf, flat_start=False)
    res_ang = est_ang.estimate()
    assert res_ang.converged

    # 1) 验证预过滤原因准确标注 unsupported_angle，且活跃量测中 0 相角行
    reasons = getattr(est_ang.measurements.table, "prefilter_reason", getattr(est_ang, "_prefilter_reasons", None))
    assert reasons is not None
    assert int(np.count_nonzero(reasons == REASON_UNSUPPORTED_ANGLE)) == len(angle_injections)
    act_tbl = est_ang.active_measurement_table
    assert not np.any(np.asarray(act_tbl.angle_mask, dtype=bool))
    assert not np.any(np.asarray(act_tbl.meas_type_code, dtype=np.int16) == MEAS_TYPE_AC_ANGLE_IGNORED)

    # 2) 估计状态与目标函数同不含相角量测的干净算例严格一致
    assert np.allclose(res_ang.x, res_clean.x, rtol=1e-12, atol=1e-12)
    assert res_ang.objective == pytest.approx(res_clean.objective, rel=1e-12, abs=1e-12)

    # 3) 验证 bus_3 和 bus_6 当选为两岛定电压参考母线，且所有电压参考节点的相角初值、估计值、写回值恒精确等于 0.0
    names = list(est_ang._ac_node_names)
    pos_b3 = names.index("bus_3")
    pos_b6 = names.index("bus_6")
    assert pos_b3 in est_ang.ref_voltages
    assert pos_b6 in est_ang.ref_voltages
    for v_ref_pos in est_ang.ref_voltages.keys():
        assert int(est_ang.angle_col[v_ref_pos]) == -1

    th_flat0, _ = est_ang._unpack_state(est_ang.initial_state(flat=True))
    th_warm0, _ = est_ang._unpack_state(est_ang.initial_state(flat=False))
    th_est, _ = est_ang._unpack_state(res_ang.x)
    est_ang.apply_state(res_ang.x)
    bus_ppc = est_ang._ac_ppc_dict()["bus"]
    for v_ref_pos in est_ang.ref_voltages.keys():
        assert float(th_flat0[v_ref_pos]) == 0.0
        assert float(th_warm0[v_ref_pos]) == 0.0
        assert float(th_est[v_ref_pos]) == 0.0
        row_ppc = int(est_ang._ac_first_node_row_by_solver_pos[v_ref_pos])
        assert float(bus_ppc[row_ppc, BUS_COLS["angle"]]) == 0.0

    # 4) 验证通过内存 Measurement 对象列表直接传入 HybridStateEstimator 时同样屏蔽相角且电压参考节点相角恒为 0
    mem_objs = list(Measurement.read_from_file(m_clean))
    mem_objs.append(Measurement(901, "mem_ang", "ACNode", "bus_1", "THETA", 5000.0, True, 123.4))
    hyb_est = HybridStateEstimator(e_file, m_clean, measurements=mem_objs, parameters=SE_PARAMS, flat_start=True)
    hyb_res = hyb_est.estimate()
    assert hyb_res.converged
    ac_sub = hyb_est._delegate() or hyb_est._ac_sub_estimator
    assert ac_sub is not None
    th_hyb, _ = ac_sub._unpack_state(hyb_res.x[: ac_sub.n_state])
    for v_ref_pos in ac_sub.ref_voltages.keys():
        assert float(th_hyb[v_ref_pos]) == 0.0


def test_ac_blind_observability_never_generates_angle_pseudo_measurements(tmp_path: Path):
    """验证严重盲区（含预埋失效相角行）修补可观测性时绝不生成或复苏任何相角伪量测。"""
    e_file, _, _ = _write_two_island_ac_case(tmp_path)
    # 仅保留每岛 1 条电压量测，其余功率全盲，并放入多条 valid=0 的相角量测诱导秩恢复候选器
    sparse_lines = [
        "<Measurement>",
        "@ idx name dev_type dev_name meas_type weight valid value",
        "# 1 m1 ACNode bus_2 V 100.0 1 111.1",
        "# 2 m2 ACNode bus_5 V 100.0 1 112.2",
        "# 3 inv_a1 ACNode bus_1 ANGLE 100.0 0 0.1",
        "# 4 inv_a2 ACNode bus_3 THETA 100.0 0 -0.2",
        "# 5 inv_a3 ACBranch br_1_2 ANGLE_FROM 100.0 0 0.05",
        "</Measurement>",
    ]
    m_sparse = tmp_path / "two_isl_sparse.meas"
    m_sparse.write_text("\n".join(sparse_lines) + "\n", encoding="utf-8")

    est = ACStateEstimator(e_file, m_sparse, parameters=SE_PARAMS, flat_start=True)
    obs = est.observability_analysis()
    assert obs.observable
    act_tbl = est.active_measurement_table
    assert not np.any(np.asarray(act_tbl.angle_mask, dtype=bool))
    assert not np.any(np.asarray(act_tbl.meas_type_code, dtype=np.int16) == MEAS_TYPE_AC_ANGLE_IGNORED)
    if act_tbl.meas_type is not None and int(np.asarray(act_tbl.meas_type).size) > 0:
        for mt_s in np.asarray(act_tbl.meas_type, dtype=object).tolist():
            if mt_s:
                assert str(mt_s).strip().upper() not in AC_ANGLE_MEAS_TYPE_NAMES

    res = est.estimate(observability=obs)
    assert res.converged
    th_est, _ = est._unpack_state(res.x)
    for v_ref_pos in est.ref_voltages.keys():
        assert float(th_est[v_ref_pos]) == 0.0


def test_fluid_passive_pipe_capacity_prefilter_and_flat_start_secant_homotopy(tmp_path: Path):
    """验证无源管段物理容量上限预过滤与混合列式盲支路链平启动阻尼割线同伦。"""
    steam_lines = [
        "<SteamMedium>",
        "@ heat_capacity ambient_enthalpy feedwater_enthalpy reference_enthalpy reference_temperature",
        "# 2.1 2500.0 419.0 2800.0 200.0",
        "</SteamMedium>",
        "<SteamNode>",
        "@ idx name pressure enthalpy run_stat",
        "# 1 sn_1 8.5 2950.0 1",
        "# 2 sn_2 8.5 2950.0 1",
        "# 3 sn_3 8.5 2950.0 1",
        "</SteamNode>",
        "<SteamSource>",
        "@ idx name node control_type pressure_set flow_set enthalpy_set alpha flow_min flow_max run_stat",
        "# 1 ss_1 1 PRESSURE 10.0 0.0 3000.0 1.0 0.0 50.0 1",
        "</SteamSource>",
        "<SteamLoad>",
        "@ idx name node flow_set condensate_enthalpy run_stat",
        "# 1 sl_3 3 2.0 419.0 1",
        "</SteamLoad>",
        "<SteamPipe>",
        "@ idx name i_node j_node conductance heat_loss run_stat",
        "# 1 sp_1_2 1 2 1.0 1e-5 1",
        "# 2 sp_2_3 2 3 1.0 1e-5 1",
        "</SteamPipe>",
    ]
    e_path = tmp_path / "steam_chain.e"
    e_path.write_text("\n".join(steam_lines) + "\n", encoding="utf-8")

    # 真解：q = 2.0 -> Δ(p^2) = q^2 / c^2 = 4.0 -> p1=10.0 (π=100), p2=sqrt(96)=9.797959, p3=sqrt(92)=9.591663
    # 故意不给任何正常流量量测，仅给一条超物理极限粗差 FLOW_FROM = 8000.0（细管 c=1.0 在 p_hi~35 下极限约 35）
    meas_lines = [
        "<Measurement>",
        "@ idx name dev_type dev_name meas_type weight valid value",
        "# 1 m1 SteamNode sn_1 PRESSURE 400.0 1 10.0",
        "# 2 m2 SteamNode sn_3 PRESSURE 400.0 1 9.5916630466",
        "# 3 m3 SteamNode sn_1 ENTHALPY 4.0 1 3000.0",
        "# 4 m4 SteamNode sn_2 ENTHALPY 4.0 1 2999.9",
        "# 5 m5 SteamNode sn_3 ENTHALPY 4.0 1 2999.8",
        "# 6 m_huge SteamPipe sp_1_2 FLOW_FROM 100.0 1 8000.0",
        "# 7 m_ld SteamLoad sl_3 FLOW 100.0 1 2.0",
        "</Measurement>",
    ]
    m_path = tmp_path / "steam_chain.meas"
    m_path.write_text("\n".join(meas_lines) + "\n", encoding="utf-8")

    est = SteamStateEstimator(load_steam_network_from_e_file(str(e_path)), str(m_path), parameters=SE_PARAMS, flat_start=True)
    est.prepare()
    # 验证 m_huge (idx=6) 在预过滤阶段即因超出无源支路物理容量极限被剔除
    raw_tbl = est.measurements.table
    reasons = getattr(raw_tbl, "prefilter_reason", None)
    assert reasons is not None
    assert reasons[5] == REASON_DEVICE_LIMIT_EXCEEDED

    res = est.estimate()
    assert res.converged
    assert res.iterations <= 15
    p_est = np.sqrt(np.maximum(res.x[:3], 1e-12))
    assert p_est[0] == pytest.approx(10.0, abs=1e-2)
    assert p_est[1] == pytest.approx(np.sqrt(96.0), abs=2e-2)
    assert p_est[2] == pytest.approx(np.sqrt(92.0), abs=2e-2)
