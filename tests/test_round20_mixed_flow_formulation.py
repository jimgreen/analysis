# -*- coding: utf-8 -*-
"""第 20 轮回归测试：流体混合列式（无源流量状态 + 带导纳不确定度本构）与 BDR 幅值代理。

覆盖：
1. 留一（删除）预测幅值代理：粗差行不再借被拖偏的估计值自抬门限，正常行保持真实幅值；
2. 混合列式全量测零噪声真值复现，本构残差趋零；
3. 无源流量盒约束不窄于势能界下的物理可达流量 c·sqrt(π_hi − π_lo)；
4. 主循环结束后冻结自适应恢复掩码，结果附近模型连续（中心差分与解析雅可比一致）；
5. 统计驻点收敛证书阈值为正且有限。
"""
from pathlib import Path

import numpy as np
import pytest

import algorithm_parameters
from model.steam_model import load_steam_network_from_e_file
from secore.fluid_se import FluidStateEstimator
from secore.se_math import deleted_prediction_magnitude_proxy
from secore.steam_se import SteamStateEstimator

SE_PARAMS = algorithm_parameters.StateEstimationParameters(
    tol=1e-6,
    max_iter=30,
    diff_step=1e-6,
    flat_start=True,
    bad_threshold=3.0,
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

_STEAM_MESH = [
    "<SteamMedium>",
    "@ heat_capacity ambient_enthalpy feedwater_enthalpy reference_enthalpy reference_temperature",
    "# 2.1 2500.0 419.0 2800.0 200.0",
    "</SteamMedium>",
    "<SteamNode>",
    "@ idx name pressure enthalpy run_stat",
    "# 1 sn_1 10.0 3000.0 1",
    "# 2 sn_2 9.8 2985.0 1",
    "# 3 sn_3 9.6 2970.0 1",
    "# 4 sn_4 9.5 2960.0 1",
    "</SteamNode>",
    "<SteamSource>",
    "@ idx name node control_type pressure_set flow_set enthalpy_set alpha flow_min flow_max run_stat",
    "# 1 ss_1 1 PRESSURE 10.0 0.0 3000.0 1.0 0.0 50.0 1",
    "</SteamSource>",
    "<SteamLoad>",
    "@ idx name node flow_set condensate_enthalpy run_stat",
    "# 1 sl_2 2 0.20 419.0 1",
    "# 2 sl_3 3 0.20 419.0 1",
    "# 3 sl_4 4 0.10 419.0 1",
    "</SteamLoad>",
    "<SteamPipe>",
    "@ idx name i_node j_node conductance heat_loss run_stat",
    "# 1 sp_1_2 1 2 1.2 2e-5 1",
    "# 2 sp_2_3 2 3 1.2 2e-5 1",
    "# 3 sp_1_3 1 3 0.8 2e-5 1",
    "# 4 sp_3_4 3 4 1.0 2e-5 1",
    "</SteamPipe>",
]
_MEAS_SPECS = [
    ("SteamNode", "sn_1", "PRESSURE", 400.0),
    ("SteamNode", "sn_2", "PRESSURE", 400.0),
    ("SteamNode", "sn_3", "PRESSURE", 400.0),
    ("SteamNode", "sn_4", "PRESSURE", 400.0),
    ("SteamNode", "sn_1", "ENTHALPY", 4.0),
    ("SteamNode", "sn_2", "ENTHALPY", 4.0),
    ("SteamNode", "sn_3", "ENTHALPY", 4.0),
    ("SteamNode", "sn_4", "ENTHALPY", 4.0),
    ("SteamPipe", "sp_1_2", "FLOW_FROM", 100.0),
    ("SteamPipe", "sp_2_3", "FLOW_FROM", 100.0),
    ("SteamPipe", "sp_1_3", "FLOW_FROM", 100.0),
    ("SteamPipe", "sp_3_4", "FLOW_FROM", 100.0),
]


def _write_meas(path: Path, values) -> None:
    rows = ["<Measurement>", "@ idx name dev_type dev_name meas_type weight valid value"]
    for k, ((dt, dn, mt, w), v) in enumerate(zip(_MEAS_SPECS, values), start=1):
        rows.append(f"# {k} m{k} {dt} {dn} {mt} {w} 1 {float(v):.12g}")
    rows.append("</Measurement>")
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def _truth_estimator(tmp_path: Path):
    """以网络初值为真值生成全量零噪声量测，返回 (估计器, 经典布局真值)。"""
    e_path = tmp_path / "steam_mesh_r20.e"
    e_path.write_text("\n".join(_STEAM_MESH) + "\n", encoding="utf-8")
    m_path = tmp_path / "steam_mesh_r20.meas"
    _write_meas(m_path, [1.0] * len(_MEAS_SPECS))
    ref = SteamStateEstimator(load_steam_network_from_e_file(str(e_path)), str(m_path), parameters=SE_PARAMS, flat_start=False)
    ref.prepare()
    x_true = ref.initial_state()
    z_true = ref.evaluate(x_true, ref.active_measurements)
    _write_meas(m_path, z_true)
    est = SteamStateEstimator(load_steam_network_from_e_file(str(e_path)), str(m_path), parameters=SE_PARAMS, flat_start=True)
    return est, np.asarray(x_true, dtype=np.float64)


def test_deleted_prediction_proxy_blocks_gross_error_self_masking():
    # 行 0：正常行（r ≈ S·e）；行 1：粗差把估计值拖偏（z=-8505、ẑ=-3838，S=0.04）
    z = np.array([10.3, -8505.0])
    z_est = np.array([10.0, -3838.0])
    r = z - z_est
    w = np.array([1.0, 1.0])
    s_red = np.array([0.5, 0.04])
    lev = (1.0 - s_red) / w
    mu = deleted_prediction_magnitude_proxy(z, z_est, r, w, lev)
    # 正常行：留一预测 10.3 - 0.3/0.5 = 9.7，同号取小 → 9.7（≈ 真实幅值）
    assert mu[0] == pytest.approx(9.7)
    # 粗差行：留一预测 -8505 + 4667/0.04 > 0 与 ẑ 反号 → 幅值 0，不再自抬门限
    assert mu[1] == 0.0
    # 无杠杆信息时退化为 ẑ
    assert np.array_equal(deleted_prediction_magnitude_proxy(z, z_est, r, w, None), z_est)


def test_mixed_formulation_full_measurement_truth_reproduction(tmp_path):
    est, x_true = _truth_estimator(tmp_path)
    if not bool(getattr(FluidStateEstimator, "MIXED_FLOW_FORMULATION", False)):
        pytest.skip("混合列式未启用")
    res = est.estimate()
    assert res.converged
    assert est._mixed_active()
    x_ref = est._lift_state_to_layout(x_true.copy())
    assert res.x.size == x_ref.size > x_true.size
    pot = slice(0, est.n_potential)
    assert np.max(np.abs(res.x[pot] - x_ref[pot]) / np.abs(x_ref[pot])) < 1e-6
    q_sl = slice(est.base_passive_flow, est.base_supply_temperature)
    assert np.allclose(res.x[q_sl], est._classic_passive_flows(res.x[pot]), rtol=1e-6, atol=1e-9)
    assert np.max(np.abs(res.x[q_sl] - x_ref[q_sl])) < 1e-6
    # 本构行（内部等式）残差趋零
    law_rows = [k for k, m in enumerate(est.active_measurements) if str(m.meas_type) == "PIPE_LAW"]
    assert law_rows and float(np.max(np.abs(res.residual[law_rows]))) < 1e-8


def test_mixed_passive_flow_bounds_cover_physically_reachable_flow(tmp_path):
    est, _x_true = _truth_estimator(tmp_path)
    if not bool(getattr(FluidStateEstimator, "MIXED_FLOW_FORMULATION", False)):
        pytest.skip("混合列式未启用")
    est.analyze_observability(add_pseudo=True)
    lo, hi = est.state_bounds()
    net = est.network
    span = float(np.max(hi[: est.n_potential])) - max(float(np.min(lo[: est.n_potential])), 0.0)
    c = np.abs(np.asarray(net.edge_conductance[net.passive_edge_pos], dtype=np.float64))
    q_sl = slice(est.base_passive_flow, est.base_supply_temperature)
    assert np.all(hi[q_sl] >= c * np.sqrt(span) * (1.0 - 1e-12))
    assert np.all(lo[q_sl] <= -c * np.sqrt(span) * (1.0 - 1e-12))
    # 任意势能盒内状态的本构恢复流量都不越界（state_ties 与 clip 相容）
    x = est.initial_state()
    x[: est.n_potential] = np.linspace(hi[0] * 0.999, max(lo[0], 1e-9), est.n_potential)
    x = est._apply_state_ties(x)
    assert np.all(x[q_sl] <= hi[q_sl]) and np.all(x[q_sl] >= lo[q_sl])


def test_mixed_restore_mask_frozen_after_main_loop_keeps_model_smooth(tmp_path):
    est, _x_true = _truth_estimator(tmp_path)
    if not bool(getattr(FluidStateEstimator, "MIXED_FLOW_FORMULATION", False)):
        pytest.skip("混合列式未启用")
    res = est.estimate()
    assert res.converged
    frozen = getattr(est, "_frozen_restore_mask", None)
    assert frozen is not None and frozen.size == int(est.n_passive_flow)
    q_cl, d_cl = est._classic_passive_flow_and_deriv(res.x[: est.n_potential])
    assert np.array_equal(frozen, est._pipe_law_restore_mask_raw(q_cl, d_cl))
    # 冻结掩码下，结果点附近中心差分与解析雅可比一致（模型在终端投影 / 杠杆统计中连续）
    H = est.jacobian_sparse(res.x).toarray()
    sc = np.asarray(est.state_base_scales(), dtype=np.float64)
    for j in range(res.x.size):
        h = 1e-7 * sc[j]
        xp = res.x.copy()
        xm = res.x.copy()
        xp[j] += h
        xm[j] -= h
        fd = (est.evaluate(xp) - est.evaluate(xm)) / (2.0 * h)
        assert np.allclose(H[:, j], fd, rtol=1e-4, atol=1e-6 * max(1.0, float(np.max(np.abs(H[:, j]))))), f"col {j}"
    # 下一次 estimate 入口解冻
    est.estimate(x0=res.x)
    assert getattr(est, "_frozen_restore_mask", None) is not None  # 新一轮主循环结束后重新冻结


def test_stationarity_certificate_threshold_is_positive():
    eps = float(FluidStateEstimator.STATIONARITY_CERT_CHI2)
    assert np.isfinite(eps) and 0.0 < eps < 1e-2


def test_mixed_hall_violation_collinear_leaf_flow_pseudo_and_multi_energy(tmp_path):
    """回归 #49：同支路流量量测在经典布局形成 2x2 假匹配掩盖盲母节点压力自由度，混合布局应精准补齐且多能无量纲秩诊断零误判。"""
    from secore.hybrid_se import HybridStateEstimator
    from secore.se_math import sparse_structural_rank

    e_file = tmp_path / "me_hall.e"
    m_file = tmp_path / "me_hall.meas"
    e_file.write_text(
        "\n".join(
            [
                "<Model>",
                "@ p_base u_unit p_unit i_unit",
                "# 100.0 kV MW kA",
                "</Model>",
                "<ACNode>",
                "@ idx name vbase voltage angle isl run_stat",
                "# 1 ac1 110.0 110.0 0.0 1 1",
                "# 2 ac2 110.0 109.5 -0.8 1 1",
                "</ACNode>",
                "<ACBranch>",
                "@ idx name i_node j_node r x b run_stat",
                "# 1 br12 1 2 0.002 0.02 0.0 1",
                "</ACBranch>",
                "<ACGenerator>",
                "@ idx name node control_type p_set q_set v_set alpha run_stat",
                "# 1 g1 1 SLACK 0.0 0.0 110.0 1.0 1",
                "# 2 g2 2 PV 20.0 0.0 109.5 1.0 1",
                "</ACGenerator>",
                "<GasMedium>",
                "@ density compressibility molar_mass temperature flow_factor",
                "# 0.8 1.0 0.018 288.15 1.0",
                "</GasMedium>",
                "<GasNode>",
                "@ idx name pressure run_stat",
                "# 1 gn1 50.0 1",
                "# 2 gn2 48.0 1",
                "# 3 gn3 46.0 1",
                "</GasNode>",
                "<GasSource>",
                "@ idx name node control_type pressure_set flow_set alpha flow_min flow_max run_stat",
                "# 1 gs1 1 PRESSURE 50.0 0.0 1.0 0.0 500.0 1",
                "</GasSource>",
                "<GasLoad>",
                "@ idx name node flow_set run_stat",
                "# 1 gl2 2 1.2 1",
                "# 2 gl3 3 0.0 1",
                "</GasLoad>",
                "<GasPipe>",
                "@ idx name i_node j_node conductance run_stat",
                "# 1 gp12 1 2 50.0 1",
                "# 2 gp23 2 3 50.0 1",
                "</GasPipe>",
                "<GasToElectric>",
                "@ idx name gas_load_name electric_gen_name control_type g2e_coeff run_stat",
                "# 1 g2e1 gl2 g2 P 16.666667 1",
                "</GasToElectric>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    # gn2 为盲负荷节点，gn3 为零注入叶子节点（FLOW_BALANCE），支路 gp23 另有 FLOW_FROM 量测：
    # 经典布局中 gp23 的 FLOW_FROM 与 gn3 的 FLOW_BALANCE 形成 2x2 块假匹配掩盖 π2,π3 平移自由度
    m_file.write_text(
        "\n".join(
            [
                "<Measurement>",
                "@ idx name dev_type dev_name meas_type weight valid value",
                "# 1 m1 ACNode ac1 V 100.0 1 110.0",
                "# 2 m2 ACNode ac2 V 100.0 1 109.5",
                "# 3 m3 ACBranch br12 P_FROM 100.0 1 -20.0",
                "# 4 m4 ACBranch br12 Q_FROM 100.0 1 1.0",
                "# 5 m5 GasNode gn1 PRESSURE 100.0 1 50.0",
                "# 6 m6 GasPipe gp23 FLOW_FROM 100.0 1 0.0",
                "</Measurement>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    me_est = HybridStateEstimator(e_file, m_file, parameters=SE_PARAMS, flat_start=True)
    me_est.prepare()
    x0 = me_est._multi_energy_initial_state()
    H0 = me_est._multi_energy_jacobian_sparse(x0)
    assert int(np.count_nonzero(H0.data == 0.0)) == 0
    assert sparse_structural_rank(H0) == me_est.multi_energy_state_count

    obs0 = me_est._multi_energy_observability_analysis(x0)
    assert obs0.observable and obs0.deficiency == 0

    se_res = me_est.run(remove_bad_data=True, verbose=False)
    assert se_res is not None and se_res.statistics.converged

    # 进一步校验：若人为遮蔽气源压力量测行 m5，跨能域亏秩诊断应仅报真实压力平移缺秩，绝不因电侧导纳误杀全部无源流量列
    all_rows = np.arange(me_est.multi_energy_measurement_count, dtype=np.int64)
    tbl = me_est._multi_energy_measurement_table
    drop_m5 = [int(i) for i in all_rows if str(tbl.name[i]) != "m5"]
    obs_drop = me_est._multi_energy_observability_analysis(x0, measurement_rows=np.asarray(drop_m5, dtype=np.int64))
    assert not obs_drop.observable
    assert 1 <= obs_drop.deficiency <= 2


def test_filter_batch_preserving_structural_rank_adapts_to_dynamic_jacobian_rank():
    """回归 R19 #50：迎风流向/恢复掩码切换导致当前 H 结构秩低于旧轮缓存 baseline_rank 时，不死锁返回空集。"""
    from scipy.sparse import csr_matrix
    from secore.se_math import filter_batch_preserving_structural_rank, sparse_structural_rank

    # 4 列系统，第 3 列因流向脱耦全零，当前最大真实结构秩为 3（而旧轮 baseline_rank=4）
    # 行 0,1 为列 0 的冗余测量（其一为强粗差可安全删除），行 2 支撑列 1，行 3 支撑列 2（临界桥不可删）
    H = csr_matrix(
        np.asarray(
            [
                [1.0, 0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ],
            dtype=np.float64,
        )
    )
    act = np.ones(4, dtype=bool)
    w = np.ones(4, dtype=np.float64)
    safe_idx, crit_idx = filter_batch_preserving_structural_rank(
        H,
        act,
        w,
        [0, 3],
        baseline_rank=4,
    )
    # 候选 0（行 0）冗余可删，候选 1（行 3）为列 2 唯一支撑必须保留；删后结构秩保持为 3
    assert safe_idx == [0]
    assert 1 in crit_idx
    keep = np.array([r for i, r in enumerate([0, 1, 2, 3]) if i not in {0}])
    assert sparse_structural_rank(H[keep]) == 3


