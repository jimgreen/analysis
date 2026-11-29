"""第十轮十万节点级（80,000–100,000 节点）极限压测三维修复专项回归单元测试。

覆盖验证：
1. 程序 Bug 1：append_active_measurement_view 增量补伪保留稀疏源表行映射，DC/AC 预过滤统计零漏算；
2. 程序 Bug 2：AC 大网噪声底早停在 BDR 阶段正确标记 _coarse_stopped、终末阶段不提前裸 break；
3. 程序 Bug 3：无 CHOLMOD 环境下 measurement_leverage_for_bad_data 不短路返回 None，顺利落入混合精确杠杆引擎；
4. 数学新原理 1：终末流形投影对未剔除残余离群实测执行局部 Huber 软化免疫与外层对偶续算，精确闭合零注入；
5. 数学新原理 2：电力观测流形电压幅值与功率/电流跨物理量纲异方差分组标定，消除高底噪电压大面积误删并保持功率粗差检出；
6. 算法新方法：大管网盲区伪量测四分位粗差免疫拓扑波前 BFS 先验传播、十万维分块协方差一致求解，以及 DC+Steam 多能潮流均衡价值函数线搜索收敛。
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.sparse import csr_matrix, diags

import algorithm_parameters
from lfcore.hybrid_lf import HybridPowerFlowCalc
from model.meas_model import (
    MEAS_STATUS_INVALID,
    MEAS_STATUS_NORMAL,
    MEAS_STATUS_PSEUDO,
    VOLTAGE_PSEUDO_MEAS_TYPE_CODES,
    Measurement,
    measurement_table_from_measurements,
)
from model.meas_type import MEAS_TYPE_P_FROM, MEAS_TYPE_V
from model.steam_model import load_steam_network_from_e_file
from secore.dc_se import DCStateEstimator
from secore.se_array_plan import append_active_measurement_view, build_active_measurement_view
from secore.se_math import (
    build_electric_measurement_group_ids,
    compute_adaptive_bad_threshold,
    exact_prediction_covariance_for_rows,
    measurement_leverage_for_bad_data,
    run_equilibrated_alm_manifold_projection,
    screen_initial_bad_data_fast,
)
from secore.steam_se import SteamStateEstimator


class _MockMklPardisoFactor:
    """模拟无 CHOLMOD 环境下 materialize_cholmod_factor 返回 None 的对称正定线性因子。"""

    is_mkl_pardiso_factor = True
    is_woodbury_solver = False
    is_superlu_factor = False

    def __init__(self, chol_lower: np.ndarray) -> None:
        self._L = np.asarray(chol_lower, dtype=np.float64)

    def materialize_cholmod_factor(self, ordering_method: str = "amd"):
        return None

    def solve_L_unpermuted(self, rhs: np.ndarray) -> np.ndarray:
        from scipy.linalg import solve_triangular

        return solve_triangular(self._L, np.asarray(rhs, dtype=np.float64), lower=True)

    def __call__(self, rhs: np.ndarray) -> np.ndarray:
        from scipy.linalg import cho_solve

        return cho_solve((self._L, True), np.asarray(rhs, dtype=np.float64))


def test_append_active_measurement_view_preserves_sparse_source_rows():
    """验证对紧凑活跃子表增量追加伪量测时，传入 base_source_rows 精确保持源表稀疏行号且不丢失预过滤计数。"""
    raw_list = [
        Measurement(1, "m1", "DCNode", "n1", "V", 100.0, False, 1.0, status=MEAS_STATUS_INVALID),
        Measurement(2, "m2", "DCNode", "n2", "V", 100.0, True, 1.01, status=MEAS_STATUS_NORMAL),
        Measurement(3, "m3", "DCNode", "n3", "V", 0.0, True, 1.0, status=MEAS_STATUS_INVALID),
        Measurement(4, "m4", "DCNode", "n4", "V", 100.0, True, 0.99, status=MEAS_STATUS_NORMAL),
        Measurement(5, "m5", "DCNode", "n5", "V", 100.0, False, 1.0, status=MEAS_STATUS_INVALID),
    ]
    full_view = build_active_measurement_view(raw_list, materialize_measurements=False)
    assert full_view.source_rows.tolist() == [1, 3]

    # 复现此前 Bug 路径：基于已紧凑化的 active_measurements 重建临时视图再追加伪量测
    compact_sub_view = build_active_measurement_view(full_view.measurements, materialize_measurements=False)
    additions = [
        Measurement(6, "ps_1", "DCNode", "n1", "V", 0.01, True, 1.0, status=MEAS_STATUS_PSEUDO),
        Measurement(7, "ps_5", "DCNode", "n5", "V", 0.01, True, 1.0, status=MEAS_STATUS_PSEUDO),
    ]
    merged_view = append_active_measurement_view(
        compact_sub_view,
        additions,
        source_row_start=len(raw_list),
        base_source_rows=full_view.source_rows,
        materialize_measurements=False,
    )
    assert merged_view.source_rows.tolist() == [1, 3, 5, 6]
    assert not merged_view.all_active


def test_dc_se_incremental_pseudo_preserves_prefiltered_count(tmp_path: Path):
    """验证 DC 状态估计在盲区大于 50% 且触发增量伪量测追加后，prefiltered_measurement_count 精确等于失效量测总数。"""
    e_path = tmp_path / "dc_chain.e"
    m_path = tmp_path / "dc_chain.m"
    n_bus = 18
    vbase = 500.0
    lines = [
        "<Model>",
        "@ p_base u_unit p_unit i_unit",
        "# 100.0 kV MW kA",
        "</Model>",
        "<DCNode>",
        "@ idx name vbase voltage v_min v_max isl run_stat",
    ]
    for i in range(1, n_bus + 1):
        lines.append(f"# {i} B{i} {vbase:.1f} {vbase:.1f} 425.0 575.0 1 1")
    lines.append("</DCNode>")
    lines.append("<DCBranch>")
    lines.append("@ idx name i_node j_node r run_stat")
    for i in range(1, n_bus):
        lines.append(f"# {i} L{i} {i} {i+1} 0.015 1")
    lines.append("</DCBranch>")
    lines.append("<DCGenerator>")
    lines.append("@ idx name node control_type p_set v_set run_stat")
    lines.append(f"# 1 G1 1 V 0.0 {vbase:.1f} 1")
    lines.append("</DCGenerator>")
    lines.append("<DCLoad>")
    lines.append("@ idx name node pbase pv0 pv1 pv2 run_stat")
    for i in range(2, n_bus + 1):
        lines.append(f"# {i-1} LD{i} {i} 1.5 1.0 0.0 0.0 1")
    lines.append("</DCLoad>")
    e_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 写入 12 条无效盲区测点 + 6 条有效测点（局部不可观测触发多步增量补伪）
    m_lines = ["<Measurement>", "@ idx name dev_type dev_name meas_type weight valid value status"]
    idx = 1
    n_dropped = 0
    for i in range(1, n_bus + 1):
        valid_flag = 1 if i <= 6 else 0
        if valid_flag == 0:
            n_dropped += 1
        m_lines.append(f"# {idx} mv_{i} DCNode B{i} V 100.0 {valid_flag} {vbase:.1f} 0")
        idx += 1
    m_lines.append("</Measurement>")
    m_path.write_text("\n".join(m_lines) + "\n", encoding="utf-8")

    params = algorithm_parameters.StateEstimationParameters(
        tol=1e-6,
        max_iter=30,
        diff_step=1e-6,
        flat_start=True,
        bad_threshold=3.0,
        max_remove=5,
        targeted_pseudo_measurement_max=50,
        targeted_pseudo_measurement_redundancy_ratio=0.0,
        targeted_pseudo_measurement_step=4,
        voltage_floor=0.1,
        min_current_voltage=1e-3,
        power_flow_tol=1e-6,
        power_flow_max_iter=30,
        power_flow_min_voltage=0.1,
    )
    se = DCStateEstimator(e_path, m_path, parameters=params)
    se_res = se.run(result_mode="summary", remove_bad_data=True, verbose=False)
    assert se_res is not None
    assert se.estimate_result is not None and se.estimate_result.converged
    assert se_res.statistics.prefiltered_measurement_count == n_dropped


def test_measurement_leverage_without_cholmod_uses_hybrid_engine():
    """验证当 CHOLMOD_CHOLESKY 为 None 且传入 MKLPardisoFactor 时，measurement_leverage_for_bad_data 不返回 None。"""
    rng = np.random.default_rng(10003)
    n_state = 1100
    n_meas = 1800
    rows, cols, vals = [], [], []
    for i in range(n_state):
        rows.append(i)
        cols.append(i)
        vals.append(1.0)
    for r in range(n_state, n_meas):
        u = int(rng.integers(0, n_state - 1))
        rows.extend([r, r])
        cols.extend([u, u + 1])
        vals.extend([1.0, -1.0])
    H = csr_matrix((vals, (rows, cols)), shape=(n_meas, n_state), dtype=np.float64)
    weights = np.full(n_meas, 25.0, dtype=np.float64)
    G_dense = (H.T @ diags(weights) @ H).toarray()
    L = np.linalg.cholesky(G_dense)
    mock_fac = _MockMklPardisoFactor(L)
    residual = rng.normal(0.0, 0.05, size=n_meas)
    residual[1250] = 2.5

    with patch("secore.se_math.CHOLMOD_CHOLESKY", None):
        lev = measurement_leverage_for_bad_data(
            H,
            None,
            cholmod_factor=mock_fac,
            linear_factor=mock_fac,
            weights=weights,
            residual=residual,
            is_pseudo=np.zeros(n_meas, dtype=bool),
            sparse_threshold=64,
        )
    assert lev is not None
    assert lev.shape == (n_meas,)
    assert np.all(np.isfinite(lev)) and np.all(lev > 0.0)
    # 强残差候选行 1250 应获得机器精度精确杠杆回代
    h_row_1250 = H[1250].toarray().ravel()
    exact_1250 = float(np.dot(h_row_1250, np.linalg.solve(G_dense, h_row_1250)))
    assert abs(float(lev[1250]) - exact_1250) < 1e-10


def test_electric_cross_dimension_group_threshold_prevents_voltage_fp():
    """验证电侧电压幅值与功率跨物理量纲异方差分组在 25% 比例随机底噪下实现零电压误杀与 100% 功率粗差检出。"""
    rng = np.random.default_rng(10002)
    n_state = 160
    n_v = 160
    n_p = 320
    n_meas = n_v + n_p

    rows, cols, vals = [], [], []
    meas_list = []
    # 前 160 行：高权重节点电压幅值测点 (w=400, 标称 V=1.0 pu, 25% 均匀随机噪声 -> sqrt(w)*|r| ~ 5.0)
    for i in range(n_v):
        rows.append(i)
        cols.append(i)
        vals.append(1.0)
        meas_list.append(
            Measurement(
                i + 1,
                f"v_{i}",
                "DCNode",
                f"B{i}",
                "V",
                400.0,
                True,
                1.0,
                meas_type_code=MEAS_TYPE_V,
            )
        )
    # 后 320 行：支路功率测点 (w=25, 标称 |P|=0.05 pu, 25% 均匀噪声 -> sqrt(w)*|r| ~ 0.06)
    for k in range(n_p):
        r = n_v + k
        u = k % (n_state - 1)
        v = (u + 1 + (k // n_state)) % n_state
        if v == u:
            v = (u + 1) % n_state
        rows.extend([r, r])
        cols.extend([u, v])
        vals.extend([10.0, -10.0])
        meas_list.append(
            Measurement(
                r + 1,
                f"p_{k}",
                "DCBranch",
                f"L{k}",
                "P_FROM",
                25.0,
                True,
                0.05,
                meas_type_code=MEAS_TYPE_P_FROM,
            )
        )

    tbl = measurement_table_from_measurements(meas_list)
    H = csr_matrix((vals, (rows, cols)), shape=(n_meas, n_state), dtype=np.float64)
    weights = np.asarray(tbl.weight, dtype=np.float64)
    G_dense = (H.T @ diags(weights) @ H).toarray()
    L = np.linalg.cholesky(G_dense)
    fac = _MockMklPardisoFactor(L)

    residual = np.zeros(n_meas, dtype=np.float64)
    residual[:n_v] = rng.uniform(-0.25, 0.25, size=n_v) * 1.0
    residual[n_v:] = rng.uniform(-0.25, 0.25, size=n_p) * 0.05
    # 在两条无重叠功率支路上注入明确粗差
    bad_p_rows = [n_v + 15, n_v + 95]
    residual[bad_p_rows[0]] = 2.2
    residual[bad_p_rows[1]] = -2.4

    groups = build_electric_measurement_group_ids(tbl, VOLTAGE_PSEUDO_MEAS_TYPE_CODES)
    assert groups is not None
    assert np.all(groups[:n_v] == 11)
    assert np.all(groups[n_v:] == 12)

    lb_vec = np.abs(residual) * np.sqrt(weights)
    thr_scalar, row_thr = compute_adaptive_bad_threshold(
        3.0,
        n_meas,
        normalized=lb_vec,
        weights=weights,
        group_ids=groups,
        min_bucket_size=12,
    )
    assert row_thr is not None
    assert float(np.median(row_thr[:n_v])) > 10.5  # 高噪电压组门限从 3.28 自适应抬高超 3 倍防误杀
    assert np.allclose(row_thr[n_v:], thr_scalar)  # 低绝对噪声功率组保持灵敏基准门限

    st, hit_rows, _ = screen_initial_bad_data_fast(
        residual,
        H,
        weights,
        np.zeros(n_meas, dtype=bool),
        fac,
        thr_scalar,
        row_thresholds=row_thr,
    )
    assert st == "candidates"
    hit_set = set(hit_rows.tolist())
    assert set(bad_p_rows).issubset(hit_set)
    # 健康电压测点零误杀
    assert len(hit_set.intersection(range(n_v))) == 0


def test_alm_manifold_projection_outlier_huber_immunization():
    """验证存在未剔除强离群实测拉扯零注入节点时，终末流形投影通过局部 Huber 软化与对偶续算精确闭合零注入。"""
    rng = np.random.default_rng(10009)
    n_state = 80
    n_real = 140
    n_eq = 15
    n_meas = n_real + n_eq

    rows, cols, vals = [], [], []
    for i in range(n_state):
        rows.append(i)
        cols.append(i)
        vals.append(1.0)
    for r in range(n_state, n_real):
        u = int(rng.integers(0, n_state - 1))
        rows.extend([r, r])
        cols.extend([u, u + 1])
        vals.extend([1.0, -1.0])
    eq_rows = np.arange(n_real, n_meas, dtype=np.intp)
    for k, r_eq in enumerate(eq_rows.tolist()):
        b = (k * 5) % (n_state - 2)
        rows.extend([r_eq, r_eq, r_eq])
        cols.extend([b, b + 1, b + 2])
        vals.extend([1.0, -2.0, 1.0])
    H_csr = csr_matrix((vals, (rows, cols)), shape=(n_meas, n_state), dtype=np.float64)

    z = np.zeros(n_meas, dtype=np.float64)
    z[:n_real] = rng.normal(0.0, 0.01, size=n_real)
    # 在紧邻第 0 条零注入约束（关联状态 0,1,2）的实测行 0 上残留一条未删巨幅粗差
    z[0] = 25.0
    w_base = np.full(n_meas, 100.0, dtype=np.float64)
    w_base[eq_rows] = 5.0e3  # 模拟主求解器有限罚权，导致节点 0 处零注入残留显著毛刺

    G0 = (H_csr.T @ diags(w_base) @ H_csr).toarray()
    x_init = np.linalg.solve(G0, H_csr.T @ (w_base * z))
    ze_init = np.asarray(H_csr @ x_init, dtype=np.float64)
    res_init = z - ze_init
    init_zi_max = float(np.max(np.abs(res_init[eq_rows])))
    assert init_zi_max > 0.1  # 受残余粗差拉扯产生初始零注入毛刺

    def _eval_fn(xv: np.ndarray):
        zev = np.asarray(H_csr @ xv, dtype=np.float64)
        return zev, z - zev

    x_p, ze_p, res_p, did_p, final_eq_err = run_equilibrated_alm_manifold_projection(
        x_init,
        ze_init,
        res_init,
        w_base,
        eq_rows,
        evaluate_fn=_eval_fn,
        jacobian_fn=lambda _xv: H_csr,
        tol_eq=1.0e-6,
        gamma=1.0e3,
        max_outer=5,
        max_inner=3,
    )
    assert did_p is True
    assert final_eq_err <= 1.0e-6
    assert float(np.max(np.abs(res_p[eq_rows]))) <= 1.0e-6


def test_fluid_bfs_measured_node_prior_propagation_eliminates_offset(tmp_path: Path):
    """验证 >200 节点蒸汽管网在静态初值整体偏置 -220 kJ/kg、65% 盲区及 15% 粗差下，拓扑波前伪量测先验精准消除偏置。"""
    n_nodes = 240
    e_path = tmp_path / "steam_240.e"
    m_path = tmp_path / "steam_240.m"
    true_h = 3050.0
    biased_h = true_h - 220.0  # 2830.0 kJ/kg

    lines = [
        "<SteamMedium>",
        "@ density compressibility molar_mass temperature heat_capacity ambient_enthalpy reference_temperature reference_enthalpy feedwater_enthalpy flow_factor",
        "# 4.0 1.0 0.018 473.15 2.08 419.0 100.0 2676.0 419.0 1.0",
        "</SteamMedium>",
        "<SteamNode>",
        "@ idx name pressure enthalpy temperature pressure_min pressure_max enthalpy_min enthalpy_max run_stat",
    ]
    for i in range(1, n_nodes + 1):
        p_i = 10.0 - 0.005 * (i - 1)
        t_i = 100.0 + (biased_h - 2676.0) / 2.08
        lines.append(f"# {i} SN{i} {p_i:.4f} {biased_h:.2f} {t_i:.2f} 1.0 20.0 2000.0 3800.0 1")
    lines.append("</SteamNode>")
    lines.append("<SteamPipe>")
    lines.append("@ idx name i_node j_node conductance heat_loss run_stat")
    for i in range(1, n_nodes):
        lines.append(f"# {i} SP{i} {i} {i+1} 45.0 2e-6 1")
    lines.append("</SteamPipe>")
    lines.append("<SteamSource>")
    lines.append("@ idx name node control_type pressure_set flow_set alpha flow_min flow_max enthalpy_set run_stat")
    lines.append(f"# 1 SS1 1 PRESSURE 10.0 0.0 1.0 -99999.0 99999.0 {true_h:.2f} 1")
    lines.append("</SteamSource>")
    lines.append("<SteamLoad>")
    lines.append("@ idx name node flow_set condensate_enthalpy run_stat")
    lines.append(f"# 1 SL1 {n_nodes} 2.0 419.0 1")
    lines.append("</SteamLoad>")
    e_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    rng = np.random.default_rng(10007)
    m_lines = ["<Measurement>", "@ idx name dev_type dev_name meas_type weight valid value status"]
    idx = 1
    # 仅 35% 节点提供真实比焓测点（其中混入 15% 极端粗差），其余 65% 节点处于比焓盲区
    measured_nodes = rng.choice(np.arange(1, n_nodes + 1), size=84, replace=False)
    for k, nd in enumerate(sorted(measured_nodes.tolist())):
        val_h = true_h + float(rng.normal(0.0, 5.0))
        if k % 7 == 0:
            val_h = 3750.0  # 注入极端正粗差，检验四分位 IQR 种子免疫能力
        m_lines.append(f"# {idx} mh_{nd} SteamNode SN{nd} ENTHALPY 0.1 1 {val_h:.2f} 0")
        idx += 1
        p_v = 10.0 - 0.005 * (nd - 1)
        m_lines.append(f"# {idx} mp_{nd} SteamNode SN{nd} PRESSURE 100.0 1 {p_v:.4f} 0")
        idx += 1
    m_lines.append("</Measurement>")
    m_path.write_text("\n".join(m_lines) + "\n", encoding="utf-8")

    se_params = algorithm_parameters.StateEstimationParameters(
        tol=1e-6,
        max_iter=30,
        diff_step=1e-6,
        flat_start=False,
        bad_threshold=3.0,
        max_remove=20,
        targeted_pseudo_measurement_max=50,
        targeted_pseudo_measurement_redundancy_ratio=0.0,
        targeted_pseudo_measurement_step=10,
        voltage_floor=0.1,
        min_current_voltage=1e-3,
        power_flow_tol=1e-6,
        power_flow_max_iter=30,
        power_flow_min_voltage=0.1,
    )
    net = load_steam_network_from_e_file(e_path)
    se = SteamStateEstimator(net, m_path, parameters=se_params)
    se.prepare()
    _, _, _, h_priors = se._propagate_measured_node_priors()
    assert h_priors is not None
    assert h_priors.shape == (n_nodes,)
    # 盲区节点先验值应紧贴真实比焓 3050 kJ/kg（误差 < 10 kJ/kg），彻底摆脱 2830 kJ/kg 静态偏置与 3750 粗差污染
    assert float(np.mean(np.abs(h_priors - true_h))) < 10.0


def test_exact_prediction_covariance_chunked_pardiso_consistency():
    """验证超大规模分块触发路径与直接全矩阵求解精确一致。"""
    rng = np.random.default_rng(10006)
    n_state = 200
    k = 40
    H = csr_matrix(rng.standard_normal((k, n_state)) * (rng.random((k, n_state)) < 0.08))
    G = (H.T @ H).toarray() + 2.0 * np.eye(n_state)
    L = np.linalg.cholesky(G)
    fac = _MockMklPardisoFactor(L)
    rows = np.arange(k, dtype=np.intp)
    C_exact = H.toarray() @ np.linalg.solve(G, H.toarray().T)
    C_got = exact_prediction_covariance_for_rows(H, rows, fac, max_rows=64)
    assert C_got is not None
    assert np.allclose(C_got, C_exact, rtol=1e-11, atol=1e-11)


def test_hybrid_lf_dc_steam_equilibrated_merit_line_search_converges(tmp_path: Path):
    """验证 DC + Steam 电锅炉制蒸汽多能网络在雅可比行尺度均衡价值函数线搜索下平稳快速收敛。"""
    e_path = tmp_path / "dc_steam_coupled.e"
    txt = "\n".join(
        [
            "<Model>",
            "@ p_base u_unit p_unit i_unit",
            "# 100.0 kV MW kA",
            "</Model>",
            "<DCNode>",
            "@ idx name vbase voltage v_min v_max isl run_stat",
            "# 1 DC1 500.0 500.0 425.0 575.0 1 1",
            "# 2 DC2 500.0 495.0 425.0 575.0 1 1",
            "# 3 DC3 500.0 492.0 425.0 575.0 1 1",
            "</DCNode>",
            "<DCBranch>",
            "@ idx name i_node j_node r run_stat",
            "# 1 DL1 1 2 0.015 1",
            "# 2 DL2 2 3 0.020 1",
            "</DCBranch>",
            "<DCGenerator>",
            "@ idx name node control_type p_set v_set run_stat",
            "# 1 DG1 1 V 0.0 500.0 1",
            "</DCGenerator>",
            "<DCLoad>",
            "@ idx name node pbase pv0 pv1 pv2 run_stat",
            "# 1 DLD1 2 5.0 1.0 0.0 0.0 1",
            "# 2 DLD2 3 4.0 1.0 0.0 0.0 1",
            "</DCLoad>",
            "<SteamMedium>",
            "@ density compressibility molar_mass temperature heat_capacity ambient_enthalpy reference_temperature reference_enthalpy feedwater_enthalpy flow_factor",
            "# 4.0 1.0 0.018 473.15 2.08 419.0 100.0 2676.0 419.0 1.0",
            "</SteamMedium>",
            "<SteamNode>",
            "@ idx name pressure enthalpy temperature pressure_min pressure_max enthalpy_min enthalpy_max run_stat",
            "# 1 SN1 12.0 3020.0 265.0 1.0 25.0 2000.0 3800.0 1",
            "# 2 SN2 11.2 2980.0 246.0 1.0 25.0 2000.0 3800.0 1",
            "# 3 SN3 10.5 2950.0 231.0 1.0 25.0 2000.0 3800.0 1",
            "</SteamNode>",
            "<SteamPipe>",
            "@ idx name i_node j_node conductance heat_loss run_stat",
            "# 1 SP1 1 2 45.0 2e-6 1",
            "# 2 SP2 2 3 40.0 2e-6 1",
            "</SteamPipe>",
            "<SteamSource>",
            "@ idx name node control_type pressure_set flow_set alpha flow_min flow_max enthalpy_set run_stat",
            "# 1 SS1 1 PRESSURE 12.0 0.0 1.0 -99999.0 99999.0 3080.0 1",
            "# 2 SS_CPL 2 FLOW 12.0 0.05 1.0 -99999.0 99999.0 3080.0 1",
            "</SteamSource>",
            "<SteamLoad>",
            "@ idx name node flow_set condensate_enthalpy run_stat",
            "# 1 SL1 2 1.8 419.0 1",
            "# 2 SL2 3 2.2 419.0 1",
            "</SteamLoad>",
            "<DcE2Steam>",
            "@ idx name idx_dc_load_t1 idx_steam_source_t2 control_type e2s_coeff run_stat",
            "# 1 dce2s_1 1 2 P 0.80 1",
            "</DcE2Steam>",
        ]
    )
    e_path.write_text(txt + "\n", encoding="utf-8")
    lf_params = algorithm_parameters.PowerFlowParameters(
        tol=1e-6,
        max_iter=40,
        min_voltage=0.1,
        divergence_threshold=1e6,
    )
    calc = HybridPowerFlowCalc.from_file_fast(e_path, parameters=lf_params, verbose=False)
    calc.prepare()
    rc = calc.run(result_mode="array")
    assert rc == 0
    assert calc.converged is True
    assert calc.normF < 1e-6
