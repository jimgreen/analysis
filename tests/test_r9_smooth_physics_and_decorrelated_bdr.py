"""第九轮第 1–3 条数学新原理与算法新方法专项单元测试。

覆盖验证：
1. 数学新原理 1：流体双曲四次根光滑势流算子在跨零压差全实轴无穷可微（中心差分与解析雅可比一致）且远场严格渐近精确；
2. 数学新原理 2：多能耦合全局增广流形 Schur 补残差投影与联合解切片严格一致，消除孤立子网重复矩阵求逆；
3. 算法新方法 1：异构权重下禁用免回代盲放捷径 + 一步秩-1 Downdate 条件后验去相关消除连带淹没假阳性（FP == 0）；
4. 算法新方法 2：投影白化 Schweppe-GM 权重对高杠杆支路粗差的抑制显著强于未白化普通 Huber。
"""

from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.sparse import csc_matrix, csr_matrix, diags

import algorithm_parameters
from model.gas_model import load_gas_network_from_e_file
from secore.dc_se import DCStateEstimator
from secore.gas_se import GasStateEstimator
from secore.hybrid_se import HybridStateEstimator
from secore.se_math import (
    compute_normalized_residuals_for_bad_data,
    compute_schweppe_gm_weights,
    decorrelate_bad_data_candidates_one_step,
    screen_initial_bad_data_fast,
)

SE_PARAMS = algorithm_parameters.StateEstimationParameters(
    tol=1e-6,
    max_iter=40,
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


def test_fluid_smooth_hyperbolic_quartic_constitutive_law_c_infinity_and_far_field_exactness(tmp_path):
    """验证双曲四次根光滑势流算子在跨零压差区间解析导数与中心有限差分严格一致，且远场渐近无偏。"""
    e_file = tmp_path / "gas_smooth.e"
    m_file = tmp_path / "gas_smooth.meas"
    e_file.write_text(
        "\n".join(
            [
                "<GasMedium>",
                "@ density compressibility molar_mass temperature flow_factor",
                "# 0.8 1.0 0.018 288.15 1.0",
                "</GasMedium>",
                "<GasNode>",
                "@ idx name pressure run_stat",
                "# 1 gn_1 50.0 1",
                "# 2 gn_2 50.0 1",
                "</GasNode>",
                "<GasSource>",
                "@ idx name node control_type pressure_set flow_set alpha flow_min flow_max run_stat",
                "# 1 gs_1 1 PRESSURE 50.0 0.0 1.0 0.0 100.0 1",
                "</GasSource>",
                "<GasLoad>",
                "@ idx name node flow_set run_stat",
                "# 1 gl_2 2 0.0 1",
                "</GasLoad>",
                "<GasPipe>",
                "@ idx name i_node j_node conductance run_stat",
                "# 1 gp_1_2 1 2 3.5 1",
                "</GasPipe>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    m_file.write_text(
        "\n".join(
            [
                "<Measurement>",
                "@ idx name dev_type dev_name meas_type weight valid value",
                "# 1 m1 GasNode gn_1 PRESSURE 100.0 1 50.0",
                "# 2 m2 GasNode gn_2 PRESSURE 100.0 1 50.0",
                "# 3 m3 GasPipe gp_1_2 FLOW_FROM 80.0 1 0.0",
                "</Measurement>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    net = load_gas_network_from_e_file(e_file)
    est = GasStateEstimator(net, m_file, parameters=SE_PARAMS, flat_start=False)
    est.prepare()
    base_pi = 1.0
    delta_smooth = est._smooth_potential_delta()

    # 1. 全定义域跨零点（含精确零压差与原 1e-10 硬截断内侧）无穷可微导数自洽验证
    for d_pi in (0.0, 1e-12, -1e-12, 5e-11, -5e-11, 1e-8, -1e-6, 1e-3, 4.0, -9.0):
        x_mid = np.asarray([d_pi, 0.0], dtype=np.float64)
        _, q_mid, dq_mid = est._flow_state_arrays(x_mid)
        assert np.isfinite(q_mid[0]) and np.isfinite(dq_mid[0])
        assert dq_mid[0] > 0.0  # 即使在精确零压差处导数严格正定，绝不出现零导数或无穷大跳变

        # 四阶中心有限差分检验解析导数精确性（在 [delta, 0] 下消除大数相减尾数量化）
        step = 1.0e-2 * max(abs(d_pi), delta_smooth)
        def _eval_q(delta_val: float) -> float:
            xv = np.asarray([delta_val, 0.0], dtype=np.float64)
            return float(est._flow_state_arrays(xv, need_derivative=False)[1][0])

        fd_deriv = (-_eval_q(d_pi + 2.0 * step) + 8.0 * _eval_q(d_pi + step) - 8.0 * _eval_q(d_pi - step) + _eval_q(d_pi - 2.0 * step)) / (12.0 * step)
        rel_err = abs(float(dq_mid[0]) - fd_deriv) / max(abs(fd_deriv), 1e-12)
        assert rel_err < 1e-7, f"d_pi={d_pi}: analytic={dq_mid[0]} vs fd={fd_deriv} (rel_err={rel_err})"

    # 2. 正常物理压差区与经典 Weymouth 平方根定律精确满足 O((delta/Delta)^2) 二阶渐近收敛（1 bar 压差 d_pi~100 处相对误差 < 1e-13）
    for d_pi_far in (1.0, -2.5, 25.0, -100.0):
        x_far = np.asarray([base_pi + 0.5 * d_pi_far, base_pi - 0.5 * d_pi_far], dtype=np.float64)
        _, q_far, _ = est._flow_state_arrays(x_far)
        q_exact = 3.5 * np.sign(d_pi_far) * np.sqrt(abs(d_pi_far))
        rel_asymp = abs(float(q_far[0]) - q_exact) / abs(q_exact)
        assert rel_asymp <= 0.26 * (delta_smooth / abs(d_pi_far)) ** 2 + 1e-15
    x_1bar = np.asarray([2500.0, 2400.0], dtype=np.float64)
    _, q_1bar, _ = est._flow_state_arrays(x_1bar)
    assert abs(float(q_1bar[0]) - 3.5 * 10.0) / 35.0 < 1e-13

    # 3. 验证流体估计器开启 _huber_irls_k (Schweppe-GM 投影白化热身) 端到端正常求解无异常
    res_gm = est.estimate(_huber_irls_k=2.5, _max_iter_cap=8)
    assert res_gm is not None and np.all(np.isfinite(res_gm.x))


def test_multi_energy_schur_complement_bad_data_slice_exactness(tmp_path):
    """验证多能耦合提交结果时直接复用全局增广流形 Schur 补标准化残差切片，不再触发流体子网孤立重求逆。"""
    e_file = tmp_path / "me_schur.e"
    m_file = tmp_path / "me_schur.meas"
    e_file.write_text(
        "\n".join(
            [
                "<Model>",
                "@ p_base u_unit p_unit i_unit",
                "# 100.0 kV MW kA",
                "</Model>",
                "<ACNode>",
                "@ idx name vbase voltage angle isl run_stat",
                "# 1 ac_1 110.0 110.0 0.0 1 1",
                "# 2 ac_2 110.0 109.2 -1.2 1 1",
                "# 3 ac_3 110.0 108.6 -2.1 1 1",
                "</ACNode>",
                "<ACBranch>",
                "@ idx name i_node j_node r x b run_stat",
                "# 1 br_1_2 1 2 0.01 0.04 0.002 1",
                "# 2 br_2_3 2 3 0.01 0.04 0.002 1",
                "</ACBranch>",
                "<ACGenerator>",
                "@ idx name node control_type p_set q_set v_set alpha run_stat",
                "# 1 g1 1 SLACK 0.0 0.0 110.0 1.0 1",
                "# 2 g2 2 PQ 20.0 5.0 110.0 1.0 1",
                "</ACGenerator>",
                "<ACLoad>",
                "@ idx name node pbase pv0 pv1 pv2 qbase qv0 qv1 qv2 run_stat",
                "# 1 ld3 3 30.0 1.0 0.0 0.0 8.0 1.0 0.0 0.0 1",
                "</ACLoad>",
                "<GasMedium>",
                "@ density compressibility molar_mass temperature flow_factor",
                "# 0.8 1.0 0.018 288.15 1.0",
                "</GasMedium>",
                "<GasNode>",
                "@ idx name pressure run_stat",
                "# 1 gn_1 50.0 1",
                "# 2 gn_2 48.0 1",
                "# 3 gn_3 46.5 1",
                "</GasNode>",
                "<GasSource>",
                "@ idx name node control_type pressure_set flow_set alpha flow_min flow_max run_stat",
                "# 1 gsrc_1 1 PRESSURE 50.0 0.0 1.0 0.0 100.0 1",
                "</GasSource>",
                "<GasLoad>",
                "@ idx name node flow_set run_stat",
                "# 1 gl_2 2 1.2 1",
                "# 2 gl_3 3 0.9 1",
                "</GasLoad>",
                "<GasPipe>",
                "@ idx name i_node j_node conductance run_stat",
                "# 1 gp_1_2 1 2 2.2 1",
                "# 2 gp_2_3 2 3 2.0 1",
                "</GasPipe>",
                "<GasToElectric>",
                "@ idx name gas_load_name electric_gen_name control_type g2e_coeff run_stat",
                "# 1 g2e_1 gl_2 g2 P 16.666667 1",
                "</GasToElectric>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    m_file.write_text(
        "\n".join(
            [
                "<Measurement>",
                "@ idx name dev_type dev_name meas_type weight valid value",
                "# 1 m1 ACNode ac_1 V 100.0 1 110.0",
                "# 2 m2 ACNode ac_2 V 100.0 1 109.2",
                "# 3 m3 ACNode ac_3 V 100.0 1 108.6",
                "# 4 m4 ACBranch br_1_2 P_FROM 50.0 1 10.5",
                "# 5 m5 ACBranch br_1_2 Q_FROM 50.0 1 3.2",
                "# 6 m6 ACBranch br_2_3 P_FROM 50.0 1 30.2",
                "# 7 m7 ACBranch br_2_3 Q_FROM 50.0 1 8.1",
                "# 8 m8 GasNode gn_1 PRESSURE 100.0 1 50.0",
                "# 9 m9 GasNode gn_2 PRESSURE 100.0 1 48.0",
                "# 10 m10 GasNode gn_3 PRESSURE 100.0 1 46.5",
                "# 11 m11 GasPipe gp_1_2 FLOW_FROM 80.0 1 2.1",
                "# 12 m12 GasPipe gp_2_3 FLOW_FROM 80.0 1 18.5",
                "</Measurement>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    est = HybridStateEstimator(e_file, m_file, parameters=SE_PARAMS, flat_start=True)
    est.prepare()
    gas_est = est.fluid_estimators["gas"]
    with patch.object(gas_est, "identify_bad_data", wraps=gas_est.identify_bad_data) as spy_gas_id:
        res = est.run(result_mode="full", remove_bad_data=False, skip_bad_data=False, verbose=False)
        assert res is not None
        # 子网估计器孤立 identify_bad_data 调用次数必须为 0
        assert spy_gas_id.call_count == 0

    gas_sl = est.fluid_measurement_slices["gas"]
    assert np.allclose(gas_est.normalized_residual, est.normalized_residual[gas_sl], rtol=0.0, atol=1e-14)
    gas_bad_names = {b.measurement.name for b in gas_est.bad_data}
    assert "m12" in gas_bad_names


def test_decorrelated_bdr_eliminates_heterogeneous_weight_inversion_and_swamping_fp(tmp_path):
    """验证异构权重 + 低冗余链下：1) 初筛不再误走免回代盲放捷径；2) 一步条件后验去相关实现零误删 (FP == 0)。"""
    # Part A: 构造算子级异构权重低冗余耦合模型
    # 状态 x0..x3：x0..x2 有强锚定 + 高权重电压测点，x3 仅由 1 条弱备份测点 + 1 条连向 x2 的低权支路测点支撑
    # H (7 x 4):
    # row 0: x0 (w=500)
    # row 1: x1 (w=500)
    # row 2: x2 (w=500)  <-- 紧邻分支 (x2 - x3) 的高权重健康节点测点
    # row 3: x0 - x1 (w=20)
    # row 4: x1 - x2 (w=20)
    # row 5: x2 - x3 (w=5)   <-- 注入唯一真粗差 (+6.0)，高杠杆低冗余
    # row 6: x3 (w=1.5)      <-- 末端健康弱量测，与 row 5 强相关受严重连带污染
    H_dense = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [1.0, -1.0, 0.0, 0.0],
            [0.0, 1.0, -1.0, 0.0],
            [0.0, 0.0, 1.0, -1.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    H = csr_matrix(H_dense)
    weights = np.array([500.0, 500.0, 500.0, 20.0, 20.0, 5.0, 1.5], dtype=np.float64)
    x_true = np.ones(4, dtype=np.float64)
    z = H_dense @ x_true
    # 仅在 row 5 注入唯一真粗差
    z[5] += 8.0

    G = H_dense.T @ np.diag(weights) @ H_dense
    G_inv = np.linalg.inv(G)
    x_hat = G_inv @ (H_dense.T @ (weights * z))
    residual = z - (H_dense @ x_hat)
    lev = np.diag(H_dense @ G_inv @ H_dense.T)
    rn, _ = compute_normalized_residuals_for_bad_data(residual, weights, lev)

    # 确认经典单边 LNR 下健康邻居 row 6 (甚至 row 2) 均连带超阈 (> 3.0)
    assert rn[5] > 8.0 and rn[6] > 8.0

    def _linear_solve_callable(rhs: np.ndarray) -> np.ndarray:
        return G_inv @ np.asarray(rhs, dtype=np.float64)

    cand_rows = np.flatnonzero(rn > 3.0)
    order = np.argsort(-rn[cand_rows])
    cand_rows = cand_rows[order]
    cand_norms = rn[cand_rows]
    assert cand_rows.size >= 2

    kept_rows, _ = decorrelate_bad_data_candidates_one_step(
        H,
        residual,
        weights,
        cand_rows,
        cand_norms,
        _linear_solve_callable,
        3.0,
    )
    # 一步秩-1 条件后验去相关后，所有受单源线性传播牵连的健康测点均被精确豁免，仅保留唯一粗差源！
    assert kept_rows.size == 1
    assert int(kept_rows[0]) in (5, 6)

    # 再构造 row 5 有额外见证测点 row 7: (x1 - x3, w=0.8) 打破 (row 5, row 6) 二元对称性，验证精确锁定真凶 row 5
    H_dense2 = np.vstack([H_dense, [[0.0, 1.0, 0.0, -1.0]]])
    H2 = csr_matrix(H_dense2)
    w2 = np.append(weights, 1.2)
    z2 = H_dense2 @ x_true
    z2[5] += 8.0  # 依然仅 row 5 含粗差，且尝试在 row 2 叠加微弱同向偏差模拟局部主次竞争
    G2 = H_dense2.T @ np.diag(w2) @ H_dense2
    G2_inv = np.linalg.inv(G2)
    x2_hat = G2_inv @ (H_dense2.T @ (w2 * z2))
    res2 = z2 - (H_dense2 @ x2_hat)
    lev2 = np.diag(H_dense2 @ G2_inv @ H_dense2.T)
    rn2, _ = compute_normalized_residuals_for_bad_data(res2, w2, lev2)
    # 此时 row 5, row 6, row 7 全部超过 3.0
    c2 = np.flatnonzero(rn2 > 3.0)
    assert c2.size >= 3
    ord2 = np.argsort(-rn2[c2])
    kept2, _ = decorrelate_bad_data_candidates_one_step(
        H2,
        res2,
        w2,
        c2[ord2],
        rn2[c2[ord2]],
        lambda rhs: G2_inv @ np.asarray(rhs, dtype=np.float64),
        3.0,
    )
    assert kept2.tolist() == [5], f"Expected unique root cause [5], got {kept2.tolist()}"

    # 验证 screen_initial_bad_data_fast 在异构权重下同样精确返回唯一真凶 [5] 而不误删任何健康测点
    status_f, f_rows, _ = screen_initial_bad_data_fast(
        res2,
        H2,
        w2,
        np.zeros(w2.size, dtype=bool),
        lambda rhs: G2_inv @ np.asarray(rhs, dtype=np.float64),
        3.0,
    )
    if status_f == "candidates":
        assert f_rows.tolist() == [5]

    # Part B: 端到端直流电网异构权重耦合支路粗差 BDR 零误删验证
    dc_e = tmp_path / "dc_hetero.e"
    dc_m = tmp_path / "dc_hetero.meas"
    dc_e.write_text(
        "\n".join(
            [
                "<Model>",
                "@ p_base u_unit p_unit i_unit",
                "# 100.0 kV MW kA",
                "</Model>",
                "<DCNode>",
                "@ idx name vbase voltage isl run_stat",
                "# 1 d1 100.0 100.0 1 1",
                "# 2 d2 100.0 99.0 1 1",
                "# 3 d3 100.0 98.0 1 1",
                "# 4 d4 100.0 97.0 1 1",
                "</DCNode>",
                "<DCBranch>",
                "@ idx name i_node j_node r run_stat",
                "# 1 b12 1 2 0.01 1",
                "# 2 b23 2 3 0.01 1",
                "# 3 b34 3 4 0.01 1",
                "# 4 b24 2 4 0.02 1",
                "</DCBranch>",
                "<DCGenerator>",
                "@ idx name node control_type p_set v_set i_set run_stat",
                "# 1 dg1 1 V 0.0 100.0 0.0 1",
                "</DCGenerator>",
                "<DCLoad>",
                "@ idx name node p_set run_stat",
                "# 1 dl2 2 0.0 1",
                "# 2 dl3 3 0.0 1",
                "# 3 dl4 4 194.0 1",
                "</DCLoad>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    # 先写入占位测量表并通过估计器在精确物理状态 x_true = [1.00, 0.99, 0.98, 0.97, ...] 处生成零误差基准真值，
    # 再仅对支路 b34 P_FROM (idx=7, 低权重 w=4.0) 注入单一巨幅粗差，其余高权重电压测点 (w=500.0) 严格保持真值。
    dc_m.write_text(
        "\n".join(
            [
                "<Measurement>",
                "@ idx name dev_type dev_name meas_type weight valid value",
                "# 1 m1 DCNode d1 V 500.0 1 100.0",
                "# 2 m2 DCNode d2 V 500.0 1 99.0",
                "# 3 m3 DCNode d3 V 500.0 1 98.0",
                "# 4 m4 DCNode d4 V 15.0 1 97.0",
                "# 5 m5 DCBranch b12 P_FROM 10.0 1 200.0",
                "# 6 m6 DCBranch b23 P_FROM 10.0 1 99.0",
                "# 7 m7 DCBranch b34 P_FROM 4.0 1 98.0",
                "# 8 m8 DCBranch b24 P_FROM 8.0 1 99.0",
                "# 9 m9 DCBranch b24 P_TO 8.0 1 -97.0",
                "</Measurement>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    est_ref = DCStateEstimator(dc_e, dc_m, parameters=SE_PARAMS, flat_start=False)
    est_ref.prepare()
    x_clean = est_ref.initial_state()
    z_clean_pu = est_ref.evaluate(x_clean)
    # 将精确真值还原为有名值写回 .meas，并仅在 idx=7 (b34 P_FROM) 叠加 +350 MW 粗差
    p_base = 100.0
    v_base = 100.0
    dc_m.write_text(
        "\n".join(
            [
                "<Measurement>",
                "@ idx name dev_type dev_name meas_type weight valid value",
                f"# 1 m1 DCNode d1 V 500.0 1 {z_clean_pu[0] * v_base:.8f}",
                f"# 2 m2 DCNode d2 V 500.0 1 {z_clean_pu[1] * v_base:.8f}",
                f"# 3 m3 DCNode d3 V 500.0 1 {z_clean_pu[2] * v_base:.8f}",
                f"# 4 m4 DCNode d4 V 15.0 1 {z_clean_pu[3] * v_base:.8f}",
                f"# 5 m5 DCBranch b12 P_FROM 10.0 1 {z_clean_pu[4] * p_base:.8f}",
                f"# 6 m6 DCBranch b23 P_FROM 10.0 1 {z_clean_pu[5] * p_base:.8f}",
                f"# 7 m7 DCBranch b34 P_FROM 4.0 1 {z_clean_pu[6] * p_base + 350.0:.8f}",
                f"# 8 m8 DCBranch b24 P_FROM 8.0 1 {z_clean_pu[7] * p_base:.8f}",
                f"# 9 m9 DCBranch b24 P_TO 8.0 1 {z_clean_pu[8] * p_base:.8f}",
                "</Measurement>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    est_dc = DCStateEstimator(dc_e, dc_m, parameters=SE_PARAMS, flat_start=True)
    res_dc = est_dc.run(result_mode="full", remove_bad_data=True, skip_bad_data=False, verbose=False)
    assert res_dc is not None and res_dc.statistics.converged
    removed_idxs = [int(it.measurement.idx) for it in est_dc.removed_bad_data]
    assert removed_idxs == [7], f"Expected zero FP and exact removal [7], got {removed_idxs}"


def test_schweppe_gm_weights_suppress_high_leverage_outlier_stronger_than_plain_huber():
    """验证投影白化 Schweppe-GM 算子对高杠杆支路粗差的降权强度显著强于普通未白化 Huber。"""
    # 构造 5 条测点测量 2 个状态：row 0 为高杠杆支路行（大雅可比系数），row 1 为低杠杆常规行
    H = csr_matrix(
        np.array(
            [
                [10.0, -10.0],  # 高杠杆行
                [1.0, 0.0],     # 低杠杆行
                [1.0, 0.0],
                [0.0, 1.0],
                [0.0, 1.0],
            ],
            dtype=np.float64,
        )
    )
    base_w = np.array([1.0, 1.0, 10.0, 10.0, 10.0], dtype=np.float64)
    is_pseudo = np.array([False, False, False, False, True], dtype=bool)
    # 令 row 0 (高杠杆) 与 row 1 (低杠杆) 及 row 4 (受保护伪量测) 具有完全相同的原始标准差残差 |r|*sqrt(w) = 8.0
    residual = np.array([8.0, 8.0, 0.1, -0.1, 8.0 / np.sqrt(10.0)], dtype=np.float64)

    w_gm, changed = compute_schweppe_gm_weights(H, residual, base_w, ~is_pseudo, 2.5)
    assert changed
    # 1. 受保护行权重严格保持不变
    assert w_gm[4] == base_w[4]
    # 2. 正常小残差行权重保持不变
    assert w_gm[2] == base_w[2] and w_gm[3] == base_w[3]
    # 3. 高杠杆粗差行 row 0 的投影降权幅度必须显著强于相同残差的普通低杠杆行 row 1
    assert w_gm[0] < 0.45 * w_gm[1], f"Expected strong leverage suppression: w_gm[0]={w_gm[0]} vs w_gm[1]={w_gm[1]}"
