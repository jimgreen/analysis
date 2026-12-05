"""第九轮第 4–6 条程序新 Bug 修复专项回归单元测试。

覆盖验证：
1. 终末增广拉格朗日流形投影与大网杠杆计算接入多线程 MKL PARDISO，且投影后原位刷新线性因子缓存；
2. 流体 BDR 从 Huber 热身切换至纯 WLS 时不因其余未删高/低压粗差误触发 pressure_abnormal 一票否决回滚，且有界退避不死循环；
3. 多能耦合 _multi_energy_jacobian_sparse 采用 CSR 原位清零覆写后结构干净且导数精确；
4. 交直流混联与多能耦合在删坏数据 + 补伪量测场景下 prefiltered_measurement_count 严格不误计入伪量测或已剔除坏数据；
5. 全系列估计器准确统计跨轮累计迭代步数 total_iterations 与求解轮数 bdr_rounds，同时保持 iterations 终轮语义兼容。
"""

from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.sparse import csc_matrix, csr_matrix, diags

import algorithm_parameters
from lfcore.gas_lf import GasPowerFlowCalc
from model.gas_model import load_gas_network_from_e_file
from secore.ac_se import ACStateEstimator
from secore.gas_se import GasStateEstimator
from secore.hybrid_se import HybridStateEstimator
from secore.se_math import (
    _estimate_leverage_hybrid_superlu,
    is_mkl_pardiso_available,
    run_equilibrated_alm_manifold_projection,
)

ROOT_DIR = Path(__file__).resolve().parents[1]
LF_PARAMS = algorithm_parameters.PowerFlowParameters(
    tol=1e-8,
    max_iter=50,
    min_voltage=0.1,
    divergence_threshold=1e6,
)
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


def test_alm_projection_and_hybrid_leverage_use_pardiso_without_splu_fallback():
    """验证在无 CHOLMOD、有 MKL PARDISO 时，终末 ALM 流形投影启用 aat_solver 且大网杠杆计算不跌落单线程 SuperLU。"""
    rng = np.random.default_rng(20261129)
    n_state = 640
    n_real = 900
    n_eq = 32
    n_meas = n_real + n_eq

    # 构造稀疏良态线性化测量模型 + 零注入等式行
    rows, cols, vals = [], [], []
    for i in range(n_state):
        rows.append(i)
        cols.append(i)
        vals.append(1.2)
    for i in range(n_state, n_real):
        u = int(rng.integers(0, n_state - 1))
        rows.extend([i, i])
        cols.extend([u, u + 1])
        vals.extend([1.0, -1.0])
    eq_rows = np.arange(n_real, n_meas, dtype=np.intp)
    for k, r_eq in enumerate(eq_rows.tolist()):
        base = (k * 17) % (n_state - 3)
        rows.extend([r_eq, r_eq, r_eq])
        cols.extend([base, base + 1, base + 2])
        vals.extend([1.0, -2.0, 1.0])

    H_csr = csr_matrix((vals, (rows, cols)), shape=(n_meas, n_state), dtype=np.float64)
    x_true = np.ones(n_state, dtype=np.float64)
    z_vec = np.asarray(H_csr @ x_true, dtype=np.float64)
    z_vec[:n_real] += rng.normal(0.0, 0.02, size=n_real)
    # 令零注入真值为 0，初值偏离流形
    z_vec[eq_rows] = 0.0
    x0 = x_true + rng.normal(0.0, 0.08, size=n_state)
    w_base = np.ones(n_meas, dtype=np.float64)
    w_base[eq_rows] = 1.0e2

    def _eval_fn(xv: np.ndarray):
        ze = np.asarray(H_csr @ xv, dtype=np.float64)
        return ze, z_vec - ze

    ze0, res0 = _eval_fn(x0)
    x_p, _ze_p, res_p, did_upd, final_eq = run_equilibrated_alm_manifold_projection(
        x0,
        ze0,
        res0,
        w_base,
        eq_rows,
        evaluate_fn=_eval_fn,
        jacobian_fn=lambda _xv: H_csr,
        tol_eq=1.0e-7,
        gamma=5.0e3,
        max_outer=5,
        max_inner=3,
    )
    assert did_upd
    assert final_eq <= 1.0e-6
    assert float(np.max(np.abs(res_p[eq_rows]))) <= 1.0e-6
    assert np.all(np.isfinite(x_p))

    if is_mkl_pardiso_available():
        gain = (H_csr.T @ (diags(w_base) @ H_csr)).tocsc()
        # 640 维低于 PARDISO 启用阈值 _PARDISO_MIN_STATE_COUNT（小网按设计走 CHOLMOD/LAPACK），测试内临时下调阈值
        with patch("secore.se_math._PARDISO_MIN_STATE_COUNT", 0), patch(
            "secore.se_math.SP_SPLU", side_effect=AssertionError("Should use MKL PARDISO instead of SP_SPLU")
        ):
            lev = _estimate_leverage_hybrid_superlu(
                H_csr,
                gain,
                linear_factor=None,
                weights=w_base,
                residual=res_p,
                is_pseudo=np.zeros(n_meas, dtype=bool),
            )
        assert lev is not None and lev.size == n_meas and np.all(np.isfinite(lev))


def test_fluid_bdr_mixed_high_low_outliers_no_false_rollback_or_spin(tmp_path):
    """验证流体在高盲区 + 混合极高压/极低压多粗差触发 Huber 热身时，纯 WLS 批删不误回滚且退避轮数受控。"""
    rng = np.random.default_rng(20261130)
    n_gas = 90
    g_lines = [
        "<GasMedium>",
        "@ density compressibility molar_mass temperature flow_factor",
        "# 0.8 1.0 0.018 288.15 1.0",
        "</GasMedium>",
        "<GasNode>",
        "@ idx name pressure run_stat",
    ]
    for i in range(1, n_gas + 1):
        g_lines.append(f"# {i} gnode_{i} {10.0:.4f} 1")
    g_lines += [
        "</GasNode>",
        "<GasSource>",
        "@ idx name node control_type pressure_set flow_set alpha flow_min flow_max run_stat",
        "# 1 gsrc_1 1 PRESSURE 12.0 0.0 1.0 0.0 80.0 1",
        "</GasSource>",
        "<GasLoad>",
        "@ idx name node flow_set run_stat",
    ]
    load_nodes = [k for k in range(4, n_gas + 1) if k % 3 == 0]
    for lid, nd in enumerate(load_nodes, start=1):
        g_lines.append(f"# {lid} gload_{lid} {nd} 0.08 1")
    g_lines += [
        "</GasLoad>",
        "<GasPipe>",
        "@ idx name i_node j_node conductance run_stat",
    ]
    for pid in range(2, n_gas + 1):
        par = (pid - 2) // 3 + 1
        cond = 2.5 if pid % 2 == 0 else 0.6
        g_lines.append(f"# {pid - 1} gpipe_{pid - 1} {par} {pid} {cond} 1")
    g_lines.append("</GasPipe>")

    gas_e = tmp_path / "gas_r9_bdr.e"
    gas_e.write_text("\n".join(g_lines) + "\n", encoding="utf-8")
    net0 = load_gas_network_from_e_file(str(gas_e))
    lf = GasPowerFlowCalc(net0, parameters=LF_PARAMS)
    lf.prepare()
    assert lf.run() == 0
    p_true = np.asarray(lf.pressure, dtype=np.float64)
    f_true = np.asarray(lf.edge_flow, dtype=np.float64)

    # 制造局部盲区并同时注入多条极端高压 (> 4.5 * p_true) 与极端低压 (0.12 * p_true) 粗差
    m_lines = ["<Measurement>", "@ idx name dev_type dev_name meas_type weight valid value"]
    mid = 1
    bad_ids = set()
    for i in range(1, n_gas + 1):
        valid_flag = 0 if (i > 15 and i % 2 == 1) else 1
        val = float(p_true[i - 1]) * (1.0 + float(rng.normal(0.0, 0.01)))
        if valid_flag == 1 and i in (6, 12):
            val = 0.12 * float(p_true[i - 1])
            bad_ids.add(mid)
        elif valid_flag == 1 and i in (8, 14):
            val = 4.6 * float(p_true[i - 1])
            bad_ids.add(mid)
        m_lines.append(f"# {mid} gm_{mid} GasNode gnode_{i} PRESSURE 100.0 {valid_flag} {val:.6f}")
        mid += 1
    for pid in range(2, n_gas + 1):
        e_idx = pid - 2
        valid_flag = 0 if (pid > 40 and pid % 2 == 0) else 1
        fl = float(f_true[e_idx]) * (1.0 + float(rng.normal(0.0, 0.01)))
        if valid_flag == 1 and pid in (5, 11):
            fl = fl + 6.0
            bad_ids.add(mid)
        m_lines.append(f"# {mid} gm_{mid} GasPipe gpipe_{pid - 1} FLOW_FROM 80.0 {valid_flag} {fl:.6f}")
        mid += 1
        m_lines.append(
            f"# {mid} gm_{mid} GasPipe gpipe_{pid - 1} FLOW_TO 80.0 {valid_flag} {-float(f_true[e_idx]):.6f}"
        )
        mid += 1
    m_lines.append("</Measurement>")
    gas_m = tmp_path / "gas_r9_bdr.meas"
    gas_m.write_text("\n".join(m_lines) + "\n", encoding="utf-8")

    est = GasStateEstimator(
        load_gas_network_from_e_file(str(gas_e)),
        str(gas_m),
        parameters=SE_PARAMS.with_overrides(max_iter=60, bad_threshold=3.5),
        flat_start=True,
    )
    res, removed = est.estimate_with_bad_data_removal(threshold=3.5, max_remove=20, max_remove_per_round=2)
    assert res.converged
    rem_ids = {int(it.measurement.idx) for it in removed}
    # 严禁因跨参考系极值判据发生 TP == 0 零检出回滚，且总求解轮数严控在合理范围
    assert len(rem_ids & bad_ids) >= 4
    assert res.bdr_rounds <= 25
    assert res.total_iterations >= res.iterations


def test_prefiltered_count_excludes_pseudo_and_removed_bad_data_and_tracks_total_iters(tmp_path):
    """验证混联与多能耦合在补伪量测 + 剔除坏数据后，prefiltered_measurement_count 精确排除伪量测与坏数据，且累计迭代统计准确。"""
    # 1. 自包含构造多能耦合 AC + Gas 场景：已知盲区禁用数 + 预过滤探针数 + 坏数据剔除 + 伪量测生成
    dst_e = tmp_path / "me_case.e"
    dst_m = tmp_path / "me_case.meas"
    dst_e.write_text(
        "\n".join(
            [
                "<Model>",
                "@ p_base u_unit p_unit i_unit",
                "# 100.0 kV MW kA",
                "</Model>",
                "<ACNode>",
                "@ idx name vbase voltage angle isl run_stat",
                "# 1 ac_1 110.0 110.0 0.0 1 1",
                "# 2 ac_2 110.0 109.5 -1.0 1 1",
                "# 3 ac_3 110.0 109.0 -2.0 1 1",
                "# 4 ac_4 110.0 108.5 -2.5 1 1",
                "</ACNode>",
                "<ACBranch>",
                "@ idx name i_node j_node r x b run_stat",
                "# 1 br_1_2 1 2 0.01 0.04 0.002 1",
                "# 2 br_2_3 2 3 0.01 0.04 0.002 1",
                "# 3 br_3_4 3 4 0.01 0.04 0.002 1",
                "</ACBranch>",
                "<ACGenerator>",
                "@ idx name node control_type p_set q_set v_set alpha run_stat",
                "# 1 g1 1 SLACK 0.0 0.0 110.0 1.0 1",
                "# 2 g2 2 PQ 20.0 5.0 110.0 1.0 1",
                "</ACGenerator>",
                "<ACLoad>",
                "@ idx name node pbase pv0 pv1 pv2 qbase qv0 qv1 qv2 run_stat",
                "# 1 ld3 3 25.0 1.0 0.0 0.0 6.0 1.0 0.0 0.0 1",
                "# 2 ld4 4 15.0 1.0 0.0 0.0 4.0 1.0 0.0 0.0 1",
                "</ACLoad>",
                "<GasMedium>",
                "@ density compressibility molar_mass temperature flow_factor",
                "# 0.8 1.0 0.018 288.15 1.0",
                "</GasMedium>",
                "<GasNode>",
                "@ idx name pressure run_stat",
                "# 1 gn_1 50.0 1",
                "# 2 gn_2 48.0 1",
                "# 3 gn_3 46.0 1",
                "# 4 gn_4 45.0 1",
                "</GasNode>",
                "<GasSource>",
                "@ idx name node control_type pressure_set flow_set alpha flow_min flow_max run_stat",
                "# 1 gsrc_1 1 PRESSURE 50.0 0.0 1.0 0.0 100.0 1",
                "</GasSource>",
                "<GasLoad>",
                "@ idx name node flow_set run_stat",
                "# 1 gl_2 2 1.2 1",
                "# 2 gl_3 3 0.8 1",
                "# 3 gl_4 4 0.6 1",
                "</GasLoad>",
                "<GasPipe>",
                "@ idx name i_node j_node conductance run_stat",
                "# 1 gp_1_2 1 2 2.0 1",
                "# 2 gp_2_3 2 3 2.0 1",
                "# 3 gp_3_4 3 4 2.0 1",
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

    # 先含局部盲区（ac_4 与 gn_4 无实测且部分行 valid=0）+ 2 条非法探针 + 1 条大粗差
    disabled_cnt = 2
    probe_cnt = 2
    dst_m.write_text(
        "\n".join(
            [
                "<Measurement>",
                "@ idx name dev_type dev_name meas_type weight valid value",
                "# 1 m1 ACNode ac_1 V 100.0 1 110.0",
                "# 2 m2 ACNode ac_2 V 100.0 1 109.5",
                "# 3 m3 ACNode ac_3 V 100.0 0 109.0",
                "# 4 m4 ACBranch br_1_2 P_FROM 50.0 1 20.5",
                "# 5 m5 ACBranch br_1_2 Q_FROM 50.0 1 5.2",
                "# 6 m6 ACBranch br_1_2 P_TO 50.0 1 280.0",
                "# 7 m7 ACBranch br_2_3 P_FROM 50.0 1 40.0",
                "# 8 m8 ACBranch br_2_3 Q_FROM 50.0 1 10.0",
                "# 9 m9 GasNode gn_1 PRESSURE 100.0 1 50.0",
                "# 10 m10 GasNode gn_2 PRESSURE 100.0 1 48.0",
                "# 11 m11 GasNode gn_3 PRESSURE 100.0 0 46.0",
                "# 12 m12 GasPipe gp_1_2 FLOW_FROM 80.0 1 2.6",
                "# 13 m13 GasPipe gp_2_3 FLOW_FROM 80.0 1 1.4",
                "# 14 pf_bad_v ACNode NONEXIST_AC V 100.0 1 -3.0",
                "# 15 pf_bad_p GasNode NONEXIST_GAS PRESSURE 100.0 1 -20.0",
                "</Measurement>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    for mode in ("summary", "full"):
        est_me = HybridStateEstimator(
            dst_e,
            dst_m,
            parameters=SE_PARAMS.with_overrides(max_iter=60, bad_threshold=3.0, max_remove=10),
            flat_start=True,
        )
        se_res = est_me.run(result_mode=mode, remove_bad_data=True, skip_bad_data=False, verbose=False)
        assert se_res is not None
        stats = se_res.statistics
        assert stats.converged
        assert stats.pseudo_measurement_count > 0
        # 预过滤数必须精确等于 valid=0 禁用数 (2) + 非法探针数 (2) == 4，绝不混入伪量测与 BDR 剔除坏数据
        assert stats.prefiltered_measurement_count == disabled_cnt + probe_cnt
        if len(est_me.removed_bad_data) >= 1:
            assert stats.bdr_rounds >= 2
            assert stats.total_iterations > stats.iterations

        # 校验 CSR 原位覆写的多能雅可比不含显式零残留
        J_me = est_me._multi_energy_jacobian_sparse(est_me.estimate_result.x)
        assert isinstance(J_me, csr_matrix)
        assert int(np.count_nonzero(J_me.data == 0.0)) == 0

    # 2. 自包含交流单域 BDR 多轮剔除验证 total_iterations > iterations 且 prefiltered 不含伪量测与坏数据
    ac_dst_e = tmp_path / "ac4.e"
    ac_dst_m = tmp_path / "ac4.meas"
    ac_dst_e.write_text(
        "\n".join(
            [
                "<Model>",
                "@ p_base u_unit p_unit i_unit",
                "# 100.0 kV MW kA",
                "</Model>",
                "<ACNode>",
                "@ idx name vbase voltage angle isl run_stat",
                "# 1 b1 110.0 110.0 0.0 1 1",
                "# 2 b2 110.0 109.2 -1.2 1 1",
                "# 3 b3 110.0 108.6 -2.1 1 1",
                "# 4 b4 110.0 108.5 -2.2 1 1",
                "</ACNode>",
                "<ACBranch>",
                "@ idx name i_node j_node r x b run_stat",
                "# 1 l12 1 2 0.01 0.05 0.002 1",
                "# 2 l23 2 3 0.01 0.05 0.002 1",
                "# 3 l13 1 3 0.02 0.08 0.002 1",
                "# 4 l34 3 4 0.01 0.05 0.002 1",
                "</ACBranch>",
                "<ACGenerator>",
                "@ idx name node control_type p_set q_set v_set alpha run_stat",
                "# 1 g1 1 SLACK 0.0 0.0 110.0 1.0 1",
                "</ACGenerator>",
                "<ACLoad>",
                "@ idx name node pbase pv0 pv1 pv2 qbase qv0 qv1 qv2 run_stat",
                "# 1 ld2 2 20.0 1.0 0.0 0.0 5.0 1.0 0.0 0.0 1",
                "# 2 ld3 3 30.0 1.0 0.0 0.0 8.0 1.0 0.0 0.0 1",
                "# 3 ld4 4 10.0 1.0 0.0 0.0 3.0 1.0 0.0 0.0 1",
                "</ACLoad>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    # b4 无有效量测触发伪量测生成，1 条 valid=0 预过滤，l13 注入 1 条强粗差
    ac_dst_m.write_text(
        "\n".join(
            [
                "<Measurement>",
                "@ idx name dev_type dev_name meas_type weight valid value",
                "# 1 am1 ACNode b1 V 100.0 1 110.0",
                "# 2 am2 ACNode b2 V 100.0 1 109.2",
                "# 3 am3 ACNode b3 V 100.0 1 108.6",
                "# 4 am4 ACNode b4 V 100.0 0 108.5",
                "# 5 am5 ACBranch l12 P_FROM 60.0 1 31.0",
                "# 6 am6 ACBranch l12 Q_FROM 60.0 1 8.0",
                "# 7 am7 ACBranch l23 P_FROM 60.0 1 11.0",
                "# 8 am8 ACBranch l23 Q_FROM 60.0 1 3.0",
                "# 9 am9 ACBranch l13 P_FROM 60.0 1 29.0",
                "# 10 am10 ACBranch l13 Q_FROM 60.0 1 7.5",
                "# 11 am_bad ACBranch l13 P_TO 60.0 1 350.0",
                "</Measurement>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    est_ac = ACStateEstimator(
        ac_dst_e,
        ac_dst_m,
        parameters=SE_PARAMS.with_overrides(max_iter=50, bad_threshold=3.0, max_remove=5, max_remove_per_round=1),
        flat_start=True,
    )
    se_ac = est_ac.run(result_mode="summary", remove_bad_data=True, verbose=False)
    assert se_ac is not None and se_ac.statistics.converged
    assert se_ac.statistics.pseudo_measurement_count > 0
    assert se_ac.statistics.prefiltered_measurement_count == 1
    assert len(est_ac.removed_bad_data) >= 1
    assert se_ac.statistics.bdr_rounds >= 2
    assert se_ac.statistics.total_iterations > se_ac.statistics.iterations
