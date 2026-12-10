#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""1000 极端样本压测发现的程序 Bug 与数理统计底座升级专项回归单测。

覆盖：
1. ACStateEstimator Python 3.11 注解导入完整性（Any）；
2. DCStateEstimator._fast_constructive_observability_certificate 严格校验小阻抗直流支路
   归零电流状态位（branch_zero_current），杜绝缺测小阻抗支路虚假认证满秩并导致 BDR 奇异拒绝；
3. compute_adaptive_bad_threshold 截尾半正态理论证伪机制：
   - 真实高噪声轻微剥洋葱（删 5% 尾部）严格保持尺度记忆锁；
   - 首轮粗差淹没污染的记忆在删坏坍塌后自动证伪释放；
4. _calibrate_rate_hetero / _calibrate_jacobian_induced_hetero 方差分解与可辨识性检验：
   - 均匀或反向粗差淹没（s_heavy <= s_light）零虚假膨胀；
   - 真实乘性异方差与局部高导纳尾部簇保持精确包络与零掩蔽。
"""

from __future__ import annotations

from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np

from algorithm_parameters import PowerFlowParameters, StateEstimationParameters
from lfcore.dc_lf import DCPowerFlowCalc
from model.dc_array_model import build_dc_ppc_from_e_file
from secore.dc_se import DCStateEstimator
from secore.se_math import (
    NormalEquationSolver,
    apply_falsifiable_scale_memory,
    compute_adaptive_bad_threshold,
    robust_half_normal_scale,
)


def _make_se_params() -> StateEstimationParameters:
    return StateEstimationParameters(
        tol=1e-6,
        max_iter=60,
        diff_step=1e-6,
        flat_start=True,
        bad_threshold=3.5,
        max_remove=None,
        max_remove_per_round=None,
        targeted_pseudo_measurement_max=100,
        targeted_pseudo_measurement_redundancy_ratio=0.0,
        targeted_pseudo_measurement_step=10,
        pseudo_measurement_weight_v=0.1,
        pseudo_measurement_weight_pq=0.01,
        voltage_floor=0.1,
        min_current_voltage=1e-3,
        power_flow_tol=1e-8,
        power_flow_max_iter=50,
        power_flow_min_voltage=0.1,
    )


def test_dc_fast_observability_certificate_checks_small_r_branch_zero_current(tmp_path: Path) -> None:
    """缺测小阻抗直流支路（|r|<5e-4）生成 branch_zero_current 状态位时，0ms 快检不得虚假放行，
    须交由精确秩分析定向补盲，确保随后 BDR 正常识别并剔除远端强粗差。"""
    e_text = """<Model>
@ p_base u_unit p_unit i_unit
# 100.0 kV MW kA
</Model>
<DCNode>
@ idx name vbase voltage isl run_stat
# 1 dcbus_1 100.0 100.0 1 1
# 2 dcbus_2 100.0 100.0 1 1
# 3 dcbus_3 100.0 100.0 1 1
# 4 dcbus_4 100.0 100.0 1 1
</DCNode>
<DCBranch>
@ idx name i_node j_node r run_stat
# 1 dcbr_1 1 2 0.000100 1
# 2 dcbr_2 2 3 0.020000 1
# 3 dcbr_3 3 4 0.020000 1
# 4 dcbr_4 1 4 0.025000 1
</DCBranch>
<DCGenerator>
@ idx name node control_type p_set v_set run_stat
# 1 dcgen_1 1 V 0.0 102.0 1
</DCGenerator>
<DCLoad>
@ idx name node pbase pv0 pv1 pv2 run_stat
# 1 dcload_1 2 8.0 1.0 0.0 0.0 1
# 2 dcload_2 3 10.0 1.0 0.0 0.0 1
# 3 dcload_3 4 6.0 1.0 0.0 0.0 1
</DCLoad>
"""
    e_path = tmp_path / "dc_small_r_obs.e"
    m_path = tmp_path / "dc_small_r_obs.meas"
    e_path.write_text(e_text, encoding="utf-8")

    lf_p = PowerFlowParameters(tol=1e-9, max_iter=50, min_voltage=0.1, divergence_threshold=1e6)
    calc = DCPowerFlowCalc(build_dc_ppc_from_e_file(e_path), parameters=lf_p, keep_node_objects=False, verbose=False)
    calc.prepare()
    assert calc.run(result_mode="array") == 0
    bus_res = calc.result["bus"]
    br_res = calc.result["branch"]
    p_base = float(calc.ppc["base"]["p_base"])

    # 故意不提供小阻抗支路 dcbr_1 的 P_FROM / P_TO / I 量测，但在正常支路 dcbr_3 的 P_FROM 注入 40σ 粗差
    mlines = ["<Measurement>", "@ idx name dev_type dev_name meas_type weight valid value"]
    mid = 1
    for i in range(4):
        mlines.append(f"# {mid} m_{mid} DCNode dcbus_{i + 1} V 10000.0 1 {bus_res[i, 2] * bus_res[i, 1]:.8f}")
        mid += 1
    bad_idx = None
    for b in (1, 2, 3):  # 跳过 b=0 (dcbr_1 小阻抗支路)
        for mt, col in (("P_FROM", 5), ("P_TO", 6)):
            val = float(br_res[b, col] * p_base)
            if b == 2 and mt == "P_FROM":
                val += 80.0  # 40σ 强粗差
                bad_idx = mid
            mlines.append(f"# {mid} m_{mid} DCBranch dcbr_{b + 1} {mt} 2500.0 1 {val:.8f}")
            mid += 1
    mlines.append("</Measurement>\n")
    m_path.write_text("\n".join(mlines), encoding="utf-8")

    # 禁用定向补盲构造器检验快检必须诚实返回 False
    est_chk = DCStateEstimator(
        e_file=e_path,
        meas_file=m_path,
        parameters=_make_se_params().with_overrides(targeted_pseudo_measurement_max=0),
        auto_prepare=True,
    )
    assert est_chk._fast_constructive_observability_certificate() is False

    # 启用默认定向补盲后应满秩收敛且精准剔除唯一粗差
    est = DCStateEstimator(e_file=e_path, meas_file=m_path, parameters=_make_se_params(), auto_prepare=True)
    res, removed = est.estimate_with_bad_data_removal(threshold=3.5, verbose=False)
    assert res.converged is True
    assert res.observability is not None and res.observability.observable is True
    assert [int(it.measurement.idx) for it in removed] == [bad_idx]


def test_scale_memory_truncated_half_normal_falsification_vs_peeling() -> None:
    """验证截尾半正态记忆证伪：真高噪声剥洋葱保持锁定，粗差淹没污染坍塌自动释放。"""
    rng = np.random.default_rng(20261210)
    n = 120
    w = np.full(n, 2500.0, dtype=np.float64)
    g = np.full(n, 12, dtype=np.int64)

    # 场景 A：真 4x 高噪声（标准半正态放大 4 倍），删掉顶部 5% 后仍应保持记忆防护
    mem_peel: dict = {}
    z_hi = np.abs(rng.normal(0.0, 4.0, size=n))
    _, thr1 = compute_adaptive_bad_threshold(
        3.5, n, normalized=z_hi, weights=w, group_ids=g,
        bucket_scale_memory=mem_peel, update_scale_memory=True, min_bucket_size=12,
    )
    assert thr1 is not None and float(np.median(thr1)) > 11.0
    # 模拟删除顶部 5% 正常尾部（剥洋葱）
    order = np.argsort(z_hi)
    z_peel = z_hi[order[: int(n * 0.95)]]
    w_p = w[: z_peel.size]
    g_p = g[: z_peel.size]
    _, thr2 = compute_adaptive_bad_threshold(
        3.5, z_peel.size, normalized=z_peel, weights=w_p, group_ids=g_p,
        bucket_scale_memory=mem_peel, update_scale_memory=True, min_bucket_size=12,
    )
    assert thr2 is not None and float(np.median(thr2)) >= 0.90 * float(np.median(thr1))

    # 场景 B：首轮受粗差淹没写入虚高记忆（4x），删掉 4 条粗差后主体坍塌至真实 0.3σ 底噪 -> 必须释放记忆
    mem_swamp: dict = {}
    _, thr_s1 = compute_adaptive_bad_threshold(
        3.5, n, normalized=z_hi, weights=w, group_ids=g,
        bucket_scale_memory=mem_swamp, update_scale_memory=True, min_bucket_size=12,
    )
    assert thr_s1 is not None and float(np.median(thr_s1)) > 11.0
    z_clean = np.abs(rng.normal(0.0, 0.30, size=n - 4))
    z_clean[0] = 25.0  # 残留最后一条 25σ 真粗差
    eff_s2, thr_s2 = compute_adaptive_bad_threshold(
        3.5, z_clean.size, normalized=z_clean, weights=w[: z_clean.size], group_ids=g[: z_clean.size],
        bucket_scale_memory=mem_swamp, update_scale_memory=True, min_bucket_size=12,
    )
    assert thr_s2 is None or float(thr_s2[0]) <= eff_s2 * 1.05
    assert 25.0 > (float(thr_s2[0]) if thr_s2 is not None else eff_s2)


def test_rate_hetero_rejects_uniform_or_reverse_swamping() -> None:
    """反向或均匀粗差淹没（轻载残差 >= 重载残差）不得触发乘性异方差虚假门限爆炸。"""
    rng = np.random.default_rng(20261211)
    n = 60
    # 模拟轻载支路被淹没（norm~5.0）、重载支路相对较干净（norm~1.0），与乘性模型方向相反
    mu = np.concatenate([rng.uniform(0.05, 0.25, size=35), rng.uniform(2.0, 8.0, size=25)])
    norm = np.concatenate([rng.uniform(3.0, 8.0, size=35), rng.uniform(0.4, 1.5, size=25)])
    norm[-1] = 28.0  # 重载支路注入 28σ 真粗差
    w = np.full(n, 100.0, dtype=np.float64)
    g = np.full(n, 42, dtype=np.int64)
    z_est = mu.copy()
    z_vals = mu + norm / np.sqrt(w)
    mem: dict = {}
    eff, thr = compute_adaptive_bad_threshold(
        3.5, n, normalized=norm, weights=w, residual=z_vals - z_est,
        group_ids=g, z_values=z_vals, z_est=z_est,
        bucket_scale_memory=mem, update_scale_memory=True, min_bucket_size=8,
    )
    # 不得写入虚假乘性记忆 -20042，且重载真粗差 28σ 必须被检出
    assert -20042 not in mem
    row_thr_last = float(thr[-1]) if thr is not None else eff
    assert 28.0 > row_thr_last


def test_robust_half_normal_scale_positive_homogeneity_and_zero_retention() -> None:
    """验证 robust_half_normal_scale 严格满足正齐次性 sigma(c*X) = |c|*sigma(X) 及 zero_floor=-1.0 保留零值语义。"""
    # 含 35% 异常高尾部的无量纲比例样本，尺度在 0.05 量级
    base = np.array([0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10, 0.11, 0.12, 0.80, 0.90, 1.20, 1.50, 2.00])
    s1 = robust_half_normal_scale(base)
    for c in (1.0e-4, 1.0e-2, 0.1, 3.7, 100.0):
        sc = robust_half_normal_scale(base * c, zero_floor=-1.0)
        assert abs(sc - c * s1) <= 1.0e-12 * max(1.0, abs(c * s1))
    # 当数组超过 50% 为精确 0.0（例如净超额 sqrt(max(0, norm^2 - s_low^2))）且尾部有少数粗差时，
    # zero_floor=-1.0 必须保留零值（返回 0.0），严禁剔零后仅在尾部粗差上算出虚高尺度
    excess = np.array([0.0] * 18 + [0.45, 0.60, 0.80, 1.10], dtype=np.float64)
    assert robust_half_normal_scale(excess, zero_floor=-1.0) == 0.0


def test_rate_hetero_zero_excess_no_false_inflation_on_clustered_outliers() -> None:
    """重载层超过半数测点无净超额（norm <= s_light）、仅尾部存在 4 个成簇粗差时，
    _calibrate_rate_hetero 不得因剔除精确零超额点或破坏正齐次性而把门限虚吹至掩蔽 30σ 真粗差。"""
    rng = np.random.default_rng(20261212)
    n_light = 36
    n_heavy = 28
    mu_l = rng.uniform(0.05, 0.20, size=n_light)
    mu_h = rng.uniform(0.60, 1.80, size=n_heavy)
    norm_l = rng.uniform(0.05, 0.65, size=n_light)
    # 重载层 20 个正常/弱涂抹点 + 8 个局部粗差与 1-hop 邻域涂抹（复现 s0873_steam 形态）
    norm_h = np.concatenate([
        rng.uniform(0.05, 0.35, size=12),
        rng.uniform(0.60, 1.40, size=8),
        np.array([6.2, 6.3, 6.4, 6.5, 12.9, 13.3, 18.8, 32.9]),
    ])
    mu = np.concatenate([mu_l, mu_h])
    norm = np.concatenate([norm_l, norm_h])
    w = np.full(mu.size, 400.0, dtype=np.float64)
    g = np.full(mu.size, 52, dtype=np.int64)
    z_est = mu.copy()
    z_vals = mu + norm / np.sqrt(w)

    eff, thr = compute_adaptive_bad_threshold(
        3.5,
        mu.size,
        normalized=norm,
        weights=w,
        residual=z_vals - z_est,
        group_ids=g,
        z_values=z_vals,
        z_est=z_est,
        min_bucket_size=8,
    )
    row_thr_max = float(thr[-1]) if thr is not None else eff
    # 修复 Bug #1 + Bug #2 后，32.9σ 真粗差远超行门限（修复前会被虚吹至 ~34.2σ 彻底掩蔽）
    assert row_thr_max < 20.0
    assert 32.9 > row_thr_max


def test_fluid_and_multi_energy_exact_alm_recheck_before_bdr_exit(tmp_path: Path) -> None:
    """验证流体/多能 BDR 主循环在半成品解（_alm_skipped=True）因伪残差致首轮无候选时，
    退出前必须触发精确 ALM 复核（_skip_terminal_alm=False）并成功剔除真实粗差。"""
    from secore.hybrid_se import HybridStateEstimator

    # 构造 5 节点辐射+环网天然气系统，零注入中继节点 + 双端成簇粗差
    e_text = """<Model>
@ p_base u_unit p_unit i_unit
# 100.0 kV MW kA
</Model>
<GasNode>
@ idx name p_min p_max p_init node_type p_set q_set run_stat
# 1 gn_1 0.1 10.0 5.0 1 5.0 0.0 1
# 2 gn_2 0.1 10.0 4.8 0 0.0 0.0 1
# 3 gn_3 0.1 10.0 4.6 0 0.0 -8.0 1
# 4 gn_4 0.1 10.0 4.5 0 0.0 -6.0 1
# 5 gn_5 0.1 10.0 4.7 0 0.0 -5.0 1
</GasNode>
<GasPipe>
@ idx name i_node j_node c_val run_stat
# 1 gp_1 1 2 12.0 1
# 2 gp_2 2 3 10.0 1
# 3 gp_3 2 4 10.0 1
# 4 gp_4 1 5 11.0 1
# 5 gp_5 5 3 9.0 1
# 6 gp_6 4 5 8.0 1
</GasPipe>
"""
    e_path = tmp_path / "gas_alm_recheck.e"
    m_path = tmp_path / "gas_alm_recheck.meas"
    e_path.write_text(e_text, encoding="utf-8")

    # 用无坏数据精确求解获取自洽真值
    base_mlines = ["<Measurement>", "@ idx name dev_type dev_name meas_type weight valid value"]
    mid = 1
    for i, pval in enumerate((5.0, 4.8, 4.6, 4.5, 4.7), start=1):
        base_mlines.append(f"# {mid} m_{mid} GasNode gn_{i} PRESSURE 100.0 1 {pval:.6f}")
        mid += 1
    base_mlines.append("</Measurement>\n")
    m_path.write_text("\n".join(base_mlines), encoding="utf-8")

    est0 = HybridStateEstimator(e_file=e_path, meas_file=m_path, parameters=_make_se_params())
    est0.prepare()
    est0.run(result_mode="none", remove_bad_data=False, skip_bad_data=True, verbose=False)
    fe0 = est0.fluid_estimators["gas"]
    res0 = fe0.result
    assert res0 is not None and res0.converged

    # 构造全套压力 + 管道双端流量量测，并在 gp_6 的 FLOW_FROM 注入 35σ 强粗差
    _, pipe_flows, _ = fe0._flow_state_arrays(res0.x, need_derivative=False)
    pw = max(float(fe0.network.potential_power), 1e-12)
    node_p = np.maximum(res0.x[: fe0.n_potential], 1e-12) ** (1.0 / pw)
    mlines = ["<Measurement>", "@ idx name dev_type dev_name meas_type weight valid value"]
    mid = 1
    for i in range(fe0.n_potential):
        mlines.append(f"# {mid} m_{mid} GasNode gn_{i + 1} PRESSURE 100.0 1 {float(node_p[i]):.8f}")
        mid += 1
    bad_idx = None
    for p_i in range(pipe_flows.size):
        q_v = float(pipe_flows[p_i])
        for mt in ("FLOW_FROM", "FLOW_TO"):
            val = q_v
            if p_i == 5 and mt == "FLOW_FROM":
                val += 7.0  # weight=25 -> sigma=0.2 -> 35σ 粗差
                bad_idx = mid
            mlines.append(f"# {mid} m_{mid} GasPipe gp_{p_i + 1} {mt} 25.0 1 {val:.8f}")
            mid += 1
    mlines.append("</Measurement>\n")
    m_path.write_text("\n".join(mlines), encoding="utf-8")

    # 模拟半成品解 _alm_skipped=True 且首轮 identify 返回空（被伪残差淹没）的场景，验证退出前精算复核闭环被触发并精准剔除粗差
    est = HybridStateEstimator(e_file=e_path, meas_file=m_path, parameters=_make_se_params())
    est.prepare()
    orig_est_me = est._estimate_multi_energy
    orig_id = est.identify_bad_data
    exact_alm_calls = {"count": 0}
    suppressed_first = {"done": False}

    def wrapped_est(*args, **kwargs):
        r = orig_est_me(*args, **kwargs)
        if kwargs.get("_skip_terminal_alm", False):
            r._alm_skipped = True
        else:
            exact_alm_calls["count"] += 1
            r._alm_skipped = False
        return r

    def wrapped_id(res_obj, thr):
        if (not suppressed_first["done"]) and bool(getattr(res_obj, "_alm_skipped", False)):
            suppressed_first["done"] = True
            return [], np.zeros(int(res_obj.residual.size), dtype=np.float64)
        return orig_id(res_obj, thr)

    est._estimate_multi_energy = wrapped_est
    est.identify_bad_data = wrapped_id
    est.run(result_mode="none", remove_bad_data=True, skip_bad_data=False, bad_threshold=3.5, verbose=False)

    assert suppressed_first["done"] is True
    assert exact_alm_calls["count"] >= 1
    assert bad_idx in {int(it.measurement.idx) for it in (est.removed_bad_data or ())}


def test_jacobian_induced_hetero_rejects_flat_top_tier_single_outliers() -> None:
    """顶尖高灵敏度支路（nu 最大 Top-1/3）实测残差趋近于零时，即使中段混入强单点粗差，
    _calibrate_jacobian_induced_hetero 也必须证伪状态微扰异方差假设；
    而真实状态微扰诱导异方差（残差随 sqrt(w)*nu 单调放大且顶尖层显著超标）须继续正常包络。"""
    rng = np.random.default_rng(20261213)
    n = 64
    w = np.full(n, 250.0, dtype=np.float64)
    g = np.full(n, 32, dtype=np.int64)
    # 复现 s0712_heat_S03：nu 跨度大（中位 ~165，顶尖 ~4317），但顶尖 8 条高灵敏管道残差仅 0.02~0.55
    nu = np.concatenate([
        rng.uniform(40.0, 260.0, size=48),
        rng.uniform(300.0, 950.0, size=10),
        np.array([960.0, 970.0, 1170.0, 1180.0, 4310.0, 4320.0]),
    ])
    norm = np.concatenate([
        rng.uniform(0.05, 0.90, size=48),
        np.array([4.6, 5.5, 6.2, 7.1, 8.0, 9.5, 11.2, 28.7, 32.1, 35.9]),
        np.array([0.02, 0.22, 0.03, 0.05, 0.54, 0.07]),
    ])
    mem_false: dict = {}
    eff, thr = compute_adaptive_bad_threshold(
        3.5, n, normalized=norm, weights=w, group_ids=g,
        jacobian_row_norms=nu, bucket_scale_memory=mem_false, update_scale_memory=True, min_bucket_size=8,
    )
    assert -40032 not in mem_false
    row_thr_bad = float(thr[57]) if thr is not None else eff
    assert row_thr_bad < 10.0 and 35.9 > row_thr_bad

    # 对照正例：真实状态微扰 sigma_x = 0.002，残差随 sqrt(w)*nu 严格单调放大
    norm_true = np.abs(rng.normal(0.0, np.sqrt(1.0 + (0.002 * np.sqrt(w) * nu) ** 2)))
    mem_true: dict = {}
    eff_t, thr_t = compute_adaptive_bad_threshold(
        3.5, n, normalized=norm_true, weights=w, group_ids=g,
        jacobian_row_norms=nu, bucket_scale_memory=mem_true, update_scale_memory=True, min_bucket_size=8,
    )
    assert -40032 in mem_true and mem_true[-40032] > 0.0
    assert thr_t is not None and float(thr_t[-1]) > 10.0 * eff_t


def test_dense_normal_equation_solver_reuses_cholesky_factor() -> None:
    """验证 NormalEquationSolver 在无阻尼未缩放求解中小稀疏矩阵（n<=192）与稠密矩阵时，
    直接暴露可复用的稠密 Cholesky 因子（is_superlu_factor=False，支持 solve_L_unpermuted），
    且阻尼求解（damping>0）时严格不暴露脏因子。"""
    from scipy import sparse

    rng = np.random.default_rng(20261214)
    n = 32
    A = rng.normal(size=(n, n))
    G_dense = A.T @ A + np.eye(n) * 2.0
    rhs = rng.normal(size=n)

    # 1) 稀疏输入 (n <= 192 走稠密路径)
    solver_sp = NormalEquationSolver()
    dx_sp, _ = solver_sp.solve(sparse.csc_matrix(G_dense), rhs, return_factor_diag=True, damping=0.0)
    fac_sp = solver_sp.last_linear_factor
    assert fac_sp is not None
    assert getattr(fac_sp, "is_superlu_factor", False) is False
    assert getattr(fac_sp, "is_dense_cholesky_factor", False) is True
    assert np.allclose(fac_sp(rhs), dx_sp, rtol=1e-11, atol=1e-12)
    # 验证半边三角回代 Y = L^{-1} B 满足 Y^T Y = B^T G^{-1} B
    B = rng.normal(size=(n, 4))
    Y = fac_sp.solve_L_unpermuted(B)
    assert np.allclose(Y.T @ Y, B.T @ np.linalg.solve(G_dense, B), rtol=1e-11, atol=1e-12)

    # 2) 稠密输入
    solver_dn = NormalEquationSolver()
    dx_dn, _ = solver_dn.solve(G_dense, rhs, return_factor_diag=True, damping=0.0)
    fac_dn = solver_dn.last_linear_factor
    assert fac_dn is not None and np.allclose(fac_dn(rhs), dx_dn, rtol=1e-11, atol=1e-12)

    # 3) 阻尼求解严格不暴露因子
    solver_dn.solve(G_dense, rhs, return_factor_diag=False, damping=1.0e-3)
    assert solver_dn.last_linear_factor is None


def test_falsifiable_scale_memory_releases_on_collapse_and_locks_on_peeling() -> None:
    """验证统一算子 apply_falsifiable_scale_memory 对所有记忆键（如全局 -99999、稀疏桶、AC 跨通道）
    在删坏坍塌时释放旧污染记忆、在真高噪声剥洋葱时保持锁定。"""
    mem_peel: dict = {}
    v1 = apply_falsifiable_scale_memory(mem_peel, -99999, 4.0, 100, update_scale_memory=True, min_store_gate=1.35, require_cur_le=1.05)
    assert v1 == 4.0 and mem_peel[-99999] == 4.0
    # 剥洋葱 5%：实测略降至 3.5 -> 保持 0.92 * 4.0 = 3.68 锁定
    v2 = apply_falsifiable_scale_memory(mem_peel, -99999, 3.5, 95, update_scale_memory=True, min_store_gate=1.35, require_cur_le=1.05)
    assert v2 >= 3.68 - 1e-9

    # 粗差淹没污染坍塌：删掉 4 条后实测骤降至 0.45（远低于截尾理论下界）-> 立即释放记忆
    v3 = apply_falsifiable_scale_memory(mem_peel, -99999, 0.45, 91, update_scale_memory=True, min_store_gate=1.35, require_cur_le=1.05)
    assert v3 == 0.45
    assert -99999 not in mem_peel


def test_ac_lf_sparse_lm_fallback_converges_on_phase_shifter_zero_branch_chain(tmp_path: Path) -> None:
    """验证大型环链 AC 网络在同时含大移相非标变比变压器、极小阻抗与零阻抗支路导致裸牛顿电压穿零发散时，
    ACPowerFlowCalc 通过稀疏行均衡 LM 信赖域回退精确收敛至双精度高电压解。"""
    from algorithm_parameters import PowerFlowParameters
    from lfcore.ac_lf import ACPowerFlowCalc
    from model.ac_array_model import build_ac_ppc_from_e_file

    n_bus = 60
    lines = [
        "<Model>",
        "@ p_base u_unit p_unit i_unit",
        "# 100.0 kV MW kA",
        "</Model>",
        "<ACNode>",
        "@ idx name vbase voltage angle isl run_stat",
    ]
    for i in range(1, n_bus + 1):
        lines.append(f"# {i} b_{i} 110.0 110.0 0.0 1 1")
    lines.append("</ACNode>")

    br_lines = ["<ACBranch>", "@ idx name i_node j_node r x b run_stat"]
    tx_lines = [
        "<ACTransformer>",
        "@ idx name i_node j_node r x gt bt tap shift run_stat",
    ]
    zb_lines = ["<ACZeroBranch>", "@ idx name i_node j_node run_stat"]
    b_idx = t_idx = z_idx = 1
    edges = [(i, i + 1) for i in range(1, n_bus)] + [(n_bus, 1), (10, 35), (20, 50)]
    for k, (u, v) in enumerate(edges):
        if k % 11 == 3:
            zb_lines.append(f"# {z_idx} zb_{z_idx} {u} {v} 1")
            z_idx += 1
        elif k % 7 == 2:
            tap = 1.09 if (t_idx % 2 == 0) else 0.91
            shift = 13.5 if (t_idx % 2 == 0) else -13.5
            tx_lines.append(f"# {t_idx} tx_{t_idx} {u} {v} 0.004 0.032 0.0 0.0 {tap:.4f} {shift:.2f} 1")
            t_idx += 1
        else:
            r_val = 6.0e-5 if (k % 9 == 1) else 0.006
            x_val = 1.2e-4 if (k % 9 == 1) else 0.025
            br_lines.append(f"# {b_idx} br_{b_idx} {u} {v} {r_val:.6f} {x_val:.6f} 0.008 1")
            b_idx += 1
    lines.extend(br_lines + ["</ACBranch>"])
    lines.extend(tx_lines + ["</ACTransformer>"])
    lines.extend(zb_lines + ["</ACZeroBranch>"])

    lines.extend([
        "<ACGenerator>",
        "@ idx name node control_type p_set q_set v_set alpha run_stat",
        "# 1 g_1 1 SLACK 0.0 0.0 112.2 0.0 1",
        "# 2 g_2 25 PV 35.0 0.0 111.1 0.0 1",
        "# 3 g_3 45 PV 30.0 0.0 110.5 0.0 1",
        "</ACGenerator>",
        "<ACLoad>",
        "@ idx name node pbase pv0 pv1 pv2 qbase qv0 qv1 qv2 run_stat",
    ])
    ld_idx = 1
    for i in range(2, n_bus + 1):
        if i in (25, 45):
            continue
        lines.append(f"# {ld_idx} ld_{ld_idx} {i} 1.6 1.0 0.0 0.0 0.6 1.0 0.0 0.0 1")
        ld_idx += 1
    lines.append("</ACLoad>\n")

    e_path = tmp_path / "ac_lm_chain.e"
    e_path.write_text("\n".join(lines), encoding="utf-8")
    ppc = build_ac_ppc_from_e_file(e_path)
    params = PowerFlowParameters(tol=1e-9, max_iter=30, min_voltage=1e-6, divergence_threshold=1e6)
    calc = ACPowerFlowCalc(ppc, parameters=params, keep_node_objects=False, verbose=False)
    calc.prepare()
    # 即使故意从严重偏离解域的初值出发使裸牛顿发散，LM 信赖域回退仍须稳定收敛至高电压解
    calc.x[: calc.n_theta] = 0.75 * np.sin(np.arange(calc.n_theta))
    calc.x[calc.n_theta : calc.n_theta + calc.n_V] = 0.45
    rc = calc.run(result_mode="array")
    assert rc == 0 and calc.converged
    assert calc.normF < 1e-9
    v_pu = np.asarray(calc.result["bus"][:, 2], dtype=np.float64)
    assert float(np.min(v_pu)) > 0.75


def test_dc_and_hybrid_lf_sparse_lm_fallback_converges_from_adverse_init(tmp_path: Path) -> None:
    """验证 DCPowerFlowCalc 与 HybridPowerFlowCalc 在不良低电压初值触发裸牛顿穿零发散时，
    经稀疏 LM 信赖域回退均精确收敛至物理正电压解。"""
    from algorithm_parameters import PowerFlowParameters
    from lfcore.dc_lf import DCPowerFlowCalc
    from lfcore.hybrid_lf import HybridPowerFlowCalc
    from model.dc_array_model import build_dc_ppc_from_e_file
    from model.hybrid_array_model import build_hybrid_ppc_from_e_file

    params = PowerFlowParameters(tol=1e-9, max_iter=25, min_voltage=1e-6, divergence_threshold=1e6)

    # 1) 纯 DC 重载恒功率负荷 + 零阻抗支路，从极低电压初值出发
    dc_txt = """<Model>
@ p_base u_unit p_unit i_unit
# 100.0 kV MW kA
</Model>
<DCNode>
@ idx name vbase voltage isl run_stat
# 1 d1 10.0 10.0 1 1
# 2 d2 10.0 10.0 1 1
# 3 d3 10.0 10.0 1 1
# 4 d4 10.0 10.0 1 1
# 5 d5 10.0 10.0 1 1
</DCNode>
<DCBranch>
@ idx name i_node j_node r run_stat
# 1 db1 1 2 0.015 1
# 2 db2 2 3 0.018 1
# 3 db3 4 5 0.012 1
# 4 db4 1 5 0.020 1
</DCBranch>
<DCZeroBranch>
@ idx name i_node j_node run_stat
# 1 dz1 3 4 1
</DCZeroBranch>
<DCGenerator>
@ idx name node control_type p_set v_set i_set run_stat
# 1 dg1 1 V 0.0 10.2 0.0 1
</DCGenerator>
<DCLoad>
@ idx name node pbase pv0 pv1 pv2 run_stat
# 1 dl1 2 18.0 1.0 0.0 0.0 1
# 2 dl2 3 20.0 1.0 0.0 0.0 1
# 3 dl3 5 16.0 1.0 0.0 0.0 1
</DCLoad>
"""
    dc_path = tmp_path / "dc_lm_adverse.e"
    dc_path.write_text(dc_txt, encoding="utf-8")
    dc_ppc = build_dc_ppc_from_e_file(dc_path)
    dc_calc = DCPowerFlowCalc(dc_ppc, parameters=params, keep_node_objects=False, verbose=False)
    dc_calc.prepare()
    # 故意设置近电压崩溃初值触发常规裸牛顿发散
    dc_calc.x[dc_calc.unknown_nodes] = 0.22
    rc_dc = dc_calc.run(result_mode="array")
    assert rc_dc == 0 and dc_calc.converged
    assert dc_calc.normF < 1e-9
    assert float(np.min(dc_calc.result["bus"][:, 2])) > 0.80

    # 2) 纯交直流混联（not self.fluid_calcs 分支）从不良低电压与大相角初值出发
    hyb_txt = """<Model>
@ p_base u_unit p_unit i_unit
# 100.0 kV MW kA
</Model>
<ACNode>
@ idx name vbase voltage angle isl run_stat
# 1 a1 110.0 110.0 0.0 1 1
# 2 a2 110.0 110.0 0.0 1 1
# 3 a3 110.0 110.0 0.0 1 1
</ACNode>
<ACBranch>
@ idx name i_node j_node r x b run_stat
# 1 ab1 1 2 0.008 0.035 0.004 1
</ACBranch>
<ACTransformer>
@ idx name i_node j_node r x gt bt tap shift run_stat
# 1 at1 2 3 0.005 0.030 0.0 0.0 1.08 14.0 1
</ACTransformer>
<ACGenerator>
@ idx name node control_type p_set q_set v_set alpha run_stat
# 1 ag1 1 SLACK 0.0 0.0 111.0 0.0 1
</ACGenerator>
<ACLoad>
@ idx name node pbase pv0 pv1 pv2 qbase qv0 qv1 qv2 run_stat
# 1 al1 2 25.0 1.0 0.0 0.0 8.0 1.0 0.0 0.0 1
# 2 al2 3 22.0 1.0 0.0 0.0 7.0 1.0 0.0 0.0 1
</ACLoad>
<DCNode>
@ idx name vbase voltage isl run_stat
# 101 d1 10.0 10.0 1 1
# 102 d2 10.0 10.0 1 1
</DCNode>
<DCBranch>
@ idx name i_node j_node r run_stat
# 1 db1 101 102 0.02 1
</DCBranch>
<DCGenerator>
@ idx name node control_type p_set v_set i_set run_stat
# 1 dg1 101 V 0.0 10.1 0.0 1
</DCGenerator>
<DCLoad>
@ idx name node pbase pv0 pv1 pv2 run_stat
# 1 dl1 102 12.0 1.0 0.0 0.0 1
</DCLoad>
<DCACConverter>
@ idx name ac_node dc_node r1 r2 ac_control_type dc_control_type p_ac_set p_dc_set q_ac_set v_ac_set v_dc_set run_stat
# 1 conv1 3 101 0.005 0.005 PQ NONE 10.0 0.0 2.0 0.0 0.0 1
</DCACConverter>
"""
    hyb_path = tmp_path / "hyb_lm_adverse.e"
    hyb_path.write_text(hyb_txt, encoding="utf-8")
    hnet, _ = build_hybrid_ppc_from_e_file(str(hyb_path))
    hcalc = HybridPowerFlowCalc(hnet, parameters=params, keep_node_objects=False, verbose=False)
    hcalc.prepare()
    # 施加严重低电压与大相角初值触发裸牛顿发散，检验 LM 回退恢复收敛
    hcalc.x[: hcalc.ac_calc.n_theta] = 1.2
    hcalc.x[hcalc.ac_calc.n_theta : hcalc.ac_calc.n_theta + hcalc.ac_calc.n_V] = 0.28
    hcalc.x[hcalc.ac_size + hcalc.dc_calc.unknown_nodes] = 0.25
    rc_h = hcalc.run(result_mode="array")
    assert rc_h == 0 and hcalc.converged
    assert hcalc.normF < 1e-9
    assert float(np.min(hcalc.ac_calc.result["bus"][:, 2])) > 0.75
    assert float(np.min(hcalc.dc_calc.result["bus"][:, 2])) > 0.75


def test_falsifiable_scale_memory_releases_on_same_count_cross_bucket_collapse() -> None:
    """验证跨桶涂抹或首轮未收敛污染在删掉其他桶粗差后本桶样本数不变（n_cur == n_ref）但尺度骤降时，
    apply_falsifiable_scale_memory 必须立即释放旧污染记忆而不再因严格 < 锁死。"""
    mem: dict = {}
    v1 = apply_falsifiable_scale_memory(mem, -51301, 6.0, 24, update_scale_memory=True, min_store_gate=1.50)
    assert v1 == 6.0 and mem[-51301] == 6.0
    # 跨桶删坏后本桶样本数仍为 24，但尺度骤降至 0.8（< 0.55 * 6.0）-> 立即释放记忆
    v2 = apply_falsifiable_scale_memory(mem, -51301, 0.8, 24, update_scale_memory=True, min_store_gate=1.50)
    assert v2 == 0.8
    assert -51301 not in mem


def test_ac_lf_inplace_x_mutation_and_writeback_no_stale_cache(tmp_path: Path) -> None:
    """验证 ac_lf 在外部原地修改 x 后调用 get_jacobi(x) 不命中过期状态缓存，
    且 max_iter=1 未收敛退出时 _write_back_ppc 的电压/相角与最终 calc.x 严格一致无撕裂。"""
    from algorithm_parameters import PowerFlowParameters
    from lfcore.ac_lf import ACPowerFlowCalc
    from model.ac_array_model import build_ac_ppc_from_e_file

    e_txt = """<Model>
@ p_base u_unit p_unit i_unit
# 100.0 kV MW kA
</Model>
<ACNode>
@ idx name vbase voltage angle isl run_stat
# 1 n1 110.0 110.0 0.0 1 1
# 2 n2 110.0 110.0 0.0 1 1
# 3 n3 110.0 110.0 0.0 1 1
</ACNode>
<ACBranch>
@ idx name i_node j_node r x b run_stat
# 1 b1 1 2 0.01 0.05 0.005 1
# 2 b2 2 3 0.01 0.05 0.005 1
</ACBranch>
<ACGenerator>
@ idx name node control_type p_set q_set v_set alpha run_stat
# 1 g1 1 SLACK 0.0 0.0 111.0 0.0 1
</ACGenerator>
<ACLoad>
@ idx name node pbase pv0 pv1 pv2 qbase qv0 qv1 qv2 run_stat
# 1 l1 2 20.0 1.0 0.0 0.0 8.0 1.0 0.0 0.0 1
# 2 l2 3 15.0 1.0 0.0 0.0 6.0 1.0 0.0 0.0 1
</ACLoad>
"""
    ep = tmp_path / "ac_stale.e"
    ep.write_text(e_txt, encoding="utf-8")
    ppc = build_ac_ppc_from_e_file(ep)
    params = PowerFlowParameters(tol=1e-12, max_iter=1, min_voltage=0.1, divergence_threshold=1e6)
    calc = ACPowerFlowCalc(ppc, parameters=params, keep_node_objects=False, verbose=False)
    calc.prepare()
    x_buf = calc.x.copy()
    j1 = calc.get_jacobi(x_buf).toarray()
    # 原地修改 x_buf 数值但不改变对象身份
    x_buf[: calc.n_theta] += 0.12
    x_buf[calc.n_theta : calc.n_theta + calc.n_V] -= 0.08
    j2 = calc.get_jacobi(x_buf).toarray()
    assert float(np.max(np.abs(j2 - j1))) > 1.0e-2

    # max_iter=1 未收敛退出后，回填的 bus 电压/相角必须与更新后的 calc.x 严格一致
    rc = calc.run(result_mode="array")
    assert rc == -1 and not calc.converged
    bus_res = calc.result["bus"]
    assert np.allclose(bus_res[calc.V_unknown, 2], calc.x[calc.n_theta : calc.n_theta + calc.n_V], atol=1e-12)
    assert np.allclose(bus_res[calc.theta_unknown, 3], calc.x[: calc.n_theta], atol=1e-12)


def test_fluid_lf_microflow_jacobian_fd_exact_and_indptr_crc_cache_hits(tmp_path: Path) -> None:
    """验证 fluid_lf 微流锚定交叉导数与有限差分精确一致，反向热源 arrays 与 full 口径一致，
    且 NormalEquationSolver 的 _indptr_crc_cache 真实命中。"""
    from scipy import sparse
    from algorithm_parameters import PowerFlowParameters
    from lfcore.heat_lf import HeatPowerFlowCalc
    from model.heat_model import load_heat_network_from_e_file

    # 1) 验证 scipy.sparse.csc_matrix 弱引用可保活匹配（修复 _indptr_crc_cache 传 ndarray 恒返回 None 的死缓存 Bug）
    from secore.se_math import make_weakref_or_none, match_weakref_or_obj

    rng = np.random.default_rng(20261215)
    n = 24
    B = sparse.random(n, n, density=0.3, random_state=rng, format="csc")
    G = (B.T @ B + sparse.eye(n, format="csc") * 2.0).tocsc()
    wref_g = make_weakref_or_none(G)
    assert wref_g is not None and match_weakref_or_obj(wref_g, G) is True
    assert match_weakref_or_obj(wref_g, G.copy()) is False

    # 2) 验证热网极微流区 (0 < m_in < 1e-7) 解析雅可比交叉块与中心差分一致
    heat_txt = """<HeatMedium>
@ density heat_capacity ambient_temperature temperature flow_factor
# 998.0 4.186 15.0 353.15 1.0
</HeatMedium>
<HeatNode>
@ idx name pressure temperature supply_temperature return_temperature temperature_min temperature_max run_stat
# 1 hn_1 5.0 95.0 95.0 50.0 10.0 160.0 1
# 2 hn_2 5.0 80.0 80.0 50.0 10.0 160.0 1
</HeatNode>
<HeatSource>
@ idx name node control_type pressure_set flow_set supply_temperature_set return_temperature_set alpha flow_min flow_max run_stat
# 1 hs_1 1 PRESSURE 5.0 0.0 95.0 50.0 1.0 -99999.0 99999.0 1
</HeatSource>
<HeatLoad>
@ idx name node flow_set run_stat
# 1 hl_1 2 1.0e-8 1
</HeatLoad>
<HeatPipe>
@ idx name i_node j_node conductance heat_loss run_stat
# 1 hp_1 1 2 1.0e-5 1.0e-12 1
</HeatPipe>
"""
    hp = tmp_path / "heat_micro.e"
    hp.write_text(heat_txt, encoding="utf-8")
    net = load_heat_network_from_e_file(hp)
    calc = HeatPowerFlowCalc(
        net,
        parameters=PowerFlowParameters(tol=1e-9, max_iter=30, min_voltage=1e-6, divergence_threshold=1e6),
        verbose=False,
    )
    calc.prepare()
    # 构造微流状态点，使节点 2 入流 0 < m_in < 1e-7（落入 C^1 微流锚定区）
    x_micro = calc.x.copy()
    x_micro[0] = 5.0 - 1.0e-6
    x_micro[calc.hydraulic_state_count :] += 5.0
    _f0, j_an, _, _ = calc._residual_and_jacobian(x_micro, return_jacobian=True)
    j_dense = j_an.toarray()
    eps = 1.0e-9
    for col in range(calc.hydraulic_state_count):
        xp = x_micro.copy()
        xm = x_micro.copy()
        xp[col] += eps
        xm[col] -= eps
        fp = calc._residual_and_jacobian(xp, return_jacobian=False)[0]
        fm = calc._residual_and_jacobian(xm, return_jacobian=False)[0]
        fd_col = (fp - fm) / (2.0 * eps)
        th_sl = slice(calc.hydraulic_state_count, None)
        assert float(np.max(np.abs(j_dense[th_sl, col]))) > 10.0
        assert np.allclose(j_dense[th_sl, col], fd_col[th_sl], rtol=1e-5, atol=1e-6)

    # 3) 验证反向热源在 arrays 与 full 对象模式下的热功率口径完全一致
    rev_txt = """<HeatMedium>
@ density heat_capacity ambient_temperature temperature flow_factor
# 998.0 4.186 15.0 353.15 1.0
</HeatMedium>
<HeatNode>
@ idx name pressure temperature supply_temperature return_temperature temperature_min temperature_max run_stat
# 1 hn_1 7.1 100.0 76.45 70.79 10.0 165.0 1
# 2 hn_2 7.1 100.0 76.45 70.79 10.0 165.0 1
# 3 hn_3 7.1 100.0 76.45 70.79 10.0 165.0 1
</HeatNode>
<HeatSource>
@ idx name node control_type pressure_set flow_set supply_temperature_set return_temperature_set alpha flow_min flow_max run_stat
# 1 hnsrc_1 1 PRESSURE 8.346 0.0 94.45 60.79 1.0 -99999.0 99999.0 1
# 2 hnsrc_cpl 2 FLOW 8.266 6.5 94.45 60.79 1.0 -99999.0 99999.0 1
</HeatSource>
<HeatLoad>
@ idx name node flow_set run_stat
# 1 hnld_1 3 0.04911 1
</HeatLoad>
<HeatPipe>
@ idx name i_node j_node conductance heat_loss run_stat
# 1 hnp_1 1 2 75.6 0.00002 1
# 2 hnp_2 1 3 19.5504 0.00002 1
</HeatPipe>
"""
    rp = tmp_path / "heat_rev_sync.e"
    rp.write_text(rev_txt, encoding="utf-8")
    rnet = load_heat_network_from_e_file(rp)
    rcalc = HeatPowerFlowCalc(
        rnet,
        parameters=PowerFlowParameters(tol=1e-9, max_iter=60, min_voltage=0.1, divergence_threshold=1e6),
        verbose=False,
    )
    rcalc.prepare()
    assert rcalc.run(result_mode="full") == 0 and rcalc.converged
    arr_hp = np.asarray(rcalc.lf_result.arrays["source_heat_power"], dtype=np.float64)
    obj_hp = np.asarray([rcalc.lf_result.sources[nm].heat_power for nm in rnet.source_name.tolist()], dtype=np.float64)
    assert np.allclose(arr_hp, obj_hp, rtol=1e-12, atol=1e-12)


def test_audit3_model_parsers_switching_and_table_backed_list(tmp_path: Path) -> None:
    """回归第三轮审计（model/ + unit_system）：
    1) 仅提供 closed_status=0 的开关不被 legacy=1.0 强合；
    2) DCDCConverter j 侧定电流 i_set 按 j_node 电流基准标幺化；
    3) 量测回退解析器在 status 列位于靠后位置时不被 split_limit 提前截断；
    4) TableBackedMeasurementList 删后再增与 concat_measurement_tables 词典重映射不丢名/不串号。
    """
    from types import SimpleNamespace
    from model.dc_array_model import build_dc_ppc_from_e_file
    from model.meas_array_model import build_meas_ppc_from_e_file
    from model.meas_model import (
        MEAS_STATUS_INVALID,
        MEAS_STATUS_NORMAL,
        MEAS_STATUS_PSEUDO,
        Measurement,
        MeasurementTable,
        TableBackedMeasurementList,
        mark_measurement_pseudo,
        measurement_table_from_measurements,
    )
    from model.switching_status import normalize_switching_device_fields, switching_status_columns
    from secore.se_array_plan import concat_measurement_tables, measurement_table_take

    # 1) 仅提供 closed_status=0 的开关应保持断开，不被 legacy=1.0 强合
    _leg, cs_set, cs = switching_status_columns([["0"], ["1"]], {"closed_status": 0})
    assert cs_set.tolist() == [0.0, 1.0] and cs.tolist() == [0.0, 1.0]
    sw_open = SimpleNamespace(closed_status=0)
    normalize_switching_device_fields(sw_open)
    assert sw_open.closed_status_set == 0 and sw_open.closed_status == 0

    # 2) DCDCConverter j_control=I, i_control=NONE 时 i_set 按 j_node 电流基准标幺化
    dcdc_txt = """<Model>
@ p_base u_unit p_unit i_unit
# 100.0 kV MW kA
</Model>
<DCNode>
@ idx name vbase voltage isl run_stat
# 1 d1 100.0 100.0 1 1
# 2 d2 50.0 50.0 1 1
</DCNode>
<DCGenerator>
@ idx name node control_type p_set v_set i_set run_stat
# 1 g1 1 V 0.0 100.0 0.0 1
</DCGenerator>
<DCDCConverter>
@ idx name i_node j_node r i_control_type j_control_type p_set v_set i_set run_stat
# 1 dc1 1 2 0.01 NONE I 0.0 0.0 1.0 1
</DCDCConverter>
"""
    dcdc_path = tmp_path / "dcdc_j_ctrl_i.e"
    dcdc_path.write_text(dcdc_txt, encoding="utf-8")
    dc_ppc = build_dc_ppc_from_e_file(dcdc_path)
    # p_base=100 MW, j_node vbase=50 kV -> I_base_j = 100 / 50 = 2.0 kA -> i_set=1.0 kA == 0.5 p.u.
    dcdc_arr = dc_ppc["dcdc"]
    col_i_set = dc_ppc["dcdc_cols"]["i_set"]
    assert abs(float(dcdc_arr[0, col_i_set]) - 0.5) < 1e-9

    # 3) 回退量测解析器（含前导自定义列，使 status 位于索引 12）不截断 status
    meas_txt = (
        "<Measurement>\n"
        "@ idx name dev_type dev_name meas_type weight valid value extra1 extra2 extra3 extra4 status\n"
        "# 1 m1 ACNode n1 V 100.0 1 110.0 a b c d 2\n"
        "# 2 m2 ACNode n1 P_FROM 100.0 1 10.0 a b c d 0\n"
        "</Measurement>\n"
    )
    meas_path = tmp_path / "wide_status.meas"
    meas_path.write_text(meas_txt, encoding="utf-8")
    m_ppc = build_meas_ppc_from_e_file(meas_path)
    st_col = m_ppc["meas_cols"]["status"]
    assert int(m_ppc["meas"][0, st_col]) == MEAS_STATUS_PSEUDO
    assert int(m_ppc["meas"][1, st_col]) == MEAS_STATUS_NORMAL

    # 4) Measurement(valid=False, status=NORMAL) 自动转 INVALID，mark_measurement_pseudo 同步 valid=True
    m_bad = Measurement(1, "m1", "ACNode", "n1", "V", 10.0, False, 1.0, status=MEAS_STATUS_NORMAL)
    assert m_bad.status == MEAS_STATUS_INVALID
    mark_measurement_pseudo(m_bad)
    assert m_bad.valid is True and m_bad.status == MEAS_STATUS_PSEUDO

    # 5) TableBackedMeasurementList pop + append 不丢元素，且词典拼接不串号
    base_tbl = MeasurementTable(
        idx=np.asarray([1, 2], dtype=np.int64),
        name=np.asarray([], dtype=object),
        device_type=np.asarray([], dtype=object),
        device_name=np.asarray([], dtype=object),
        meas_type=np.asarray([], dtype=object),
        weight=np.asarray([10.0, 10.0], dtype=np.float64),
        valid=np.asarray([True, True], dtype=bool),
        value=np.asarray([1.0, 2.0], dtype=np.float64),
        device_type_code=np.asarray([1, 1], dtype=np.int16),
        angle_mask=np.asarray([False, False], dtype=bool),
        status_code=np.asarray([0, 0], dtype=np.int16),
        device_name_id=np.asarray([0, 1], dtype=np.int64),
        device_names=np.asarray(["bus_a", "bus_b"], dtype=object),
        meas_type_code=np.asarray([1, 1], dtype=np.int16),
    )
    tlist = TableBackedMeasurementList(base_tbl)
    popped = tlist.pop()
    assert popped.idx == 2
    tlist.append(Measurement(3, "m3", "ACNode", "bus_c", "V", 5.0, True, 1.02))
    assert len(tlist) == 2 and [m.idx for m in tlist] == [1, 3]
    rebuilt = measurement_table_from_measurements(tlist)
    assert rebuilt.idx.tolist() == [1, 3]

    # concat_measurement_tables 词典重映射 + measurement_table_take 保留 device_names
    tail_tbl = MeasurementTable(
        idx=np.asarray([10], dtype=np.int64),
        name=np.asarray([], dtype=object),
        device_type=np.asarray([], dtype=object),
        device_name=np.asarray([], dtype=object),
        meas_type=np.asarray([], dtype=object),
        weight=np.asarray([5.0], dtype=np.float64),
        valid=np.asarray([True], dtype=bool),
        value=np.asarray([1.05], dtype=np.float64),
        device_type_code=np.asarray([1], dtype=np.int16),
        angle_mask=np.asarray([False], dtype=bool),
        status_code=np.asarray([0], dtype=np.int16),
        device_name_id=np.asarray([0], dtype=np.int64),
        device_names=np.asarray(["bus_c"], dtype=object),
        meas_type_code=np.asarray([1], dtype=np.int16),
    )
    merged = concat_measurement_tables(base_tbl, tail_tbl)
    assert merged.device_names is not None
    assert merged.device_names[merged.device_name_id[2]] == "bus_c"
    taken = measurement_table_take(merged, [0, 2])
    assert taken.device_names is not None and taken.device_names[taken.device_name_id[1]] == "bus_c"


def test_audit3_secore_and_lfcore_math_invariants(tmp_path: Path) -> None:
    """回归第三轮审计（secore/ + lfcore/）：
    1) SolveFactorSnapshot 校验原位版本 _numeric_version 与 _closed/_factorized 状态；
    2) check_device_bounds_violation 对 symmetric_upper=True 的零下界允许双向反向潮流且跳过 only_lo 零占位；
    3) select_safe_zero_impedance_edges 逐条贪心接纳安全 PQ 小阻边而不连坐全拒；
    4) build_compressed_pattern_from_raw_coords 校验越界/负坐标，apply_raw_sum_plan 清零未映射槽并防别名；
    5) steam_lf 零流端焓连续与反向吸汽源采用节点真实比焓。
    """
    from lfcore._sparse_pattern import (
        apply_raw_sum_plan,
        build_compressed_pattern_from_raw_coords,
        build_raw_sum_plan,
    )
    from lfcore.common import select_safe_zero_impedance_edges
    from lfcore.steam_lf import SteamPowerFlowCalc
    from model.steam_model import load_steam_network_from_e_file
    from algorithm_parameters import PowerFlowParameters
    from secore.meas_prefilter import check_device_bounds_violation
    from secore.se_wls_solver import make_factor_snapshot

    # 1) SolveFactorSnapshot 检测原位版本变动与关闭状态
    class _DummyH:
        pass

    class _DummyFac:
        def __init__(self) -> None:
            self._numeric_version = 1
            self._factorized = True
            self._closed = False

    H_obj = _DummyH()
    fac_obj = _DummyFac()
    snap = make_factor_snapshot(H_obj, None, fac_obj, is_unscaled_undamped=True)
    assert snap is not None and snap.matches(H_obj) is True
    fac_obj._numeric_version = 2
    assert snap.matches(H_obj) is False
    fac_obj._numeric_version = 1
    fac_obj._closed = True
    assert snap.matches(H_obj) is False

    # 2) check_device_bounds_violation 对称零下界放行反向潮流、only_lo 零占位不误杀负值
    v_bi = np.asarray([-35.0, -120.0, 20.0], dtype=np.float64)
    lo_bi = np.asarray([0.0, 0.0, 0.0], dtype=np.float64)
    hi_bi = np.asarray([40.0, 40.0, 40.0], dtype=np.float64)
    viol_bi = check_device_bounds_violation(v_bi, lo_bi, hi_bi, factor=2.0, symmetric_upper=True)
    assert viol_bi.tolist() == [False, True, False]
    # only_lo 零下界：单向非负物理量 (symmetric_upper=False) 拦截明显负值，双向物理量 (symmetric_upper=True) 放行负值
    viol_lo = check_device_bounds_violation(
        np.asarray([-10.0, 5.0], dtype=np.float64),
        np.asarray([0.0, 0.0], dtype=np.float64),
        None,
        factor=2.0,
        symmetric_upper=False,
    )
    assert viol_lo.tolist() == [True, False]
    viol_lo_sym = check_device_bounds_violation(
        np.asarray([-10.0, 5.0], dtype=np.float64),
        np.asarray([0.0, 0.0], dtype=np.float64),
        None,
        factor=2.0,
        symmetric_upper=True,
    )
    assert viol_lo_sym.tolist() == [False, False]

    # 3) select_safe_zero_impedance_edges：边 0(0-1) 连接两台电压源必须拒绝，边 1(1-2) 仅挂 PQ 节点应接纳
    accepted = select_safe_zero_impedance_edges(
        n_nodes=3,
        controlled_mask=np.asarray([True, True, False], dtype=bool),
        existing_a=np.empty(0, dtype=np.int32),
        existing_b=np.empty(0, dtype=np.int32),
        cand_a=np.asarray([0, 1], dtype=np.int32),
        cand_b=np.asarray([1, 2], dtype=np.int32),
    )
    assert accepted.tolist() == [False, True]

    # 4) _sparse_pattern 负坐标/越界抛 ValueError；apply_raw_sum_plan 清零未映射槽并防别名
    for bad_major, bad_minor in (([-1, 0], [0, 1]), ([0, 3], [0, 1])):
        raised = False
        try:
            build_compressed_pattern_from_raw_coords(bad_major, bad_minor, 2)
        except ValueError:
            raised = True
        assert raised is True
    plan = build_raw_sum_plan(np.asarray([0, 2, 2], dtype=np.intp), 3)
    buf = np.asarray([99.0, 88.0, 77.0], dtype=np.float64)
    apply_raw_sum_plan(buf, buf, plan)
    # 槽 0 取原 buf[0]=99，槽 1 无映射应清零为 0，槽 2 取 buf[1]+buf[2]=88+77=165（未受别名覆盖污染）
    assert np.allclose(buf, [99.0, 0.0, 165.0], atol=1e-12)

    # 5) steam_lf 反向吸汽源按节点真实比焓算热功率 + 零流管段端焓等于本端节点比焓
    steam_txt = """<SteamMedium>
@ density heat_capacity ambient_temperature reference_temperature ambient_enthalpy feedwater_enthalpy
# 4.0 2.08 20.0 100.0 2500.0 420.0
</SteamMedium>
<SteamNode>
@ idx name pressure enthalpy run_stat
# 1 sn1 1.0 2800.0 1
# 2 sn2 1.0 2750.0 1
# 3 sn3 1.0 2700.0 1
</SteamNode>
<SteamSource>
@ idx name node control_type pressure_set flow_set enthalpy_set run_stat
# 1 ss1 1 PRESSURE 1.0 0.0 2900.0 1
# 2 ss2 2 FLOW 1.0 5.0 2650.0 1
</SteamSource>
<SteamLoad>
@ idx name node flow_set condensate_enthalpy run_stat
# 1 sl1 2 1.0 420.0 1
</SteamLoad>
<SteamPipe>
@ idx name i_node j_node conductance heat_loss run_stat
# 1 sp1 1 2 10.0 0.02 1
# 2 sp2 2 3 10.0 0.02 1
</SteamPipe>
"""
    sp = tmp_path / "steam_rev_zero.e"
    sp.write_text(steam_txt, encoding="utf-8")
    snet = load_steam_network_from_e_file(sp)
    scalc = SteamPowerFlowCalc(
        snet,
        parameters=PowerFlowParameters(tol=1e-9, max_iter=50, min_voltage=0.05, divergence_threshold=1e6),
        verbose=False,
    )
    scalc.prepare()
    assert scalc.run(result_mode="full") == 0 and scalc.converged
    # ss1 处于反向吸汽（source_flow < 0），其 source_enthalpy 应为节点 1 真实比焓（而非设定值 2900.0）
    assert float(scalc.source_flow[0]) < -1.0
    assert abs(float(scalc.lf_result.arrays["source_enthalpy"][0]) - float(scalc.enthalpy[0])) < 1e-9
    assert abs(float(scalc.lf_result.arrays["source_enthalpy"][0]) - 2900.0) > 1.0
    # sp2 末端无负荷零流，两端比焓应分别等于本端节点比焓
    assert abs(float(scalc.edge_flow[1])) < 1e-9
    assert abs(float(scalc.lf_result.arrays["edge_i_enthalpy"][1]) - float(scalc.enthalpy[1])) < 1e-9
    assert abs(float(scalc.lf_result.arrays["edge_j_enthalpy"][1]) - float(scalc.enthalpy[2])) < 1e-9


def test_audit4_infra_math_and_fluid_fixes(tmp_path: Path) -> None:
    """回归第四轮审计（基础解析/一次调频/se_math/fluid_se）：
    1) EBook UTF-8 中文往返与无空格 #2 跳过快路径不发生列左移；
    2) sanitize_fixed_setpoints 区间夹紧不硬写越界 1.0，且 NaN 修正去重；
    3) 一次调频构网储能高虚拟惯量隐式联立无振荡发散，非整除时长末步截齐；
    4) CholmodAAtNormalEquationPlan.assemble_rhs_only 变权精确计算 H^T W_new r；
       compute_active_column_degrees 过滤固定模式显式 0.0；
    5) 隐式回水热网 TS_FROM/TS_TO/TR_FROM/TR_TO 迎风热损解析雅可比与中心差分一致。
    """
    from scipy.sparse import csc_matrix, csr_matrix
    from efile_read import EBook, _read_efile_rows
    from model.setpoint_validation import append_setpoint_corrections, sanitize_fixed_setpoints
    from simu.primary_frequency_response import (
        DieselGovernor,
        Disturbance,
        GridFormingStorage,
        SystemFrequencyModel,
        simulate_primary_frequency_response,
    )
    from secore.se_math import (
        CholmodAAtNormalEquationPlan,
        compute_active_column_degrees,
    )
    from model.heat_model import load_heat_network_from_e_file
    from secore.heat_se import HeatStateEstimator
    from algorithm_parameters import StateEstimationParameters

    # 1) EBook UTF-8 中文往返 + #2 无空格不左移（同时验证 read_efile_rows 块读快路径降级）
    e_path = tmp_path / "cn_roundtrip.e"
    e_path.write_text(
        "<ACNode>\n@ idx name vbase\n# 1 中文母线 110.0\n#2 紧邻编号 220.0\n</ACNode>\n",
        encoding="utf-8",
    )
    eb = EBook(str(e_path))
    rows = eb.to_dict()["ACNode"]["data"]
    assert len(rows) == 2 and rows[0]["name"] == "中文母线" and rows[1]["name"] == "紧邻编号"
    out_path = tmp_path / "cn_out.e"
    eb.apply_to_file(str(out_path))
    eb2 = EBook(str(out_path))
    assert eb2.to_dict()["ACNode"]["data"][0]["name"] == "中文母线"
    rr = _read_efile_rows(str(e_path))["ACNode"]["rows"]
    assert len(rr) == 2 and rr[1][0] == "2" and rr[1][1] == "紧邻编号"

    # 2) setpoint_validation 越界区间夹紧与 NaN 去重
    vals = np.array([np.nan, 2.0], dtype=np.float64)
    vals.setflags(write=False)
    clean, corrs = sanitize_fixed_setpoints(
        vals,
        np.array([True, True], dtype=bool),
        fallback=np.nan,
        default_fallback=np.nan,
        minimum=2.0,
        maximum=3.0,
        device_type="TestDev",
        field="v_set",
    )
    assert clean[0] == 2.0 and clean[1] == 2.0 and len(corrs) == 1
    tgt: dict = {}
    append_setpoint_corrections(tgt, corrs)
    append_setpoint_corrections(tgt, corrs)
    assert len(tgt["_setpoint_corrections"]) == 1

    # 3) 一次调频构网储能大虚拟惯量隐式求解无振荡发散，非整除时长精确截齐
    res_pfr = simulate_primary_frequency_response(
        system=SystemFrequencyModel(f_nom_hz=50.0, s_base_mw=50.0, inertia_s=4.0, damping_mw_per_hz=1.0),
        diesels=[DieselGovernor(reserve_mw=20.0, droop_mw_per_hz=20.0, time_constant_s=0.01, ramp_mw_per_s=10.0, name="DG1")],
        storages=[
            GridFormingStorage(
                discharge_limit_mw=30.0,
                charge_limit_mw=30.0,
                droop_mw_per_hz=25.0,
                inertia_mw_s_per_hz=120.0,
                response_time_s=0.05,
                name="GFM1",
            )
        ],
        disturbance=Disturbance(start_s=0.0, deficit_mw=5.0),
        duration_s=1.05,
        dt_s=0.1,
    )
    assert abs(float(res_pfr.time_s[-1]) - 1.05) < 1e-9
    assert np.all(np.isfinite(res_pfr.frequency_hz))
    assert float(np.min(res_pfr.frequency_hz)) > 45.0 and float(np.max(res_pfr.frequency_hz)) < 55.0

    # 4) CholmodAAtNormalEquationPlan.assemble_rhs_only 变权不产生几何平均误差 + 列度过滤显式 0.0
    H_sp = csr_matrix(np.array([[1.0, 2.0], [0.0, 3.0], [4.0, 0.0]], dtype=np.float64))
    plan_aat = CholmodAAtNormalEquationPlan.from_jacobian(H_sp)
    r_vec = np.array([0.5, -1.0, 2.0], dtype=np.float64)
    w_old = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    w_new = np.array([100.0, 4.0, 25.0], dtype=np.float64)
    plan_aat.assemble(H_sp, r_vec, w_old, assume_fixed_weights=False)
    rhs_new = plan_aat.assemble_rhs_only(r_vec, w_new, assume_fixed_weights=False, copy_rhs=True)
    rhs_exact = H_sp.T @ (w_new * r_vec)
    assert np.allclose(rhs_new, rhs_exact, rtol=1e-12, atol=1e-12)

    H_zero_explicit = csc_matrix(
        (np.array([0.0, 1.0, 2.0]), np.array([0, 1, 1]), np.array([0, 2, 3])),
        shape=(2, 2),
    )
    deg = compute_active_column_degrees(H_zero_explicit, np.array([True, True]), np.array([1.0, 1.0]))
    assert deg.tolist() == [1, 1]

    # 5) 隐式回水热网管段迎风热损解析雅可比中心差分核验（正/负流双检）
    e_heat = tmp_path / "imp_heat_upwind.e"
    m_heat = tmp_path / "imp_heat_upwind.meas"
    e_heat.write_text(
        "\n".join([
            "<HeatMedium>",
            "@ heat_capacity ambient_temperature",
            "# 4.186 15.0",
            "</HeatMedium>",
            "<HeatNode>",
            "@ idx name pressure supply_temperature return_temperature run_stat",
            "# 1 hn1 0.80 95.0 52.0 1",
            "# 2 hn2 0.72 91.0 48.0 1",
            "</HeatNode>",
            "<HeatSource>",
            "@ idx name node control_type pressure_set flow_set supply_temperature_set return_temperature_set alpha run_stat",
            "# 1 hs1 1 PRESSURE 0.80 0.0 95.0 52.0 1.0 1",
            "</HeatSource>",
            "<HeatLoad>",
            "@ idx name node flow_set heat_power_set run_stat",
            "# 1 hl2 2 10.0 1500.0 1",
            "</HeatLoad>",
            "<HeatPipe>",
            "@ idx name i_node j_node conductance heat_loss run_stat",
            "# 1 hp12 1 2 40.0 0.35 1",
            "</HeatPipe>",
        ]) + "\n",
        encoding="utf-8",
    )
    m_heat.write_text(
        "\n".join([
            "<Measurement>",
            "@ idx name dev_type dev_name meas_type weight valid value",
            "# 1 m1 HeatNode hn1 PRESSURE 100.0 1 0.80",
            "# 2 m2 HeatNode hn2 PRESSURE 100.0 1 0.72",
            "# 3 m3 HeatPipe hp12 TS_FROM 50.0 1 95.0",
            "# 4 m4 HeatPipe hp12 TS_TO 50.0 1 91.0",
            "# 5 m5 HeatPipe hp12 TR_FROM 50.0 1 46.0",
            "# 6 m6 HeatPipe hp12 TR_TO 50.0 1 48.0",
            "</Measurement>",
        ]) + "\n",
        encoding="utf-8",
    )
    se_params = StateEstimationParameters(
        tol=1e-6, max_iter=100, diff_step=1e-6, flat_start=False, bad_threshold=3.5,
        max_remove=None, targeted_pseudo_measurement_max=100,
        targeted_pseudo_measurement_redundancy_ratio=0.0, targeted_pseudo_measurement_step=10,
        voltage_floor=0.1, min_current_voltage=1e-3, power_flow_tol=1e-8,
        power_flow_max_iter=80, power_flow_min_voltage=0.1,
    )
    hest = HeatStateEstimator(load_heat_network_from_e_file(e_heat), measurement_file=m_heat, parameters=se_params)
    hest.prepare()
    hest.analyze_observability(add_pseudo=True)
    for p_pair in ([0.85, 0.72], [0.72, 0.85]):
        hx = hest.initial_state(flat_start=False)
        hx[:2] = np.asarray(p_pair, dtype=np.float64)
        if hest._mixed_active():
            hx[hest.base_passive_flow : hest.base_supply_temperature] = hest._classic_passive_flows(hx[:2])
        J_an = hest.jacobian_sparse(hx).toarray()
        fd = np.zeros_like(J_an)
        for j in range(hx.size):
            h_step = 1e-6 * max(1.0, abs(float(hx[j])))
            xp, xm = hx.copy(), hx.copy()
            xp[j] += h_step
            xm[j] -= h_step
            fd[:, j] = (hest.evaluate(xp) - hest.evaluate(xm)) / (2.0 * h_step)
        assert np.allclose(J_an, fd, rtol=1e-6, atol=1e-7)


def test_audit4_multi_energy_bidirectional_coupling_and_hybrid_fixes(tmp_path: Path) -> None:
    """回归第四轮审计（项 E1/E2 跨能域双向实时耦合 + hybrid_se/hybrid_electric_se 修复）：
    1) AcE2Heat(P/T_OUT) + AcE2Gas(P) + AcE2Steam(P) + AcE2Water(P) 启用受控端双向实时状态耦合，
       解析雅可比与中心差分误差 < 1e-7，且不再清零受控端真实量测行；
    2) _build_hybrid_se_network_from_ppc 透传 multi_energy 上下文；
    3) HybridStateEstimator 直代路径正确设置 _raw_input_max_idx 且 print_state 支持多能流。
    """
    from algorithm_parameters import StateEstimationParameters
    from secore.hybrid_electric_se import _build_hybrid_se_network_from_ppc
    from secore.hybrid_se import HybridStateEstimator

    se_params = StateEstimationParameters(
        tol=1e-6, max_iter=100, diff_step=1e-6, flat_start=False, bad_threshold=3.5,
        max_remove=None, targeted_pseudo_measurement_max=100,
        targeted_pseudo_measurement_redundancy_ratio=0.0, targeted_pseudo_measurement_step=10,
        voltage_floor=0.1, min_current_voltage=1e-3, power_flow_tol=1e-8,
        power_flow_max_iter=80, power_flow_min_voltage=0.1,
    )
    e_me = tmp_path / "me_bidir.e"
    m_me = tmp_path / "me_bidir.meas"
    e_me.write_text(
        "\n".join([
            "<Model>",
            "@ name p_base u_unit p_unit i_unit",
            "# me_test 10.0 kV MW kA",
            "</Model>",
            "<ACNode>",
            "@ idx name vbase v_init a_init v_min v_max island run_stat",
            "# 1 ac1 10.0 10.1 0.0 9.0 11.0 1 1",
            "# 2 ac2 10.0 10.0 -0.02 9.0 11.0 1 1",
            "</ACNode>",
            "<ACBranch>",
            "@ idx name i_node j_node r x b run_stat",
            "# 1 br12 1 2 0.01 0.05 0.0 1",
            "</ACBranch>",
            "<ACGenerator>",
            "@ idx name node control_type p_set q_set v_set alpha run_stat",
            "# 1 g1 1 SLACK 0.0 0.0 10.1 1.0 1",
            "</ACGenerator>",
            "<ACLoad>",
            "@ idx name node p_set q_set run_stat",
            "# 1 ld_eh 2 1.2 0.2 1",
            "# 2 ld_eg 2 0.8 0.1 1",
            "# 3 ld_es 2 1.0 0.1 1",
            "# 4 ld_ew 2 0.6 0.1 1",
            "</ACLoad>",
            "<HeatMedium>",
            "@ heat_capacity ambient_temperature",
            "# 4.186 15.0",
            "</HeatMedium>",
            "<HeatNode>",
            "@ idx name pressure supply_temperature return_temperature run_stat",
            "# 1 hn1 0.80 95.0 55.0 1",
            "# 2 hn2 0.72 90.0 50.0 1",
            "</HeatNode>",
            "<HeatSource>",
            "@ idx name node control_type pressure_set flow_set supply_temperature_set return_temperature_set alpha run_stat",
            "# 1 hs1 1 PRESSURE 0.80 0.0 95.0 55.0 1.0 1",
            "</HeatSource>",
            "<HeatLoad>",
            "@ idx name node flow_set heat_power_set run_stat",
            "# 1 hl2 2 8.0 1200.0 1",
            "</HeatLoad>",
            "<HeatPipe>",
            "@ idx name i_node j_node conductance heat_loss run_stat",
            "# 1 hp12 1 2 30.0 0.1 1",
            "</HeatPipe>",
            "<GasNode>",
            "@ idx name pressure run_stat",
            "# 1 gn1 5.0 1",
            "# 2 gn2 4.6 1",
            "</GasNode>",
            "<GasSource>",
            "@ idx name node control_type pressure_set flow_set alpha run_stat",
            "# 1 gs1 1 PRESSURE 5.0 0.0 1.0 1",
            "</GasSource>",
            "<GasLoad>",
            "@ idx name node flow_set run_stat",
            "# 1 gl2 2 200.0 1",
            "</GasLoad>",
            "<GasPipe>",
            "@ idx name i_node j_node conductance run_stat",
            "# 1 gp12 1 2 120.0 1",
            "</GasPipe>",
            "<SteamMedium>",
            "@ heat_capacity ambient_enthalpy feedwater_enthalpy reference_enthalpy reference_temperature",
            "# 2.1 2500.0 419.0 2800.0 200.0",
            "</SteamMedium>",
            "<SteamNode>",
            "@ idx name pressure enthalpy run_stat",
            "# 1 sn1 10.0 3000.0 1",
            "# 2 sn2 9.5 2960.0 1",
            "</SteamNode>",
            "<SteamSource>",
            "@ idx name node control_type pressure_set flow_set enthalpy_set alpha run_stat",
            "# 1 ss1 1 PRESSURE 10.0 0.0 3000.0 1.0 1",
            "</SteamSource>",
            "<SteamLoad>",
            "@ idx name node flow_set condensate_enthalpy run_stat",
            "# 1 sl2 2 1.2 419.0 1",
            "</SteamLoad>",
            "<SteamPipe>",
            "@ idx name i_node j_node conductance heat_loss run_stat",
            "# 1 sp12 1 2 2.0 0.01 1",
            "</SteamPipe>",
            "<WaterNode>",
            "@ idx name pressure run_stat",
            "# 1 wn1 0.60 1",
            "# 2 wn2 0.50 1",
            "</WaterNode>",
            "<WaterSource>",
            "@ idx name node control_type pressure_set flow_set alpha run_stat",
            "# 1 ws1 1 PRESSURE 0.60 0.0 1.0 1",
            "</WaterSource>",
            "<WaterLoad>",
            "@ idx name node flow_set run_stat",
            "# 1 wl2 2 10.0 1",
            "</WaterLoad>",
            "<WaterPipe>",
            "@ idx name i_node j_node conductance run_stat",
            "# 1 wp12 1 2 40.0 1",
            "</WaterPipe>",
            "<AcE2Heat>",
            "@ idx name idx_ac_load_t1 idx_heat_source_t2 control_type e2h_coeff run_stat",
            "# 1 eh1 1 1 P 0.92 1",
            "</AcE2Heat>",
            "<AcE2Gas>",
            "@ idx name idx_ac_load_t1 idx_gas_source_t2 control_type e2g_coeff run_stat",
            "# 1 eg1 2 1 P 0.25 1",
            "</AcE2Gas>",
            "<AcE2Steam>",
            "@ idx name idx_ac_load_t1 idx_steam_source_t2 control_type e2s_coeff run_stat",
            "# 1 es1 3 1 P 0.85 1",
            "</AcE2Steam>",
            "<AcE2Water>",
            "@ idx name idx_ac_load_t1 idx_water_source_t2 control_type e2w_coeff run_stat",
            "# 1 ew1 4 1 P 0.02 1",
            "</AcE2Water>",
        ]) + "\n",
        encoding="utf-8",
    )
    m_me.write_text(
        "\n".join([
            "<Measurement>",
            "@ idx name dev_type dev_name meas_type weight valid value",
            "# 1 m1 ACNode ac1 V 400.0 1 10.1",
            "# 2 m2 ACNode ac2 V 400.0 1 10.0",
            "# 3 m3 ACNode ac1 ANGLE 400.0 1 0.0",
            "# 4 m4 ACLoad ld_eh P_LOAD 100.0 1 1.2",
            "# 5 m5 ACLoad ld_eg P_LOAD 100.0 1 0.8",
            "# 6 m6 ACLoad ld_es P_LOAD 100.0 1 1.0",
            "# 7 m7 ACLoad ld_ew P_LOAD 100.0 1 0.6",
            "# 8 m8 HeatNode hn1 PRESSURE 100.0 1 0.80",
            "# 9 m9 HeatNode hn2 PRESSURE 100.0 1 0.72",
            "# 10 m10 HeatNode hn1 T_SUPPLY 50.0 1 95.0",
            "# 11 m11 HeatNode hn2 T_RETURN 50.0 1 50.0",
            "# 12 m12 GasNode gn1 PRESSURE 100.0 1 5.0",
            "# 13 m13 GasNode gn2 PRESSURE 100.0 1 4.6",
            "# 14 m14 SteamNode sn1 PRESSURE 100.0 1 10.0",
            "# 15 m15 SteamNode sn2 PRESSURE 100.0 1 9.5",
            "# 16 m16 SteamNode sn1 ENTHALPY 50.0 1 3000.0",
            "# 17 m17 WaterNode wn1 PRESSURE 100.0 1 0.60",
            "# 18 m18 WaterNode wn2 PRESSURE 100.0 1 0.50",
            "</Measurement>",
        ]) + "\n",
        encoding="utf-8",
    )
    est = HybridStateEstimator(e_me, m_me, parameters=se_params, flat_start=False)
    est.prepare()
    assert est._raw_input_max_idx >= 18
    assert len(est.multi_energy_se_coupling_plans) == 4
    x0 = est._multi_energy_initial_state()
    H0 = est._multi_energy_jacobian_sparse(x0).toarray()
    # 校验全部 4 类直控耦合均已启用双向实时状态耦合，且解析雅可比与中心差分一致
    for pl in est.multi_energy_se_coupling_plans:
        assert pl.controlled_has_state is True
        # 受控端真实量测行雅可比未被清零
        for cr in pl.controlled_measurement_rows:
            assert float(np.max(np.abs(H0[int(cr)]))) > 0.0
    fd = np.zeros_like(H0)
    for j in range(x0.size):
        h_step = 1e-6 * max(1.0, abs(float(x0[j])))
        xp, xm = x0.copy(), x0.copy()
        xp[j] += h_step
        xm[j] -= h_step
        fd[:, j] = (est._evaluate_multi_energy(xp) - est._evaluate_multi_energy(xm)) / (2.0 * h_step)
    assert np.allclose(H0, fd, rtol=1e-6, atol=1e-6)
    # print_state 对多能流状态向量分段输出不抛异常
    est.print_state(x0, limit=5)

    # _build_hybrid_se_network_from_ppc 透传 multi_energy 上下文
    sentinel_me = object()
    ppc_min = {
        "format": "hybrid_ppc_v1",
        "source": "",
        "base": {"p_base": 100.0, "u_scale": 1.0, "p_scale": 1.0, "i_scale": 1.0, "p_base_kW": 100000.0},
        "ac": None,
        "dc": None,
        "dcac": np.empty((0, 1), dtype=np.float64),
        "multi_energy": sentinel_me,
    }
    net_ppc = _build_hybrid_se_network_from_ppc(ppc_min)
    assert getattr(net_ppc, "multi_energy", None) is sentinel_me


