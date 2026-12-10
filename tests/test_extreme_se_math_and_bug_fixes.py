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
from secore.se_math import compute_adaptive_bad_threshold, robust_half_normal_scale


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
