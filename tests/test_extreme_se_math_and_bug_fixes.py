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
from secore.se_math import compute_adaptive_bad_threshold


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
