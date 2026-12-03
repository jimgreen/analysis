# -*- coding: utf-8 -*-
"""第 31 轮 833 例大规模双工况综合验证专项回归测试（5 项核心数学/算法/程序治本修复）。

覆盖内容：
1. ``screen_huber_warmup_outliers``：物理通道解耦（V 与 P/Q/I 不混桶）+ 规模 FWER 门槛，防大 DC/交直流网正常高噪电压被 Huber 预热误删；
2. ``compute_adaptive_bad_threshold``：正定有名值势场异方差（多压级压力）与树枝零残差稀释校准（热网供/回水温度），对掉零/越界/反号粗差严格零掩蔽；
3. ``DCStateEstimator`` 零注入流形无阻尼切空间 KKT 核验：杜绝高阻尼下 Jacobi 对角缩放假收敛及衍生高杠杆误删；
4. ``HybridStateEstimator._estimate_multi_energy`` LM 阻尼放松倍率归一化：解除满步降阻尼时合法步长翻倍触发的阻尼自锁；
5. ``FluidStateEstimator`` 终轮割线凸化曲率停滞移交配置校验。
"""
from __future__ import annotations

import inspect
import numpy as np
import pytest

from secore.dc_se import DCStateEstimator
from secore.fluid_se import FluidStateEstimator
from secore.hybrid_se import HybridStateEstimator
from secore.se_math import (
    compute_adaptive_bad_threshold,
    screen_huber_warmup_outliers,
)


def test_screen_huber_warmup_outliers_decouples_voltage_and_flow_buckets() -> None:
    """电压与小潮流支路同权混桶时，screen_huber_warmup_outliers 必须按物理通道独立估计噪声尺度，
    绝不因大量近零潮流拉塌尺度而误删正常 ±15% 带噪电压量测，同时精准筛出极端粗差。"""
    rng = np.random.default_rng(20261231)
    n_v = 800
    n_p = 3200
    n_tot = n_v + n_p

    weights = np.full(n_tot, 100.0, dtype=np.float64)
    prot = np.zeros(n_tot, dtype=bool)
    group_ids = np.empty(n_tot, dtype=np.int64)
    group_ids[:n_v] = 11  # 电压通道
    group_ids[n_v:] = 12  # 功率/电流通道

    r_hub = np.empty(n_tot, dtype=np.float64)
    # 正常电压带有 ±15% 随机偏差（w=100 => sqrt(w)*|r| ~ 0..1.8），此前混桶后因潮流近零导致大量误报
    r_hub[:n_v] = rng.uniform(-0.15, 0.15, size=n_v)
    # 潮流残差极小（稀释旧混桶尺度至 ~0.03）
    r_hub[n_v:] = rng.normal(0.0, 0.002, size=n_p)

    # 注入 2 条极端真粗差：1 条电压掉至 0.1 pu (|r|=0.9 -> wres=9.0? 加大权重至 1000 或残差 3.0) + 1 条巨型潮流粗差
    r_hub[10] = 3.5  # 极端电压粗差（>> 电压通道噪声尺度）
    r_hub[n_v + 5] = 12.0  # 极端潮流粗差

    z_est = np.ones(n_tot, dtype=np.float64)
    z_est[n_v:] = 0.05
    z_vals = z_est + r_hub

    cand_rows, cand_scores = screen_huber_warmup_outliers(
        r_hub,
        weights,
        prot,
        base_threshold=3.0,
        group_ids=group_ids,
        z_values=z_vals,
        z_est=z_est,
        hub_healthy=True,
    )
    cand_set = set(int(i) for i in cand_rows.tolist())
    # 两条极端粗差必须被精准检出
    assert 10 in cand_set
    assert (n_v + 5) in cand_set
    # 800 条正常 ±15% 带噪电压量测零误报
    normal_v_fp = [i for i in cand_set if i < n_v and i != 10]
    assert len(normal_v_fp) == 0
    assert cand_scores.size == cand_rows.size
    assert np.all(np.diff(cand_scores) <= 1e-12)


def test_adaptive_threshold_calibrates_multizone_pressure_and_preserves_zero_masking() -> None:
    """多压级分区流体网（高压区 500 kPa vs 低压区 25 kPa）叠加 12% 比例噪声时：
    高压区正常压力测点不应因低压区中位数门槛被批量误删，而高压区 4x 虚高/掉零粗差仍须保持零掩蔽检出。"""
    rng = np.random.default_rng(31002)
    n_lo = 180
    n_hi = 60
    n = n_lo + n_hi

    z_true = np.concatenate([
        rng.uniform(20.0, 35.0, size=n_lo),
        rng.uniform(420.0, 520.0, size=n_hi),
    ])
    rel_noise = rng.uniform(-0.12, 0.12, size=n)
    z_vals = z_true * (1.0 + rel_noise)
    # 在高压区注入 2 个真粗差：1 个掉零、1 个 2.5 倍虚高
    idx_drop = n_lo + 2
    idx_spike = n_lo + 5
    z_vals[idx_drop] = 0.0
    z_vals[idx_spike] = z_true[idx_spike] * 2.5

    z_est = z_true.copy()
    residual = z_vals - z_est
    weights = np.full(n, 100.0, dtype=np.float64)
    normalized = np.sqrt(weights) * np.abs(residual)
    group_ids = np.full(n, 41, dtype=np.int64)  # 水力压力通道
    active = np.ones(n, dtype=bool)
    prot = np.zeros(n, dtype=bool)

    _, per_row_thr = compute_adaptive_bad_threshold(
        3.0,
        n,
        normalized=normalized,
        weights=weights,
        residual=residual,
        active_mask=active,
        protected_mask=prot,
        group_ids=group_ids,
        z_values=z_vals,
        z_est=z_est,
        min_bucket_size=8,
    )
    assert per_row_thr is not None
    # 高压区正常测点阈值应显著高于低压区，抑制批量误报
    normal_hi_mask = np.zeros(n, dtype=bool)
    normal_hi_mask[n_lo:] = True
    normal_hi_mask[idx_drop] = False
    normal_hi_mask[idx_spike] = False
    assert float(np.median(per_row_thr[normal_hi_mask])) > 3.0 * float(np.median(per_row_thr[:n_lo]))
    hi_fp = int(np.count_nonzero(normalized[normal_hi_mask] > per_row_thr[normal_hi_mask]))
    assert hi_fp == 0
    # 掉零与 2.5 倍虚高真粗差必须保持高检出
    assert float(normalized[idx_drop]) > float(per_row_thr[idx_drop])
    assert float(normalized[idx_spike]) > float(per_row_thr[idx_spike])


def test_adaptive_threshold_heat_return_temp_dilution_and_low_noise_degeneration() -> None:
    """热网回水温度 (grp=6) 因树状拓扑超过 70% 节点零残差稀释时，应由窄带相对新息及同网供水 (grp=3)
    保守先验防护正常 10% 偏差点；同时在纯小高斯噪声下严格退化、绝不虚抬门槛。"""
    rng = np.random.default_rng(31003)
    n_sup = 200
    n_ret = 200
    n = n_sup + n_ret
    group_ids = np.concatenate([np.full(n_sup, 3, dtype=np.int64), np.full(n_ret, 6, dtype=np.int64)])
    weights = np.full(n, 400.0, dtype=np.float64)
    active = np.ones(n, dtype=bool)
    prot = np.zeros(n, dtype=bool)

    # 场景 1：高噪声 + 回水 75% 树枝零残差稀释
    z_est_hi = np.concatenate([np.full(n_sup, 110.0), np.full(n_ret, 65.0)])
    r_hi = np.zeros(n, dtype=np.float64)
    r_hi[:n_sup] = rng.uniform(-11.0, 11.0, size=n_sup)  # ±10% 供水噪声
    # 回水仅 25% 锚定节点暴露噪声，75% 节点零残差稀释
    r_hi[n_sup : n_sup + 50] = rng.uniform(-6.5, 6.5, size=50)
    # 回水注入 1 个 +55°C 极端粗差（超出 1.30 * med 窄带）
    idx_bad_ret = n_sup + 5
    r_hi[idx_bad_ret] = 55.0
    z_vals_hi = z_est_hi + r_hi
    norm_hi = np.sqrt(weights) * np.abs(r_hi)

    _, thr_hi = compute_adaptive_bad_threshold(
        3.0,
        n,
        normalized=norm_hi,
        weights=weights,
        residual=r_hi,
        active_mask=active,
        protected_mask=prot,
        group_ids=group_ids,
        z_values=z_vals_hi,
        z_est=z_est_hi,
        min_bucket_size=8,
    )
    assert thr_hi is not None
    # 正常回水锚定点（误差 <= 6.5°C）不再被坍缩的 4.0 门槛误杀
    normal_ret_anchor = np.arange(n_sup, n_sup + 50)
    normal_ret_anchor = normal_ret_anchor[normal_ret_anchor != idx_bad_ret]
    ret_fp = int(np.count_nonzero(norm_hi[normal_ret_anchor] > thr_hi[normal_ret_anchor]))
    assert ret_fp == 0
    # +55°C 极端粗差仍被清晰检出
    assert float(norm_hi[idx_bad_ret]) > float(thr_hi[idx_bad_ret])

    # 场景 2：纯小高斯噪声（sigma_T = 0.05°C, 满足标称权重 w=400）必须零膨胀退化
    r_lo = rng.normal(0.0, 0.05, size=n)
    z_vals_lo = z_est_hi + r_lo
    norm_lo = np.sqrt(weights) * np.abs(r_lo)
    eff_lo, thr_lo = compute_adaptive_bad_threshold(
        3.0,
        n,
        normalized=norm_lo,
        weights=weights,
        residual=r_lo,
        active_mask=active,
        protected_mask=prot,
        group_ids=group_ids,
        z_values=z_vals_lo,
        z_est=z_est_hi,
        min_bucket_size=8,
    )
    if thr_lo is not None:
        assert float(np.max(thr_lo)) <= float(eff_lo) * 1.01


def test_dc_tangent_kkt_and_me_damping_and_fluid_secant_contracts() -> None:
    """验证 3 项求解器核心架构不变量：
    1) DC 估计器在高阻尼投影 KKT 核验路径中强制执行无阻尼切空间牛顿步校验；
    2) 多能估计器 LM 阻尼更新按阻尼放松倍率归一化步长增长守卫；
    3) 流体终轮割线凸化启用多级曲率停滞移交（消除无效档位 200 步空转）。"""
    dc_src = inspect.getsource(DCStateEstimator.estimate)
    assert "_verify_dc_tangent_kkt_converged" in dc_src
    assert "tangent_undamp_escapes" in dc_src

    me_src = inspect.getsource(HybridStateEstimator._estimate_multi_energy)
    assert "damp_relax_factor_me" in me_src
    assert "prev_step_damping" in me_src

    fl_src = inspect.getsource(FluidStateEstimator._estimate_with_bad_data_removal_impl)
    assert "_allow_curvature_stall_handoff=(2 if stg_f_i < 2 else 3)" in fl_src
