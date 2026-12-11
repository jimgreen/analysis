#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 30 轮（4,000 基准断面深度体检与四大数学工具根治）专项单元测试。

验证四大系统性数学工具的数学不变量与无回归契约：
1. Jacobi 双侧对角均衡秩认证（列缩放不变性定理 + 平方阵主元灰色区间二分图满匹配确认）；
2. 物理分组分离（平衡/本构方程不污染温度桶）与热力温度桶强冗余核心子集尺度校准；
3. 全局逐组反掩蔽不变量（Universal Peak Anti-Masking Invariant）与势场物理空间异方差上界守卫；
4. 欠标定相对权重下物理相对偏离安全地板（防止微弱残余偏差将门限压低至 0.07 引发雪崩误杀）。
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import csc_matrix, diags

from secore.se_math import (
    compute_adaptive_bad_threshold,
    observability_rank_details,
)


def test_observability_rank_jacobi_equilibration_cross_scale_full_rank():
    """验证跨 15 个数量级的多物理量纲满秩雅可比经 Jacobi 对角均衡后严格认证满秩（deficiency=0）。"""
    rng = np.random.default_rng(20261211)
    n = 320  # > dense_svd_limit=256，覆盖稀疏大网路径
    m = 420
    # 构造稀疏强对角占优满秩矩阵，前 160 列尺度为 1e-2（压势列），后 160 列尺度为 1e6（高导流量列）
    rows, cols, vals = [], [], []
    scales = np.concatenate([np.full(160, 1.0e-2), np.full(160, 1.0e6)])
    for i in range(n):
        rows.append(i)
        cols.append(i)
        vals.append(scales[i])
        if i + 1 < n:
            rows.append(i)
            cols.append(i + 1)
            vals.append(0.15 * scales[i + 1])
    for r in range(n, m):
        c1 = int(rng.integers(0, n))
        c2 = int(rng.integers(0, n))
        rows.extend([r, r])
        cols.extend([c1, c2])
        vals.extend([0.3 * scales[c1], -0.25 * scales[c2]])
    H = csc_matrix((vals, (rows, cols)), shape=(m, n), dtype=np.float64)
    rank, deficiency, _, weak = observability_rank_details(H, n)
    assert rank == n
    assert deficiency == 0
    assert weak == []


def test_observability_rank_still_detects_true_zero_and_deficient_column():
    """验证 Jacobi 列均衡不破坏真缺秩检测：全零列或线性相关列必须准确报缺秩。"""
    n = 40
    H_dense = np.eye(n, dtype=np.float64)
    H_dense[:, 10] = 0.0  # 真零列
    H = csc_matrix(H_dense)
    rank, deficiency, _, weak = observability_rank_details(H, n)
    assert rank == n - 1
    assert deficiency == 1
    assert any(idx == 10 for idx, _ in weak)


def test_universal_peak_anti_masking_invariant_releases_giant_outlier():
    """验证全局逐组反掩蔽数学不变量：高权势场出现 rN=2200 巨型粗差时，严禁被异方差/相对新息门限反掩蔽。"""
    n = 60
    gids = np.full(n, 61, dtype=np.int64)
    weights = np.full(n, 10.0, dtype=np.float64)
    weights[:8] = 1000.0
    z_est = np.full(n, 30.0, dtype=np.float64)
    z_vals = z_est.copy()
    z_vals[:8] = 9.0
    z_vals[0] = 90.0  # 10 倍巨型粗差
    residual = z_vals - z_est
    residual[8:] = np.linspace(-2.5, 2.5, n - 8)
    norm = np.sqrt(weights) * np.abs(residual)
    norm[0] = 2206.4  # 模拟高权主峰
    norm[1] = 938.8
    norm[2] = 938.7
    lev = np.full(n, 0.2, dtype=np.float64) / weights

    eff_thr, per_row_thr = compute_adaptive_bad_threshold(
        3.0,
        n,
        normalized=norm,
        weights=weights,
        residual=residual,
        active_mask=np.ones(n, dtype=bool),
        group_ids=gids,
        z_values=z_vals,
        z_est=z_est,
        leverage=lev,
        min_bucket_size=8,
    )
    thr0 = float(per_row_thr[0]) if per_row_thr is not None else float(eff_thr)
    # 顶峰粗差（rN=2206.4）绝不可被门限盖住
    assert norm[0] > thr0


def test_heat_temp_core_high_redundancy_calibration_prevents_tree_dilution():
    """验证热网温度桶树枝低冗余零残差稀释防护：50% 低冗余近零 + 50% 强冗余 3x 欠标定高斯噪声时应正确抬高阈值。"""
    rng = np.random.default_rng(20261212)
    n = 200
    gids = np.full(n, 33, dtype=np.int64)
    weights = np.full(n, 8.0, dtype=np.float64)
    # 前 100 条为树枝低冗余零残差 (S_ii = 0.05)，后 100 条为强冗余核心 (S_ii = 0.65) 且呈 3.0x 高斯噪声
    lev = np.concatenate([np.full(100, 0.95 / 8.0), np.full(100, 0.35 / 8.0)])
    res_low = rng.normal(0.0, 0.02, size=100) / np.sqrt(8.0)
    res_core = rng.normal(0.0, 3.0, size=100) * np.sqrt(0.65 / 8.0)
    residual = np.concatenate([res_low, res_core])
    norm = np.concatenate([
        np.abs(res_low) * np.sqrt(8.0 / 0.05),
        np.abs(res_core) * np.sqrt(8.0 / 0.65),
    ])

    eff_thr, per_row_thr = compute_adaptive_bad_threshold(
        3.0,
        n,
        normalized=norm,
        weights=weights,
        residual=residual,
        active_mask=np.ones(n, dtype=bool),
        group_ids=gids,
        leverage=lev,
        min_bucket_size=8,
    )
    assert per_row_thr is not None
    # 核心组真实噪声约 3.0x，校准后阈值应显著高于标称 3.0（约 7~10），避免正常高斯尾部被误删
    assert float(np.median(per_row_thr[100:])) > 6.0
    assert int(np.count_nonzero(norm > per_row_thr)) <= 3


def test_underscaled_relative_weight_avoids_sub_0p45_avalanche_on_mild_residual():
    """验证相对权重欠标定分支在无 25% 以上物理大偏离时绝不把门限压低至 0.07 误杀 |rN|=0.35~0.42 的微弱残差。"""
    rng = np.random.default_rng(20261213)
    n = 300
    gids = np.full(n, 12, dtype=np.int64)
    weights = np.full(n, 2.0, dtype=np.float64)
    z_est = np.full(n, 2.0, dtype=np.float64)
    # 295 条高精度低噪 (sigma_r ≈ 0.005)，5 条微弱局部误差 r=0.25 (相对偏差 12.5% < 25%, rN ≈ 0.35 < 0.45)
    residual = rng.normal(0.0, 0.005, size=n)
    residual[:5] = 0.25
    z_vals = z_est + residual
    norm = np.sqrt(weights) * np.abs(residual)
    lev = np.full(n, 0.1 / 2.0, dtype=np.float64)

    eff_thr, per_row_thr = compute_adaptive_bad_threshold(
        3.0,
        n,
        normalized=norm,
        weights=weights,
        residual=residual,
        active_mask=np.ones(n, dtype=bool),
        group_ids=gids,
        z_values=z_vals,
        z_est=z_est,
        leverage=lev,
        converged=True,
        min_bucket_size=8,
    )
    thr_arr = per_row_thr if per_row_thr is not None else np.full(n, eff_thr, dtype=np.float64)
    # 相对偏离仅 12.5% 且 |rN| ≈ 0.35 < 0.45 时不可误杀
    assert int(np.count_nonzero(norm[:5] > thr_arr[:5])) == 0
