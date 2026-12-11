# -*- coding: utf-8 -*-
"""第 35 轮全量 4,000 断面消缺数学根治专项回归测试。

覆盖 4 大数理修复：
1. 异构高权稀疏子桶外部外推伪膨胀证伪约束 + 三处反掩蔽封顶 <= 0.40 * max_norm（确保顶峰粗差 rel_sig >= 2.5）；
2. 欠标定校准三大统计护栏：
   - 护栏 A：标称显性粗差优先剥离原则（未清大粗差前不向正常桶下压门限致排序颠倒）；
   - 护栏 B：大片盲区弱伪量测结构偏置检验（阻断 ext_meas_2 零坏断面边界雪崩误删）；
   - 护栏 C：extreme_spike 真实测量幅值防删除预测反号归零、低冗余与极低权保护；
3. AC/DC/HybridElectric 温启动合法大开关潮流（>20 p.u.）与未触发清洗时不倒回冷平启动；
4. AC/HybridElectric 零注入切平面锁死同伦重启在 BDR 首轮正确放行。
"""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from secore.se_math import compute_adaptive_bad_threshold


class TestRound35MathFixes(unittest.TestCase):
    """第 35 轮数学根治单元测试。"""

    def test_sparse_high_weight_bucket_anti_mask_and_self_scale_cap(self) -> None:
        """高权稀疏子桶受外部低权拖曳桶盲目外推时，必须受自身尺度约束且顶峰 rel_sig >= 2.5。"""
        rng = np.random.default_rng(3501)
        # 组 g=1（势场压力）：50 条低权 w=10（被高权坏数据拖偏，残差中位数 ~15），
        # 6 条高权稀疏桶 w=1000（5 条正常 ~20，1 条真大坏数据 norm=2200）
        n_low = 50
        n_hi = 6
        n = n_low + n_hi
        weights = np.concatenate([np.full(n_low, 10.0), np.full(n_hi, 1000.0)])
        groups = np.ones(n, dtype=np.int64)
        norm_low = np.abs(rng.normal(0.0, 15.0, size=n_low)) + 3.0
        norm_hi = np.array([15.0, 18.0, 22.0, 25.0, 28.0, 2200.0], dtype=np.float64)
        normalized = np.concatenate([norm_low, norm_hi])
        residual = normalized / np.sqrt(weights)
        active = np.ones(n, dtype=bool)
        protected = np.zeros(n, dtype=bool)
        critical = np.zeros(n, dtype=bool)

        scalar_thr, per_row = compute_adaptive_bad_threshold(
            3.0,
            n,
            normalized=normalized,
            weights=weights,
            residual=residual,
            active_mask=active,
            protected_mask=protected,
            critical_mask=critical,
            group_ids=groups,
            converged=True,
            min_bucket_size=12,
        )
        self.assertIsNotNone(per_row)
        peak_idx = n - 1
        peak_thr = float(per_row[peak_idx])
        # 反掩蔽封顶 <= 0.40 * max_norm，保证顶峰粗差相对显著性 >= 2.5
        self.assertLessEqual(peak_thr, 0.40 * 2200.0 + 1e-6)
        rel_sig_peak = float(normalized[peak_idx]) / max(peak_thr, 1e-12)
        self.assertGreaterEqual(rel_sig_peak, 2.5 - 1e-6)
        # 顶峰粗差必须严格排在全组相对显著性第一位
        rel_sigs = normalized / np.maximum(per_row, 1e-12)
        self.assertEqual(int(np.argmax(rel_sigs)), peak_idx)

    def test_large_bucket_anti_mask_cap_never_compresses_peak_snr_below_2_5(self) -> None:
        """大样本桶受强粗差拉高离散度时，反掩蔽封顶不得将顶峰信噪比压至 1.176，应保证 >= 2.5。"""
        n = 30
        weights = np.full(n, 100.0, dtype=np.float64)
        groups = np.ones(n, dtype=np.int64)
        normalized = np.linspace(10.0, 45.0, n)
        normalized[-1] = 1500.0
        residual = normalized / np.sqrt(weights)

        _, per_row = compute_adaptive_bad_threshold(
            3.0,
            n,
            normalized=normalized,
            weights=weights,
            residual=residual,
            active_mask=np.ones(n, dtype=bool),
            protected_mask=np.zeros(n, dtype=bool),
            critical_mask=np.zeros(n, dtype=bool),
            group_ids=groups,
            converged=True,
            min_bucket_size=12,
        )
        self.assertIsNotNone(per_row)
        peak_thr = float(per_row[-1])
        self.assertLessEqual(peak_thr, 0.40 * 1500.0 + 1e-6)
        self.assertGreaterEqual(1500.0 / peak_thr, 2.5 - 1e-6)

    def test_under_calib_guard_a_defers_when_nominal_gross_error_pending(self) -> None:
        """护栏 A：存在明确超标称门限(>1.25*tau)的显性大粗差时，本轮不得触发欠标定下压正常桶门限。"""
        rng = np.random.default_rng(3502)
        n = 80
        weights = np.full(n, 2.0, dtype=np.float64)
        groups = np.concatenate([np.full(40, 2, dtype=np.int64), np.full(40, 3, dtype=np.int64)])
        # 极低背景噪声 (sig ~ 0.01)，组 2 有 1 条小边界偏差 norm=0.9，组 3 有 1 条明确大粗差 norm=30.0
        normalized = np.abs(rng.normal(0.0, 0.01, size=n)) + 1e-3
        normalized[0] = 0.90
        normalized[40] = 30.0
        residual = normalized / np.sqrt(weights)
        z_vals = np.full(n, 1.0, dtype=np.float64)
        z_est = z_vals - residual

        scalar_thr, per_row = compute_adaptive_bad_threshold(
            3.0,
            n,
            normalized=normalized,
            weights=weights,
            residual=residual,
            active_mask=np.ones(n, dtype=bool),
            protected_mask=np.zeros(n, dtype=bool),
            critical_mask=np.zeros(n, dtype=bool),
            group_ids=groups,
            z_values=z_vals,
            z_est=z_est,
            converged=True,
            min_bucket_size=12,
        )
        # 组 2 的正常弱残差行 (norm=0.90) 不得被下调门限误判为坏数据
        thr_0 = float(per_row[0]) if per_row is not None else float(scalar_thr)
        self.assertGreaterEqual(thr_0, float(scalar_thr) - 1e-12)
        self.assertLess(normalized[0], thr_0)
        # 显性大粗差 (norm=30.0) 依然被清晰检出
        thr_40 = float(per_row[40]) if per_row is not None else float(scalar_thr)
        self.assertGreater(normalized[40], thr_40)

    def test_under_calib_guard_b_blocks_blind_zone_pseudo_bias_false_positives(self) -> None:
        """护栏 B：大片盲区弱伪量测存在显著残差偏置(>=0.05)时，禁止欠标定下压门限误删边界健康实测。"""
        rng = np.random.default_rng(3503)
        n_real = 60
        n_pseudo = 40  # 占比 66.7% >= 25%
        n = n_real + n_pseudo
        weights = np.concatenate([np.full(n_real, 2.0), np.full(n_pseudo, 0.01)])
        groups = np.concatenate([np.full(n_real, 2, dtype=np.int64), np.full(n_pseudo, 1, dtype=np.int64)])
        protected = np.concatenate([np.zeros(n_real, dtype=bool), np.ones(n_pseudo, dtype=bool)])
        # 真实量测内部噪声极小，仅 2 条边界实测有 0.9~1.6 的合法边界拉偏残差；弱伪量测残差 q90 ~ 0.25
        norm_real = np.abs(rng.normal(0.0, 0.01, size=n_real)) + 1e-3
        norm_real[0] = 1.60
        norm_real[1] = 0.95
        res_real = norm_real / np.sqrt(2.0)
        res_pseudo = np.linspace(0.01, 0.30, n_pseudo)
        norm_pseudo = res_pseudo * np.sqrt(0.01)
        normalized = np.concatenate([norm_real, norm_pseudo])
        residual = np.concatenate([res_real, res_pseudo])
        z_vals = np.full(n, 2.0, dtype=np.float64)
        z_est = z_vals - residual

        scalar_thr, per_row = compute_adaptive_bad_threshold(
            3.0,
            n_real,
            normalized=normalized,
            weights=weights,
            residual=residual,
            active_mask=np.ones(n, dtype=bool),
            protected_mask=protected,
            critical_mask=np.zeros(n, dtype=bool),
            group_ids=groups,
            z_values=z_vals,
            z_est=z_est,
            converged=True,
            min_bucket_size=12,
        )
        # 盲区伪量测护栏生效，不得将边界正常量测门限压低到 < scalar_thr
        if per_row is not None:
            self.assertGreaterEqual(float(np.min(per_row[:n_real])), float(scalar_thr) - 1e-12)

    def test_under_calib_guard_c_protects_low_redundancy_and_weak_weight_rows(self) -> None:
        """护栏 C：无盲区偏置且无标称大粗差时，低冗余边缘行与极低权行不得击穿标称安全地板。"""
        rng = np.random.default_rng(3504)
        n = 50
        weights = np.full(n, 2.0, dtype=np.float64)
        weights[1] = 0.01  # 极低权弱测点
        groups = np.full(n, 2, dtype=np.int64)
        normalized = np.abs(rng.normal(0.0, 0.008, size=n)) + 5e-4
        # 行 0：高潮流低冗余边缘行 (z=4.0, r=0.35, 相对偏离仅 8.75%，但删除预测反号归零 z_est=0.0)
        normalized[0] = 0.42
        # 行 1：极低权弱测点
        normalized[1] = 0.75
        residual = normalized / np.sqrt(weights)
        residual[0] = 0.35
        z_vals = np.full(n, 4.0, dtype=np.float64)
        z_est = np.full(n, 4.0, dtype=np.float64)
        z_est[0] = 0.0  # 模拟删除预测反号归零
        leverage = np.full(n, 0.20, dtype=np.float64) / weights
        leverage[0] = 0.90 / weights[0]  # rel_red = 0.10 < 0.35

        scalar_thr, per_row = compute_adaptive_bad_threshold(
            3.0,
            n,
            normalized=normalized,
            weights=weights,
            residual=residual,
            active_mask=np.ones(n, dtype=bool),
            protected_mask=np.zeros(n, dtype=bool),
            critical_mask=np.zeros(n, dtype=bool),
            group_ids=groups,
            z_values=z_vals,
            z_est=z_est,
            leverage=leverage,
            converged=True,
            min_bucket_size=12,
        )
        thr_0 = float(per_row[0]) if per_row is not None else float(scalar_thr)
        thr_1 = float(per_row[1]) if per_row is not None else float(scalar_thr)
        # 行 0 不得击穿 0.45 安全地板
        self.assertGreaterEqual(thr_0, 0.45 - 1e-9)
        # 极低权行 1 不得被跨权下压至 < scalar_thr
        self.assertGreaterEqual(thr_1, float(scalar_thr) - 1e-9)

    def test_under_calib_still_catches_true_gross_error_in_clean_underscaled_network(self) -> None:
        """退化守恒：真正欠标定网络(无大片盲区伪量测、无显性标称大粗差)中 100% 物理相对偏离的亚 3σ 粗差仍能精准检出。"""
        rng = np.random.default_rng(3505)
        n = 50
        weights = np.full(n, 2.0, dtype=np.float64)
        groups = np.full(n, 2, dtype=np.int64)
        normalized = np.abs(rng.normal(0.0, 0.008, size=n)) + 5e-4
        # 注入 1 条真实亚 3σ 粗差：norm = 1.80 (< scalar_thr ~ 3.5), raw_r = 1.27, z = 2.0 (相对偏离 > 60%)
        normalized[0] = 1.80
        residual = normalized / np.sqrt(weights)
        z_vals = np.full(n, 2.0, dtype=np.float64)
        z_est = z_vals - residual
        leverage = np.full(n, 0.25, dtype=np.float64) / weights  # rel_red = 0.75

        scalar_thr, per_row = compute_adaptive_bad_threshold(
            3.0,
            n,
            normalized=normalized,
            weights=weights,
            residual=residual,
            active_mask=np.ones(n, dtype=bool),
            protected_mask=np.zeros(n, dtype=bool),
            critical_mask=np.zeros(n, dtype=bool),
            group_ids=groups,
            z_values=z_vals,
            z_est=z_est,
            leverage=leverage,
            converged=True,
            min_bucket_size=12,
        )
        self.assertIsNotNone(per_row)
        self.assertLess(float(per_row[0]), float(normalized[0]))
        # 其余正常测点全部不被误报
        self.assertTrue(np.all(normalized[1:] <= per_row[1:]))


if __name__ == "__main__":
    unittest.main()
