#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 39 轮数学治本回归单元测试。

覆盖：
1. NielsenTrustRegionController 降阻尼后的正常步长放大不再触发半速自锁；
2. NielsenTrustRegionController 低阻尼温和有效下降回溯连续收紧、杜绝 1e-3 硬阶跃引发 30x 阻尼炸升极限环；
3. compute_adaptive_bad_threshold 亚 3σ 连续重尾剥洋葱防线（25% 崩溃点 Q75 判别：拦截连续健康重尾，完整放行 7.5% 真风暴）；
4. SEScaleProfile 大网 BDR 中间轮次迭代预算提升至 >= 22 防止高频假发散回滚；
5. 多能/流体终解重纳入与多能阻尼假收敛护栏源码契约自检。
"""

from __future__ import annotations

import math
import unittest

import numpy as np

from secore.se_math import (
    NielsenTrustRegionController,
    SEScaleProfile,
    compute_adaptive_bad_threshold,
    nielsen_lm_damping_update,
)


class TestRound39FpAndItersMathFixes(unittest.TestCase):
    """第 39 轮 FP 压降与单轮/累计迭代压缩数学不变量测试。"""

    def test_nielsen_tr_releases_damping_without_half_speed_self_lock(self) -> None:
        """上步刚缩减阻尼且本步满步二次拟合极佳时，正常步长增长不应冻结阻尼缩减。"""
        ctrl = NielsenTrustRegionController()
        n = 8
        rhs = np.ones(n, dtype=np.float64)
        diag = np.ones(n, dtype=np.float64)

        # 第 1 步：良态满步，阻尼应平滑缩减 1/3，并置 _was_reduced=True
        lam0 = 1.0e-2
        dx1 = rhs / (1.0 + lam0)
        pred1 = 0.5 * (float(np.dot(rhs, dx1)) + lam0 * float(np.dot(dx1 * dx1, diag)))
        lam1, rho1 = ctrl.update(
            lam0, rhs, dx1, pred1, 1.0,
            current_obj=100.0, half_obj=True, diag_reg=diag, dx_growing=False,
        )
        self.assertAlmostEqual(rho1, 1.0, places=6)
        self.assertLess(lam1, lam0 * 0.5)
        self.assertTrue(ctrl._was_reduced)

        # 第 2 步：因阻尼缩小导致 dx 正常变大（dx_growing=True），但本步满步且 rho=1.0 完美匹配二次模型
        dx2 = rhs / (1.0 + lam1)
        pred2 = 0.5 * (float(np.dot(rhs, dx2)) + lam1 * float(np.dot(dx2 * dx2, diag)))
        lam2, rho2 = ctrl.update(
            lam1, rhs, dx2, pred2, 1.0,
            current_obj=90.0, half_obj=True, diag_reg=diag, dx_growing=True,
        )
        self.assertAlmostEqual(rho2, 1.0, places=6)
        self.assertLess(lam2, lam1 * 0.5, "降阻尼引发的良态正常步长增长不应被 dx_growing 冻结阻尼释放")

    def test_nielsen_tr_mild_descent_backtrack_avoids_hard_floor_jump(self) -> None:
        """低阻尼遇到温和有效下降回溯（alpha=0.35, rho=0.6）时应连续倍增而非硬跳 1e-3。"""
        ctrl = NielsenTrustRegionController()
        n = 6
        rhs = np.ones(n, dtype=np.float64)
        diag = np.ones(n, dtype=np.float64)
        lam_low = 3.0e-5
        dx = rhs / (1.0 + lam_low)
        alpha = 0.35
        pred = 0.5 * (alpha * (2.0 - alpha) * float(np.dot(rhs, dx)) + (alpha ** 2) * lam_low * float(np.dot(dx * dx, diag)))

        # 温和下降回溯：连续收缩至 ~6e-5，严禁炸飞 33 倍到 1e-3
        lam_next, rho = ctrl.update(
            lam_low, rhs, dx, 0.65 * pred, alpha,
            current_obj=50.0, half_obj=True, diag_reg=diag,
        )
        self.assertGreater(rho, 0.5)
        self.assertGreater(lam_next, lam_low)
        self.assertLess(lam_next, 2.0e-4, f"温和下降回溯不应硬跳 1e-3 地板，实得 {lam_next}")

        # 对照：严重悬崖回溯（alpha=0.02）仍应果断抬升至安全地板 >= 1e-3
        ctrl2 = NielsenTrustRegionController()
        lam_cliff, _ = ctrl2.update(
            lam_low, rhs, dx, 1.0e-6, 0.02,
            current_obj=50.0, half_obj=True, diag_reg=diag, cliff_step=1e-2, cliff_bump=10.0,
        )
        self.assertGreaterEqual(lam_cliff, 1.0e-3)

        # 独立函数 nielsen_lm_damping_update 同步保持温和回溯连续性
        lam_fn, _ = nielsen_lm_damping_update(
            lam_low, rhs, dx, 0.65 * pred, alpha, half_obj=True, diag_reg=diag,
        )
        self.assertLess(lam_fn, 2.0e-4)

    def test_underscaled_rate_bucket_blocks_sub_3sigma_continuous_tail_but_keeps_storm(self) -> None:
        """亚 3σ 连续健康重尾应被 Q75 防线拦截，而真实 7.5% 欠标定孤峰风暴仍应检出。"""
        rng = np.random.default_rng(20260412)
        n = 120
        weights = np.full(n, 2.0, dtype=np.float64)
        group_ids = np.full(n, 2, dtype=np.int64)  # 率通道
        leverage = np.full(n, 0.15, dtype=np.float64)

        # 场景 A：亚 3σ 连续重尾（无标称 >=3.0 粗差，整体呈平滑重尾 max <= 2.5*Q80 且 max <= 3.0*Q75）
        # 主体呈连续重尾（~0.08~0.60），尾部平滑拖至 1.15（超过 0.45 标称地板但无断层）
        tail_vals = np.linspace(0.03, 0.55, 96)
        tail_hi = np.linspace(0.56, 1.12, 24)
        norm_cont = np.concatenate([tail_vals, tail_hi])
        # 确认 sig_u 落入欠标定区间 [1e-4, 0.30]
        _, row_thr_cont = compute_adaptive_bad_threshold(
            3.0,
            n,
            normalized=norm_cont,
            weights=weights,
            residual=norm_cont / np.sqrt(weights),
            group_ids=group_ids,
            leverage=leverage,
            converged=True,
        )
        # 连续亚 3σ 无断层重尾不得被压低到 0.45 引发成片误删
        if row_thr_cont is not None:
            self.assertGreaterEqual(float(np.min(row_thr_cont)), 2.99)

        # 场景 B：7.5%（9 条）真实欠标定风暴孤峰（背景 ~0.04，9 条孤峰达 2.2 >> 3*Q75）
        norm_storm = np.abs(rng.normal(0.0, 0.04, size=n))
        norm_storm[:9] = 2.2
        z_est = np.full(n, 1.0, dtype=np.float64)
        z_val = z_est + norm_storm / np.sqrt(weights)
        _, row_thr_storm = compute_adaptive_bad_threshold(
            3.0,
            n,
            normalized=norm_storm,
            weights=weights,
            residual=z_val - z_est,
            z_values=z_val,
            z_est=z_est,
            group_ids=group_ids,
            leverage=leverage,
            converged=True,
        )
        self.assertIsNotNone(row_thr_storm, "真实 7.5% 欠标定孤峰风暴应激活欠标定校准")
        detected = int(np.count_nonzero(norm_storm[:9] > row_thr_storm[:9]))
        self.assertEqual(detected, 9, f"应完整检出 9 条欠标定风暴孤峰，实得 {detected}")

    def test_scale_profile_large_grid_bdr_mid_caps(self) -> None:
        """大网（n_state >= 5000）BDR 中间步数上限应 >= 22，防止热启高频假发散回滚。"""
        prof = SEScaleProfile.for_problem(n_state=13030, n_meas=30000, nnz_h=160000, multi_solve=True)
        self.assertGreaterEqual(int(prof.bdr_mid_batch_iter_cap or 0), 22)
        self.assertGreaterEqual(int(prof.bdr_mid_burst_iter_cap or 0), 20)
        self.assertGreaterEqual(int(prof.bdr_mid_single_iter_cap or 0), 22)

    def test_terminal_reinclusion_and_basin_guard_present(self) -> None:
        """核验多能电侧解耦热启恢复与 60 步重纳入上限已正确接入。"""
        from pathlib import Path

        me_src = Path(__file__).resolve().parents[1] / "secore" / "multi_energy_se.py"
        fl_src = Path(__file__).resolve().parents[1] / "secore" / "fluid_se.py"
        me_text = me_src.read_text(encoding="utf-8")
        fl_text = fl_src.read_text(encoding="utf-8")
        self.assertIn("Electric Block-Coordinate Basin Guard", me_text)
        self.assertIn("for _ra_pass_me in range(2):", me_text)
        self.assertIn("for _ra_pass_fl in range(2):", fl_text)
        self.assertIn("tr_ctrl.bounce_floor > 0.0 and step_damping <= 100.0", fl_text)


if __name__ == "__main__":
    unittest.main()
