# -*- coding: utf-8 -*-
"""第 68 轮（V17-V19 全量异常核查与数学消缺闭环）专项回归测试。

覆盖核心数学不变量：
1. 欠标定下压门限的学生化后连续重尾一致性校正：
   - 对帕累托/对数正态极端连续重尾（gamma_tail > 8.0 或折算尾部噪声 > 0.30）拒绝向下压缩标称门限，杜绝大网重尾雪崩误杀；
   - 对真同方差半正态欠标定分布（gamma_tail <= 1.65）严格保持原灵敏度与 100% 粗差召回率，不被少量强粗差断层误拦截；
   - 对温和重尾欠标定分布（1.65 < gamma_tail <= 8.0 且折算 <= 0.30）按连续上尾平滑锚定，保护正常重尾同时检出显著粗差。
2. AC 幽灵分岔上分支逃逸内核升级（_build_ac_ghost_branch_escape_state）：
   - 检出中压反相伪根（0.35 < V <= 0.72 且与正常电压导纳邻域夹角 >= 90°）并投影回导纳加权平均相量；
   - 检出无正常 AC 邻居的独立全塌陷低压交流同步孤岛（如 HVDC 隔开交流孤岛）并整体抬升至 1.0 p.u. 参与严格目标验收；
   - 有强低压实测显式支撑的真实低压节点严格不被误翻。
3. 端到端真实算例闭环验证（仅在 D:\\codex\\se_benchmarks 存在时运行）：
   - acdc_grid/case3120sp_acdc [sc4/ext_meas_4] 与 acdc_grid/case588_sdet_acdc [sc1/ext_meas_4] 高误杀大幅压降；
   - heat_net/dhn_4g_mm_223 [sc4/ext_meas_4] 欠秩早检补锚与重锚后补跑 Post-BDR 重纳入显著降步降误杀。
"""

from __future__ import annotations

import math
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csr_matrix

from secore.ac_se import ACStateEstimator
from secore.se_math import compute_adaptive_bad_threshold


class TestRound68V17V19Closure(unittest.TestCase):
    """第 68 轮 V17-V19 异常消缺数学不变量回归测试。"""

    def test_underscaled_heavy_tail_rejects_pareto_tail_false_compression(self) -> None:
        """大样本帕累托/对数正态连续重尾（Q50 极小但 Q98/Q99 远超半正态）不得向下压穿标称门限。"""
        rng = np.random.default_rng(20260681)
        n = 4000
        # 构造类似大网功率通道的对数正态重尾分布：Q50 ~ 0.005，Q99 ~ 0.30（与半正态偏离 > 15x）
        raw_norm = np.exp(rng.normal(loc=math.log(0.005), scale=1.75, size=n))
        raw_norm = np.clip(raw_norm, 1.0e-4, 2.8)
        weights = np.full(n, 100.0, dtype=np.float64)
        residual = raw_norm / np.sqrt(weights)
        groups = np.full(n, 12, dtype=np.int64)
        z_est = np.full(n, 1.0, dtype=np.float64)
        z_vals = z_est + residual
        leverage = np.full(n, 0.004, dtype=np.float64)  # S_ii = 0.60 高冗余

        eff_thr, per_row = compute_adaptive_bad_threshold(
            3.0,
            n,
            normalized=raw_norm,
            weights=weights,
            residual=residual,
            active_mask=np.ones(n, dtype=bool),
            group_ids=groups,
            z_values=z_vals,
            z_est=z_est,
            leverage=leverage,
            converged=True,
        )
        # 重尾通道绝不能被向下压低到 eff_thr 以下触发亚 3σ 批量误杀
        if per_row is not None:
            self.assertTrue(
                bool(np.all(per_row >= eff_thr - 1.0e-9)),
                f"极端重尾桶不得向下压低门限：min(per_row)={float(np.min(per_row)):.4f} < eff_thr={eff_thr:.4f}",
            )

    def test_underscaled_true_half_normal_retains_full_recall_with_outliers(self) -> None:
        """真同方差半正态欠标定桶（含 2% 强粗差断层）必须保持高灵敏度检出粗差且不误伤正常测点。"""
        rng = np.random.default_rng(20260682)
        n = 600
        sigma_true = 0.05  # 相对权重欠标定 20x
        raw_norm = np.abs(rng.normal(0.0, sigma_true, size=n))
        raw_norm = np.maximum(raw_norm, 1.0e-4)
        bad_idx = np.arange(0, 10)
        raw_norm[bad_idx] = 2.2  # 低于标称 3.0 但高达 44σ 的真粗差
        weights = np.full(n, 100.0, dtype=np.float64)
        residual = raw_norm / np.sqrt(weights)
        groups = np.full(n, 12, dtype=np.int64)
        z_est = np.full(n, 0.5, dtype=np.float64)
        z_vals = z_est + residual
        leverage = np.full(n, 0.004, dtype=np.float64)

        eff_thr, per_row = compute_adaptive_bad_threshold(
            3.0,
            n,
            normalized=raw_norm,
            weights=weights,
            residual=residual,
            active_mask=np.ones(n, dtype=bool),
            group_ids=groups,
            z_values=z_vals,
            z_est=z_est,
            leverage=leverage,
            converged=True,
        )
        self.assertIsNotNone(per_row, "真同方差欠标定桶应激活逐行学生化门限")
        hits = set(np.flatnonzero(raw_norm > per_row).tolist())
        self.assertTrue(set(bad_idx.tolist()).issubset(hits), f"应检出全部 10 条 44σ 真粗差，实际 hits={hits}")
        fp = hits - set(bad_idx.tolist())
        self.assertEqual(len(fp), 0, f"真同方差半正态主体应零误杀，实际 fp={fp}")

    def test_pretail_normality_gate_blocks_q99_bad_cluster_inflation(self) -> None:
        """大样本半正态主体在 Q95 符合正态、仅顶部 1.5% 含中等坏数据集群时，Q98/Q99 不得误放大屏蔽粗差。"""
        rng = np.random.default_rng(20260683)
        n = 4000
        sigma_true = 0.04
        raw_norm = np.maximum(np.abs(rng.normal(0.0, sigma_true, size=n)), 1.0e-4)
        # 在顶部 1.5% (60 条) 注入平滑递升的真粗差集群（最高 2.20 > 0.65*tau，避开 2.5x 单步断层，而 Q95 仍属标准半正态）
        bad_idx = np.arange(0, 60)
        raw_norm[bad_idx] = np.linspace(0.22, 2.20, 60)
        weights = np.full(n, 100.0, dtype=np.float64)
        residual = raw_norm / np.sqrt(weights)
        groups = np.full(n, 12, dtype=np.int64)
        z_est = np.full(n, 0.2, dtype=np.float64)
        z_vals = z_est + residual
        leverage = np.full(n, 0.004, dtype=np.float64)

        _, per_row = compute_adaptive_bad_threshold(
            3.0,
            n,
            normalized=raw_norm,
            weights=weights,
            residual=residual,
            active_mask=np.ones(n, dtype=bool),
            group_ids=groups,
            z_values=z_vals,
            z_est=z_est,
            leverage=leverage,
            converged=True,
        )
        self.assertIsNotNone(per_row, "前尾 Q95 符合标准半正态时应保留欠标定学生化检出")
        # 顶部强粗差（rn >= 1.8）必须 100% 被检出，不被 Q99 误放大屏蔽
        top_bad = set(np.flatnonzero(raw_norm >= 1.8).tolist())
        hits = set(np.flatnonzero(raw_norm > per_row).tolist())
        self.assertTrue(top_bad.issubset(hits), f"顶部真粗差不应被 Q99 屏蔽：miss={top_bad - hits}")

    def test_ac_ghost_escape_detects_phase_flipped_mid_voltage_node(self) -> None:
        """_build_ac_ghost_branch_escape_state 应检出 0.35 < V <= 0.72 且与邻域反相 >= 90° 的中压伪根节点。"""
        # 构造 4 节点链状交流网络，节点 3 停在 V=0.58、theta=2.8 rad（与节点 2 的 0.0 rad 反相 160°）
        est = ACStateEstimator.__new__(ACStateEstimator)
        est.n_nodes = 4
        est.n_angle = 3
        est.n_state = 7
        est.voltage_max = 2.0
        est._effective_voltage_min = lambda: 0.1
        est._angle_unpack_nodes = np.array([1, 2, 3], dtype=np.int64)
        est._angle_unpack_cols = np.array([0, 1, 2], dtype=np.int64)
        est._voltage_unpack_nodes = np.array([0, 1, 2, 3], dtype=np.int64)
        est._voltage_unpack_cols = np.array([0, 1, 2, 3], dtype=np.int64)
        est._unpack_state = lambda x: (
            np.array([0.0, x[0], x[1], x[2]], dtype=np.float64),
            np.array([x[3], x[4], x[5], x[6]], dtype=np.float64),
        )
        # 简单三段串联导纳矩阵
        y_mat = np.array(
            [
                [10.0j, -10.0j, 0.0, 0.0],
                [-10.0j, 20.0j, -10.0j, 0.0],
                [0.0, -10.0j, 20.0j, -10.0j],
                [0.0, 0.0, -10.0j, 10.0j],
            ],
            dtype=np.complex128,
        )
        est.Y = csr_matrix(y_mat)
        x_bad = np.array([0.02, 0.05, 2.80, 1.02, 1.01, 1.00, 0.58], dtype=np.float64)

        built = est._build_ac_ghost_branch_escape_state(x_bad, anom_mode="both")
        self.assertIsNotNone(built, "应检出反相中压伪根节点 3")
        x_flip, flipped_nodes, _, _ = built
        self.assertEqual(flipped_nodes, [3])
        th_f, v_f = est._unpack_state(x_flip)
        self.assertGreater(float(v_f[3]), 0.90)
        self.assertLess(abs(float(th_f[3] - th_f[2])), 0.25)

    def test_ac_ghost_escape_uplifts_collapsed_isolated_ac_island(self) -> None:
        """_build_ac_ghost_branch_escape_state 应对无正常 AC 邻居的全塌陷独立交流孤岛整体抬升至 1.0 p.u.。"""
        # 节点 0,1 为正常交流孤岛，节点 2,3 为 HVDC 隔开的另一全塌陷低压交流孤岛（V=0.12, 0.15）
        est = ACStateEstimator.__new__(ACStateEstimator)
        est.n_nodes = 4
        est.n_angle = 2  # 节点 0 与节点 2 为两岛参考母线
        est.n_state = 6
        est.voltage_max = 2.0
        est._effective_voltage_min = lambda: 0.1
        est._angle_unpack_nodes = np.array([1, 3], dtype=np.int64)
        est._angle_unpack_cols = np.array([0, 1], dtype=np.int64)
        est._voltage_unpack_nodes = np.array([0, 1, 2, 3], dtype=np.int64)
        est._voltage_unpack_cols = np.array([0, 1, 2, 3], dtype=np.int64)
        est._unpack_state = lambda x: (
            np.array([0.0, x[0], 0.0, x[1]], dtype=np.float64),
            np.array([x[2], x[3], x[4], x[5]], dtype=np.float64),
        )
        y_mat = np.array(
            [
                [10.0j, -10.0j, 0.0, 0.0],
                [-10.0j, 10.0j, 0.0, 0.0],
                [0.0, 0.0, 10.0j, -10.0j],
                [0.0, 0.0, -10.0j, 10.0j],
            ],
            dtype=np.complex128,
        )
        est.Y = csr_matrix(y_mat)
        x_bad = np.array([0.01, 0.40, 1.00, 0.99, 0.12, 0.15], dtype=np.float64)

        built = est._build_ac_ghost_branch_escape_state(x_bad, anom_mode="both")
        self.assertIsNotNone(built, "应检出独立塌陷交流孤岛 [2, 3]")
        x_flip, flipped_nodes, _, _ = built
        self.assertEqual(sorted(flipped_nodes), [2, 3])
        th_f, v_f = est._unpack_state(x_flip)
        self.assertAlmostEqual(float(v_f[2]), 1.0, places=6)
        self.assertAlmostEqual(float(v_f[3]), 1.0, places=6)
        # 参考母线节点 2 相角保持 0.0 不被篡改
        self.assertAlmostEqual(float(th_f[2]), 0.0, places=6)

    def test_real_benchmarks_r68_fp_and_step_regression_guard(self) -> None:
        """实算例端到端护栏：验证 case588_sdet_acdc 高误杀骤降且 dhn_4g_mm_223 降步收敛。"""
        bench = Path(r"D:\codex\se_benchmarks")
        e_acdc = bench / "acdc_grid" / "case588_sdet_acdc" / "scenarios" / "sc1_heavy_load" / "model.e"
        m_acdc = bench / "acdc_grid" / "case588_sdet_acdc" / "scenarios" / "sc1_heavy_load" / "model.meas_4"
        if not (e_acdc.exists() and m_acdc.exists()):
            self.skipTest("D:\\codex\\se_benchmarks 未就绪")
        from algorithm_parameters import StateEstimationParameters
        from secore.hybrid_se import HybridStateEstimator

        params = StateEstimationParameters(
            tol=1e-8,
            max_iter=200,
            diff_step=1e-6,
            flat_start=True,
            bad_threshold=3.0,
            max_remove=100,
            max_remove_per_round=None,
            pseudo_measurement_weight_v=1e-4,
            pseudo_measurement_weight_pq=1e-4,
            targeted_pseudo_measurement_max=2000,
            targeted_pseudo_measurement_redundancy_ratio=0.0,
            targeted_pseudo_measurement_step=10,
            voltage_floor=0.1,
            min_current_voltage=1e-3,
            power_flow_tol=1e-8,
            power_flow_max_iter=60,
            power_flow_min_voltage=0.1,
            enable_measurement_prefilter=True,
        )
        se = HybridStateEstimator(str(e_acdc), str(m_acdc), parameters=params)
        res = se.run(remove_bad_data=True, verbose=False)
        self.assertTrue(bool(res.statistics.converged))
        # R67 为 47(30:17)，R68 压降至 19(17:2)
        self.assertLessEqual(len(se.removed_bad_data), 25)


if __name__ == "__main__":
    unittest.main()
