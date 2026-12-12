# -*- coding: utf-8 -*-
"""第 44 轮深水静态审计与第 45 轮外部 v15 异常样本数学根治专项回归测试。"""
from __future__ import annotations

import math
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csc_matrix, csr_matrix

from algorithm_parameters import StateEstimationParameters
from model.array_common import EFileTableRows, _is_missing_cell_token
from model.meas_array_model import MeasurementTable, MEAS_STATUS_PSEUDO
from model.meas_model import TableBackedMeasurementList
from secore.hybrid_se import HybridStateEstimator
from secore.se_bdr_engine import (
    _build_group_equalized_weights,
    detect_hetero_weight_dominance_anomaly,
)
from secore.se_math import (
    apply_falsifiable_scale_memory,
    compute_adaptive_bad_threshold,
)


class TestRound44And45DeepAuditFixes(unittest.TestCase):
    """覆盖第 44 轮 P0/P1 核心修复与第 45 轮数学根治的回归单元测试。"""

    def test_table_backed_measurement_list_sync_preserves_underlying_table(self) -> None:
        """回归测试：TableBackedMeasurementList._sync_incorporated_tail_for 必须只清理前缀缓存而不清空底层表。"""
        tbl = SimpleNamespace(
            idx=np.array([1, 2, 3], dtype=np.int64),
            value=np.array([1.0, 2.0, 3.0], dtype=np.float64),
            weight=np.array([10.0, 10.0, 10.0], dtype=np.float64),
            valid=np.array([1, 1, 1], dtype=np.int8),
        )
        lst = TableBackedMeasurementList(tbl, normalized=False)
        lst._table_prefix_size = 2
        tail_item = SimpleNamespace(idx=3, value=3.0, weight=10.0)
        list.append(lst, tail_item)
        lst._sync_incorporated_tail_for([SimpleNamespace(idx=4, value=4.0, weight=10.0)])
        self.assertIs(lst.table, tbl)
        self.assertEqual(int(lst.table.idx.size), 3)
        self.assertEqual(lst._table_prefix_size, 3)
        self.assertEqual(list.__len__(lst), 0)

    def test_array_common_missing_token_and_table_rows(self) -> None:
        """回归测试：缺失值占位符识别与空表行切片保持安全一致。"""
        self.assertTrue(_is_missing_cell_token("--"))
        self.assertTrue(_is_missing_cell_token("N/A"))
        self.assertFalse(_is_missing_cell_token("0.0"))
        rows = EFileTableRows([], ["a", "b"])
        self.assertEqual(len(rows), 0)
        self.assertFalse(bool(rows))

    def test_apply_falsifiable_scale_memory_rejects_non_finite_values(self) -> None:
        """回归测试：NaN/Inf 不得污染尺度记忆，且在已有记忆时应回退至衰减保护值。"""
        mem = {"k": 2.0, ("__n__", "k"): 100}
        val_nan = apply_falsifiable_scale_memory(mem, "k", float("nan"), 100, update_scale_memory=True)
        self.assertTrue(math.isfinite(val_nan))
        self.assertAlmostEqual(val_nan, 0.92 * 2.0, places=6)
        self.assertEqual(mem["k"], 2.0)

        mem_empty = {}
        val_inf = apply_falsifiable_scale_memory(mem_empty, "k2", float("inf"), 50, update_scale_memory=True)
        self.assertEqual(val_inf, 0.0)
        self.assertNotIn("k2", mem_empty)

    def test_detect_hetero_weight_dominance_and_group_equalization(self) -> None:
        """回归测试：同构权重零触发；异构 100x 权重+多点冲突精准触发且仅封顶非保护高权实测。"""
        n = 60
        gids = np.full(n, 12, dtype=np.int64)
        prot = np.zeros(n, dtype=bool)
        prot[-2:] = True  # 最后 2 条为受保护零注入等式

        # 1) 同构权重：即使存在多点冲突也不得触发异构霸权检测
        w_homo = np.full(n, 2.0, dtype=np.float64)
        w_homo[-2:] = 1.0e6
        r_big = np.full(n, 0.05, dtype=np.float64)
        r_big[:10] = 10.0
        self.assertFalse(detect_hetero_weight_dominance_anomaly(r_big, w_homo, prot, gids, 4.0))

        # 2) 异构 100x 权重（w=200 vs med=2）+ 多点强冲突：必须精准触发
        w_het = w_homo.copy()
        w_het[:8] = 200.0
        self.assertTrue(detect_hetero_weight_dominance_anomaly(r_big, w_het, prot, gids, 4.0))

        # 3) 低冲突异构权重 / 低冲突密度大网：不得误触发
        r_quiet = np.full(n, 0.05, dtype=np.float64)
        self.assertFalse(detect_hetero_weight_dominance_anomaly(r_quiet, w_het, prot, gids, 4.0))
        n_big = 20000
        g_big = np.full(n_big, 12, dtype=np.int64)
        p_big = np.zeros(n_big, dtype=bool)
        w_big = np.full(n_big, 2.0, dtype=np.float64)
        w_big[:1000] = 200.0
        r_big_clean = np.full(n_big, 0.01, dtype=np.float64)
        r_big_clean[1000:1008] = 6.0  # 仅 8/20000 条孤立残差，全组 mean(u^2) ~ 0.029 < 0.05，严禁误判霸权拉偏
        self.assertFalse(detect_hetero_weight_dominance_anomaly(r_big_clean, w_big, p_big, g_big, 4.0))

        # 4) 分组等权化：仅封顶非保护高权至 4*med=8.0，受保护等式 1e6 原样保留
        w_eq = _build_group_equalized_weights(w_het, prot, gids, cap_mult=4.0)
        self.assertTrue(np.allclose(w_eq[:8], 8.0))
        self.assertTrue(np.allclose(w_eq[8:-2], 2.0))
        self.assertTrue(np.allclose(w_eq[-2:], 1.0e6))

    def test_underscaled_rate_channel_quiet_relative_error_floor_preserves_tau_scale(self) -> None:
        """回归测试：欠标定率通道内物理相对偏差 < 8% 的正常测点门限不得下穿 tau_scale。"""
        rng = np.random.default_rng(42)
        n = 80
        w = np.full(n, 2.0, dtype=np.float64)
        gids = np.full(n, 12, dtype=np.int64)
        z_est = np.full(n, 50.0, dtype=np.float64)
        # 整体欠标定高斯底噪（sigma ~ 0.05），注入 1 条 50% 物理大粗差 + 1 条 2% 相对误差的正常波动（u=1.41）
        res = rng.normal(0.0, 0.03, size=n)
        res[0] = 25.0   # 50% 相对误差真粗差
        res[1] = 1.0    # 仅 2% 相对误差（w=2 -> norm=1.414 < 4.0），严禁被欠标定压缩误杀
        z_val = z_est + res
        norm = np.sqrt(w) * np.abs(res)
        tau_s, per_row = compute_adaptive_bad_threshold(
            4.0,
            n,
            normalized=norm,
            weights=w,
            residual=res,
            active_mask=np.ones(n, dtype=bool),
            protected_mask=np.zeros(n, dtype=bool),
            group_ids=gids,
            z_values=z_val,
            z_est=z_est,
            converged=True,
            min_bucket_size=16,
        )
        if per_row is not None:
            # 2% 相对误差正常测点门限必须守住 tau_scale（不得跌穿 4.0 误杀）
            self.assertGreaterEqual(float(per_row[1]), float(tau_s) - 1.0e-9)
            # 50% 相对误差真粗差仍被检出
            self.assertGreater(float(norm[0]), float(per_row[0]))

    def test_v15_benchmark_regression_heat_steam_and_ac_dominance(self) -> None:
        """集成回归测试：校验 dhn_3g_rs_22、steam_real61_nhs64 与 csee_ras_tas 三类核心缺陷彻底治愈。"""
        bench = Path(r"D:\codex\se_benchmarks")
        if not bench.exists():
            self.skipTest("D:\\codex\\se_benchmarks 不存在，跳过基准集成回归测试")

        params = StateEstimationParameters(
            tol=1e-8,
            max_iter=200,
            diff_step=1e-6,
            flat_start=True,
            bad_threshold=4.0,
            max_remove=100,
            max_remove_per_round=10,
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

        # 1) 热网 IRLS 显影不再被自适应门限自我掩蔽：dhn_3g_rs_22 [base/meas_6]
        sd_h = bench / "heat_net" / "dhn_3g_rs_22"
        est_h = HybridStateEstimator(e_file=str(sd_h / "model.e"), meas_file=str(sd_h / "model.meas_6"), parameters=params)
        est_h.run(remove_bad_data=True)
        res_h = est_h.multi_energy_estimate_result
        self.assertTrue(res_h.converged)
        self.assertLess(float(res_h.objective), 30.0)
        self.assertGreaterEqual(len(est_h.removed_bad_data), 2)

        # 2) 蒸汽网终端投影后热力守恒残余粗差闭环：steam_real61_nhs64 [sc2/meas_4]
        sd_s = bench / "steam_net" / "steam_real61_nhs64" / "scenarios" / "sc2_light_reverse"
        est_s = HybridStateEstimator(e_file=str(sd_s / "model.e"), meas_file=str(sd_s / "model.meas_4"), parameters=params)
        est_s.run(remove_bad_data=True)
        res_s = est_s.multi_energy_estimate_result
        self.assertTrue(res_s.converged)
        self.assertLess(float(res_s.objective), 30.0)
        rm_names_s = {(it.measurement.device_name, it.measurement.meas_type) for it in est_s.removed_bad_data}
        self.assertIn(("steam_n4", "ENTHALPY"), rm_names_s)

        # 3) 交流异构高权霸权 GNC Cauchy-IRLS 显影：csee_ras_tas [sc1/meas_4]
        sd_a = bench / "ac_grid" / "csee_ras_tas" / "scenarios" / "sc1_heavy_load"
        est_a = HybridStateEstimator(e_file=str(sd_a / "model.e"), meas_file=str(sd_a / "model.meas_4"), parameters=params)
        est_a.run(remove_bad_data=True)
        res_a = est_a.estimate_result
        self.assertTrue(res_a.converged)
        dof_a = max(1, int(res_a.residual.size) - int(res_a.x.size))
        self.assertLess(2.0 * float(res_a.objective) / dof_a, 1.0)
        rm_names_a = {(it.measurement.device_name, it.measurement.meas_type) for it in est_a.removed_bad_data}
        # 两个曾逍遥法外的 w=200 反号/归零霸主必须被精准捕获
        self.assertIn(("line_135_96_5", "P_TO"), rm_names_a)
        self.assertIn(("line_158_118_5", "P_FROM"), rm_names_a)


if __name__ == "__main__":
    unittest.main()
