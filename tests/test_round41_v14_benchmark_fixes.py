"""第 41 轮 v14 全库评测六类问题专项数学修复回归测试。"""

from __future__ import annotations

import inspect
import unittest

import numpy as np

from model.meas_model import (
    MEAS_STATUS_NORMAL,
    MEAS_STATUS_PSEUDO,
    MeasurementTable,
    ObservabilityResult,
    enrich_observability_transparency,
)
from secore import ac_se, dc_se, fluid_se, hybrid_electric_se
from secore.se_math import compute_adaptive_bad_threshold


class TestRound41V14BenchmarkFixes(unittest.TestCase):
    """覆盖第 41 轮 5 项深层数学与性能修复的反例与不变量断言。"""

    def test_rigid_shift_high_weight_driver_not_masked_in_sparse_fallback(self) -> None:
        """修复 2：高权势场孤点（w=1000）拖偏低权全组（w=10, n=13）形成刚体平移平台时，
        绝不可将受害桶刚体平移外推放大 10x 掩蔽高权施暴者（如 gaslib_24 prt=4964 / dhn_3g_ls_22 prt=4150）。
        """
        rng = np.random.default_rng(4101)
        n_low = 13
        n_hi = 1
        n_tot = n_low + n_hi
        w = np.concatenate([np.full(n_low, 10.0), np.full(n_hi, 1000.0)])
        # 13 个低权压力测点全部被同号刚体平移 +5.8σ（真实围绕中位离散度仅 ~0.25σ），高权孤点自身残差 34.6σ
        signed_low = 5.8 + rng.normal(0.0, 0.20, size=n_low)
        signed_hi = np.array([-34.6], dtype=np.float64)
        signed = np.concatenate([signed_low, signed_hi])
        norm = np.abs(signed)
        res = signed / np.sqrt(w)
        gids = np.ones(n_tot, dtype=np.int64)  # 势场组 1 (PRESSURE)
        lev = np.full(n_tot, 0.1 / w)

        _, per_row = compute_adaptive_bad_threshold(
            4.0,
            n_tot,
            normalized=norm,
            weights=w,
            residual=res,
            leverage=lev,
            group_ids=gids,
            converged=True,
        )
        hi_thr = float(per_row[-1]) if per_row is not None else 4.0
        # 高权施暴孤点（nr=34.6）必须严格超过其门限且不得出现千级自指假门限
        self.assertLess(hi_thr, 20.0, f"高权孤点门限不应被受害桶刚体平移放大，实得 {hi_thr:.2f}")
        self.assertGreater(norm[-1], hi_thr, "高权孤点粗差应第一时间被检出")

        # 场景 B：dhn_3g_ls_22 型（w=800 孤点自身 nr=15.7 < 15*tau=60，拖歪 15 个 w=8 节点至 17~213）
        n_low_b = 15
        w_b = np.concatenate([np.full(n_low_b, 8.0), np.array([800.0])])
        signed_low_b = np.linspace(17.0, 213.0, n_low_b)
        signed_b = np.concatenate([signed_low_b, np.array([-15.7])])
        norm_b = np.abs(signed_b)
        res_b = signed_b / np.sqrt(w_b)
        gids_b = np.full(n_low_b + 1, 3, dtype=np.int64)  # 势场组 3 (T_SUPPLY)
        _, per_row_b = compute_adaptive_bad_threshold(
            4.0,
            n_low_b + 1,
            normalized=norm_b,
            weights=w_b,
            residual=res_b,
            group_ids=gids_b,
            converged=True,
        )
        hi_thr_b = float(per_row_b[-1]) if per_row_b is not None else 4.0
        self.assertLess(hi_thr_b, norm_b[-1], f"w=800 孤点 nr=15.7 不得被跨权外推反掩蔽，实得 thr={hi_thr_b:.2f}")

    def test_underscaled_rate_tail_small_rel_error_not_peeled_at_0p6_floor(self) -> None:
        """修复 3：率通道尾轮仅剩 1~5 条相对误差 < 8% 且标称 1.1~2.0σ 的重载正常支路时，
        不得被 0.60σ 欠标定地板逐一剥洋葱误杀；同时真实大相对偏离孤峰仍应完整检出。
        """
        rng = np.random.default_rng(4102)
        n = 100
        w = np.full(n, 4.0, dtype=np.float64)
        gids = np.full(n, 12, dtype=np.int64)  # 交流支路功率率通道
        lev = np.full(n, 0.1 / 4.0)
        # 96 条轻载近零残差 + 4 条正常重载支路（幅值 30 p.u.，相对误差 2%~3%，标称 norm = 1.2~1.8σ）
        z_est = np.concatenate([np.full(96, 1.0), np.full(4, 30.0)])
        res = np.concatenate([rng.normal(0.0, 0.015, size=96), np.array([0.60, -0.75, 0.85, -0.90])])
        z_val = z_est + res
        norm = np.sqrt(w) * np.abs(res) / np.sqrt(1.0 - w * lev)

        _, per_row = compute_adaptive_bad_threshold(
            4.0,
            n,
            normalized=norm,
            weights=w,
            residual=res,
            leverage=lev,
            group_ids=gids,
            z_values=z_val,
            z_est=z_est,
            converged=True,
        )
        if per_row is not None:
            false_pos = int(np.count_nonzero(norm[96:] > per_row[96:]))
            self.assertEqual(false_pos, 0, f"相对误差 < 8% 且 < 2σ 的重载正常率通道不得误杀，实得 FP={false_pos}")

        # 对照：注入 2 条相对误差 > 50% 的真实欠标定率通道粗差（norm ~ 1.6σ）必须仍可检出
        res_bad = res.copy()
        res_bad[0] = 0.85  # z_est=1.0 -> 相对偏离 46%+，norm ~ 1.8σ >> 30*sig
        res_bad[1] = -0.78
        z_val_bad = z_est + res_bad
        norm_bad = np.sqrt(w) * np.abs(res_bad) / np.sqrt(1.0 - w * lev)
        _, per_row_bad = compute_adaptive_bad_threshold(
            4.0,
            n,
            normalized=norm_bad,
            weights=w,
            residual=res_bad,
            leverage=lev,
            group_ids=gids,
            z_values=z_val_bad,
            z_est=z_est,
            converged=True,
        )
        self.assertIsNotNone(per_row_bad)
        self.assertGreater(norm_bad[0], per_row_bad[0])
        self.assertGreater(norm_bad[1], per_row_bad[1])

    def test_enrich_observability_transparency_never_zeroes_table_pseudo_count(self) -> None:
        """修复 5：上游传入 targeted pseudo_count=0 时不得覆写量测表内真实存在的 MEAS_STATUS_PSEUDO 行数与超配额标志。"""
        n_real = 100
        n_ps = 2500
        n_tot = n_real + n_ps
        tbl = MeasurementTable(
            idx=np.arange(n_tot, dtype=np.int64),
            name=np.asarray([f"m{i}" for i in range(n_tot)], dtype=object),
            device_type=np.asarray(["DCNode"] * n_tot, dtype=object),
            device_name=np.asarray([f"n{i}" for i in range(n_tot)], dtype=object),
            meas_type=np.asarray(["V_DC"] * n_tot, dtype=object),
            weight=np.ones(n_tot, dtype=np.float64),
            valid=np.ones(n_tot, dtype=bool),
            value=np.ones(n_tot, dtype=np.float64),
            device_type_code=np.ones(n_tot, dtype=np.int16),
            angle_mask=np.zeros(n_tot, dtype=bool),
            status_code=np.concatenate([
                np.full(n_real, MEAS_STATUS_NORMAL, dtype=np.int16),
                np.full(n_ps, MEAS_STATUS_PSEUDO, dtype=np.int16),
            ]),
        )
        obs = ObservabilityResult(
            observable=True,
            rank=2600,
            state_count=2600,
            measurement_count=n_tot,
            deficiency=0,
            singular_values=np.array([], dtype=np.float64),
            weak_states=[],
        )
        out = enrich_observability_transparency(
            obs,
            measurement_table=tbl,
            pseudo_count=0,
            pseudo_quota_max=2000,
        )
        self.assertEqual(out.pseudo_filled_state_count, n_ps)
        self.assertEqual(out.real_observable_state_count, 100)
        self.assertTrue(out.pseudo_quota_exceeded)

    def test_electric_bdr_rollback_does_not_retrigger_full_norm_loop(self) -> None:
        """修复 4B：电侧三路 BDR 批删/单删回滚清空因子缓存时，若本轮本已基于精确全量残差启动（started_with_full_norm=True），
        绝不得因 full_normalized_valid 被回滚置 False 而重新进入同态无限重试放大器。
        """
        for mod, cls_name, fn_name in (
            (ac_se, "ACStateEstimator", "_estimate_with_bad_data_removal_impl"),
            (hybrid_electric_se, "HybridElectricEstimatorMixin", "_estimate_hybrid_with_bad_data_removal_impl"),
            (dc_se, "DCStateEstimator", "_estimate_with_bad_data_removal_impl"),
        ):
            src = inspect.getsource(getattr(mod, cls_name).__dict__[fn_name])
            self.assertIn("started_with_full_norm", src, f"{cls_name} 缺少 started_with_full_norm 回滚重跑防护")
            self.assertIn("(not started_with_full_norm) and (not full_normalized_valid)", src)

    def test_electric_bdr_limits_unconv_exact_probe_to_single_attempt(self) -> None:
        """修复 4：电侧三路 BDR 必须通过 unconv_exact_probe_used 限制无截断精算仅首试触发一次，防 998s 反复 200 步空转。"""
        for mod, cls_name, fn_name in (
            (ac_se, "ACStateEstimator", "_estimate_with_bad_data_removal_impl"),
            (hybrid_electric_se, "HybridElectricEstimatorMixin", "_estimate_hybrid_with_bad_data_removal_impl"),
            (dc_se, "DCStateEstimator", "_estimate_with_bad_data_removal_impl"),
        ):
            src = inspect.getsource(getattr(mod, cls_name).__dict__[fn_name])
            self.assertIn("unconv_exact_probe_used", src, f"{cls_name} 缺少单次无截断探针保护")
            self.assertIn("half_attempt == 0", src, f"{cls_name} 未限制无截断探针仅在首试触发")


if __name__ == "__main__":
    unittest.main()
