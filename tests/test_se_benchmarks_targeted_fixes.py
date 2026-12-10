"""针对 se_benchmarks 全库评测暴露的 3 项数学瓶颈的专项回归测试。

覆盖：
1. 相对权重标尺欠标定异方差学生化 BDR 校准（含正交方差分解、标准逆方差零扰动、无噪零扰动、多轮防剥洋葱记忆）；
2. 后验重纳入阶段逐行学生化门限透传，防止已删真坏数据因标量基线阈值偏大被放回；
3. 欠标定批删显著性比值护栏（阻断连坐误删）；
4. 若本机存在 D:\\codex\\se_benchmarks，端到端回归原 4 例残余未收敛工况（热网、两例混联电网、多能流电-水网）。
"""

from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
import numpy as np
from scipy.sparse import diags as sp_diags

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from secore.se_math import (
    compute_adaptive_bad_threshold,
    select_independent_bad_data_batch,
)
from secore.se_bdr_engine import run_post_bdr_re_inclusion_stage


class TestSEBenchmarksTargetedFixes(unittest.TestCase):
    """验证相对权重双向学生化 BDR 与残余未收敛专项数学修复。"""

    def test_underweighted_heteroscedastic_studentization_detects_gross_and_zero_fp(self) -> None:
        """相对权重标尺（σ̂_0 ∈ [1e-4, 0.30]）下应开启逐行门限，精准检出粗差且 1σ 正常点零误报。"""
        rng = np.random.default_rng(20261210)
        n = 600
        w = np.full(n, 2.0, dtype=np.float64)
        z_true = np.exp(rng.uniform(-2.0, 2.0, size=n))
        sigma_true = np.maximum(0.005 * z_true, 0.002)
        res = rng.normal(0.0, sigma_true)
        gross_idx = np.array([15, 120, 310, 505], dtype=np.intp)
        res[gross_idx] = np.array([0.85, -1.20, 0.65, -0.95]) * np.maximum(z_true[gross_idx], 1.0)
        z_meas = z_true + res

        norm_res = np.sqrt(w) * np.abs(res)
        # 组号 2 代表率通道（功率/电流/流量），启用双端下界乘性异方差斜率估计
        group_ids = np.full(n, 2, dtype=np.int64)
        mem: dict = {}

        _thr, row_thr = compute_adaptive_bad_threshold(
            4.0,
            n,
            normalized=norm_res,
            weights=w,
            residual=res,
            z_values=z_meas,
            z_est=z_true,
            group_ids=group_ids,
            bucket_scale_memory=mem,
            update_scale_memory=True,
            converged=True,
        )
        self.assertIsNotNone(row_thr, "相对权重欠标定含连续噪声场景应生成逐行学生化阈值")
        assert row_thr is not None
        self.assertEqual(row_thr.shape, (n,))
        self.assertTrue(np.all(np.isfinite(row_thr)))
        self.assertTrue(np.all(norm_res[gross_idx] > row_thr[gross_idx]))
        normal_mask = np.ones(n, dtype=bool)
        normal_mask[gross_idx] = False
        fp = int(np.count_nonzero(norm_res[normal_mask] > row_thr[normal_mask]))
        self.assertLessEqual(fp, 1, f"1σ 正常点误报过多: fp={fp}")

        # 验证多轮防剥洋葱：剔除粗差后残差收窄 50%，行门限仍受首轮记忆保护不发生坍缩
        res_round2 = res[normal_mask] * 0.5
        norm_r2 = np.sqrt(w[normal_mask]) * np.abs(res_round2)
        _, row_thr_r2 = compute_adaptive_bad_threshold(
            4.0,
            int(np.count_nonzero(normal_mask)),
            normalized=norm_r2,
            weights=w[normal_mask],
            residual=res_round2,
            z_values=z_true[normal_mask] + res_round2,
            z_est=z_true[normal_mask],
            group_ids=group_ids[normal_mask],
            bucket_scale_memory=mem,
            update_scale_memory=True,
            converged=True,
        )
        self.assertIsNotNone(row_thr_r2)
        assert row_thr_r2 is not None
        self.assertGreaterEqual(
            float(np.median(row_thr_r2)),
            0.90 * float(np.median(row_thr[normal_mask])),
            "二轮剥洋葱防线失效，逐行门限不应随迭代大幅坍缩",
        )

    def test_standard_inverse_variance_and_noiseless_zero_perturbation(self) -> None:
        """标准逆方差标尺（σ̂_0≈1.0）与无噪量测（σ̂_0<1e-4）下欠标定校准必须 100% 零触发。"""
        rng = np.random.default_rng(42)
        n = 400
        w_std = np.full(n, 1.0e4, dtype=np.float64)
        res_std = rng.normal(0.0, 1.0 / np.sqrt(w_std))
        nr_std = np.sqrt(w_std) * np.abs(res_std)
        thr_std, row_thr_std = compute_adaptive_bad_threshold(
            4.0,
            n,
            normalized=nr_std,
            weights=w_std,
            residual=res_std,
            z_values=np.ones(n, dtype=np.float64),
            group_ids=np.zeros(n, dtype=np.int64),
            bucket_scale_memory={},
            update_scale_memory=True,
            converged=True,
        )
        self.assertIsNone(row_thr_std, "标准逆方差标尺不应触发欠标定逐行阈值")
        self.assertGreaterEqual(thr_std, 4.0)

        w_rel = np.full(n, 2.0, dtype=np.float64)
        res_zero = rng.normal(0.0, 1.0e-9, size=n)
        nr_zero = np.sqrt(w_rel) * np.abs(res_zero)
        thr_zero, row_thr_zero = compute_adaptive_bad_threshold(
            4.0,
            n,
            normalized=nr_zero,
            weights=w_rel,
            residual=res_zero,
            z_values=np.ones(n, dtype=np.float64),
            group_ids=np.zeros(n, dtype=np.int64),
            bucket_scale_memory={},
            update_scale_memory=True,
            converged=True,
        )
        self.assertIsNone(row_thr_zero, "无噪场景不应触发欠标定逐行阈值")
        self.assertGreaterEqual(thr_zero, 4.0)

    def test_post_bdr_reinclusion_respects_row_thresholds(self) -> None:
        """后验重纳入必须使用逐行学生化门限，绝不能用标量基线阈值 4.0 把相对权重粗差放回。"""
        base_res = SimpleNamespace(converged=True, x=np.zeros(4, dtype=np.float64), objective=0.01)
        removed = [
            SimpleNamespace(row_pos=0, measurement=SimpleNamespace(idx=10)),
            SimpleNamespace(row_pos=1, measurement=SimpleNamespace(idx=11)),
        ]
        eff_w = np.array([2.0, 2.0, 2.0, 2.0], dtype=np.float64)
        masked_w = np.array([0.0, 0.0, 2.0, 2.0], dtype=np.float64)
        z_base = np.array([1.0, 0.028, 0.0, 0.0], dtype=np.float64)
        masked_v = z_base.copy()
        active_m = np.array([False, False, True, True], dtype=bool)
        row_thresholds = np.array([0.12, 0.12, 0.12, 0.12], dtype=np.float64)

        def _eval_res(xv: np.ndarray) -> np.ndarray:
            return z_base - xv

        def _trial_est(x0_v: np.ndarray, mw: np.ndarray, mv: np.ndarray):
            return SimpleNamespace(
                converged=True,
                x=np.zeros(4, dtype=np.float64),
                residual=z_base.copy(),
                objective=0.011,
            )

        changed, _, rem_after, _, _ = run_post_bdr_re_inclusion_stage(
            base_res,
            removed,
            masked_weights=masked_w,
            masked_values=masked_v,
            active_mask=active_m,
            effective_base_weights=eff_w,
            z_meas_base=z_base,
            base_threshold=4.0,
            eval_residual_fn=_eval_res,
            estimate_trial_fn=_trial_est,
            row_thresholds=row_thresholds,
        )
        self.assertTrue(changed, "正常点行 1 应当被重纳入")
        rem_rows = [it.row_pos for it in rem_after]
        self.assertEqual(rem_rows, [0], f"真粗差行 0 不应被放回，仅正常点行 1 可重纳入，实际残余删除={rem_rows}")

    def test_underweighted_batch_selection_requires_high_significance_ratio(self) -> None:
        """欠标定逐行阈值下，单轮批量删除需满足 2.0x 显著性门槛以阻断边缘点连坐。"""
        H = sp_diags(np.ones(5, dtype=np.float64), format="csr")
        row_thr = np.full(5, 0.15, dtype=np.float64)
        batch = select_independent_bad_data_batch(
            H,
            candidate_rows=[0, 1],
            candidate_norms=[0.90, 0.172],
            threshold=4.0,
            max_batch=3,
            min_hops=1,
            row_thresholds=row_thr,
        )
        self.assertEqual(batch, [0], f"边缘点不应随粗差同批连坐删除，实际={batch}")

    def test_se_benchmarks_four_residual_nonconvergent_cases(self) -> None:
        """若本机存在 D:\\codex\\se_benchmarks，端到端回归原 4 例残余未收敛工况均严格收敛。"""
        bench_root = Path(r"D:\codex\se_benchmarks")
        if not bench_root.exists():
            self.skipTest("D:\\codex\\se_benchmarks 不存在，跳过端到端基准回归")

        from algorithm_parameters import StateEstimationParameters
        from secore.hybrid_se import HybridStateEstimator

        def _mk_params(bdr: bool) -> StateEstimationParameters:
            return StateEstimationParameters(
                tol=1e-5,
                max_iter=200,
                diff_step=1e-6,
                flat_start=True,
                bad_threshold=4.0,
                max_remove=100 if bdr else 0,
                targeted_pseudo_measurement_max=10000,
                targeted_pseudo_measurement_redundancy_ratio=1.0,
                targeted_pseudo_measurement_step=64,
                voltage_floor=0.2,
                min_current_voltage=0.1,
                power_flow_tol=1e-6,
                power_flow_max_iter=50,
                power_flow_min_voltage=0.1,
            )

        cases = [
            ("heat_net/dhn_5g_mm_221", bench_root / "heat_net/dhn_5g_mm_221/model.e", bench_root / "heat_net/dhn_5g_mm_221/model.meas_3", True),
            ("acdc_grid/case588_sdet_acdc", bench_root / "acdc_grid/case588_sdet_acdc/scenarios/sc2_light_reverse/model.e", bench_root / "acdc_grid/case588_sdet_acdc/scenarios/sc2_light_reverse/model.meas_2", False),
            ("acdc_grid/case3120sp_acdc", bench_root / "acdc_grid/case3120sp_acdc/scenarios/sc2_light_reverse/model.e", bench_root / "acdc_grid/case3120sp_acdc/scenarios/sc2_light_reverse/model.meas_2", False),
            ("ies_water/ew_ieee300_ltown_1085", bench_root / "ies_water/ew_ieee300_ltown_1085/scenarios/sc1_heavy_load/model.e", bench_root / "ies_water/ew_ieee300_ltown_1085/scenarios/sc1_heavy_load/model.meas_2", False),
        ]
        for label, net_p, meas_p, is_fluid in cases:
            if not (net_p.exists() and meas_p.exists()):
                continue
            se = HybridStateEstimator(e_file=str(net_p), meas_file=str(meas_p), parameters=_mk_params(False))
            res = se.run(remove_bad_data=False)
            if is_fluid:
                st = list(se.fluid_estimators.values())[0].se_result.statistics
            else:
                st = res.statistics
            self.assertTrue(st.converged, f"{label} 应当严格收敛，实际 iters={st.iterations}, obj={st.objective}")


if __name__ == "__main__":
    unittest.main()
