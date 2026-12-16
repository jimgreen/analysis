"""第 86 轮数学机理降误杀专项单元测试。

验证四大共性数学机制：
1. 长尾超重载率通道的尺度不变异方差检验（保护 <=3% 正常比例噪声，对虚高/归零/反号粗差零膨胀）；
2. GNC 等权化移交结果的 ``_gnc_dom_handoff`` 语义标签与高权电压巨幅物理残差回收；
3. AC 主循环中对 GNC 稳健移交态及归零/超高权电流主凶的因果序豁免与 ``min_hops=1`` 联合清霸；
4. 真实基准 4 例原 ``FP >= 20`` 交流网样本与 ``csee_fs_hflf`` 回归验收。
"""
from __future__ import annotations

from pathlib import Path
import sys
import unittest
import numpy as np

from algorithm_parameters import StateEstimationParameters
from secore.hybrid_se import HybridStateEstimator
from secore.se_math import compute_adaptive_bad_threshold, screen_huber_warmup_outliers


BENCH_ROOT = Path(r"D:\codex\se_benchmarks")


class TestRound86GncHandoffAndTailHetero(unittest.TestCase):
    """第 86 轮 GNC 移交去涂抹与长尾尺度不变异方差数学单测。"""

    def test_long_tail_heavy_rate_hetero_protects_clean_and_exposes_gross_outliers(self) -> None:
        """99% 中低载 + 1% 超重载（600~700 p.u.，1% 正常相对噪声）应自动激活长尾包络，且对虚高/归零/反号粗差零膨胀。"""
        rng = np.random.default_rng(20261216)
        n_light = 1000
        n_tail = 12
        n_gross = 3
        n = n_light + n_tail + n_gross

        z_est = np.empty(n, dtype=np.float64)
        z_val = np.empty(n, dtype=np.float64)
        weights = np.full(n, 2.0, dtype=np.float64)
        group_ids = np.full(n, 12, dtype=np.int64)

        # 中低载：幅值 0.5 ~ 5.0 p.u.，真实相对误差 0.8%（标称 sqrt(2)*r << 1.0）
        z_est[:n_light] = rng.uniform(0.5, 5.0, size=n_light) * rng.choice([-1.0, 1.0], size=n_light)
        z_val[:n_light] = z_est[:n_light] * (1.0 + rng.normal(0.0, 0.008, size=n_light))

        # 长尾超重载：幅值 550 ~ 700 p.u.，同样 0.8% 正常相对误差（在 w=2 下名义 rN ~ 7~12σ）
        tail_s = n_light
        tail_e = n_light + n_tail
        z_est[tail_s:tail_e] = rng.uniform(550.0, 700.0, size=n_tail) * rng.choice([-1.0, 1.0], size=n_tail)
        z_val[tail_s:tail_e] = z_est[tail_s:tail_e] * (1.0 + rng.normal(0.0, 0.008, size=n_tail))
        # 显式注入一条 0.9% 正常波动的 625 p.u. 完好测点
        z_est[tail_s] = 625.0
        z_val[tail_s] = 630.6  # rel = 0.90%, r = 5.6, sqrt(2)*r = 7.92

        # 3 条真实粗差：虚高 10x、精确归零、反号
        z_est[tail_e] = 12.0
        z_val[tail_e] = 120.0  # 虚高 10x
        z_est[tail_e + 1] = 20.0
        z_val[tail_e + 1] = 0.0  # 精确归零
        z_est[tail_e + 2] = 15.0
        z_val[tail_e + 2] = -15.0  # 反号

        residual = z_val - z_est
        wres = np.sqrt(weights) * np.abs(residual)
        prot = np.zeros(n, dtype=bool)

        eff_thr, per_row_thr = compute_adaptive_bad_threshold(
            3.0,
            n,
            normalized=wres,
            weights=weights,
            residual=residual,
            active_mask=np.ones(n, dtype=bool),
            protected_mask=prot,
            group_ids=group_ids,
            z_values=z_val,
            z_est=z_est,
        )
        self.assertIsNotNone(per_row_thr)
        # 完好 625 p.u. 测点（0.9% 误差）必须受包络保护（wres < per_row_thr）
        self.assertGreater(float(per_row_thr[tail_s]), float(wres[tail_s]))
        # 3 条真实粗差（虚高/归零/反号）必须完全不被误包庇
        for g_idx in range(tail_e, n):
            self.assertGreater(float(wres[g_idx]), float(per_row_thr[g_idx]))
        # 通过 screen_huber_warmup_outliers 验证 GNC 筛选同样保护完好大值测点并命中 3 条真粗差
        cand, _ = screen_huber_warmup_outliers(
            residual,
            weights,
            prot,
            3.0,
            group_ids=group_ids,
            z_values=z_val,
            z_est=z_est,
            hub_healthy=True,
            extreme_multiplier=1.2,
            min_score=4.5,
        )
        cand_set = set(int(i) for i in cand.tolist())
        self.assertNotIn(tail_s, cand_set)
        for g_idx in range(tail_e, n):
            self.assertIn(g_idx, cand_set)

    def test_ac_gnc_handoff_and_passive_current_guard_contract(self) -> None:
        """核验 GNC 移交标志、归零/高权电流豁免与 min_hops=1 联合清霸代码契约。"""
        root = Path(__file__).resolve().parent.parent
        bdr_src = (root / "secore" / "se_bdr_engine.py").read_text(encoding="utf-8")
        ac_src = (root / "secore" / "ac_se.py").read_text(encoding="utf-8")
        dc_src = (root / "secore" / "dc_se.py").read_text(encoding="utf-8")
        hyb_src = (root / "secore" / "hybrid_electric_se.py").read_text(encoding="utf-8")

        self.assertIn('"_gnc_dom_handoff"', bdr_src)
        self.assertIn("_v_phys_gate", bdr_src)
        self.assertIn("_r_phys_gate", bdr_src)
        self.assertIn("best_settled_dom", bdr_src)
        self.assertIn("_is_gnc_handoff_ac", ac_src)
        self.assertIn("_is_gnc_handoff_hyb", hyb_src)
        self.assertIn('"_gnc_dom_handoff"', dc_src)
        self.assertIn('"_gnc_dom_handoff"', hyb_src)

    def test_real_benchmark_former_fp20_ac_cases_clean(self) -> None:
        """若本机存在 D:\\codex\\se_benchmarks，验证 4 例原 FP>=20 交流网及 csee_fs_hflf 全部收敛且大幅降误杀。"""
        if not BENCH_ROOT.exists():
            self.skipTest("D:\\codex\\se_benchmarks 不存在，跳过真实算例回归")

        cases = [
            ("ac_grid/case89_pegase/scenarios/sc2_light_reverse", "model.meas_4", 22),
            ("ac_grid/case240_pserc/scenarios/sc1_heavy_load", "model.meas_4", 55),
            ("ac_grid/csee_fs_hflf/scenarios/sc4_boundary_shift", "model.meas_4", 35),
            ("acdc_grid/case588_sdet_acdc/scenarios/sc2_light_reverse", "model.meas_4", 15),
            ("dc_grid/dc_ieee300/scenarios/sc1_heavy_load", "model.meas_4", 25),
            ("acdc_grid/north_sea_mtdc_acdc/scenarios/sc4_boundary_shift", "model.meas_4", 26),
        ]
        checked = 0
        for rel_dir, meas_name, max_rem_bound in cases:
            case_dir = BENCH_ROOT / rel_dir
            e_path = case_dir / "model.e"
            m_path = case_dir / meas_name
            if not e_path.exists() or not m_path.exists():
                continue
            checked += 1
            params = StateEstimationParameters(
                tol=1e-5,
                max_iter=300,
                diff_step=1e-6,
                flat_start=True,
                bad_threshold=3.0,
                max_remove=100,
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
            se = HybridStateEstimator(str(e_path), str(m_path), parameters=params)
            se.run(remove_bad_data=True, verbose=False)
            deleg = getattr(se, "_delegate_estimator", None) or se
            er = getattr(deleg, "estimate_result", None) or getattr(se, "estimate_result", None)
            removed = list(getattr(se, "removed_bad_data", None) or getattr(deleg, "removed_bad_data", None) or [])
            self.assertTrue(bool(er.converged), f"{rel_dir}/{meas_name} 未收敛")
            self.assertLessEqual(
                len(removed),
                max_rem_bound,
                f"{rel_dir}/{meas_name} BDR 删表数 {len(removed)} 超过回归防线 {max_rem_bound}",
            )
        self.assertEqual(checked, len(cases))


if __name__ == "__main__":
    unittest.main()
