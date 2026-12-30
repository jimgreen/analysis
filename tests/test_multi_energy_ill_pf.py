# -*- coding: utf-8 -*-
"""多能流系统高可靠潮流算法（ME-ESPR）专项单元测试。

验证覆盖：
1. 三类潮流求解器公开 API 签名一致性回归；
2. 真实多能流（电–气–热、全六域）ME-ESPR-Newton 极速高精度收敛与原生解严格一致；
3. 恶劣跨能域平启动/错乱初值 + 高阻电网下 ME-ESPR-Newton 可靠脱困收敛；
4. 柱石 I（两层快速可解性判据）精准区分可解/不可解多能流断面并归因瓶颈能域；
5. 柱石 III（ME-SG-MCFR 多能互补最小代价恢复）100% 恢复不可解多能流并验证调整后标准 NR 收敛。
"""

from __future__ import annotations

import inspect
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from algorithm_parameters import PowerFlowParameters
from lfcore.ac_lf import ACPowerFlowCalc
from lfcore.dc_lf import DCPowerFlowCalc
from lfcore.hybrid_lf import HybridPowerFlowCalc
from lfcore.multi_energy_ill_solver import (
    MEESPRConfig,
    MultiEnergyLoadScaler,
    restore_multi_energy_feasibility_min_cost,
    run_me_espr_newton,
    screen_multi_energy_solvability,
)

BENCH_ROOT = Path(r"D:\codex\se_benchmarks")
PARAMS = PowerFlowParameters(tol=1e-8, max_iter=60, min_voltage=0.05, divergence_threshold=1e6)


class TestMultiEnergyIllConditionedPF(unittest.TestCase):
    """多能流三位一体高可靠潮流算法单元测试。"""

    def test_1_public_signature_consistency(self) -> None:
        sig_ac = inspect.signature(ACPowerFlowCalc.__init__)
        sig_dc = inspect.signature(DCPowerFlowCalc.__init__)
        sig_hy = inspect.signature(HybridPowerFlowCalc.__init__)
        self.assertEqual(list(sig_ac.parameters.keys()), list(sig_dc.parameters.keys()))
        self.assertEqual(list(sig_ac.parameters.keys()), list(sig_hy.parameters.keys()))

    @unittest.skipUnless(
        (BENCH_ROOT / "ies_eh_ehh" / "ies6_ieee30_all_six_domains" / "model.e").is_file(),
        "需要多能流基准库",
    )
    def test_2_six_domain_espr_matches_standard(self) -> None:
        ep = BENCH_ROOT / "ies_eh_ehh" / "ies6_ieee30_all_six_domains" / "model.e"
        c_std = HybridPowerFlowCalc.from_file_fast(str(ep), parameters=PARAMS, result_mode="summary", solver_mode="standard")
        c_espr = HybridPowerFlowCalc.from_file_fast(str(ep), parameters=PARAMS, result_mode="summary", solver_mode="espr")
        self.assertEqual(c_std.run(), 0)
        self.assertEqual(c_espr.run(), 0)
        self.assertTrue(c_espr.converged)
        self.assertIsNotNone(c_espr.espr_diagnostics)
        # 验证全 309 维六域状态向量与标准解数值严格一致
        rel_diff = float(np.max(np.abs(c_espr.x - c_std.x) / np.maximum(np.abs(c_std.x), 1.0)))
        self.assertLess(rel_diff, 1e-6, msg=f"六域解相对偏差过大: {rel_diff:.3e}")

    @unittest.skipUnless(
        (BENCH_ROOT / "ies_egh" / "egh_ieee14_g20_h22_56" / "model.e").is_file(),
        "需要电-气-热基准算例",
    )
    def test_3_poor_cross_domain_init_convergence(self) -> None:
        ep = BENCH_ROOT / "ies_egh" / "egh_ieee14_g20_h22_56" / "model.e"
        calc = HybridPowerFlowCalc.from_file_fast(str(ep), parameters=PARAMS, result_mode="summary", solver_mode="espr")
        calc.prepare()
        # 故意注入跨能域恶劣初值（低电压、大相角、拉平气网压力、错乱热网温度）
        rng = np.random.default_rng(2026)
        x_bad = calc.x.copy()
        n_th = calc.ac_calc.n_theta
        n_v = calc.ac_calc.n_V
        x_bad[:n_th] = rng.uniform(-0.85, 0.85, size=n_th)
        x_bad[n_th : n_th + n_v] = rng.uniform(0.48, 0.68, size=n_v)
        for fn, fc in calc.fluid_calcs.items():
            sl = calc.fluid_state_slices[fn]
            n_free = fc.network.free_node_pos.size
            if n_free > 0:
                ref_p = float(np.median(fc.network.initial_potential()[fc.network.fixed_node_pos]))
                x_bad[sl.start : sl.start + n_free] = 0.65 * ref_p
            if fc.network.thermal:
                x_bad[sl.start + fc.base_temperature : sl.stop] = 35.0

        ok, x_sol, _F, _nf, diag = run_me_espr_newton(calc, x_bad, tol=1e-8)
        self.assertTrue(ok, msg=f"恶劣跨能域初值未收敛: {diag.failure_reason}")
        self.assertLess(diag.eq_residual_inf, 1e-8)

    @unittest.skipUnless(
        (BENCH_ROOT / "ies_egh" / "eg_ieee14_belgian20_34" / "model.e").is_file(),
        "需要电-气基准算例",
    )
    def test_4_solvability_screen_and_bottleneck_attribution(self) -> None:
        ep = BENCH_ROOT / "ies_egh" / "eg_ieee14_belgian20_34" / "model.e"
        calc = HybridPowerFlowCalc.from_file_fast(str(ep), parameters=PARAMS, result_mode="summary", solver_mode="standard")
        calc.prepare()

        # 1) 常态应快速判为可解
        s_ok = screen_multi_energy_solvability(calc, tol=1e-8)
        self.assertEqual(s_ok.verdict, "solvable")

        # 2) 将电力负荷推至超载（4.8x）制造电侧越界无解，验证精准检出 unsolvable 且归因至 ac
        scaler = MultiEnergyLoadScaler(calc)
        try:
            scaler.apply_scale(1.0, domain_scales={"electric": 4.8, "gas": 1.0, "coupling": 1.0})
            s_unsolv = screen_multi_energy_solvability(calc, tol=1e-8)
            self.assertEqual(s_unsolv.verdict, "unsolvable")
            self.assertIsNotNone(s_unsolv.boundary_normal)
            self.assertEqual(s_unsolv.bottleneck_domain, "ac")
        finally:
            scaler.restore()

    @unittest.skipUnless(
        (BENCH_ROOT / "ies_egh" / "eg_ieee14_belgian20_34" / "model.e").is_file(),
        "需要电-气基准算例",
    )
    def test_5_min_cost_restoration_closed_loop(self) -> None:
        ep = BENCH_ROOT / "ies_egh" / "eg_ieee14_belgian20_34" / "model.e"
        calc = HybridPowerFlowCalc.from_file_fast(str(ep), parameters=PARAMS, result_mode="summary", solver_mode="standard")
        calc.prepare()
        scaler = MultiEnergyLoadScaler(calc)
        try:
            scaler.apply_scale(1.0, domain_scales={"electric": 4.6, "gas": 1.2, "coupling": 1.0})
            scr = screen_multi_energy_solvability(calc, tol=1e-8)
            self.assertEqual(scr.verdict, "unsolvable")
            rest = restore_multi_energy_feasibility_min_cost(calc, screen_result=scr, tol=1e-8)
            self.assertTrue(rest.restored, msg=f"恢复失败: {rest.message}")
            self.assertTrue(rest.post_espr_converged)
            self.assertGreater(rest.total_equivalent_shed_mw, 0.0)
        finally:
            scaler.restore()

    @unittest.skipUnless(
        (BENCH_ROOT / "ies_egh" / "eg_ieee14_belgian20_34" / "model.e").is_file(),
        "需要电-气基准算例",
    )
    def test_6_multi_energy_reactive_limits_pv_pq_switching(self) -> None:
        from lfcore.multi_energy_ill_solver import solve_me_with_q_limits

        ep = BENCH_ROOT / "ies_egh" / "eg_ieee14_belgian20_34" / "model.e"
        calc = HybridPowerFlowCalc.from_file_fast(str(ep), parameters=PARAMS, result_mode="summary", solver_mode="standard")
        calc.prepare()
        qlim = {1: (-0.40, 0.25), 2: (0.0, 0.20), 3: (-0.06, 0.24), 4: (-0.06, 0.24)}
        res = solve_me_with_q_limits(calc, q_limits=qlim, tol=1e-8)
        self.assertTrue(res.converged, msg=f"多能 PV-PQ 切换未收敛: {res.message}")
        self.assertEqual(res.status, "solved")
        self.assertGreaterEqual(res.passes, 2)
        self.assertGreaterEqual(len(res.limited_gen_rows), 2)
        self.assertLess(res.residual_norm, 1e-8)


if __name__ == "__main__":
    unittest.main(verbosity=2)
