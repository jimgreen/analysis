"""第 69 轮回归单测：非注入节点零迎风流出零梯度闭合、热网最小值原理下界与水力无锚空洞图拉普拉斯调和复苏。"""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.sparse import coo_matrix

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from algorithm_parameters import StateEstimationParameters
from secore.fluid_se import FluidStateEstimator, MEAS_TYPE_CODES
from secore.hybrid_se import HybridStateEstimator

BENCH_ROOT = Path(r"D:\codex\se_benchmarks")


def _make_qinling_params(remove_bad_data: bool, n_nodes: int) -> StateEstimationParameters:
    """构造与秦岭评测一致的严格 se.para 参数。"""
    return StateEstimationParameters(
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
        enable_device_limit_prefilter=True,
        enable_cross_measurement_prefilter=False,
    )


class TestRound69FluidDriftAndV19Closure(unittest.TestCase):
    """锁定第 69 轮三大通用物理/数学消缺不变量与真实算例护栏。"""

    def test_non_injector_stagnant_outflow_jacobian_and_linear_terms_consistency(self) -> None:
        """非注入零迎风流出闭合：残差、解析雅可比（FD 机器精度）与线性投影系数三者严格一致。"""
        case_dir = BENCH_ROOT / "heat_net" / "dhn_5g_mm_221" / "scenarios" / "sc2_light_reverse"
        if not case_dir.exists():
            self.skipTest("缺少基准算例 dhn_5g_mm_221")
        se = HybridStateEstimator(
            str(case_dir / "model.e"),
            str(case_dir / "model.meas_3"),
            parameters=_make_qinling_params(False, 221),
        )
        fest = se.fluid_estimators["heat"]
        tp = fest._get_compiled_meas_plan(fest.active_measurements)["tbal_plan"]
        self.assertIn("row_non_injector", tp)
        self.assertTrue(bool(np.any(tp["row_non_injector"])))

        rng = np.random.default_rng(2026)
        x = fest.initial_state(flat_start=False)
        x[fest.base_temperature : fest.base_enthalpy] += rng.normal(0.0, 6.0, size=fest.base_enthalpy - fest.base_temperature)
        flow = rng.normal(0.0, 2.0e-4, size=len(fest.network.edges))

        # 1. 验证 _thermal_balance_linear_terms 与 _eval_thermal_balance_plan 代数严格恒等
        val_eval = FluidStateEstimator._eval_thermal_balance_plan(x, flow, tp)
        self_c, other_c, amb_rhs, _, _ = FluidStateEstimator._thermal_balance_linear_terms(flow, tp)
        K = int(tp["rows"].size)
        val_lin = (
            self_c * x[tp["self_col"]]
            + np.bincount(tp["he_k"], weights=other_c * x[tp["he_other_col"]], minlength=K)
            - amb_rhs
        )
        self.assertLess(float(np.max(np.abs(val_eval - val_lin))), 1.0e-11)

        # 2. 验证解析雅可比与中心有限差分在状态 u 与流量 q 方向均精确对齐
        rp, cp, dp = FluidStateEstimator._jac_thermal_balance_plan(
            x,
            flow,
            np.ones(fest.n_passive_flow, dtype=np.float64),
            tp,
            passive_col_base=fest.base_passive_flow,
            passive_q_deriv=np.ones(fest.n_passive_flow, dtype=np.float64),
        )
        J_ana = coo_matrix(
            (np.concatenate(dp), (np.concatenate(rp), np.concatenate(cp))),
            shape=(len(fest.active_measurements), fest.state_count),
        ).tocsr()[tp["rows"], :]

        eps_u = 1.0e-7
        max_u_err = 0.0
        for cc in range(fest.base_temperature, fest.base_enthalpy, 17):
            xp = x.copy(); xp[cc] += eps_u
            xm = x.copy(); xm[cc] -= eps_u
            fd = (FluidStateEstimator._eval_thermal_balance_plan(xp, flow, tp) - FluidStateEstimator._eval_thermal_balance_plan(xm, flow, tp)) / (2.0 * eps_u)
            ana = np.asarray(J_ana[:, cc].todense()).ravel()
            max_u_err = max(max_u_err, float(np.max(np.abs(fd - ana))))
        self.assertLess(max_u_err, 1.0e-6)

        eps_q = 1.0e-9
        max_q_rel = 0.0
        for pi in range(0, min(50, fest.n_passive_flow)):
            ei = int(fest.network.passive_edge_pos[pi])
            fp = flow.copy(); fp[ei] += eps_q
            fm = flow.copy(); fm[ei] -= eps_q
            fd = (FluidStateEstimator._eval_thermal_balance_plan(x, fp, tp) - FluidStateEstimator._eval_thermal_balance_plan(x, fm, tp)) / (2.0 * eps_q)
            ana = np.asarray(J_ana[:, fest.base_passive_flow + pi].todense()).ravel()
            rel = float(np.max(np.abs(fd - ana))) / max(float(np.max(np.abs(ana))), 1.0)
            max_q_rel = max(max_q_rel, rel)
        self.assertLess(max_q_rel, 1.0e-6)

    def test_steam_h_balance_keeps_pure_upwind_gate(self) -> None:
        """蒸汽网 H_BALANCE（mode=2）保持纯单侧迎风失活门控，防止制造伪高杠杆误杀。"""
        case_dir = BENCH_ROOT / "steam_net" / "steam_seu_hs3_225" / "scenarios" / "sc2_light_reverse"
        if not case_dir.exists():
            self.skipTest("缺少基准算例 steam_seu_hs3_225")
        se = HybridStateEstimator(
            str(case_dir / "model.e"),
            str(case_dir / "model.meas_4"),
            parameters=_make_qinling_params(True, 225),
        )
        fest = se.fluid_estimators["steam"]
        tp = fest._get_compiled_meas_plan(fest.active_measurements)["tbal_plan"]
        self.assertFalse(bool(np.any(tp["row_non_injector"])))

    def test_thermal_minimum_principle_guards_heat_meas_and_subzero(self) -> None:
        """无 HEAT 量测纯正温热网施加环境温度下界；存在 HEAT 量测时回水下界安全保留 -40°C。"""
        case_dir = BENCH_ROOT / "heat_net" / "dhn_5g_mm_221" / "scenarios" / "sc2_light_reverse"
        if not case_dir.exists():
            self.skipTest("缺少基准算例 dhn_5g_mm_221")
        se = HybridStateEstimator(
            str(case_dir / "model.e"),
            str(case_dir / "model.meas_3"),
            parameters=_make_qinling_params(False, 221),
        )
        fest = se.fluid_estimators["heat"]
        env_no_heat = fest._maximum_principle_envelope()
        self.assertGreaterEqual(float(env_no_heat.get("temperature_lower", -1.0)), 19.9)
        self.assertGreaterEqual(float(env_no_heat.get("return_temperature_lower", -1.0)), 19.9)

        # 模拟存在有效 HEAT 量测时，回水离散最小值下界不得强施
        tbl = fest.active_measurements.table
        saved_mt = int(tbl.meas_type_code[0])
        try:
            tbl.meas_type_code[0] = int(MEAS_TYPE_CODES["HEAT"])
            env_with_heat = fest._maximum_principle_envelope()
            self.assertNotIn("return_temperature_lower", env_with_heat)
        finally:
            tbl.meas_type_code[0] = saved_mt

    def test_real_heat_dhn5g_eliminates_zero_and_subzero_drift(self) -> None:
        """真实算例 dhn_5g_mm_221 [sc2/em3 & em4]：彻底消除 0°C 与 -37°C 反物理温度漂移。"""
        case_dir = BENCH_ROOT / "heat_net" / "dhn_5g_mm_221" / "scenarios" / "sc2_light_reverse"
        if not case_dir.exists():
            self.skipTest("缺少基准算例 dhn_5g_mm_221")
        for cfg, bdr in (("model.meas_3", False), ("model.meas_4", True)):
            se = HybridStateEstimator(
                str(case_dir / "model.e"),
                str(case_dir / cfg),
                parameters=_make_qinling_params(bdr, 221),
            )
            se.run(remove_bad_data=bdr, verbose=False)
            er = se.multi_energy_estimate_result
            self.assertTrue(er.converged)
            self.assertTrue(er.observability.observable)
            fest = se.fluid_estimators["heat"]
            n_pot = fest.n_potential
            n_flow = len(fest.network.edges) if fest._mixed_active() else 0
            ts = er.x[n_pot + n_flow : 2 * n_pot + n_flow]
            tr = er.x[2 * n_pot + n_flow : 3 * n_pot + n_flow]
            self.assertGreater(float(np.min(ts)), 75.0, f"{cfg} 不应出现供温跌落至 0°C")
            self.assertGreater(float(np.min(tr)), 19.0, f"{cfg} 不应出现负温回水")

    def test_real_hydraulic_void_harmonic_recovery_dhn4g_and_steam(self) -> None:
        """真实算例 dhn_4g_mm_223 [sc4/em4] 与 steam_seu_hs3_225 [sc2/em4]：水力无锚空洞复位并显著降低误杀。"""
        d1 = BENCH_ROOT / "heat_net" / "dhn_4g_mm_223" / "scenarios" / "sc4_boundary_shift"
        if d1.exists():
            se1 = HybridStateEstimator(
                str(d1 / "model.e"),
                str(d1 / "model.meas_4"),
                parameters=_make_qinling_params(True, 223),
            )
            se1.run(remove_bad_data=True, verbose=False)
            er1 = se1.multi_energy_estimate_result
            self.assertTrue(er1.converged)
            self.assertTrue(er1.observability.observable)
            fest1 = se1.fluid_estimators["heat"]
            p1 = er1.x[: fest1.n_potential]
            self.assertGreater(float(np.min(p1)), 8.0, "dhn_4g_mm_223 不应滞留 3.78 bar 低压空洞")
            self.assertLess(float(np.max(p1)), 10.0, "dhn_4g_mm_223 不应滞留 11.48 bar 高压空洞")

        d2 = BENCH_ROOT / "steam_net" / "steam_seu_hs3_225" / "scenarios" / "sc2_light_reverse"
        if d2.exists():
            se2 = HybridStateEstimator(
                str(d2 / "model.e"),
                str(d2 / "model.meas_4"),
                parameters=_make_qinling_params(True, 225),
            )
            se2.run(remove_bad_data=True, verbose=False)
            er2 = se2.multi_energy_estimate_result
            self.assertTrue(er2.converged)
            self.assertTrue(er2.observability.observable)
            fest2 = se2.fluid_estimators["steam"]
            p2 = np.sqrt(np.maximum(er2.x[: fest2.n_potential], 0.0))
            self.assertGreater(float(p2[54]), 8.0, "steam_n55 删坏压后不应继续滞留 1.23 bar 爆管伪态")


if __name__ == "__main__":
    unittest.main()
