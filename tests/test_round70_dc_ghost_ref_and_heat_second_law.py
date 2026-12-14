"""第 70 轮三大跨能域深水消缺专项回归单元测试。

覆盖：
1. 参考母线健康区间严格准入（禁止孤岛无健康电压测点时回退至极端坏压钉死）；
2. 纯 DC / 交直流混联 / 多能直流子网双侧贴盒界幽灵分岔上分支逃逸；
3. 标准供热网终态热力学第二定律严重倒挂（T_s < T_r - 5°C）事务性消缺闭环。
"""
from __future__ import annotations

import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from algorithm_parameters import StateEstimationParameters
from model.meas_model import DEVICE_TYPE_CODES, MEAS_TYPE_CODES
from secore.fluid_se import FluidStateEstimator
from secore.hybrid_se import HybridStateEstimator
from secore.se_math import select_island_fixed_voltage_reference_buses


BENCH_ROOT = Path(r"D:\codex\se_benchmarks")


def _make_strict_params(remove_bad_data: bool) -> StateEstimationParameters:
    return StateEstimationParameters(
        tol=1.0e-8,
        max_iter=200,
        diff_step=1.0e-6,
        flat_start=True,
        bad_threshold=3.0,
        max_remove=100,
        max_remove_per_round=None,
        pseudo_measurement_weight_v=1.0e-4,
        pseudo_measurement_weight_pq=1.0e-4,
        targeted_pseudo_measurement_max=2000,
        targeted_pseudo_measurement_redundancy_ratio=0.0,
        targeted_pseudo_measurement_step=10,
        voltage_floor=0.1,
        min_current_voltage=1.0e-3,
        power_flow_tol=1.0e-8,
        power_flow_max_iter=60,
        power_flow_min_voltage=0.1,
        enable_measurement_prefilter=True,
        enable_device_limit_prefilter=True,
        enable_cross_measurement_prefilter=False,
    )


class TestRound70DcGhostRefAndHeatSecondLaw(unittest.TestCase):
    def test_select_island_fixed_voltage_reference_rejects_extreme_outlier_fallback(self) -> None:
        """孤岛仅存在极端坏压（0.10 / 1.85 pu）而无 [0.8, 1.2] 健康测点时，严禁钉死为定电压参考母线。"""
        # 两个孤岛：岛 0（节点 0, 1）含健康测点 1.01；岛 1（节点 2, 3）仅有极端坏压 0.10 与 1.85
        component_by_pos = np.asarray([0, 1, 2, 3], dtype=np.int64)
        node_island_pos = np.asarray([0, 0, 1, 1], dtype=np.int64)
        sample_pos = np.asarray([0, 1, 2, 3], dtype=np.int64)
        sample_val = np.asarray([1.01, 0.10, 0.10, 1.85], dtype=np.float64)
        sample_weights = np.asarray([100.0, 100.0, 100.0, 100.0], dtype=np.float64)

        refs = select_island_fixed_voltage_reference_buses(
            n_components=4,
            component_by_pos=component_by_pos,
            sample_pos=sample_pos,
            sample_val=sample_val,
            node_island_pos=node_island_pos,
            sample_weights=sample_weights,
        )
        # 岛 0 正常选取健康母线 0；岛 1 无健康测点，绝不可选取 2 或 3
        self.assertIn(0, refs)
        self.assertAlmostEqual(refs[0], 1.01, places=9)
        self.assertNotIn(2, refs)
        self.assertNotIn(3, refs)
        self.assertEqual(len(refs), 1)

    def test_heat_second_law_inversion_finder_guards_cooling_and_hx(self) -> None:
        """热力学第二定律倒挂检测须严格守卫供热网语义，绝不误伤制冷网或含换热器管网。"""

        def _make_mock_heat_est(
            ts_vals: np.ndarray,
            tr_vals: np.ndarray,
            *,
            n_hx: int = 0,
            n_sto: int = 0,
        ):
            n = int(ts_vals.size)
            est = object.__new__(FluidStateEstimator)
            est.n_potential = n
            est.base_temperature = n
            est.base_enthalpy = n + 2 * n
            est.state_count = n + 2 * n
            est.network = SimpleNamespace(
                thermal=True,
                prefix="Heat",
                heat_exchangers=[object()] * n_hx,
                storages=[object()] * n_sto,
                supply_temperature_state_by_node=np.arange(n, dtype=np.int64),
                return_temperature_state_by_node=np.arange(n, 2 * n, dtype=np.int64),
                node_explicit_return=np.zeros(n, dtype=bool),
                edge_i=np.arange(n - 1, dtype=np.int64),
                edge_j=np.arange(1, n, dtype=np.int64),
                source_node_pos=np.asarray([0], dtype=np.int64),
                load_supply_node_pos=np.arange(1, n, dtype=np.int64),
            )
            ts_code = int(MEAS_TYPE_CODES["T_SUPPLY"])
            node_dt = int(DEVICE_TYPE_CODES["HeatNode"])
            tbl = SimpleNamespace(
                idx=np.arange(1, n + 1, dtype=np.int64),
                meas_type_code=np.full(n, ts_code, dtype=np.int16),
                device_type_code=np.full(n, node_dt, dtype=np.int16),
                device_pos=np.arange(n, dtype=np.int64),
                value=ts_vals.copy(),
                weight=np.full(n, 800.0, dtype=np.float64),
            )
            est.active_measurements = SimpleNamespace(table=tbl)
            lo = np.full(est.state_count, -40.0, dtype=np.float64)
            hi = np.full(est.state_count, 200.0, dtype=np.float64)
            est.state_bounds = lambda: (lo, hi)
            x = np.concatenate((np.ones(n, dtype=np.float64), ts_vals, tr_vals))
            return est, x, tbl

        # 1) 标准供热网：叶端节点 3 供温 30°C < 回温 82°C（严重倒挂 52°C）
        ts_heat = np.asarray([98.0, 97.5, 97.0, 30.0], dtype=np.float64)
        tr_heat = np.asarray([83.0, 82.5, 82.0, 82.0], dtype=np.float64)
        est_h, x_h, tbl_h = _make_mock_heat_est(ts_heat, tr_heat)
        cands = est_h._find_terminal_ts_tr_inversion_bad_rows(
            x_h,
            active_mask=np.ones(4, dtype=bool),
            weight_vec=tbl_h.weight,
            z_vec=tbl_h.value,
        )
        self.assertEqual(len(cands), 1)
        r_idx, depth, t_anc, scol, nd_pos, is_sup = cands[0]
        self.assertEqual(r_idx, 3)
        self.assertEqual(nd_pos, 3)
        self.assertTrue(is_sup)
        self.assertAlmostEqual(depth, 52.0, places=6)
        self.assertGreaterEqual(t_anc, 95.0)

        # 2) 制冷网（供水 7°C < 回水 12°C）：必须零误触发
        ts_cool = np.asarray([7.0, 7.2, 7.5, 7.8], dtype=np.float64)
        tr_cool = np.asarray([12.0, 12.2, 12.5, 12.8], dtype=np.float64)
        est_c, x_c, tbl_c = _make_mock_heat_est(ts_cool, tr_cool)
        self.assertEqual(
            est_c._find_terminal_ts_tr_inversion_bad_rows(
                x_c,
                active_mask=np.ones(4, dtype=bool),
                weight_vec=tbl_c.weight,
                z_vec=tbl_c.value,
            ),
            [],
        )

        # 3) 含换热器管网：守卫直接跳过
        est_hx, x_hx, tbl_hx = _make_mock_heat_est(ts_heat, tr_heat, n_hx=1)
        self.assertEqual(
            est_hx._find_terminal_ts_tr_inversion_bad_rows(
                x_hx,
                active_mask=np.ones(4, dtype=bool),
                weight_vec=tbl_hx.weight,
                z_vec=tbl_hx.value,
            ),
            [],
        )

    def test_ac_island_bad_vref_escape_veragrid_10bus_hvdc(self) -> None:
        """veragrid_10bus_hvdc [sc3/ext_meas_4]：独立交流孤岛不再被坏压钉死在 0.10 pu。"""
        scen = BENCH_ROOT / "acdc_grid" / "veragrid_10bus_hvdc" / "scenarios" / "sc3_n1_contingency"
        model_e = scen / "model.e"
        meas_f = scen / "model.meas_4"
        if not (model_e.exists() and meas_f.exists()):
            self.skipTest("Benchmark case not found")
        se = HybridStateEstimator(str(model_e), str(meas_f), parameters=_make_strict_params(True))
        se.run(remove_bad_data=True, verbose=False)
        er = se.estimate_result
        self.assertTrue(er.converged)
        self.assertTrue(er.observability is None or er.observability.observable)
        _, v_ac = se._ac_sub_estimator._unpack_state(er.x[: se._ac_sub_estimator.n_state])
        self.assertGreater(float(np.min(v_ac)), 0.85)
        self.assertLess(float(np.max(v_ac)), 1.15)

    def test_hybrid_dc_ghost_branch_escape_real_benchmarks(self) -> None:
        """case67_acdc_scopf [sc4/em2] 与 north_sea_mtdc_acdc [sc2/em2]：直流子网脱离 0.10 pu 幽灵下分支。"""
        cases = [
            ("case67_acdc_scopf", "sc4_boundary_shift", "model.meas_2"),
            ("north_sea_mtdc_acdc", "sc2_light_reverse", "model.meas_2"),
        ]
        for cname, sc, mcfg in cases:
            scen = BENCH_ROOT / "acdc_grid" / cname / "scenarios" / sc
            model_e = scen / "model.e"
            meas_f = scen / mcfg
            if not (model_e.exists() and meas_f.exists()):
                self.skipTest(f"Benchmark {cname} not found")
            se = HybridStateEstimator(str(model_e), str(meas_f), parameters=_make_strict_params(False))
            se.run(remove_bad_data=False, verbose=False)
            er = se.estimate_result
            self.assertTrue(er.converged, f"{cname} must converge")
            self.assertTrue(er.observability is None or er.observability.observable)
            dc_sub = se._dc_sub_estimator
            v_dc = np.asarray(dc_sub._unpack_state(er.x[se.dc_state_slice])[0], dtype=np.float64)
            self.assertGreater(float(np.min(v_dc)), 0.85, f"{cname} DC voltage trapped in lower branch: {v_dc}")

    def test_heat_second_law_terminal_closure_sw_heat_488(self) -> None:
        """sw_heat_488 [sc2/ext_meas_4]：终态热力学第二定律倒挂消缺清空 3 条高权供温坏数据且无严重倒挂。"""
        scen = BENCH_ROOT / "heat_net" / "sw_heat_488" / "scenarios" / "sc2_light_reverse"
        model_e = scen / "model.e"
        meas_f = scen / "model.meas_4"
        if not (model_e.exists() and meas_f.exists()):
            self.skipTest("Benchmark sw_heat_488 not found")
        se = HybridStateEstimator(str(model_e), str(meas_f), parameters=_make_strict_params(True))
        se.run(remove_bad_data=True, verbose=False)
        er = se.multi_energy_estimate_result
        self.assertTrue(er.converged)
        self.assertTrue(er.observability is None or er.observability.observable)
        self.assertLess(float(er.objective), 300.0)
        fest = se.fluid_estimators["heat"]
        xf = er.x[se.fluid_state_slices["heat"]]
        tv = xf[fest.base_temperature : fest.base_enthalpy]
        sup = fest.network.supply_temperature_state_by_node
        ret = fest.network.return_temperature_state_by_node
        valid_m = (sup >= 0) & (ret >= 0)
        max_inv = float(np.max(tv[ret[valid_m]] - tv[sup[valid_m]]))
        self.assertLess(max_inv, 5.0, f"Residual severe Ts<Tr inversion: {max_inv:.2f}C")


if __name__ == "__main__":
    unittest.main()
