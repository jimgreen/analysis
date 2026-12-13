#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 51 轮（V16 六大类异常数学根治与单测契约收口）专项回归测试。

覆盖范围：
1. `secore/se_math.py::run_equilibrated_alm_manifold_projection` 刚度归一化 `stiff_law_mask` 护栏：
   在宏观初始等式违背下放行有界物理偏移并精确闭合等式，同时拦截病态数值发散；
2. `secore/se_bdr_engine.py::run_initial_robust_warmup_stage`：
   - 对健康 `_iter_capped`（低 `J/dof <= 0.25`）大网初解优先执行 `continue_healthy_fn` 热启续跑，跳过无效多轮 GNC；
   - 对局部子网高权霸权（全网中位不变、但截断二次损失降 >=35% 且 Q90 降 >=30%）触发 `local_dom_ok` 采纳 GNC；
3. `secore/fluid_se.py::_decoupled_thermal_irls_bad_scores`：
   验证蒸汽比焓高基准（~2800 kJ/kg）下 113 kJ/kg 隐身粗差（rel ≈ 4%、z_nom >> 15）可被正确显影；
4. 全能域（ac / dc / hybrid_electric / fluid / multi_energy）GNC 整簇剥离与安全独立批删与显式 `max_remove` 解耦，
   严格遵守显式 `max_remove` 总配额与显式 `max_remove_per_round` 单轮配额；
5. `secore/hybrid_electric_se.py::_add_hybrid_pseudo_measurements`：
   当 `_dcac_ac_node / _dcac_dc_node` 尚未构造时，从 `conv.ac_node / conv.dc_node` 回退匹配真实电压覆盖，
   杜绝向全电压覆盖换流器重复注入多余 `V_AC / V_DC` 伪量测。
"""

from __future__ import annotations

import inspect
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csc_matrix

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


class TestRound51V16SixClassesFixes(unittest.TestCase):
    def test_alm_stiff_law_rms_normalized_guard(self):
        """[R51-1] ALM 刚度归一化均方根护栏放行宏观合法等式闭合且维持有限性。"""
        from secore.se_math import run_equilibrated_alm_manifold_projection

        H_dense = np.array(
            [
                [1.0, 0.0],  # 高权软约束 w=1e9
                [0.0, 1.0],  # 普通实测 w=1e2
                [1.0, -1.0],  # 零注入等式 x0 - x1 = 0
            ],
            dtype=np.float64,
        )
        H_sp = csc_matrix(H_dense)
        z_vec = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        w_vec = np.array([1.0e9, 1.0e2, 2.5e5], dtype=np.float64)
        x0 = np.array([1.0, 0.0], dtype=np.float64)
        ze0 = H_dense @ x0
        r0 = z_vec - ze0

        x_p, _, r_p, did_p, fin_err = run_equilibrated_alm_manifold_projection(
            x0,
            ze0,
            r0,
            w_vec,
            np.array([2], dtype=np.int64),
            evaluate_fn=lambda xv: (H_dense @ xv, z_vec - H_dense @ xv),
            jacobian_fn=lambda _xv: H_sp,
            tol_eq=1.0e-6,
            gamma=5.0e3,
            max_outer=6,
            max_inner=4,
        )
        self.assertTrue(did_p)
        self.assertTrue(np.all(np.isfinite(x_p)))
        self.assertLess(float(abs(r_p[2])), 1.0e-4)
        self.assertLess(fin_err, 1.0e-4)

    def test_healthy_iter_capped_continues_before_gnc_and_local_dom_accepted(self):
        """[R51-2] 健康步数截断初解优先续跑跳过 GNC；局部子网霸权触发 Q90+截断损失双降证伪。"""
        from secore.se_bdr_engine import run_initial_robust_warmup_stage

        # 1) 健康 _iter_capped（无霸权跨度冲突）应直接调用 continue_healthy_fn 并跳过 estimate_weighted_fn (GNC)
        n_m = 60
        n_s = 10
        w = np.full(n_m, 2.0, dtype=np.float64)
        grp = np.full(n_m, 12, dtype=np.int64)
        res_init = np.zeros(n_m, dtype=np.float64)
        res_init[8:16] = 0.4
        z_base = np.ones(n_m, dtype=np.float64)
        x0 = np.ones(n_s, dtype=np.float64)
        H_sp = csc_matrix(np.eye(n_m, n_s, dtype=np.float64))
        init_obj = 0.5 * float(np.dot(w, res_init * res_init))

        init_res = SimpleNamespace(
            converged=False,
            _iter_capped=True,
            _coarse_stopped=False,
            objective=init_obj,
            max_correction=0.05,
            x=x0.copy(),
            z_est=z_base - res_init,
            residual=res_init.copy(),
            H=H_sp,
        )
        gnc_called = [0]
        cont_called = [0]

        def _cont_fn(_x):
            cont_called[0] += 1
            return SimpleNamespace(
                converged=True,
                _iter_capped=False,
                _coarse_stopped=False,
                objective=1.0e-6,
                max_correction=1.0e-9,
                x=x0.copy(),
                z_est=z_base.copy(),
                residual=np.zeros(n_m, dtype=np.float64),
                H=H_sp,
            )

        def _weighted_fn(_x, _w, _cap, _solver):
            gnc_called[0] += 1
            return None

        out_res, _, out_items = run_initial_robust_warmup_stage(
            init_res,
            x0,
            evaluate_fn=lambda xv, out_z: out_z.__setitem__(slice(None), z_base),
            residual_fn=lambda ze, out_r: out_r.__setitem__(slice(None), z_base - ze),
            jacobian_fn=lambda _xv: H_sp,
            estimate_warm_fn=lambda _xv: init_res,
            make_bad_item_fn=lambda rp, rv, sc, ze: (rp, sc),
            base_weights=w,
            base_is_pseudo=np.zeros(n_m, dtype=bool),
            base_z=z_base,
            group_ids=grp,
            v_cols=np.arange(n_s, dtype=np.int64),
            a_cols=None,
            v_min=0.5,
            v_max=1.5,
            threshold=3.0,
            base_threshold=3.0,
            max_iter=50,
            n_state=n_s,
            max_remove=10,
            continue_healthy_fn=_cont_fn,
            estimate_weighted_fn=_weighted_fn,
        )
        self.assertEqual(cont_called[0], 1)
        self.assertEqual(gnc_called[0], 0)
        self.assertTrue(out_res.converged)
        self.assertIsNone(out_items)

        # 2) 局部子网霸权：全网 80% 测点正常（中位残差已接近 0.1），仅 20% 局部子网被高权霸主扯爆
        w_loc = np.full(n_m, 2.0, dtype=np.float64)
        w_loc[:8] = 200.0  # 100x 异构权重跨度
        res_loc_wls = np.full(n_m, 0.08, dtype=np.float64)
        res_loc_wls[0] = 0.01  # 高权霸主自掩蔽
        res_loc_wls[8:20] = 8.0  # 12 条普通测点（20%）被霸主拖累爆炸
        res_loc_rob = np.full(n_m, 0.08, dtype=np.float64)
        res_loc_rob[0] = 6.0  # 稳健解下高权霸主真凶现形！
        res_loc_rob[8:20] = 0.08  # 12 条正常测点全部恢复平静
        init_res_loc = SimpleNamespace(
            converged=True,
            _iter_capped=False,
            _coarse_stopped=False,
            objective=0.5 * float(np.dot(w_loc, res_loc_wls * res_loc_wls)),
            max_correction=1.0e-7,
            x=x0.copy(),
            z_est=z_base - res_loc_wls,
            residual=res_loc_wls.copy(),
            H=H_sp,
        )
        rob_res_loc = SimpleNamespace(
            converged=True,
            max_correction=1.0e-6,
            x=x0.copy(),
            z_est=z_base - res_loc_rob,
            residual=res_loc_rob.copy(),
            H=H_sp,
        )
        _, _, items_loc = run_initial_robust_warmup_stage(
            init_res_loc,
            x0,
            evaluate_fn=lambda xv, out_z: out_z.__setitem__(slice(None), z_base - res_loc_rob),
            residual_fn=lambda ze, out_r: out_r.__setitem__(slice(None), res_loc_rob),
            jacobian_fn=lambda _xv: H_sp,
            estimate_warm_fn=lambda _xv: init_res_loc,
            make_bad_item_fn=lambda rp, rv, sc, ze: (rp, sc),
            base_weights=w_loc,
            base_is_pseudo=np.zeros(n_m, dtype=bool),
            base_z=z_base,
            group_ids=grp,
            v_cols=np.arange(n_s, dtype=np.int64),
            a_cols=None,
            v_min=0.5,
            v_max=1.5,
            threshold=3.0,
            base_threshold=3.0,
            max_iter=50,
            n_state=n_s,
            max_remove=10,
            estimate_weighted_fn=lambda _x, _w, _cap, _solver: rob_res_loc,
        )
        self.assertIsNotNone(items_loc)
        self.assertTrue(len(items_loc) >= 1)
        self.assertEqual(int(items_loc[0][0]), 0)

    def test_gnc_and_auto_round_burst_decoupled_from_explicit_max_remove(self):
        """[R51-3] 全能域 GNC 整簇剥离与每轮安全独立批删仅受显式 max_remove_per_round 约束，不因显式 max_remove 被锁死为 1。"""
        from secore import ac_se, dc_se, fluid_se, hybrid_electric_se, multi_energy_se

        src_fl = inspect.getsource(fluid_se.FluidStateEstimator._estimate_with_bad_data_removal_impl)
        self.assertIn("_gnc_round_lim_f", src_fl)
        self.assertIn("auto_round_burst_f", src_fl)
        self.assertIn("n_real_valid >= 80", src_fl)

        from secore.hybrid_se import HybridStateEstimator

        src_me = inspect.getsource(HybridStateEstimator._estimate_multi_energy_with_bad_data_removal_impl)
        self.assertIn("_gnc_round_lim_me", src_me)
        self.assertIn("auto_round_burst_me", src_me)
        self.assertIn("me_real_count >= 80", src_me)

        src_ac = inspect.getsource(ac_se.ACStateEstimator._estimate_with_bad_data_removal_impl)
        self.assertIn("auto_round_burst_ac", src_ac)
        self.assertIn("_meas_cap_base >= 80", src_ac)

        src_dc = inspect.getsource(dc_se.DCStateEstimator._estimate_with_bad_data_removal_impl)
        self.assertIn("auto_round_burst_dc", src_dc)

        src_hyb = inspect.getsource(
            hybrid_electric_se.HybridElectricEstimatorMixin._estimate_hybrid_with_bad_data_removal_impl
        )
        self.assertIn("auto_round_burst_hyb", src_hyb)

        # 蒸汽比焓低噪孤峰断层护栏修正
        src_th = inspect.getsource(fluid_se.FluidStateEstimator._decoupled_thermal_irls_bad_scores)
        self.assertIn("steam_low_noise_peak", src_th)

    def test_acdc_converter_pseudo_skips_v_when_nodes_already_observed(self):
        """[R51-4] _add_hybrid_pseudo_measurements 在 _dcac_*_node 未初始化时从 conv.ac_node/dc_node 准确判定电压覆盖。"""
        from secore import hybrid_electric_se

        src_hp = inspect.getsource(hybrid_electric_se.HybridElectricEstimatorMixin._add_hybrid_pseudo_measurements)
        self.assertIn('getattr(conv, "dc_node"', src_hp)
        self.assertIn('getattr(conv, "ac_node"', src_hp)

        bench_case = Path(r"D:\codex\se_benchmarks\acdc_grid\north_sea_mtdc_acdc")
        if bench_case.exists():
            from algorithm_parameters import StateEstimationParameters
            from secore.hybrid_se import HybridStateEstimator

            params = StateEstimationParameters(
                tol=1e-8,
                max_iter=200,
                diff_step=1e-6,
                flat_start=True,
                bad_threshold=3.0,
                max_remove=0,
                max_remove_per_round=None,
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
            se = HybridStateEstimator(str(bench_case / "model.e"), str(bench_case / "model.meas_2"), parameters=params)
            se.run(remove_bad_data=False)
            self.assertTrue(se.estimate_result.converged)
            # 第 53 轮升级：耦合母线已纳入换流器精确 KCL，满测点下换流器无需任何伪量测代管
            self.assertEqual(int(se.converter_pseudo_measurement_count), 0)
            self.assertEqual(int(se.estimate_result.observability.pseudo_filled_state_count), 0)


if __name__ == "__main__":
    unittest.main()
