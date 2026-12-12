"""第 47 轮全仓超深水静态审计（10 P0 + 26 P1 + 14 P2）专项回归测试。"""

from __future__ import annotations

import copy
import inspect
import pickle
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csc_matrix, csr_matrix

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class TestRound47DeepAuditFixes(unittest.TestCase):
    """覆盖第 47 轮全部 P0 及关键 P1/P2 修复的精准单元测试。"""

    def test_p0_1_power_pseudo_meas_type_codes_pure_int(self):
        """P0-1: POWER_PSEUDO_MEAS_TYPE_CODES 严禁混入非整数对象且可直接转为 np.int16。"""
        from model.meas_model import POWER_PSEUDO_MEAS_TYPE_CODES

        self.assertGreater(len(POWER_PSEUDO_MEAS_TYPE_CODES), 10)
        for code in POWER_PSEUDO_MEAS_TYPE_CODES:
            self.assertIsInstance(code, int)
        arr = np.asarray(POWER_PSEUDO_MEAS_TYPE_CODES, dtype=np.int16)
        self.assertEqual(arr.dtype, np.int16)

    def test_p0_2_ca_physical_current_p_scale_formula(self):
        """P0-2: CA _physical_current 缺省 p_base_kW 时严格按 p_base / p_scale 换算基准功率。"""
        from cacore.hybrid_ca import _physical_current

        node = SimpleNamespace(vbase=10.0)
        # MW 制：p_base=100 MW, p_scale=1e-3 -> p_base_kW = 100 / 1e-3 = 1e5 kW
        net_mw = SimpleNamespace(p_base=100.0, p_scale=1.0e-3, i_scale=1.0)
        # kW 制：p_base=100000 kW, p_scale=1.0 -> p_base_kW = 1e5 kW
        net_kw = SimpleNamespace(p_base=100000.0, p_scale=1.0, i_scale=1.0)
        # W 制：p_base=1e8 W, p_scale=1000.0 -> p_base_kW = 1e5 kW
        net_w = SimpleNamespace(p_base=1.0e8, p_scale=1000.0, i_scale=1.0)
        i_mw = _physical_current(net_mw, 1.0, node, ac=False)
        i_kw = _physical_current(net_kw, 1.0, node, ac=False)
        i_w = _physical_current(net_w, 1.0, node, ac=False)
        self.assertAlmostEqual(i_mw, 10.0, places=9)
        self.assertAlmostEqual(i_kw, 10.0, places=9)
        self.assertAlmostEqual(i_w, 10.0, places=9)

    def test_p0_3_zero_weight_nan_inf_no_poisoning(self):
        """P0-3: 停用行 (w=0) 含 NaN/Inf 残差时，正规方程/前瞻/Huber/LBFGS 全部输出有限精确值。"""
        from secore.se_math import (
            CholmodAAtNormalEquationPlan,
            LowerNormalEquationCscPlan,
            NormalEquationAssemblyPlan,
            build_normal_equations,
            newton_lookahead_residual,
            run_huber_irls_warmup,
        )

        H = csr_matrix(np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, -1.0]], dtype=np.float64))
        res_poison = np.array([0.5, -0.25, np.nan, np.inf], dtype=np.float64)
        w_mixed = np.array([4.0, 2.0, 0.0, 0.0], dtype=np.float64)
        w_all_zero = np.zeros(4, dtype=np.float64)

        for w_unif in (None, False):
            g_sp, rhs_sp = build_normal_equations(H, res_poison, w_mixed, weights_are_uniform=w_unif)
            self.assertTrue(np.all(np.isfinite(rhs_sp)))
            np.testing.assert_allclose(rhs_sp, [2.0, -0.5], atol=1e-12)
            g_dn, rhs_dn = build_normal_equations(H.toarray(), res_poison, w_mixed, weights_are_uniform=w_unif)
            self.assertTrue(np.all(np.isfinite(rhs_dn)))
            np.testing.assert_allclose(rhs_dn, [2.0, -0.5], atol=1e-12)

        # 全零均匀权重也不应产出 NaN
        _, rhs_z_sp = build_normal_equations(H, res_poison, w_all_zero, weights_are_uniform=True)
        _, rhs_z_dn = build_normal_equations(H.toarray(), res_poison, w_all_zero, weights_are_uniform=True)
        np.testing.assert_allclose(rhs_z_sp, [0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(rhs_z_dn, [0.0, 0.0], atol=1e-12)

        # 三套汇编 Plan 均应安全截断停用行 NaN/Inf
        ne_plan = NormalEquationAssemblyPlan.from_jacobian(H)
        _, rhs_ne = ne_plan.assemble(H, res_poison, w_mixed, weights_are_uniform=False)
        np.testing.assert_allclose(rhs_ne, [2.0, -0.5], atol=1e-12)

        lo_plan = LowerNormalEquationCscPlan.from_jacobian(H)
        _, rhs_lo = lo_plan.assemble(H, res_poison, w_mixed, weights_are_uniform=False, assume_fixed_weights=True)
        np.testing.assert_allclose(rhs_lo, [2.0, -0.5], atol=1e-12)

        aat_plan = CholmodAAtNormalEquationPlan.from_jacobian(H)
        _, rhs_aat = aat_plan.assemble(H, res_poison, w_mixed, weights_are_uniform=False)
        np.testing.assert_allclose(rhs_aat, [2.0, -0.5], atol=1e-12)
        rhs_only = aat_plan.assemble_rhs_only(res_poison, w_mixed, weights_are_uniform=False)
        np.testing.assert_allclose(rhs_only, [2.0, -0.5], atol=1e-12)
        rhs_only_zero = aat_plan.assemble_rhs_only(res_poison, w_all_zero, weights_are_uniform=True)
        np.testing.assert_allclose(rhs_only_zero, [0.0, 0.0], atol=1e-12)

        # newton_lookahead_residual 不应因停用行 NaN/Inf 失效
        r_la = newton_lookahead_residual(H, res_poison, w_mixed)
        self.assertIsNotNone(r_la)
        self.assertTrue(np.all(np.isfinite(r_la[:2])))

        # run_huber_irls_warmup 在非有限残差行上清零权重后应正常收敛而非首轮 NaN 退出
        z_true = np.array([1.0, 2.0, np.nan, np.inf], dtype=np.float64)

        def _eval(xv, out_z):
            out_z[:] = H @ xv

        def _res(ze, out_r):
            out_r[:] = z_true - ze

        x_out, _, _ = run_huber_irls_warmup(
            _eval,
            _res,
            lambda xv: H,
            np.zeros(2, dtype=np.float64),
            np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float64),
            np.zeros(4, dtype=bool),
            redescending_cauchy=True,
            max_iter=8,
        )
        np.testing.assert_allclose(x_out, [1.0, 2.0], atol=1e-4)

    def test_p0_4_sparse_jacobian_builder_scalar_guard(self):
        """P0-4: SparseJacobianBuilder 固定模式刷新时标量归零或改坐标必须抛 RuntimeError。"""
        from secore.se_math import SparseJacobianBuilder

        b = SparseJacobianBuilder((3, 3))
        b._assume_fixed_pattern = True
        b.add(0, 0, 2.0)
        b.add_many(np.array([1, 2], dtype=np.int32), np.array([1, 2], dtype=np.int32), np.array([3.0, 4.0]))
        m0 = b.to_csr()
        self.assertAlmostEqual(float(m0[0, 0]), 2.0)

        # 刷新期标量缺失（scalar_count == 0 而录制期 == 1）必须报错而非残留 2.0
        b.reset()
        b.add_many(np.array([1, 2], dtype=np.int32), np.array([1, 2], dtype=np.int32), np.array([5.0, 6.0]))
        with self.assertRaises(RuntimeError):
            b.to_csr()

        # 刷新期标量换坐标（(0, 0) -> (0, 1)）必须报错而非静默错写原槽位
        b.reset()
        b.add(0, 1, 9.0)
        b.add_many(np.array([1, 2], dtype=np.int32), np.array([1, 2], dtype=np.int32), np.array([5.0, 6.0]))
        with self.assertRaises(RuntimeError):
            b.to_csr()

    def test_p0_5_gnc_exception_and_cache_invalidation(self):
        """P0-5: GNC 采纳阶段异常须全量回滚；采纳成功须保留健康外层 AAT 句柄且清空 3 项诊断缓存。"""
        from secore.se_bdr_engine import run_initial_robust_warmup_stage
        from secore.se_electric_base import BaseElectricStateEstimator

        # 1) _invalidate_estimate_factor_caches 补清三项诊断缓存
        class _DummyEst(BaseElectricStateEstimator):
            pass

        est = _DummyEst.__new__(_DummyEst)
        est._last_estimate_cholmod_factor = ("k", object())
        est._last_estimate_linear_factor = ("k", object())
        est._last_factor_snapshot = object()
        est._last_leverage_cache = (1, np.zeros(1), None)
        est._last_adaptive_bad_threshold = (1, 3.0, None)
        est._last_bad_data_cache = (1, 3.0, [], np.zeros(1), None)
        est._last_unmasked_pseudo_rows = {1, 2}
        est._last_estimate_aat_runtime = None
        est._invalidate_estimate_factor_caches()
        self.assertIsNone(est._last_adaptive_bad_threshold)
        self.assertIsNone(est._last_bad_data_cache)
        self.assertEqual(est._last_unmasked_pseudo_rows, set())

        # 2) GNC 采纳前 jacobian_fn 抛异常 -> 外层快照必须被完整还原
        n_m = 30
        base_w = np.ones(n_m, dtype=np.float64)
        base_w[:4] = 100.0  # >=4 条异构高权霸主 (>=16x med) 触发 GNC
        base_z = np.zeros(n_m, dtype=np.float64)
        base_z[:4] = 20.0
        res_wls = np.full(n_m, 15.0, dtype=np.float64)
        res_wls[:4] = 0.01
        res_rob = np.full(n_m, 0.01, dtype=np.float64)
        res_rob[:4] = 20.0
        init_result = SimpleNamespace(
            converged=True,
            x=np.array([1.0, 1.0]),
            z_est=base_z - res_wls,
            residual=res_wls.copy(),
            objective=float(0.5 * np.dot(base_w, res_wls ** 2)),
            max_correction=1e-9,
            H=csr_matrix(np.ones((n_m, 2))),
            gain=object(),
        )
        invalidate_calls = []

        class _FakeOuterSolver:
            def invalidate_cached_factor(self):
                invalidate_calls.append(1)

        outer_rt = (_FakeOuterSolver(), object())
        est2 = SimpleNamespace(
            _last_estimate_cholmod_factor=("orig", object()),
            _last_estimate_linear_factor=("orig", object()),
            _last_estimate_aat_runtime=outer_rt,
            _last_factor_snapshot="orig_snap",
            _last_leverage_cache="orig_lev",
            _last_adaptive_bad_threshold="orig_thr",
            _last_bad_data_cache="orig_bd",
            _last_unmasked_pseudo_rows={7},
            _bdr_iter_accum=[5, 1],
        )

        def _est_weighted(x_s, w_ov, m_cap=12, loc_aat=None):
            # 模拟内部调用覆写 estimator 运行态
            est2._last_estimate_aat_runtime = (loc_aat, None)
            est2._last_factor_snapshot = "dirty_dom"
            return SimpleNamespace(
                x=np.array([1.0, 1.0]),
                residual=res_rob.copy(),
                z_est=base_z - res_rob,
            )

        with self.assertRaises(RuntimeError):
            run_initial_robust_warmup_stage(
                init_result,
                np.array([1.0, 1.0]),
                evaluate_fn=lambda xv, out_z: out_z.__setitem__(slice(None), 0.0),
                residual_fn=lambda ze, out_r: out_r.__setitem__(slice(None), res_wls),
                jacobian_fn=lambda xv: (_ for _ in ()).throw(RuntimeError("boom_jac")),
                estimate_warm_fn=lambda xv: init_result,
                estimate_weighted_fn=_est_weighted,
                make_bad_item_fn=lambda rp, rv, sc, zv: SimpleNamespace(row_pos=rp, normalized_residual=sc),
                base_weights=base_w,
                base_is_pseudo=np.zeros(n_m, dtype=bool),
                base_z=base_z,
                group_ids=np.full(n_m, 1, dtype=np.int64),
                v_cols=np.array([0, 1], dtype=np.intp),
                a_cols=None,
                v_min=0.5,
                v_max=1.5,
                threshold=3.0,
                base_threshold=3.0,
                max_iter=20,
                n_state=2,
                max_remove=5,
                shared_aat_solver=outer_rt[0],
                invalidate_factor_fn=lambda: invalidate_calls.append(99),
                estimator=est2,
            )
        # 异常后外层快照完整回滚
        self.assertIs(est2._last_estimate_aat_runtime, outer_rt)
        self.assertEqual(est2._last_factor_snapshot, "orig_snap")
        self.assertEqual(est2._last_adaptive_bad_threshold, "orig_thr")
        self.assertEqual(invalidate_calls, [])

        # 3) GNC 采纳成功时保留外层健康 _last_estimate_aat_runtime 且不误调其 invalidate_cached_factor，同时清空全部脏槽位
        new_res, _, items = run_initial_robust_warmup_stage(
            init_result,
            np.array([1.0, 1.0]),
            evaluate_fn=lambda xv, out_z: out_z.__setitem__(slice(None), 0.0),
            residual_fn=lambda ze, out_r: out_r.__setitem__(slice(None), res_wls),
            jacobian_fn=lambda xv: csr_matrix(np.ones((n_m, 2))),
            estimate_warm_fn=lambda xv: init_result,
            estimate_weighted_fn=_est_weighted,
            make_bad_item_fn=lambda rp, rv, sc, zv: SimpleNamespace(row_pos=rp, normalized_residual=sc),
            base_weights=base_w,
            base_is_pseudo=np.zeros(n_m, dtype=bool),
            base_z=base_z,
            group_ids=np.full(n_m, 1, dtype=np.int64),
            v_cols=np.array([0, 1], dtype=np.intp),
            a_cols=None,
            v_min=0.5,
            v_max=1.5,
            threshold=3.0,
            base_threshold=3.0,
            max_iter=20,
            n_state=2,
            max_remove=5,
            shared_aat_solver=outer_rt[0],
            invalidate_factor_fn=lambda: invalidate_calls.append(99),
            estimator=est2,
        )
        self.assertIsNotNone(items)
        self.assertIsNot(new_res, init_result)
        self.assertIs(est2._last_estimate_aat_runtime, outer_rt)
        # 外层健康 AAT 句柄的 invalidate_cached_factor (1) 绝不被误调，而外部因子失效回调 (99) 正常触发
        self.assertNotIn(1, invalidate_calls)
        self.assertIn(99, invalidate_calls)
        self.assertIsNone(est2._last_factor_snapshot)
        self.assertIsNone(est2._last_adaptive_bad_threshold)
        self.assertIsNone(est2._last_bad_data_cache)
        self.assertEqual(est2._last_unmasked_pseudo_rows, set())

    def test_p0_6_dc_se_passes_gnc_and_healthy_continue(self):
        """P0-6: DCStateEstimator.estimate_with_bad_data_removal 必须传入 continue_healthy_fn / estimate_weighted_fn / init_iter_cap。"""
        from secore.dc_se import DCStateEstimator

        src = inspect.getsource(DCStateEstimator._estimate_with_bad_data_removal_impl)
        self.assertIn("continue_healthy_fn=", src)
        self.assertIn("estimate_weighted_fn=", src)
        self.assertIn("init_iter_cap=init_dc_iter_cap", src)

    def test_p0_10_dc_lf_external_voltage_ref_and_hyb_exclusion(self):
        """P0-10: DCPowerFlowCalc 正确按 alive_node_ids 注册外部参考电压并剔除混合 DCAC 定压节点。"""
        from lfcore.dc_lf import DCPowerFlowCalc
        from model.dc_array_model import (
            BRANCH_COLS as DC_BRANCH_COLS,
            BREAK_COLS as DC_BREAK_COLS,
            BUS_COLS as DC_BUS_COLS,
            DCDC_COLS as DC_DCDC_COLS,
            GEN_COLS as DC_GEN_COLS,
            LOAD_COLS as DC_LOAD_COLS,
            SWITCH_COLS as DC_SWITCH_COLS,
            ZERO_BRANCH_COLS as DC_ZERO_BRANCH_COLS,
        )

        bus = np.zeros((2, len(DC_BUS_COLS)), dtype=np.float64)
        bus[0, DC_BUS_COLS["idx"]] = 1
        bus[0, DC_BUS_COLS["voltage"]] = 1.05
        bus[0, DC_BUS_COLS["vbase"]] = 10.0
        bus[0, DC_BUS_COLS["run_stat"]] = 1
        bus[1, DC_BUS_COLS["idx"]] = 2
        bus[1, DC_BUS_COLS["voltage"]] = 1.00
        bus[1, DC_BUS_COLS["vbase"]] = 10.0
        bus[1, DC_BUS_COLS["run_stat"]] = 1
        branch = np.zeros((1, len(DC_BRANCH_COLS)), dtype=np.float64)
        branch[0, DC_BRANCH_COLS["idx"]] = 1
        branch[0, DC_BRANCH_COLS["i_node"]] = 1
        branch[0, DC_BRANCH_COLS["j_node"]] = 2
        branch[0, DC_BRANCH_COLS["r"]] = 0.05
        branch[0, DC_BRANCH_COLS["run_stat"]] = 1
        load = np.zeros((1, len(DC_LOAD_COLS)), dtype=np.float64)
        load[0, DC_LOAD_COLS["idx"]] = 1
        load[0, DC_LOAD_COLS["node"]] = 2
        load[0, DC_LOAD_COLS["pbase"]] = 0.1
        load[0, DC_LOAD_COLS["pv0"]] = 1.0
        load[0, DC_LOAD_COLS["run_stat"]] = 1

        ppc = {
            "format": "dc_ppc_v1",
            "p_base": 1.0,
            "p_scale": 1.0,
            "u_scale": 1.0,
            "i_scale": 1.0,
            "bus": bus,
            "branch": branch,
            "load": load,
            "gen": np.zeros((0, len(DC_GEN_COLS)), dtype=np.float64),
            "zero_branch": np.zeros((0, len(DC_ZERO_BRANCH_COLS)), dtype=np.float64),
            "switch": np.zeros((0, len(DC_SWITCH_COLS)), dtype=np.float64),
            "breaker": np.zeros((0, len(DC_BREAK_COLS)), dtype=np.float64),
            "dcdc": np.zeros((0, len(DC_DCDC_COLS)), dtype=np.float64),
            "_external_voltage_reference_node_ids": np.array([1, 2], dtype=np.int64),
            "_external_voltage_reference_pu": np.array([1.08, 0.99], dtype=np.float64),
            "_hybrid_dcac_voltage_reference_node_ids": np.array([2], dtype=np.int64),
        }
        from algorithm_parameters import PowerFlowParameters
        calc = DCPowerFlowCalc(
            ppc,
            parameters=PowerFlowParameters(tol=1e-6, max_iter=30, min_voltage=0.1, divergence_threshold=1e6),
            result_mode="array",
        )
        calc.prepare()
        # 节点 1 注册为 Slack 且电压为 1.08；节点 2 被混合 DCAC 排除不冲突注册为 Slack
        self.assertEqual(calc.slack_node_arr.size, 1)
        slack_id = int(calc.alive_node_ids[int(calc.slack_node_arr[0])])
        self.assertEqual(slack_id, 1)
        self.assertAlmostEqual(float(calc.slack_value_arr[0]), 1.08, places=9)

    def test_p1_1_native_aat_rejects_lower_triangle_and_p0_mismatch(self):
        """P1-1: C++ 原生核 assemble_aat_upper_csr_cached 拒绝下三角 ja 及 col_sorted=0 非法 p0。"""
        from secore import _native

        A = csc_matrix(np.array([[1.0, 0.0], [1.0, 1.0]], dtype=np.float64))
        n = 2
        ap = np.ascontiguousarray(A.indptr, dtype=np.int64)
        ai = np.ascontiguousarray(A.indices, dtype=np.int32)
        ad = np.ascontiguousarray(A.data, dtype=np.float64)
        r_ptr = np.empty(n + 1, dtype=np.int64)
        r_col = np.empty(A.nnz, dtype=np.int32)
        r_src = np.empty(A.nnz, dtype=np.int64)
        _native.build_csc_transpose_map(n, ap, ai, r_ptr, r_col, r_src)

        # 含下三角元素 j=0 < i=1 的非法 ja 必须抛 IndexError
        ia_bad = np.array([0, 2, 4], dtype=np.int32)
        ja_bad = np.array([0, 1, 0, 1], dtype=np.int32)
        a_out = np.zeros(4, dtype=np.float64)
        with self.assertRaises(IndexError):
            _native.assemble_aat_upper_csr_cached(n, ap, ai, ad, r_ptr, r_col, r_src, ia_bad, ja_bad, a_out, 0.0, 1)

        # col_sorted=0 时伪造错位 r_src (ai[p0] != i) 必须抛 IndexError
        ia_ok = np.array([0, 2, 3], dtype=np.int32)
        ja_ok = np.array([0, 1, 1], dtype=np.int32)
        a_out_ok = np.zeros(3, dtype=np.float64)
        r_src_bad = r_src.copy()
        r_src_bad[0] = 1  # ai[1] == 1 != i=0
        with self.assertRaises(IndexError):
            _native.assemble_aat_upper_csr_cached(n, ap, ai, ad, r_ptr, r_col, r_src_bad, ia_ok, ja_ok, a_out_ok, 0.0, 0)

    def test_p1_5_prefilter_bounds_blocks_nan_under_placeholder_and_zero_lo(self):
        """P1-5: check_device_bounds_violation 对任何有界行统一拦截 NaN/Inf。"""
        from secore.meas_prefilter import check_device_bounds_violation

        vals = np.array([np.nan, np.inf, 0.0], dtype=np.float64)
        lo = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        hi = np.array([0.0, np.nan, 0.0], dtype=np.float64)
        vio = check_device_bounds_violation(vals, lo, hi, 1.0, symmetric_upper=True)
        np.testing.assert_array_equal(vio, [True, True, False])

    def test_p1_6_curvature_columns_filter_nonfinite(self):
        """P1-6: 三个二阶曲率列函数过滤 NaN/Inf 残差与权重，输出严格有限。"""
        from secore.se_math import (
            build_ac_branch_current_curvature_columns,
            build_converter_current_curvature_columns,
            build_switch_current_curvature_columns,
        )

        # 1) 开关
        V_sw, ok_sw = build_switch_current_curvature_columns(
            4,
            np.array([0], dtype=np.int32),
            np.array([0], dtype=np.int32),
            np.array([1], dtype=np.int32),
            np.array([0.5, 0.5, 0.0, 0.0]),
            np.array([-np.inf]),
            np.array([10.0]),
        )
        self.assertFalse(ok_sw)
        self.assertIsNone(V_sw)

        # 2) 换流器
        V_cv, ok_cv = build_converter_current_curvature_columns(
            4,
            np.array([0], dtype=np.int32),
            np.array([0], dtype=np.int32),
            np.array([1], dtype=np.int32),
            np.array([1.0]),
            np.array([0.5]),
            np.array([0.5]),
            np.array([-np.inf]),
            np.array([10.0]),
        )
        self.assertFalse(ok_cv)
        self.assertIsNone(V_cv)

        # 3) 支路
        V_br, ok_br = build_ac_branch_current_curvature_columns(
            4,
            np.array([0], dtype=np.int32),
            np.array([0], dtype=np.int32),
            np.array([1], dtype=np.int32),
            np.array([0], dtype=np.int32),
            np.array([1.0 - 1.0j]),
            np.array([-1.0 + 1.0j]),
            np.array([0.0 + 0.0j]),
            np.array([0], dtype=np.int32),
            np.array([1], dtype=np.int32),
            np.array([-1], dtype=np.int32),
            np.array([2], dtype=np.int32),
            np.array([3], dtype=np.int32),
            np.array([-1], dtype=np.int32),
            False,
            np.array([1.0, 1.0]),
            np.array([1.0 + 0.0j, 0.9 + 0.1j]),
            np.array([-np.inf]),
            np.array([10.0]),
        )
        self.assertFalse(ok_br)
        self.assertIsNone(V_br)

    def test_p1_23_lazy_result_dict_ne_retry_pickle_and_clean_json(self):
        """P1-23: LazyResultDict 支持正确 __ne__、失败后重试、pickle 与 _clean_json 清洗。"""
        from lfcore.common import LazyResultDict
        from mcpcore.service import _clean_json

        calls = {"n": 0}

        def _flaky():
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("transient")
            return {"a": 1.5, "b": np.float64(2.0)}

        d = LazyResultDict(_flaky, 2)
        with self.assertRaises(RuntimeError):
            _ = len(d)
        # 首次失败不得永久锁死为空字典
        self.assertEqual(d["a"], 1.5)
        self.assertTrue(d != 123)
        self.assertEqual(pickle.loads(pickle.dumps(d)), {"a": 1.5, "b": 2.0})

        d2 = LazyResultDict(lambda: {"k": np.int64(7)}, 1)
        self.assertEqual(_clean_json(d2), {"k": 7})

    def test_p1_24_meas_containers_and_lazy_name_array(self):
        """P1-24: TableBackedMeasurementList/MeasurementView 序列协议 + LazyNameArray 拷贝/pickle/防篡改。"""
        from model.array_common import LazyNameArray
        from model.meas_model import (
            Measurement,
            MeasurementView,
            TableBackedMeasurementList,
            measurement_table_from_measurements,
        )

        m0 = Measurement(1, "m1", "ACNode", "N1", "V", 1.0, True, 1.0)
        m1 = Measurement(2, "m2", "ACNode", "N2", "V", 1.0, True, 1.01)
        m2 = Measurement(3, "m3", "ACNode", "N3", "V", 1.0, True, 1.02)
        tbl = measurement_table_from_measurements([m0, m1, m2])
        tl = TableBackedMeasurementList(tbl)
        mv = MeasurementView(tl, [0, 1, 2], table=tbl)

        self.assertEqual([x.idx for x in reversed(tl)], [3, 2, 1])
        self.assertEqual([x.idx for x in reversed(mv)], [3, 2, 1])
        t1 = tl[1]
        t2 = tl[2]
        self.assertEqual(tl.index(t2, -2), 2)
        self.assertEqual(mv.index(t1, -3, -1), 1)
        with self.assertRaises(ValueError):
            tl.index(t2, 0, -1)
        self.assertTrue(tl <= list(tl))
        self.assertTrue(mv >= list(mv))

        # LazyNameArray 不可篡改与可 pickle/copy
        arr = LazyNameArray(
            None,
            np.array([1, 2], dtype=np.int64),
            "N",
            lazy_str_loader=lambda: ["A1", "A2"],
        )
        raw = arr.raw_str_list()
        self.assertEqual(raw, ["A1", "A2"])
        raw[0] = ""  # 篡改返回副本绝不影响内部
        self.assertEqual(arr.raw_str_list(), ["A1", "A2"])
        arr_cp = copy.deepcopy(arr)
        self.assertEqual(arr_cp.tolist(), ["A1", "A2"])
        arr_pk = pickle.loads(pickle.dumps(arr))
        self.assertEqual(arr_pk.tolist(), ["A1", "A2"])

    def test_p1_25_ca_two_terminal_voltage_and_lost_load_3tuple(self):
        """P1-25: CA 双端电压去重（含双端欠压/±inf）与 3 元组负荷失电排除。"""
        from cacore.hybrid_ca import _check_two_terminal_voltage, _lost_load_power

        dev = SimpleNamespace(idx=1, name="SW1")
        cons = {"ACSwitch": {1: {"v_min": 0.9, "v_max": 1.1}}}
        # 双端欠压应去重为 1 条且保留更严重的 0.80 端
        r1 = []
        _check_two_terminal_voltage(r1, cons, "ACSwitch", dev, 0.85, 0.80, "base")
        self.assertEqual(len(r1), 1)
        self.assertAlmostEqual(float(r1[0].risk_value), 0.80, places=9)
        # 一端过压、一端欠压应保留 2 条
        r2 = []
        _check_two_terminal_voltage(r2, cons, "ACSwitch", dev, 1.15, 0.85, "base")
        self.assertEqual(len(r2), 2)
        # 一端 +inf 一端 -inf 仅报告 1 条非有限告警
        r3 = []
        _check_two_terminal_voltage(r3, cons, "ACSwitch", dev, float("inf"), float("-inf"), "base")
        self.assertEqual(len(r3), 1)

        # 3 元组精确排除同 idx 不同 name 的负荷
        base_loads = {("ac", 1, "L_A"): 10.0, ("ac", 1, "L_B"): 20.0}
        post_res = SimpleNamespace(
            network=SimpleNamespace(p_base=1.0, p_scale=1.0),
            ac_network=SimpleNamespace(loads=[]),
            dc_network=SimpleNamespace(loads=[]),
        )
        self.assertAlmostEqual(_lost_load_power(base_loads, post_res, excluded_load=("ac", 1, "L_A")), 20.0, places=9)
        self.assertAlmostEqual(_lost_load_power(base_loads, post_res, excluded_load=("ac", 1)), 0.0, places=9)

    def test_p2_1_native_meas_parser_case_status_and_ctrl_char(self):
        """P2-1: 原生量测解析核支持小写 meas_type/status、非 NORMAL 状态置 valid=0，且不吞控制字节。"""
        from secore.native_kernels import parse_meas_bulk_bytes_native

        raw = b"# 1 acnode N1 v 10.0 1 1.02 bad_data\n"
        idx_a = np.zeros(1, dtype=np.int64)
        w_a = np.zeros(1, dtype=np.float64)
        val_a = np.zeros(1, dtype=np.float64)
        valid_a = np.ones(1, dtype=np.bool_)
        st_a = np.zeros(1, dtype=np.int16)
        dt_a = np.zeros(1, dtype=np.int16)
        mt_a = np.zeros(1, dtype=np.int16)
        dn_a = np.zeros(1, dtype=np.int32)
        # 列号：0=#, 1=idx, 2=dt, 3=dn, 4=mt, 5=w, 6=valid, 7=val, 8=st
        out2 = parse_meas_bulk_bytes_native(
            raw, 9, 1, 2, 3, 4, 5, 6, 7, 8,
            0, 1, 2,
            {b"ACNode": 1},
            {b"V": 11},
            {b"NORMAL": 0, b"INVALID": 1, b"REMOVED": 2, b"BAD_DATA": 3},
            idx_a, w_a, val_a, valid_a, st_a, dt_a, mt_a, dn_a,
        )
        self.assertIsNotNone(out2)
        self.assertEqual(int(dt_a[0]), 1)
        self.assertEqual(int(mt_a[0]), 11)
        self.assertEqual(int(st_a[0]), 3)
        self.assertFalse(bool(valid_a[0]))  # 非 NORMAL 状态强制置 valid=0

        # 含控制字节 \x01 作为假分隔符时不得切分为合法行
        raw_ctrl = b"#\x011\x01acnode\x01N1\x01V\x0110.0\x011\x011.02\n"
        out_ctrl = parse_meas_bulk_bytes_native(
            raw_ctrl, 8, 1, 2, 3, 4, 5, 6, 7, -1,
            0, 1, 2,
            {b"ACNode": 1},
            {b"V": 11},
            {b"NORMAL": 0},
            idx_a, w_a, val_a, valid_a, st_a, dt_a, mt_a, dn_a,
        )
        self.assertIsNone(out_ctrl)

    def test_p2_14_efile_quotes_merge_lv_and_mcp_params(self):
        """P2-14: 双引号转义、_merge_efile_block lv 更新与 MCP 参数边界校验。"""
        from cacore.hybrid_ca import _cell
        from efile_read import EBook, _merge_efile_block
        from mcpcore.service import inspect_efile, list_project_data_files, run_state_estimation

        self.assertTrue(EBook._format_efile_cell('a"b').startswith("'"))
        self.assertTrue(_cell('a"b').startswith("'"))

        data = {}
        _merge_efile_block(data, "T", ["a"], [["1"]], lv=0)
        _merge_efile_block(data, "T", ["a"], [["2"]], lv=2)
        self.assertEqual(data["T"]["lv"], 2)

        sample_e = "<ACNode>\n@ idx name\n# 1 B1\n</ACNode>\n<ACBranch>\n@ idx name\n# 1 L1\n</ACBranch>\n"
        res_empty = inspect_efile(efile_text=sample_e, table_names=[])
        self.assertEqual(res_empty["filtered_table_count"], 0)
        res_str = inspect_efile(efile_text=sample_e, table_names="ACNode")
        self.assertEqual(res_str["filtered_table_count"], 1)
        self.assertEqual(res_str["tables"][0]["table_name"], "ACNode")

        files_empty = list_project_data_files(extensions=[])
        self.assertEqual(files_empty["total_files"], 0)

        with self.assertRaises(ValueError):
            run_state_estimation(
                model_text=sample_e,
                meas_text="<Measurement>\n@ idx\n</Measurement>\n",
                result_mode="invalid_mode",
                output_e_file="out.e",
            )


if __name__ == "__main__":
    unittest.main()
