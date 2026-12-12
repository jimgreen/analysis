"""第 46 轮全仓超深水静态审计专项回归测试。

覆盖本轮修复的 2 项 P0 + 18 项 P1 + 10 项 P2 核心与横向同源回归场景。
"""

import copy
import pickle
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.sparse import csc_matrix, csr_matrix

from cacore.hybrid_ca import collect_limit_risks
from efile_read import _class_factory, _row_class_factory, _safe_float_cell, _safe_int_cell
from lfcore.common import LazyResultDict
from lfcore.hybrid_lf import (
    _AC_SKIPPED_OBJECT_ATTRS,
    _PpcACNodeList,
    _PpcDCNodeList,
    _zero_skipped_object_side,
)
from mcpcore import service as mcp_service
from model.array_common import LazyNameArray
from model.meas_array_model import build_meas_ppc_from_e_file
from model.meas_model import (
    Measurement,
    MeasurementTable,
    MeasurementView,
    TableBackedMeasurementList,
    measurement_table_from_measurements,
)
from model.meas_type import DEVICE_TYPE_ACNode, DEVICE_TYPE_DCBranch, lookup_device_type_code
from model.topology import _object_operational_island_ids
from secore import _native
from secore.native_kernels import is_native_kernels_available
from secore.meas_prefilter import (
    check_device_bounds_violation,
    build_hybrid_dcac_device_limits_lookup,
    prefilter_multi_energy_coupling_measurements,
)
from secore.se_bdr_engine import (
    ensure_usable_aat_solver,
    run_initial_robust_warmup_stage,
)
from secore.se_math import (
    CholmodAAtNormalEquationSolver,
    compute_adaptive_bad_threshold,
    decorrelate_bad_data_candidates_one_step,
    run_huber_irls_warmup,
    screen_huber_warmup_outliers,
    solve_woodbury_after_row_removal,
    unmask_pseudo_paired_gross_errors,
    update_leverage_after_row_removal,
    update_leverage_after_batch_removal,
)


class _DummyResult:
    def __init__(self, x, residual, z_est, H=None, *, converged=False, objective=100.0):
        self.x = np.asarray(x, dtype=np.float64)
        self.residual = np.asarray(residual, dtype=np.float64)
        self.z_est = np.asarray(z_est, dtype=np.float64)
        self.H = H if H is not None else csr_matrix((self.residual.size, self.x.size), dtype=np.float64)
        self.converged = converged
        self.objective = float(objective)
        self.max_correction = 1e-9
        self.residual_inf = float(np.max(np.abs(self.residual))) if self.residual.size else 0.0
        self.gain = object()
        self._coarse_stopped = True
        self._iter_capped = True
        self._factor_deferred = True
        self._undamped_spd_failed = True
        self._final_lm_damping = 1e-2
        self._robust_reweighted_converged = True
        self._curv_stall_exited = True


class TestRound46DeepAuditFixes(unittest.TestCase):
    # ------------------------------------------------------------------
    # P0-1 & P1-1 & P2-8: GNC 事务回滚、克隆标志清零与 AAT 句柄刷新
    # ------------------------------------------------------------------
    def test_p0_1_gnc_rejected_restores_runtime_and_iter_accum(self):
        """GNC Cauchy-IRLS 显影未采纳时，不得残留已释放局部 solver 或破坏原初算因子与迭代计数。"""
        n_meas = 32
        base_w = np.full(n_meas, 10.0, dtype=np.float64)
        base_w[:4] = 5000.0  # 构造 >=4 条且 >=16x 异构高权触发 GNC
        base_is_pseudo = np.zeros(n_meas, dtype=bool)
        group_ids = np.full(n_meas, 12, dtype=np.int64)
        res0 = np.full(n_meas, 4.0, dtype=np.float64)
        res0[:4] = 0.05
        x0 = np.ones(4, dtype=np.float64)
        orig_res = _DummyResult(x0, res0, np.zeros(n_meas), converged=False, objective=200.0)

        healthy_solver = CholmodAAtNormalEquationSolver(assume_fixed_pattern=True)
        healthy_plan = object()
        fake_factor = SimpleNamespace(_closed=False, _factorized=True, _numeric_version=7)
        est = SimpleNamespace(
            _last_estimate_aat_runtime=(healthy_solver, healthy_plan),
            _last_estimate_cholmod_factor=(id(orig_res), fake_factor),
            _last_estimate_linear_factor=(id(orig_res), fake_factor),
            _last_factor_snapshot=SimpleNamespace(factor=fake_factor),
            _last_leverage_cache=(id(orig_res), np.zeros(n_meas), fake_factor),
            _bdr_iter_accum=[12, 1],
            _bdr_bucket_scale_memory={1: 1.5},
        )

        def _fake_est_weighted(x_seed, w_ov, m_cap=12, loc_aat=None):
            # 模拟 finalize_estimate_result 将局部 _dom_aat_solver 覆写进 estimator
            est._last_estimate_aat_runtime = (loc_aat, "dirty_plan")
            est._last_estimate_cholmod_factor = None
            est._bdr_iter_accum[0] += 5
            est._bdr_iter_accum[1] += 1
            # 返回较差残差以触发未采纳路径
            return _DummyResult(x_seed, res0 * 1.2, np.zeros(n_meas), converged=False, objective=300.0)

        out_res, _, items = run_initial_robust_warmup_stage(
            orig_res,
            x0,
            evaluate_fn=lambda xv, out_z: out_z.fill(0.0),
            residual_fn=lambda ze, out_r: out_r.__setitem__(slice(None), res0),
            jacobian_fn=lambda xv: csr_matrix((n_meas, 4), dtype=np.float64),
            estimate_warm_fn=lambda x_seed: _DummyResult(x_seed, res0 * 2.0, np.zeros(n_meas), objective=999.0),
            make_bad_item_fn=lambda rp, rv, scv, zv: (rp, rv, scv, zv),
            base_weights=base_w,
            base_is_pseudo=base_is_pseudo,
            base_z=res0.copy(),
            group_ids=group_ids,
            v_cols=np.arange(4, dtype=np.intp),
            a_cols=np.empty(0, dtype=np.intp),
            v_min=0.5,
            v_max=1.5,
            threshold=3.0,
            base_threshold=3.0,
            max_iter=20,
            n_state=4,
            max_remove=5,
            severe_init_state=False,
            allow_coarse_skip=True,
            shared_aat_solver=healthy_solver,
            estimate_weighted_fn=_fake_est_weighted,
            estimator=est,
        )
        self.assertIsNone(items)
        self.assertIs(out_res, orig_res)
        self.assertIs(est._last_estimate_aat_runtime[0], healthy_solver)
        self.assertIs(est._last_estimate_aat_runtime[1], healthy_plan)
        self.assertIsNotNone(est._last_estimate_cholmod_factor)
        self.assertEqual(est._bdr_iter_accum, [12, 1])

    def test_p1_1_gnc_adopted_clones_result_and_resets_all_flags(self):
        """GNC 采纳交接时必须返回新 EstimateResult 且复位全部 7 项诊断标志，不原地变异原对象。"""
        n_meas = 32
        base_w = np.full(n_meas, 10.0, dtype=np.float64)
        base_w[:4] = 5000.0
        base_is_pseudo = np.zeros(n_meas, dtype=bool)
        group_ids = np.full(n_meas, 12, dtype=np.int64)
        res0 = np.full(n_meas, 4.0, dtype=np.float64)
        res0[:4] = 0.02
        res_clean = np.full(n_meas, 0.02, dtype=np.float64)
        res_clean[0] = 20.0  # 霸主真凶显影
        x0 = np.ones(4, dtype=np.float64)
        orig_res = _DummyResult(x0, res0, np.zeros(n_meas), converged=True, objective=200.0)

        healthy_solver = CholmodAAtNormalEquationSolver(assume_fixed_pattern=True)
        est = SimpleNamespace(
            _last_estimate_aat_runtime=(healthy_solver, "plan0"),
            _last_estimate_cholmod_factor=(id(orig_res), SimpleNamespace(_closed=False, _factorized=True)),
            _last_estimate_linear_factor=None,
            _last_factor_snapshot=None,
            _last_leverage_cache=None,
            _bdr_iter_accum=[4, 1],
        )
        invalidated = []

        def _fake_est_weighted(x_seed, w_ov, m_cap=12, loc_aat=None):
            est._last_estimate_aat_runtime = (loc_aat, "dirty_plan")
            return _DummyResult(x_seed, res_clean, np.zeros(n_meas), converged=True, objective=1.0)

        out_res, _, items = run_initial_robust_warmup_stage(
            orig_res,
            x0,
            evaluate_fn=lambda xv, out_z: out_z.fill(0.0),
            residual_fn=lambda ze, out_r: out_r.__setitem__(slice(None), res0),
            jacobian_fn=lambda xv: csr_matrix((n_meas, 4), dtype=np.float64),
            estimate_warm_fn=lambda x_seed: _DummyResult(x_seed, res0, np.zeros(n_meas)),
            make_bad_item_fn=lambda rp, rv, scv, zv: (rp, rv, scv, zv),
            base_weights=base_w,
            base_is_pseudo=base_is_pseudo,
            base_z=res0.copy(),
            group_ids=group_ids,
            v_cols=np.arange(4, dtype=np.intp),
            a_cols=np.empty(0, dtype=np.intp),
            v_min=0.5,
            v_max=1.5,
            threshold=3.0,
            base_threshold=3.0,
            max_iter=20,
            n_state=4,
            max_remove=5,
            shared_aat_solver=healthy_solver,
            invalidate_factor_fn=lambda: invalidated.append(True),
            estimate_weighted_fn=_fake_est_weighted,
            estimator=est,
        )
        self.assertIsNotNone(items)
        self.assertIsNot(out_res, orig_res)
        self.assertTrue(orig_res.converged)  # 原对象未被原地污染
        self.assertFalse(out_res.converged)
        self.assertEqual(out_res.max_correction, float("inf"))
        self.assertFalse(out_res._coarse_stopped)
        self.assertFalse(out_res._iter_capped)
        self.assertFalse(out_res._factor_deferred)
        self.assertFalse(out_res._undamped_spd_failed)
        self.assertEqual(out_res._final_lm_damping, 0.0)
        self.assertFalse(out_res._robust_reweighted_converged)
        self.assertFalse(out_res._curv_stall_exited)
        self.assertIs(est._last_estimate_aat_runtime[0], healthy_solver)
        self.assertTrue(invalidated)

    def test_p2_8_ensure_usable_aat_solver_syncs_estimator_runtime(self):
        dead = SimpleNamespace(has_usable_backend=lambda: False)
        est = SimpleNamespace(_last_estimate_aat_runtime=(dead, "plan_x"))
        rebuilt = ensure_usable_aat_solver(dead, assume_fixed_pattern=True, estimator=est, plan="plan_x")
        self.assertIsNot(rebuilt, dead)
        self.assertIs(est._last_estimate_aat_runtime[0], rebuilt)
        self.assertEqual(est._last_estimate_aat_runtime[1], "plan_x")

    # ------------------------------------------------------------------
    # P0-2 & P2-1: C++17 原生核边界与 Cholesky 填充闭包校验
    # ------------------------------------------------------------------
    def test_p0_2_and_p2_1_native_bounds_and_closure_checks(self):
        # 1) assemble_aat_upper_csr: n > 0 且 ia[0] != 0 必须抛出 ValueError
        A = csc_matrix(np.eye(2, dtype=np.float64))
        ia_bad = np.array([1, 2, 3], dtype=np.int32)
        ja = np.array([0, 1, 1], dtype=np.int32)
        out = np.zeros(3, dtype=np.float64)
        with self.assertRaises(ValueError):
            _native.assemble_aat_upper_csr(2, A.indptr, A.indices, A.data, ia_bad, ja, out, 0.0)

        # 2) assemble_aat_upper_csr_cached: ce == p0 越界必须抛 IndexError
        ia_ok = np.array([0, 1, 2], dtype=np.int32)
        ja_ok = np.array([0, 1], dtype=np.int32)
        out_ok = np.zeros(2, dtype=np.float64)
        rptr = np.array([0, 1, 2], dtype=np.int64)
        rcol = np.array([0, 1], dtype=np.int32)
        # col 0 的范围是 [0, 1)，构造越界的 p0 = 1（恰好等于 ce=1）
        rsrc_bad = np.array([1, 1], dtype=np.int64)
        with self.assertRaises(IndexError):
            _native.assemble_aat_upper_csr_cached(
                2, A.indptr, A.indices, A.data, rptr, rcol, rsrc_bad, ia_ok, ja_ok, out_ok, 0.0, 1
            )

        # 3) supernodal_selected_inverse: 破坏 Cholesky 填充闭包性的非法下三角输入须返回 False
        # 列 0 含行 {0, 1, 2}，列 1 仅含行 {1}（缺少行 2，违背填充闭包）
        indptr_bad = np.array([0, 3, 4, 5], dtype=np.int32)
        indices_bad = np.array([0, 1, 2, 1, 2], dtype=np.int32)
        ldata_bad = np.array([2.0, 0.5, 0.5, 2.0, 2.0], dtype=np.float64)
        zdata_bad = np.zeros_like(ldata_bad)
        self.assertTrue(is_native_kernels_available())
        ok = _native.supernodal_selected_inverse(3, indptr_bad, indices_bad, ldata_bad, zdata_bad)
        self.assertFalse(ok)

    # ------------------------------------------------------------------
    # P1-9, P1-10, P1-11 & P2-2~5: se_math 核心鲁棒与矩阵边界修复
    # ------------------------------------------------------------------
    def test_p1_10_cauchy_warmup_does_not_short_circuit_stage1_and_handles_small_group(self):
        """redescending_cauchy=True 在阶段 1（_it <= 4）即使一步收敛也不得短路跳过阶段 2 红降。"""
        # 2 个线性观测组：主组 12 条（group=1）+ 小组 2 条（group=2，其中 1 条强粗差），初值即靠近 WLS 驻点
        n_m = 14
        H = csr_matrix(np.ones((n_m, 1), dtype=np.float64))
        z_meas = np.full(n_m, 1.0, dtype=np.float64)
        z_meas[-1] = 25.0  # 小物理组内的强粗差
        w = np.full(n_m, 10.0, dtype=np.float64)
        prot = np.zeros(n_m, dtype=bool)
        g_ids = np.array([1] * 12 + [2] * 2, dtype=np.int64)
        # 从 WLS 精确驻点起步，阶段 1 第 1 步 dx==0，但阶段 2 必须对小组强粗差降权并把 x 拉回 ~1.0
        x_wls = np.array([float(np.mean(z_meas))], dtype=np.float64)

        def _eval(xv, out_z):
            out_z[:] = float(xv[0])

        def _res(ze, out_r):
            out_r[:] = z_meas - ze

        out = run_huber_irls_warmup(
            _eval,
            _res,
            lambda xv: H,
            x_wls,
            w,
            prot,
            v_cols=np.empty(0, dtype=np.intp),
            a_cols=np.empty(0, dtype=np.intp),
            max_iter=14,
            redescending_cauchy=True,
            group_ids=g_ids,
        )
        self.assertIsNotNone(out)
        x_rob, _, _ = out
        # 阶段 1 若被短路则会停留在原 WLS 驻点 ~2.714；进入阶段 2 红降后大幅拉回真值 1.0 附近
        self.assertLess(abs(float(x_rob[0]) - 1.0), 0.35)

    def test_p1_11_potential_antimask_isolated_per_weight_bucket(self):
        """势变量组末尾反掩蔽统计与封顶必须限定同权重桶，不得跨异构权重桶压低高权正常子桶门限。"""
        # 同属电压势组 g=11，但分属两个权重桶：
        # 桶 A（高权 w=1e4，24 条，正常高噪背景 scale~20）；桶 B（低权 w=10，16 条，洁净背景 + 1 条 60σ 孤峰）
        rng = np.random.default_rng(42)
        n_a, n_b = 24, 16
        w = np.concatenate([np.full(n_a, 1e4), np.full(n_b, 10.0)])
        g = np.full(n_a + n_b, 11, dtype=np.int64)
        norm_a = np.abs(rng.normal(0.0, 20.0, size=n_a))
        norm_b = np.abs(rng.normal(0.0, 0.8, size=n_b))
        norm_b[-1] = 65.0
        norms = np.concatenate([norm_a, norm_b])
        res = norms / np.sqrt(w)
        z_est = np.ones(n_a + n_b, dtype=np.float64)
        z_val = z_est + res

        tau, per_row = compute_adaptive_bad_threshold(
            3.0,
            n_a + n_b,
            normalized=norms,
            weights=w,
            residual=res,
            group_ids=g,
            z_values=z_val,
            z_est=z_est,
            potential_group_ids=(11,),
            min_bucket_size=10,
        )
        self.assertIsNotNone(per_row)
        # 桶 A（高权高噪）的门限必须保持高位（> 35），不能被桶 B 的低中位孤峰跨桶拉低
        self.assertGreater(float(np.min(per_row[:n_a])), 35.0)
        # 桶 B 的顶峰必须可检出（门限远低于 65）
        self.assertLess(float(per_row[-1]), 40.0)

    def test_p2_2_to_p2_5_se_math_boundary_guards(self):
        # P2-2: screen_huber_warmup_outliers 超大权重 clip 不跨组碰撞
        r_h = np.zeros(24, dtype=np.float64)
        w_h = np.full(24, 1.0e40, dtype=np.float64)
        p_h = np.zeros(24, dtype=bool)
        g_h = np.array([1] * 12 + [2] * 12, dtype=np.int64)
        cand, sc = screen_huber_warmup_outliers(r_h, w_h, p_h, 3.0, group_ids=g_h)
        self.assertEqual(cand.size, 0)
        self.assertEqual(sc.size, 0)

        # P2-3: unmask_pseudo_paired_gross_errors 跳过 NaN 残差行
        H_u = csr_matrix(np.array([[1.0], [1.0]], dtype=np.float64))
        norm_u = np.array([0.0, 10.0], dtype=np.float64)
        crit_u = np.array([True, False], dtype=bool)
        res_u = np.array([np.nan, 50.0], dtype=np.float64)
        w_u = np.array([100.0, 1e-4], dtype=np.float64)
        lev_u = np.array([1.0 / 100.0, 0.0], dtype=np.float64)
        unm = unmask_pseudo_paired_gross_errors(
            H_u, res_u, w_u, lev_u, norm_u, crit_u, is_pseudo=np.array([False, True])
        )
        self.assertEqual(unm.size, 0)

        # P2-4: decorrelate_bad_data_candidates_one_step 排除 w <= 0 行
        H_d = csr_matrix(np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=np.float64))
        G_inv = np.linalg.inv((H_d.T @ H_d).toarray())
        out_r, _ = decorrelate_bad_data_candidates_one_step(
            H_d,
            np.array([5.0, 5.0, 0.1], dtype=np.float64),
            np.array([0.0, 1.0, 1.0], dtype=np.float64),
            np.array([0, 1], dtype=np.intp),
            np.array([10.0, 10.0], dtype=np.float64),
            lambda rhs: G_inv @ rhs,
            threshold=3.0,
        )
        self.assertNotIn(0, out_r.tolist())

        # P2-5: Woodbury 校验 prev_weights 长度匹配
        lev_w = np.array([0.5, 0.5, 0.5], dtype=np.float64)
        short_w = np.array([1.0], dtype=np.float64)
        dummy_fac = lambda rhs: rhs
        self.assertIsNone(update_leverage_after_row_removal(lev_w, H_d, short_w, 0, dummy_fac))
        self.assertIsNone(update_leverage_after_batch_removal(lev_w, H_d, short_w, [0, 1], dummy_fac))
        self.assertIsNone(solve_woodbury_after_row_removal(H_d, short_w, [0], np.ones(2), dummy_fac))

    # ------------------------------------------------------------------
    # P1-12 & P2-6: 预过滤反向运行不误杀、从属端反接检出与零下界容差
    # ------------------------------------------------------------------
    def test_p1_12_and_p2_6_prefilter_fixes(self):
        # 1) 反向运行（双端符号自洽，损耗导致幅值比 1.6 > 1.5）绝不误杀受控端
        params = SimpleNamespace(
            enable_measurement_prefilter=True,
            enable_cross_measurement_prefilter=True,
            prefilter_coupling_conflict_ratio=4.0,
        )
        plan = SimpleNamespace(
            controlled_measurement_rows=[0],
            dependent_measurement_rows=[1],
            t1_scale=1.0,
            t2_scale=1.0,
            controlled_setpoint=10.0,
            t1_dir_sign=1.0,
            t2_dir_sign=1.0,
        )
        z_rev = np.array([-10.0, -6.25], dtype=np.float64)  # 比值 1.6，符号同向（反向运行）
        w_rev = np.array([100.0, 100.0], dtype=np.float64)
        v_rev = np.array([True, True], dtype=bool)
        st_rev = np.array([0, 0], dtype=np.int16)
        n_drop, _ = prefilter_multi_energy_coupling_measurements(
            [plan], z_rev, w_rev, v_rev, st_rev, params
        )
        self.assertEqual(n_drop, 0)

        # 2) 受控端与设定值同号、从属端反接 -> 精准剔除从属端（行 1）而非受控端
        z_dep_bad = np.array([10.0, -9.8], dtype=np.float64)
        w_dep = np.array([100.0, 100.0], dtype=np.float64)
        v_dep = np.array([True, True], dtype=bool)
        st_dep = np.array([0, 0], dtype=np.int16)
        n_drop2, dropped2 = prefilter_multi_energy_coupling_measurements(
            [plan], z_dep_bad, w_dep, v_dep, st_dep, params
        )
        self.assertEqual(n_drop2, 1)
        self.assertIn(1, [r for r, _ in dropped2])
        self.assertFalse(v_dep[1])
        self.assertTrue(v_dep[0])

        # 3) P2-6 零下界正常微小负噪声放行、明显负值拦截
        viol = check_device_bounds_violation(
            np.array([-1e-3, -0.1, np.nan], dtype=np.float64),
            np.array([0.0, 0.0, 0.0], dtype=np.float64),
            None,
            factor=2.0,
            symmetric_upper=False,
        )
        self.assertEqual(viol.tolist(), [False, True, True])

        # 4) P2-6 build_hybrid_dcac_device_limits_lookup 遇到 NaN ID 不崩溃
        dcac_arr = np.array([[np.nan, 1.0], [1.0, 2.0]], dtype=np.float64)
        lkp = build_hybrid_dcac_device_limits_lookup(
            {"dcac": dcac_arr, "_device_limits": {"dcac": {"p_max": np.array([5.0, 10.0])}}},
            None,
            None,
            [SimpleNamespace(idx=1, ac_node=1, dc_node=1)],
        )
        self.assertIsInstance(lkp, dict)

    # ------------------------------------------------------------------
    # P1-14: ACBreaker / DCBreaker 低端欠压告警不被 pop 丢弃
    # ------------------------------------------------------------------
    def test_p1_14_breaker_undervoltage_alert_preserved(self):
        ac_n1 = SimpleNamespace(idx=1, vbase=10.0, voltage=1.05, run_stat=1, is_alive=True)
        ac_n2 = SimpleNamespace(idx=2, vbase=10.0, voltage=0.80, run_stat=1, is_alive=True)  # 8.0 kV < 9.0 kV
        ac_brk = SimpleNamespace(
            idx=10, name="BRK1", i_node=1, j_node=2, current=0.0, closed_status=1, run_stat=1, is_alive=True
        )
        dc_n1 = SimpleNamespace(idx=1, vbase=10.0, voltage=1.15, run_stat=1, is_alive=True)  # 11.5 > 11.0 过压
        dc_n2 = SimpleNamespace(idx=2, vbase=10.0, voltage=1.12, run_stat=1, is_alive=True)  # 11.2 > 11.0 过压(应去重)
        dc_brk = SimpleNamespace(
            idx=20, name="DCBRK1", i_node=1, j_node=2, current=0.0, closed_status=1, run_stat=1, is_alive=True
        )
        ac_net = SimpleNamespace(nodes=[ac_n1, ac_n2], breakers=[ac_brk], node_dict={1: ac_n1, 2: ac_n2})
        dc_net = SimpleNamespace(nodes=[dc_n1, dc_n2], breakers=[dc_brk], node_dict={1: dc_n1, 2: dc_n2})
        net = SimpleNamespace(ac=ac_net, dc=dc_net, u_scale=1.0, i_scale=1.0, p_base=1.0, dcac_converters=[])
        result = SimpleNamespace(network=net, ac_network=ac_net, dc_network=dc_net)
        constraints = {
            "ACBreaker": {10: {"v_min": 9.0, "v_max": 11.0}},
            "DCBreaker": {20: {"v_min": 9.0, "v_max": 11.0}},
        }
        risks = collect_limit_risks(result, constraints, "BASE")
        ac_v_risks = [r for r in risks if "ACBreaker.BRK1.v" in r.risk_dist]
        dc_v_risks = [r for r in risks if "DCBreaker.DCBRK1.v" in r.risk_dist]
        self.assertEqual(len(ac_v_risks), 1)
        self.assertIn("<v_min=", ac_v_risks[0].risk_info)
        self.assertEqual(len(dc_v_risks), 1)
        self.assertIn(">v_max=", dc_v_risks[0].risk_info)

    # ------------------------------------------------------------------
    # P1-15, P1-16, P1-17, P1-18, P2-9, P2-10: 容器协议、占位符、拓扑、I/O、MCP
    # ------------------------------------------------------------------
    def test_p1_15_lazy_containers_protocols_and_pickle(self):
        # 1) LazyResultDict 未物化可安全 pickle/deepcopy
        d = LazyResultDict(lambda: {"a": 1, "b": 2}, 2)
        d2 = pickle.loads(pickle.dumps(d))
        self.assertIsInstance(d2, LazyResultDict)
        self.assertEqual(d2, {"a": 1, "b": 2})
        self.assertEqual(copy.deepcopy(d), {"a": 1, "b": 2})

        # 2) TableBackedMeasurementList 与 MeasurementView 协议完备性
        m1 = Measurement(1, "m1", "ACNode", "B1", "V", 100.0, True, 1.0)
        m2 = Measurement(2, "m2", "ACNode", "B2", "V", 100.0, True, 1.02)
        tbl = measurement_table_from_measurements([m1, m2])
        tb_list = TableBackedMeasurementList(tbl)
        e1, e2 = list(tb_list)
        self.assertEqual(tb_list.copy(), [e1, e2])
        self.assertEqual(tb_list, [e1, e2])
        self.assertEqual(tb_list + [e1], [e1, e2, e1])
        self.assertEqual([e2] + tb_list, [e2, e1, e2])
        self.assertEqual(tb_list.count(e1), 1)
        self.assertEqual(len(tb_list * 2), 4)
        self.assertEqual(pickle.loads(pickle.dumps(tb_list)), [e1, e2])
        tb_list += [e1]
        self.assertEqual(len(tb_list), 3)
        tb_list.reverse()
        self.assertEqual(tb_list[0].idx, 1)
        tb_list.sort(key=lambda item: item.idx)
        self.assertEqual([item.idx for item in tb_list], [1, 1, 2])

        view = MeasurementView([m1, m2], [1, 0])
        self.assertEqual(view.copy(), [m2, m1])
        self.assertEqual(view, [m2, m1])
        self.assertEqual(view.count(m2), 1)
        self.assertEqual(pickle.loads(pickle.dumps(view)), [m2, m1])
        with self.assertRaises(TypeError):
            view.sort()
        with self.assertRaises(TypeError):
            view.reverse()
        with self.assertRaises(TypeError):
            view += [m1]

        # 3) _PpcACNodeList / _PpcDCNodeList 支持索引与切片
        ac_ppc = {"bus": np.zeros((2, 16), dtype=np.float64), "bus_name": ["A1", "A2"]}
        ac_ppc["bus"][:, 0] = [1, 2]
        ac_ppc["bus"][:, 2] = [10.0, 10.0]
        ac_nodes = _PpcACNodeList(SimpleNamespace(result=None), ac_ppc)
        self.assertTrue(bool(ac_nodes))
        self.assertEqual(ac_nodes[1].name, "A2")
        self.assertEqual(ac_nodes[-1].idx, 2)
        self.assertEqual(len(ac_nodes[:1]), 1)
        dc_nodes_empty = _PpcDCNodeList(SimpleNamespace(result=None), None)
        self.assertFalse(bool(dc_nodes_empty))
        self.assertEqual(dc_nodes_empty[:], [])

    def test_p1_16_lazy_name_array_normalizes_missing_tokens(self):
        arr = LazyNameArray(
            ["B1", "-", "none", "B4"],
            np.array([1, 2, 3, 4], dtype=np.int64),
            "ACNode",
            verified_str_list=True,
            lazy_bytes_loader=lambda: [b"B1", b"-", b"none", b"B4"],
        )
        self.assertIsNone(arr.raw_str_list())
        self.assertIsNone(arr.raw_bytes_list())
        self.assertEqual(arr.tolist(), ["B1", "ACNode_2", "ACNode_3", "B4"])
        self.assertEqual(list(arr), ["B1", "ACNode_2", "ACNode_3", "B4"])

        clean = LazyNameArray(
            ["B1", "B2"],
            np.array([1, 2], dtype=np.int64),
            "ACNode",
            verified_str_list=True,
            lazy_bytes_loader=lambda: [b"B1", b"B2"],
        )
        self.assertEqual(clean.raw_str_list(), ["B1", "B2"])
        self.assertEqual(clean.raw_bytes_list(), [b"B1", b"B2"])

    def test_p1_17_object_topology_multi_island_single_gen_kept_alive(self):
        """跨岛互联分量虽仅含 1 台平衡电源且无显式负荷，仍应保留为活岛（对齐数组路径）。"""
        isl1 = SimpleNamespace(idx=1, is_alive=True, gen_list=[], load_list=[])
        isl2 = SimpleNamespace(idx=2, is_alive=True, gen_list=[], load_list=[])
        n1 = SimpleNamespace(idx=1, run_stat=1, isl_obj=isl1)
        n2 = SimpleNamespace(idx=2, run_stat=1, isl_obj=isl2)
        gen1 = SimpleNamespace(idx=1, node=1, run_stat=1, control_type="Vtheta", node_obj=n1)
        bridge = SimpleNamespace(i_node=1, j_node=2, run_stat=1)
        alive = _object_operational_island_ids(
            [isl1, isl2],
            {1: n1, 2: n2},
            [gen1],
            [],
            [bridge],
            ("VTHETA",),
        )
        self.assertEqual(alive, {1, 2})

    def test_p1_18_p2_9_p2_10_misc_outer_fixes(self):
        # P1-18: _AC_SKIPPED_OBJECT_ATTRS 含 acac_converters 且能安全清零
        self.assertIn("acac_converters", _AC_SKIPPED_OBJECT_ATTRS)
        acac = SimpleNamespace(is_alive=True, i_p=1.0, i_q=2.0, j_p=3.0, j_q=4.0, i_i=5.0, j_i=6.0)
        _zero_skipped_object_side(SimpleNamespace(acac_converters=[acac]), _AC_SKIPPED_OBJECT_ATTRS)
        self.assertFalse(acac.is_alive)
        self.assertEqual((acac.i_p, acac.j_i), (0.0, 0.0))

        # P1-18: MCP run_contingency_analysis 对项目允许目录内不存在的 parameter_file 必须显式抛 FileNotFoundError
        missing_para = str(Path(__file__).resolve().parent.parent / "data" / "nonexistent_round46_test_file.para")
        with self.assertRaises(FileNotFoundError):
            mcp_service.run_contingency_analysis(
                model_text="<ACNode>\n@idx\n# 1\n</ACNode>\n",
                limit_text="<ACNode>\n@idx v_min v_max\n# 1 0.9 1.1\n</ACNode>\n",
                parameter_file=missing_para,
            )

        # P2-9: dev_type 大小写不敏感查表
        self.assertEqual(lookup_device_type_code("acnode"), DEVICE_TYPE_ACNode)
        self.assertEqual(lookup_device_type_code("DCBRANCH"), DEVICE_TYPE_DCBranch)
        tmp_meas = Path(__file__).resolve().parent / "_tmp_r46_case_meas.meas"
        try:
            tmp_meas.write_text(
                "<Measurement>\n"
                "@ idx name dev_type dev_name meas_type weight valid value\n"
                "# 1 m1 acnode B1 v 100 1 1.0\n"
                "# 2 m2 DCBRANCH L1 p_from 50 1 0.5\n"
                "</Measurement>\n",
                encoding="utf8",
            )
            ppc_m = build_meas_ppc_from_e_file(tmp_meas)
            self.assertEqual(ppc_m["device_type_code_array"].tolist(), [DEVICE_TYPE_ACNode, DEVICE_TYPE_DCBranch])
        finally:
            if tmp_meas.exists():
                tmp_meas.unlink()

        # P2-10: efile_read 保留带下划线数字标识符为字符串
        cls_dict = _class_factory("DummyE", ["idx", "val"], [_safe_int_cell, _safe_float_cell])
        obj_d = cls_dict({"idx": "1_1", "val": "2_5"})
        self.assertEqual(obj_d.idx, "1_1")
        self.assertEqual(obj_d.val, "2_5")
        cls_row = _row_class_factory("DummyR", ["idx", "val"], [_safe_int_cell, _safe_float_cell])
        obj_r = cls_row(["10_2", "3_4"])
        self.assertEqual(obj_r.idx, "10_2")
        self.assertEqual(obj_r.val, "3_4")


if __name__ == "__main__":
    unittest.main()
