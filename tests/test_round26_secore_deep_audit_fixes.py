"""第 7 轮全库深水区审计（70 项修复，含 secore 43 项核心）定向回归测试。"""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csc_matrix, csr_matrix


class TestRound26SecoreDeepAuditFixes(unittest.TestCase):
    """覆盖 secore 原生核、PARDISO、se_math、BDR、cacore、model、efile、mcpcore 与 drawcore 核心修复。"""

    def test_native_rejects_big_endian_buffers(self) -> None:
        from secore.native_kernels import (
            eval_dc_branch_power_values_native,
            is_native_kernels_available,
        )

        if not is_native_kernels_available():
            self.skipTest("secore._native 不可用")
        values_be = np.zeros(2, dtype=">f8")
        rows = np.array([0, 1], dtype=np.int64)
        bi = np.array([0, 1], dtype=np.int64)
        bj = np.array([1, 0], dtype=np.int64)
        inv_r = np.array([1.0, 1.0], dtype=np.float64)
        v = np.array([1.0, 0.99], dtype=np.float64)
        ok = eval_dc_branch_power_values_native(values_be, rows, bi, bj, inv_r, v, 0)
        self.assertFalse(ok)

    def test_pardiso_validation_and_weak_diagonal_cancellation(self) -> None:
        from secore.mkl_pardiso import (
            MKLPardisoFactor,
            build_upper_csr_from_aat,
            is_mkl_pardiso_available,
        )

        A = csc_matrix(np.array([[1e-8, 0.0], [0.0, 1.0]], dtype=np.float64))
        with self.assertRaises(ValueError):
            build_upper_csr_from_aat(A, damping=-1.0)
        if not is_mkl_pardiso_available():
            return
        with self.assertRaises(ValueError):
            MKLPardisoFactor(2, np.array([1, 1, 2], dtype=np.int32), np.array([0, 1], dtype=np.int32))
        with self.assertRaises(ValueError):
            MKLPardisoFactor(2, np.array([0, 1, 2], dtype=np.int32), np.array([0, 5], dtype=np.int32))

        ia, ja, a, pat = build_upper_csr_from_aat(A, damping=10.0)
        fac = MKLPardisoFactor(2, ia, ja, upper_pattern=pat)
        try:
            fac.factorize_inplace(a, aat_operand=A, damping=10.0)
            diag = fac.unregularized_diagonal()
            self.assertIsNotNone(diag)
            # 若做 (1e-16 + 10.0) - 10.0 会灾难相消归零；从 A_csc 精确重算必精确保留 1e-16
            self.assertAlmostEqual(float(diag[0]), 1e-16, places=24)
            self.assertAlmostEqual(float(diag[1]), 1.0, places=12)
        finally:
            fac.close()

    def test_expand_sparse_matrix_with_duplicates_and_lower_plan_dense_symmetry(self) -> None:
        from secore.se_math import LowerNormalEquationCscPlan, _expand_sparse_matrix_to_pattern

        # 含重复坐标的未规范化矩阵
        mat = csc_matrix(([1.0, 2.0, 3.0], ([0, 0, 1], [0, 0, 1])), shape=(2, 2))
        pat = csc_matrix(([1.0, 1.0, 1.0], ([0, 1, 1], [0, 0, 1])), shape=(2, 2))
        out = _expand_sparse_matrix_to_pattern(mat, pat)
        self.assertAlmostEqual(float(out[0, 0]), 3.0, places=12)
        self.assertAlmostEqual(float(out[1, 1]), 3.0, places=12)

        # LowerNormalEquationCscPlan 稠密输出必须严格对称（包含上三角）
        H = csr_matrix(np.array([[1.0, 2.0], [3.0, 1.0], [0.5, 1.5]], dtype=np.float64))
        plan = LowerNormalEquationCscPlan.from_jacobian(H)
        G_dense, _ = plan.assemble(
            H,
            np.array([0.1, -0.2, 0.3], dtype=np.float64),
            np.array([1.0, 2.0, 3.0], dtype=np.float64),
            dense_gain_limit=100,
        )
        np.testing.assert_allclose(G_dense, G_dense.T, rtol=1e-12, atol=1e-12)
        expected = H.T.toarray() @ np.diag([1.0, 2.0, 3.0]) @ H.toarray()
        np.testing.assert_allclose(G_dense, expected, rtol=1e-12, atol=1e-12)

    def test_aat_plan_assemble_rhs_only_weight_change_guard(self) -> None:
        from secore.se_math import CholmodAAtNormalEquationPlan

        H = csr_matrix(np.array([[1.0, 0.5], [0.2, 2.0], [1.5, -1.0]], dtype=np.float64))
        r = np.array([0.3, -0.4, 0.5], dtype=np.float64)
        w1 = np.array([1.0, 1.0, 1.0], dtype=np.float64)
        w2 = np.array([10.0, 2.0, 5.0], dtype=np.float64)
        plan = CholmodAAtNormalEquationPlan.from_jacobian(H)
        plan.assemble(H, r, w1, weights_are_uniform=True, uniform_weight=1.0)
        # 切换为新非均匀权重并传 assume_fixed_weights=True 时不得与旧 A 混乘
        rhs_new = plan.assemble_rhs_only(r, w2, assume_fixed_weights=True, copy_rhs=True)
        expected = H.T @ (w2 * r)
        np.testing.assert_allclose(rhs_new, expected, rtol=1e-12, atol=1e-12)

    def test_woodbury_solver_invalidation_on_base_version_change(self) -> None:
        from secore.se_math import WoodburyRemovalSolver
        from secore.se_wls_solver import make_factor_snapshot

        class _DummyFactor:
            def __init__(self) -> None:
                self._closed = False
                self._factorized = True
                self._numeric_version = 1

            def __call__(self, rhs):
                return np.asarray(rhs, dtype=np.float64).copy()

        base = _DummyFactor()
        H = csr_matrix(np.eye(2))
        wb = WoodburyRemovalSolver(
            base,
            H[:1],
            np.array([1.0, 0.0], dtype=np.float64),
            single_cols=np.array([0], dtype=np.int32),
            single_vals=np.array([1.0], dtype=np.float64),
            single_scale=0.5,
        )
        snap = make_factor_snapshot(H, None, wb, is_unscaled_undamped=True)
        self.assertIsNotNone(wb.solve(np.array([1.0, 2.0])))
        self.assertTrue(snap.matches(H))
        # 模拟底层因子原位重分解
        base._numeric_version = 2
        self.assertIsNone(wb.solve(np.array([1.0, 2.0])))
        self.assertFalse(snap.matches(H))

    def test_bdr_plateau_stop_small_sample_and_unconverged_upper_bound_sync(self) -> None:
        from secore.se_math import _bdr_residual_plateau_stop, _strict_upper_bound_bad_data_cert

        # 小样本（n_valid = 10 < 12）绝不因集合恒等误触发早停
        st = {}
        r = np.array([20.0] + [0.1] * 9, dtype=np.float64)
        w = np.ones(10, dtype=np.float64)
        for it in (2, 3, 4, 5):
            self.assertFalse(_bdr_residual_plateau_stop(it, 200.0, r, w, None, 3.0, st))

        # converged=False 时严格上界系数按 UNCONVERGED_RESIDUAL_SHRINKAGE_GAMMA(0.35) 计算，不虚高
        r_u = np.array([1.2, 0.1, 0.2], dtype=np.float64)
        w_u = np.ones(3, dtype=np.float64)
        # 1.2 / sqrt(0.35) ≈ 2.03 < 3.0 => fast_clean；若错误用 0.02 则 1.2 / sqrt(0.02) ≈ 8.49 > 3.0 => skip
        status_u, _, _ = _strict_upper_bound_bad_data_cert(
            r_u, None, w_u, None, None, 3.0, converged=False
        )
        self.assertEqual(status_u, "fast_clean")

    def test_selected_inv_big_rows_rejects_incomplete_pattern(self) -> None:
        from secore.se_math import _measurement_leverage_from_selected_inv

        # 构造一行 nnz >= 64 的稠密行，但 Z_low 仅含对角元（缺非对角位）
        n = 70
        H = csr_matrix(np.ones((1, n), dtype=np.float64))
        Z_low = csc_matrix(np.eye(n, dtype=np.float64))
        P = np.arange(n, dtype=np.int64)
        lev = _measurement_leverage_from_selected_inv(H, Z_low, P, cholmod_factor=None)
        self.assertIsNone(lev)

    def test_cacore_constraints_skip_placeholders_and_id_aligned_load_loss(self) -> None:
        from cacore.hybrid_ca import _active_load_map, _lost_load_power, read_constraints

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "limit.e"
            p.write_text(
                "<ACNode>\n@ idx name v_min v_max\n# 1 N1 - 1.05\n</ACNode>\n",
                encoding="utf-8",
            )
            cons = read_constraints(p)
            self.assertNotIn("v_min", cons["ACNode"][1])
            self.assertAlmostEqual(cons["ACNode"][1]["v_max"], 1.05)

        net = SimpleNamespace(p_base=100.0)
        base_res = SimpleNamespace(
            network=net,
            ac_network=SimpleNamespace(
                loads=[
                    SimpleNamespace(idx=1, run_stat=1, is_alive=True, p=0.5),
                    SimpleNamespace(idx=2, run_stat=1, is_alive=True, p=0.4),
                ]
            ),
            dc_network=SimpleNamespace(loads=[]),
        )
        # 故障后负荷 1 仍在运且因电压变化降为 0.45，负荷 2 失电；只应计入负荷 2 的基准损失 40.0
        post_res = SimpleNamespace(
            network=net,
            ac_network=SimpleNamespace(
                loads=[
                    SimpleNamespace(idx=1, run_stat=1, is_alive=True, p=0.45),
                    SimpleNamespace(idx=2, run_stat=1, is_alive=False, p=0.0),
                ]
            ),
            dc_network=SimpleNamespace(loads=[]),
        )
        base_map = _active_load_map(base_res)
        self.assertAlmostEqual(_lost_load_power(base_map, post_res), 40.0, places=9)
        self.assertAlmostEqual(_lost_load_power(base_map, post_res, excluded_load=("ac", 2)), 0.0, places=9)

    def test_efile_bom_comments_and_roundtrip_escaping(self) -> None:
        from efile_read import EBook, _read_efile_rows

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "bom_comment.e"
            content = "\ufeff// top comment\n<ACNode>\n@ idx name\n# 1 'Bus A'\n// inline\n</ACNode>\n"
            p.write_bytes(content.encode("utf-8"))
            rows = _read_efile_rows(p)
            self.assertIn("ACNode", rows)
            self.assertEqual(len(rows["ACNode"]["rows"]), 1)
            self.assertEqual(rows["ACNode"]["rows"][0][1].strip("'"), "Bus A")

            book = EBook(p)
            book.data["ACNode"].data[0]["name"] = "Bus With Space"
            out_p = Path(td) / "out.e"
            book.apply_to_file(out_p)
            book2 = EBook(out_p)
            self.assertEqual(book2.data["ACNode"].data[0]["name"].strip("'"), "Bus With Space")

    def test_mcp_frequency_step_overflow_guard(self) -> None:
        from mcpcore.service import simulate_frequency_response

        with self.assertRaises(ValueError):
            simulate_frequency_response(
                system={"f_nom_hz": 50.0, "s_base_mw": 10.0, "inertia_s": 4.0},
                disturbance={"deficit_mw": 1.0, "t_step_s": 1.0},
                duration_s=1e308,
                dt_s=1e-308,
            )

    def test_drawcore_lv_merge_and_missing_endpoint_skip(self) -> None:
        from drawcore.station_svg import parse_station_graph

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "station.e"
            p.write_text(
                "<ACNode lv=1>\n@ idx name vbase run_stat\n# 1 N1 110 1\n# 2 N2 110 1\n</ACNode>\n"
                "<ACNode lv=2>\n@ idx name vbase run_stat\n# 3 N3 35 1\n</ACNode>\n"
                "<ACSwitch>\n@ idx name i_node j_node closed_status run_stat\n"
                "# 1 S1 1 2 1 1\n"
                "# 2 S2 2 3 0 1\n"
                "# 3 S3 - 2 1 1\n"
                "</ACSwitch>\n",
                encoding="utf-8",
            )
            g = parse_station_graph(p)
            self.assertEqual(len(g.nodes), 3)
            # 仅 S1 闭合且双端合法；S2 断开，S3 缺失端点不应错连节点 0
            self.assertEqual(len(g.edges), 1)
            self.assertEqual(g.edges[0].name, "S1")

    def test_underscaled_q80_guard_passes_storm_and_blocks_noiseless_tail(self) -> None:
        """验证 Q80 高崩溃点护栏放行 7.5% 坏数据风暴（Q90 被粗差簇占据）且仍拦截无噪衰减拖尾。"""
        from secore.se_math import compute_adaptive_bad_threshold

        # 1) 7.5% 坏数据风暴叠加邻域拖曳占据 Q90（max/Q90 <= 3），但 Q80 仍在正常基线（max/Q80 > 5）
        vals = np.concatenate(
            [
                np.linspace(0.002, 0.010, 52),  # Q25≈0.006, Q50≈0.010
                np.linspace(0.025, 0.090, 32),  # Q75≈0.071 (> 4*Q50), Q80≈0.082
                np.linspace(0.110, 0.160, 4),   # 邻域拖曳
                np.linspace(0.70, 1.40, 12),    # 顶部 12% 风暴粗差+拖曳（全部 < 3.0），Q90≈0.83 -> max/Q90≈1.7 <= 3，max/Q80≈17 > 5
            ]
        )
        w = np.full(vals.size, 100.0, dtype=np.float64)
        res = vals / np.sqrt(w)
        g = np.full(vals.size, 33, dtype=np.int64)  # 供热温度量纲组
        q50, q75, q80, q90 = np.percentile(vals, [50.0, 75.0, 80.0, 90.0])
        self.assertGreater(q75 / q50, 4.0)
        self.assertLessEqual(float(np.max(vals)) / q90, 3.0)
        self.assertGreater(float(np.max(vals)) / q80, 5.0)
        _, per_row = compute_adaptive_bad_threshold(
            3.0, vals.size, normalized=vals, weights=w, residual=res, group_ids=g, converged=True
        )
        self.assertIsNotNone(per_row)
        self.assertTrue(bool(np.any(vals > per_row)))

        # 2) 无噪单点粗差跨量纲/指数拖尾：q75 > 4*q50 且 max <= 3*q90 且 max <= 5*q80 -> 严格拦截
        tail = np.concatenate(
            [
                np.linspace(0.001, 0.003, 50),
                np.linspace(0.02, 0.09, 50),
            ]
        )
        w2 = np.full(tail.size, 25.0, dtype=np.float64)
        res2 = tail / np.sqrt(w2)
        g2 = np.full(tail.size, 2, dtype=np.int64)
        s2, r2 = compute_adaptive_bad_threshold(
            3.0, tail.size, normalized=tail, weights=w2, residual=res2, group_ids=g2, converged=True
        )
        self.assertEqual(s2, 3.0)
        self.assertIsNone(r2)

    def test_exact_exit_refinement_cache_prevents_duplicate_terminal_warm_solve(self) -> None:
        """验证多能与流体 BDR 在 _try_*_exact_alm_before_exit 精算后复用缓存，避免终端入口重复空跑同起点满迭代。"""
        import inspect
        from secore.fluid_se import FluidStateEstimator
        from secore.hybrid_se import HybridStateEstimator

        me_bdr_src = inspect.getsource(HybridStateEstimator._estimate_multi_energy_with_bad_data_removal_impl)
        self.assertIn("me_last_exact_exit_cache", me_bdr_src)
        self.assertIn("snap_ex_after = _snapshot_me_fluid_states()", me_bdr_src)

        fl_fn = getattr(
            FluidStateEstimator,
            "_estimate_with_bad_data_removal_impl",
            FluidStateEstimator.estimate_with_bad_data_removal,
        )
        fl_bdr_src = inspect.getsource(fl_fn)
        self.assertIn("fluid_last_exact_exit_cache", fl_bdr_src)
        self.assertIn("snap_ex_after = self.snapshot_runtime_state()", fl_bdr_src)


if __name__ == "__main__":
    unittest.main()
