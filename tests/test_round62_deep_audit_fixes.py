"""第 62 轮全仓四路深水审计 37 项缺陷专项回归单元测试。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csc_matrix, csr_matrix

from efile_read import EBook, _read_efile_rows
from lfcore.common import solve_collapsed_zero_edge_flows
from model.array_common import _rows_for
from model.effective_state import _table_aliases
from model.meas_array_model import build_meas_ppc_from_table
from secore.fluid_se import FluidStateEstimator
from model.meas_model import MeasurementTable
from secore.se_math import (
    _jacobi_diagonal_leverage_bounds,
    _solve_normal_equations_no_cholmod,
    compute_equilibrated_alm_weights,
    compute_schweppe_gm_weights,
    estimate_fast_jacobi_leverage,
    newton_lookahead_residual,
    safe_weighted_normal_rhs,
    sparse_row_sq_sum,
)


class TestRound62DeepAuditFixes(unittest.TestCase):
    """覆盖第 62 轮 P0/P1/P2 核心修复的不变量与边界防御断言。"""

    def test_sparse_row_sq_sum_and_safe_weighted_rhs_zero_weight_inf_isolation(self) -> None:
        """零权列/零权行含 Inf/NaN 时不得出现 0.0 * Inf = NaN 传染健康行列。"""
        H_csr = csr_matrix(np.array([[2.0, np.inf], [3.0, 0.0]], dtype=np.float64))
        cw = np.array([1.0, 0.0], dtype=np.float64)
        for fmt in ("csr", "csc", "coo"):
            M = H_csr.asformat(fmt)
            res = sparse_row_sq_sum(M, cw)
            self.assertTrue(np.all(np.isfinite(res)))
            np.testing.assert_allclose(res, [4.0, 9.0], atol=1e-12)
        res_dense = sparse_row_sq_sum(H_csr.toarray(), np.array([1.0, np.nan]))
        self.assertTrue(np.all(np.isfinite(res_dense)))
        np.testing.assert_allclose(res_dense, [4.0, 9.0], atol=1e-12)

        # 零权行含 Inf 雅可比元素时 safe_weighted_normal_rhs 必须完全隔离
        H_row_inf = csr_matrix(np.array([[2.0, 1.0], [np.inf, 5.0]], dtype=np.float64))
        w = np.array([4.0, 0.0], dtype=np.float64)
        r = np.array([3.0, np.inf], dtype=np.float64)
        rhs = safe_weighted_normal_rhs(H_row_inf, w, r)
        self.assertTrue(np.all(np.isfinite(rhs)))
        np.testing.assert_allclose(rhs, [24.0, 12.0], atol=1e-12)

    def test_jacobi_leverage_newton_lookahead_and_schweppe_gm_nonfinite_guards(self) -> None:
        """Jacobi 杠杆、一步前瞻残差与 Schweppe-GM 权重必须清洗 NaN/Inf 并阻断 0*Inf 传染。"""
        H = csr_matrix(
            np.array(
                [
                    [1.0, 0.0],
                    [0.0, 1.0],
                    [1.0, 1.0],
                    [np.inf, 1.0],
                ],
                dtype=np.float64,
            )
        )
        w = np.array([1.0, 1.0, 1.0, 0.0], dtype=np.float64)
        mu_dom, h_trace = _jacobi_diagonal_leverage_bounds(H, w)
        self.assertTrue(np.all(np.isfinite(mu_dom)))
        self.assertTrue(np.all(np.isfinite(h_trace)))

        lev = estimate_fast_jacobi_leverage(H, np.array([1.0, 1.0, np.nan, np.inf]))
        self.assertIsNotNone(lev)
        self.assertTrue(np.all(np.isfinite(lev)))

        r = np.array([0.1, -0.2, 0.3, np.inf], dtype=np.float64)
        r_la = newton_lookahead_residual(H, w, r)
        self.assertIsNotNone(r_la)
        self.assertTrue(np.all(np.isfinite(r_la[:3])))

        w_in = np.array([1.0, 1.0, 1.0, np.nan], dtype=np.float64)
        w_out, changed = compute_schweppe_gm_weights(
            H, r, w_in, np.array([True, True, True, True]), huber_k=3.0
        )
        self.assertTrue(changed)
        self.assertTrue(np.all(np.isfinite(w_out)))
        self.assertEqual(float(w_out[3]), 0.0)

    def test_equilibrated_superlu_unscale_overflow_guard_and_alm_nan_weights(self) -> None:
        """均衡 SuperLU 反缩放上溢必须被拦截；ALM 权重/尺度含 NaN 不得导致等式罚权静默归零。"""
        # 1) 验证 n_dim <= 192 且 return_lu_factor=False 不再发生 3 元组解包 ValueError
        G_small = csc_matrix(np.diag([2.0, 4.0]))
        sol_s, _ = _solve_normal_equations_no_cholmod(G_small, np.array([2.0, 8.0]), return_factor_diag=False)
        np.testing.assert_allclose(sol_s, [1.0, 2.0], atol=1e-12)

        # 2) 验证 n_dim > 192 时对称均衡 SuperLU 反缩放上溢拦截（不返回 Inf）
        diag_big = np.ones(200, dtype=np.float64)
        diag_big[0] = 1.0e-150
        G_big = csc_matrix(np.diag(diag_big))
        rhs_big = np.ones(200, dtype=np.float64)
        rhs_big[0] = 1.0e260
        sol, _ = _solve_normal_equations_no_cholmod(G_big, rhs_big, return_factor_diag=False)
        self.assertFalse(bool(np.any(np.isinf(sol))))

        H_alm = csr_matrix(np.array([[1.0, 0.0], [0.0, 1.0], [1.0, -1.0]], dtype=np.float64))
        w_alm = compute_equilibrated_alm_weights(
            H_alm,
            np.array([1.0, 1.0, np.nan], dtype=np.float64),
            np.array([2], dtype=np.int64),
            state_scales=np.array([1.0, np.nan], dtype=np.float64),
        )
        self.assertTrue(np.isfinite(w_alm[2]) and w_alm[2] >= 1.0e4)

    def test_solve_collapsed_zero_edge_flows_k2_self_loop_filtered(self) -> None:
        """2 节点缩并闭合开关含自环边时，自环流量须保持 0 且并行非自环边精确均分净注入。"""
        u = np.array([0, 0, 0], dtype=np.int64)
        v = np.array([1, 1, 0], dtype=np.int64)  # 第 3 条为自环
        inj = np.array([10.0, -10.0], dtype=np.float64)
        flows = solve_collapsed_zero_edge_flows(u, v, inj)
        np.testing.assert_allclose(flows, [5.0, 5.0, 0.0], atol=1e-12)

    def test_efile_double_colon_segment_merging_and_effective_state_heatstorage2(self) -> None:
        """带 `::` 分段后缀的 E 文件块须自动归并至基表名，且 effective_state 支持 HeatStorage2 双向别名。"""
        content = (
            "<ACNode::Part1>\n"
            "@ idx name\n"
            "# 1 Bus1\n"
            "</ACNode::Part1>\n"
            "<ACNode::Part2>\n"
            "@ idx name\n"
            "# 2 Bus2\n"
            "</ACNode::Part2>\n"
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            fp = Path(tmpdir) / "seg_test.e"
            fp.write_text(content, encoding="utf-8")
            rows_map = _read_efile_rows(str(fp))
            self.assertIn("ACNode", rows_map)
            self.assertEqual(len(rows_map["ACNode"]["rows"]), 2)

            book = EBook(str(fp))
            bdict = book.to_dict()
            self.assertIn("ACNode", bdict)
            self.assertEqual(len(bdict["ACNode"]["data"]), 2)

        # 验证 _rows_for 同样兼容外部手工构造的分段键
        manual = {
            "ACNode::A": {"header_list": ["idx", "name"], "rows": [["1", "B1"]]},
            "ACNode::B": {"header_list": ["idx", "name"], "rows": [["2", "B2"]]},
        }
        cols, tbl_rows = _rows_for(manual, "ACNode")
        self.assertEqual(len(tbl_rows), 2)
        self.assertIn("idx", cols)

        # 验证 HeatStorage2 双向别名及 :: 后缀表别名
        aliases = _table_aliases({"HeatStorage2::Seg1": {"header_list": ["idx"], "rows": []}})
        self.assertEqual(aliases.get("heatstorage"), "HeatStorage2::Seg1")
        self.assertEqual(aliases.get("heatstorage2"), "HeatStorage2::Seg1")

    def test_meas_ppc_heterogeneous_device_name_str_dedup(self) -> None:
        """device_name 混含 int(1) 与 str('1') 时必须归一为同一 device_name_id，与映射字典严格一致。"""
        tbl = MeasurementTable(
            idx=np.array([1, 2], dtype=np.int64),
            name=np.array(["m1", "m2"], dtype=object),
            device_type=np.array(["ACNode", "ACNode"], dtype=object),
            device_name=np.array([1, "1"], dtype=object),
            meas_type=np.array(["V", "V"], dtype=object),
            weight=np.array([1.0, 1.0], dtype=np.float64),
            valid=np.array([True, True], dtype=bool),
            value=np.array([1.0, 1.01], dtype=np.float64),
            device_type_code=np.array([1, 1], dtype=np.int16),
            angle_mask=np.array([False, False], dtype=bool),
            meas_type_code=np.array([1, 1], dtype=np.int16),
        )
        ppc = build_meas_ppc_from_table(tbl)
        self.assertEqual(int(ppc["device_names"].size), 1)
        self.assertEqual(int(ppc["device_name_id_by_name"]["1"]), 0)
        np.testing.assert_array_equal(ppc["meas"][:, ppc["meas_cols"]["device_name_id"]].astype(np.int64), [0, 0])

    def test_fluid_heat_load_leaf_return_and_steam_source_mixing_helpers(self) -> None:
        """验证热负荷混流回水节点与蒸汽源混流节点的精确判别逻辑与安全目标函数防 0*Inf。"""
        # 热负荷 0 挂在叶回水节点 1（deg=1）；热负荷 1 挂在混流回水节点 2（deg=2）
        net_h = SimpleNamespace(
            load_explicit_return=np.array([True, True], dtype=bool),
            load_flow_set=np.array([2.0, 2.0], dtype=np.float64),
            load_return_node_pos=np.array([1, 2], dtype=np.int64),
            edge_i=np.array([0, 2, 2], dtype=np.int64),
            edge_j=np.array([1, 3, 4], dtype=np.int64),
            source_return_node_pos=np.array([0], dtype=np.int64),
            exchanger_primary_return=np.array([], dtype=np.int64),
            exchanger_secondary_return=np.array([], dtype=np.int64),
        )
        self.assertTrue(FluidStateEstimator._is_heat_load_pure_leaf_return(net_h, 0))
        self.assertFalse(FluidStateEstimator._is_heat_load_pure_leaf_return(net_h, 1))

        # 蒸汽源 0 单源叶节点（非混流），蒸汽源 1/2 共点（混流）
        net_s = SimpleNamespace(
            source_supply_node_pos=np.array([0, 2, 2], dtype=np.int64),
            edge_i=np.array([0, 2], dtype=np.int64),
            edge_j=np.array([1, 3], dtype=np.int64),
        )
        self.assertFalse(FluidStateEstimator._is_steam_source_mixing_node(net_s, 0))
        self.assertTrue(FluidStateEstimator._is_steam_source_mixing_node(net_s, 1))

        # 流体安全目标函数阻断 0.0 * Inf = NaN
        obj_f = FluidStateEstimator._weighted_objective(
            np.array([2.0, 0.0, np.nan], dtype=np.float64),
            np.array([3.0, np.inf, 10.0], dtype=np.float64),
        )
        self.assertTrue(np.isfinite(obj_f))
        self.assertAlmostEqual(obj_f, 18.0, places=12)


if __name__ == "__main__":
    unittest.main()
