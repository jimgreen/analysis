"""第 60 轮全仓超深水审计修复专项回归测试（覆盖 P0/P1/P2 核心边界复现用例）。"""

import pickle
from types import SimpleNamespace
import unittest
import numpy as np
from scipy.sparse import csc_matrix, csr_matrix, eye as sp_eye

from lfcore.common import LazyResultDict
from model.multi_energy_model import _device_row_by_idx, _endpoint_device_type
from secore import fluid_se as fluid_se_mod
from secore.hybrid_electric_se import HybridElectricEstimatorMixin
from secore.mkl_pardiso import MKLPardisoFactor, MKLPardisoFactorizationError, is_mkl_pardiso_available
from secore.se_electric_base import BaseElectricStateEstimator
from secore.se_math import (
    CholmodAAtNormalEquationPlan,
    CholmodAAtNormalEquationSolver,
    NielsenTrustRegionController,
    build_equilibrated_superlu_factor,
    build_normal_equations,
    compute_equilibrated_alm_weights,
    nielsen_lm_damping_update,
    observability_rank_details,
    pad_curvature_columns_to_slots,
    unanchored_angle_state_indices,
    unanchored_potential_island_state_indices,
    unanchored_voltage_island_state_indices,
)
from secore.se_wls_solver import retract_complex_voltage_step


class TestRound60DeepAuditFixes(unittest.TestCase):
    """覆盖第 60 轮四路超深水审计确认的核心缺陷修复。"""

    def test_aat_plan_zero_weight_bumps_assembly_version_and_no_stale_factor(self) -> None:
        """P0-1: 全零权早退必须递增装配版本号，避免 PARDISO 复用旧非零因子静默返回错解。"""
        n = 64
        H = sp_eye(n, format="csr", dtype=np.float64)
        plan = CholmodAAtNormalEquationPlan.from_jacobian(H)
        solver = CholmodAAtNormalEquationSolver(assume_fixed_pattern=True, ordering_method="auto")
        r = np.ones(n, dtype=np.float64)
        A1, rhs1 = plan.assemble(H, r, np.full(n, 100.0, dtype=np.float64), uniform_weight=100.0, weights_are_uniform=True)
        v1 = getattr(A1, "_aat_assembly_version", None)
        dx1, _ = solver.solve(A1, np.ones(n, dtype=np.float64), damping=1.0, return_factor_diag=False)
        self.assertTrue(np.allclose(dx1, 1.0 / 101.0, rtol=1e-6))

        A2, rhs2 = plan.assemble(H, r, np.zeros(n, dtype=np.float64), uniform_weight=0.0, weights_are_uniform=True)
        v2 = getattr(A2, "_aat_assembly_version", None)
        self.assertNotEqual(v1, v2)
        self.assertTrue(np.allclose(rhs2, 0.0))
        dx2, _ = solver.solve(A2, np.ones(n, dtype=np.float64), damping=1.0, return_factor_diag=False)
        self.assertTrue(np.allclose(dx2, 1.0, rtol=1e-6))

    def test_fluid_spsolve_imported_and_real_tbal_plan_key_used(self) -> None:
        """P0-2 & P0-3: fluid_se 必须正确导入 spsolve，且 _find_slave_passive_flow_mask 读取真实 tbal_plan 键。"""
        self.assertTrue(hasattr(fluid_se_mod, "spsolve") and callable(fluid_se_mod.spsolve))
        est = object.__new__(fluid_se_mod.FluidStateEstimator)
        net = SimpleNamespace(
            passive_edge_pos=np.array([0, 1], dtype=np.int64),
            edge_i=np.array([0, 1], dtype=np.int64),
            edge_j=np.array([1, 2], dtype=np.int64),
            thermal=True,
            steam=False,
        )
        est.network = net
        est.n_potential = 3
        est.base_passive_flow = 3
        est.n_passive_flow = 2
        est._mixed_active = lambda: True
        est._mixed_q_deriv = np.array([1.0, 1.0], dtype=np.float64)
        est.active_measurements = ()
        # 仅提供真实编译计划结构 tbal_plan["he_passive_idx"]（不含假键 "tbal_nodes"）
        est._get_compiled_meas_plan = lambda active: {
            "tbal_plan": {"he_passive_idx": np.array([0], dtype=np.int64)},
            "adv_passive_idx": np.array([], dtype=np.int64),
        }
        H = csr_matrix((np.array([1.0, 1.0]), (np.array([0, 1]), np.array([3, 4]))), shape=(2, 5))
        sm = est._find_slave_passive_flow_mask(H, col_offset=0, pipe_law_row_mask=np.array([True, True]))
        self.assertEqual(sm.tolist(), [False, True])

    def test_hybrid_real_voltage_observation_handles_sparse_zero_tie_dict(self) -> None:
        """P0-5: AC 稀疏 zero_tie_components 字典缺少单节点普通母线键时不抛 KeyError。"""
        hyb = object.__new__(HybridElectricEstimatorMixin)
        hyb._real_voltage_observation_nodes = lambda side: {}
        ac_sub = SimpleNamespace(
            node_pos={10: 0, 20: 1},
            zero_tie_component_by_pos=np.array([0, 1], dtype=np.int32),
            zero_tie_components={1: np.array([1, 2], dtype=np.int32)},  # 仅收录 >1 节点分量，缺少 cid=0
            nodes=[SimpleNamespace(idx=10), SimpleNamespace(idx=20), SimpleNamespace(idx=30)],
        )
        hyb._ac_sub_estimator = ac_sub
        hyb._dc_sub_estimator = None
        self.assertIsNone(hyb._real_voltage_observation_value_for_side_node("ac", 10))

    def test_unanchored_potential_local_supernode_anchor_does_not_mask_other_island(self) -> None:
        """P1-1: 局部超级节点锚定不得误判整个连通分量已锚定（4 节点秩 3 反例）。"""
        # p0 - p1 = 0, p2 - p3 = 0, 2*p0 - p1 + p2 - p3 = 0 => 真实零空间 span([0, 0, 1, 1]^T)
        H = csr_matrix(
            np.array(
                [
                    [1.0, -1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, -1.0],
                    [2.0, -1.0, 1.0, -1.0],
                ],
                dtype=np.float64,
            )
        )
        unanch = unanchored_potential_island_state_indices(H, 4)
        self.assertEqual(len(unanch), 1)
        self.assertIn(unanch[0], {2, 3})

    def test_alm_weights_and_normal_equations_immune_to_zero_weight_inf(self) -> None:
        """P1-2 & P2-2: 零权停用行含 Inf 导数不得经 0.0*Inf=NaN 毒化 ALM 等式罚权与正规阵。"""
        H = csr_matrix(
            np.array(
                [
                    [1.0, -1.0],
                    [1.0, 0.0],
                    [np.inf, 0.0],
                ],
                dtype=np.float64,
            )
        )
        w = np.array([10.0, 10.0, 0.0], dtype=np.float64)
        eq_mask = np.array([True, False, False], dtype=bool)
        w_alm = compute_equilibrated_alm_weights(H, w, eq_mask)
        self.assertTrue(np.isfinite(w_alm[0]) and w_alm[0] >= 10.0)

        G, rhs = build_normal_equations(H, np.array([1.0, 2.0, np.inf]), w)
        G_arr = G.toarray() if hasattr(G, "toarray") else np.asarray(G)
        self.assertTrue(np.all(np.isfinite(G_arr)))
        self.assertTrue(np.all(np.isfinite(rhs)))

    def test_equilibrated_superlu_zero_diag_with_tiny_pos_diag_no_inf(self) -> None:
        """P1-6: 极小正对角与零对角共存时均衡 SuperLU 不得缩放至 1e150 溢出 +Inf。"""
        G = csc_matrix(np.diag([1.0, 1.0e-300, 0.0]))
        fac = build_equilibrated_superlu_factor(G, ridge_rel=1.0e-12)
        self.assertIsNotNone(fac)
        sol = fac.solve(np.ones(3, dtype=np.float64))
        self.assertTrue(np.all(np.isfinite(sol)))

    def test_observability_small_sparse_structural_plus_numeric_nullspace(self) -> None:
        """P1-5: 小规模稀疏矩阵并存结构零列与数值零空间时必须报出全部真实缺秩维数。"""
        # 列 0 全零；列 1..3 构成秩 2 相对环；列 4 独立锚定 => 真实秩=3, 缺秩=2
        H = csr_matrix(
            np.array(
                [
                    [0.0, 1.0, -1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, -1.0, 0.0],
                    [0.0, -1.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
        )
        rank, deficiency, _, _ = observability_rank_details(H, 5)
        self.assertEqual(rank, 3)
        self.assertEqual(deficiency, 2)

    def test_unanchored_angle_and_voltage_canonicalize_duplicate_entries(self) -> None:
        """P1-7: 非规范 CSR 正负抵消重复坐标不得制造虚假连通/虚假锚定。"""
        # 行 0: th0 - th1; 行 1: (+1)*th0 + (-1)*th0 + 1*th2 => 化简后 {0,1} 仍为未锚定孤岛
        data = np.array([1.0, -1.0, 1.0, -1.0, 1.0], dtype=np.float64)
        indices = np.array([0, 1, 0, 0, 2], dtype=np.int32)
        indptr = np.array([0, 2, 5], dtype=np.int32)
        H_dup = csr_matrix((data, indices, indptr), shape=(2, 3))
        H_dup.has_canonical_format = False
        self.assertEqual(unanchored_angle_state_indices(H_dup, [0, 1, 2]), [0])
        # 电压岛同理（电压列在 0,1,2，行 1 正负抵消后仅测列 2）
        H_v = csr_matrix((np.array([1.0, -1.0, 1.0, -1.0, 1.0]), np.array([0, 1, 0, 0, 2], dtype=np.int32), np.array([0, 2, 5], dtype=np.int32)), shape=(2, 3))
        H_v.has_canonical_format = False
        self.assertEqual(unanchored_voltage_island_state_indices(H_v, [0, 1, 2], anchored_voltage_cols=[2]), [0])

    def test_pardiso_update_damping_overflow_rejected(self) -> None:
        """P1-4: MKL PARDISO 原位阻尼更新溢出 +Inf 必须拒绝而非放行返回全零假解。"""
        if not is_mkl_pardiso_available():
            self.skipTest("MKL PARDISO 不可用")
        n = 5
        ia = np.arange(0, n + 1, dtype=np.int32)
        ja = np.arange(0, n, dtype=np.int32)
        fac = MKLPardisoFactor(n, ia, ja)
        try:
            fac.factorize_inplace(np.full(n, 1.0e308, dtype=np.float64), damping=0.0)
            with np.errstate(over="ignore"):
                with self.assertRaises(MKLPardisoFactorizationError):
                    fac.update_damping_and_factorize(1.0e308)
                with self.assertRaises(MKLPardisoFactorizationError):
                    fac.update_diagonal_damping_and_factorize(np.full(n, 1.0e308, dtype=np.float64))
        finally:
            fac.close()

    def test_retract_tight_box_no_bound_inversion_and_weighted_obj_safe(self) -> None:
        """P1-8 & P1-11: 极紧电压盒裁剪不倒置；零权极大残差目标计算不返回 NaN。"""
        x_old = np.array([0.0, 1.000005], dtype=np.float64)
        dx = np.array([0.01, 0.01], dtype=np.float64)
        xn = retract_complex_voltage_step(
            x_old,
            dx,
            1.0,
            np.array([0], dtype=np.int64),
            np.array([1], dtype=np.int64),
            v_min=1.0,
            v_max=1.0 + 1.0e-5,
        )
        self.assertTrue(1.0 <= float(xn[1]) <= 1.0 + 1.0e-5)

        w = np.array([1.0, 0.0], dtype=np.float64)
        r = np.array([2.0, 1.0e200], dtype=np.float64)
        obj = BaseElectricStateEstimator._weighted_objective(w, r)
        self.assertAlmostEqual(obj, 2.0, places=12)

    def test_nielsen_nan_guard_and_curvature_slot_dtype_compat(self) -> None:
        """P2-1 & P2-2: Nielsen 控制器 NaN 步长须抬升阻尼；曲率槽位兼容 int32/int64 索引。"""
        ctrl = NielsenTrustRegionController()
        lam_new, _ = ctrl.update(1.0, np.ones(3), np.ones(3), actual_drop=float("nan"), step_scale=float("nan"), diag_reg=np.array([1.0, np.nan, 2.0]))
        self.assertGreater(lam_new, 1.0)
        lam2, _ = nielsen_lm_damping_update(1.0, np.ones(3), np.ones(3), actual_drop=float("nan"), step_scale=float("nan"), diag_reg=np.array([1.0, np.nan, 2.0]))
        self.assertGreater(lam2, 1.0)

        # 曲率槽位先用 int32 退化变长字典，再用 int64 相同列模式不得膨胀槽位
        rows_long = np.arange(10, dtype=np.int32)
        V32 = csc_matrix((np.ones(10), rows_long, np.array([0, 10], dtype=np.int32)), shape=(12, 1))
        state: dict = {}
        P1 = pad_curvature_columns_to_slots(V32, state)
        V64 = csc_matrix((np.ones(10), rows_long.astype(np.int64), np.array([0, 10], dtype=np.int64)), shape=(12, 1))
        V64.indices = V64.indices.astype(np.int64, copy=False)
        P2 = pad_curvature_columns_to_slots(V64, state)
        self.assertEqual(P1.shape[1], 1)
        self.assertEqual(P2.shape[1], 1)

    def test_multi_energy_aliases_and_lazy_result_dict_pickle(self) -> None:
        """P1-19, P2-5, P2-8: HeatStorage2 & H2Compressor 别名解析与 LazyResultDict 序列化保型。"""
        self.assertEqual(_endpoint_device_type("heat", "idx_heat_storage2_t2"), "HeatStorage2")
        dummy_model = SimpleNamespace(
            HeatStorage2=[SimpleNamespace(idx=7, name="hs2")],
            H2Compressor=[SimpleNamespace(idx=3, name="h2c")],
        )
        self.assertIsNotNone(_device_row_by_idx(dummy_model, "HeatStorage", 7))
        self.assertIsNotNone(_device_row_by_idx(dummy_model, "HeatStorage2", 7))
        self.assertIsNotNone(_device_row_by_idx(dummy_model, "HydroCompressor", 3))

        ld = LazyResultDict(lambda: {"a": 1, "b": 2}, 2)
        rt = pickle.loads(pickle.dumps(ld))
        self.assertIsInstance(rt, LazyResultDict)
        self.assertEqual(dict(rt), {"a": 1, "b": 2})


if __name__ == "__main__":
    unittest.main()
