"""第 52 轮超深水全仓审计（51 项修复）专项回归单元测试。"""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csc_matrix, csr_matrix

from algorithm_parameters import PowerFlowParameters, StateEstimationParameters, load_se_parameters
from cacore.hybrid_ca import _CONTINGENCY_TABLES, _normalize_load_name
from efile_read import EBook, _read_efile_rows
from lfcore.ac_lf import ACPowerFlowCalc
from lfcore.dc_lf import DCPowerFlowCalc
from model.ac_array_model import build_ac_ppc_from_e_file
from model.dc_array_model import build_dc_ppc_from_e_file
from model.meas_array_model import (
    build_meas_ppc_from_e_file,
    meas_ppc_active_mask,
    sync_meas_ppc_from_measurement_table,
)
from model.meas_model import (
    MEAS_STATUS_NORMAL,
    MEAS_STATUS_PSEUDO,
    EstimateResult,
    Measurement,
    MeasurementList,
    MeasurementTable,
    ObservabilityResult,
    enrich_observability_transparency,
    normalize_pseudo_measurement_object,
)
from model.ppc_topology import _hybrid_converter_topology_signature
from secore.fluid_se import FluidStateEstimator
from secore.meas_prefilter import check_single_fluid_measurement_prefilter
from secore.mkl_pardiso import MKLPardisoFactor, is_mkl_pardiso_available
from secore.se_bdr_engine import WoodburyAnchorState, finalize_masked_electric_result
from secore.se_math import (
    LowerNormalEquationCscPlan,
    NormalEquationAssemblyPlan,
    NormalEquationSolver,
    _simplicial_selected_inverse_fast,
    _solve_dense_normal_equations,
    _spearman_corr_fast,
    compute_normalized_residuals_for_bad_data,
    inverse_gain_for_bad_data,
)
from secore.se_wls_solver import (
    make_factor_snapshot,
    resolve_estimator_pseudo_quota_max,
    verify_tangent_kkt_converged,
)


class TestRound52DeepAuditFixes(unittest.TestCase):
    """覆盖第 52 轮 P0/P1/P2 核心修复的确定性单元测试。"""

    def test_p0_m1_dense_solve_and_inverse_reject_nan(self) -> None:
        """[P0-M1] 稠密正规方程求解与求逆严禁让 NaN 穿透或缓存损坏因子。"""
        G_nan = np.array([[4.0, np.nan], [np.nan, 4.0]], dtype=np.float64)
        rhs = np.array([1.0, 2.0], dtype=np.float64)
        dx, fdiag, fac = _solve_dense_normal_equations(G_nan, rhs, True, return_factor=True)
        self.assertTrue(np.all(np.isnan(dx)))
        self.assertIsNone(fdiag)
        self.assertIsNone(fac)
        self.assertIsNone(inverse_gain_for_bad_data(G_nan))

        # 合法 SPD 矩阵正常求解并返回可用因子
        G_ok = np.array([[4.0, 1.0], [1.0, 3.0]], dtype=np.float64)
        dx_ok, fdiag_ok, fac_ok = _solve_dense_normal_equations(G_ok, rhs, True, return_factor=True)
        self.assertIsNotNone(fac_ok)
        self.assertIsNotNone(fdiag_ok)
        np.testing.assert_allclose(G_ok @ dx_ok, rhs, atol=1e-12)

    def test_p0_m2_degenerate_col_scaling_consistency(self) -> None:
        """[P0-M2] NormalEquationSolver 退化列缩放采用单位度量 1.0，原空间阻尼不坍缩 1e12 倍。"""
        G = np.diag([1.0e10, 1.0, 0.0]).astype(np.float64)
        rhs = np.array([1.0, 1.0, 1.0], dtype=np.float64)
        beta = 1.0
        sol_dense, _ = NormalEquationSolver().solve(G, rhs, damping=beta, auto_scale=True)
        sol_sparse, _ = NormalEquationSolver().solve(csc_matrix(G), rhs, damping=beta, auto_scale=True)
        # 退化第 3 列 (diag=0 <= 1e-12) 按 safe_dg=1.0 施加阻尼 beta=1.0，解应为 1.0 / 1.0 = 1.0（而非 1e12）
        self.assertAlmostEqual(float(sol_dense[2]), 1.0, places=9)
        self.assertAlmostEqual(float(sol_sparse[2]), 1.0, places=9)

    def test_p0_m3_simplicial_selected_inverse_guards(self) -> None:
        """[P0-M3] _simplicial_selected_inverse_fast 必须拦截零/NaN 对角元与非闭包缺失元。"""
        # 1. 零对角元
        L_zero = csc_matrix(np.array([[2.0, 0.0], [1.0, 0.0]], dtype=np.float64))
        self.assertIsNone(_simplicial_selected_inverse_fast(L_zero))
        # 2. 非闭包下三角：第 0 列在行 1、2 有非零元，但第 1 列缺 (2, 1) 闭包元
        L_non_closed = csc_matrix(
            (
                np.array([2.0, 1.0, 1.0, 2.0, 2.0], dtype=np.float64),
                np.array([0, 1, 2, 1, 2], dtype=np.int32),
                np.array([0, 3, 4, 5], dtype=np.int32),
            ),
            shape=(3, 3),
        )
        self.assertIsNone(_simplicial_selected_inverse_fast(L_non_closed))
        # 3. 合法闭包下三角应精确还原逆矩阵下三角
        L_ok = csc_matrix(np.array([[2.0, 0.0, 0.0], [1.0, 3.0, 0.0], [0.5, 1.0, 4.0]], dtype=np.float64))
        Z = _simplicial_selected_inverse_fast(L_ok)
        self.assertIsNotNone(Z)
        G_inv_ref = np.linalg.inv((L_ok @ L_ok.T).toarray())
        np.testing.assert_allclose(np.tril(Z.toarray()), np.tril(G_inv_ref), atol=1e-12)

    def test_p1_m1_m2_m3_spearman_tiny_weight_and_plans(self) -> None:
        """[P1-M1/M2/M3] 平均秩 Spearman、极小权重无量纲残差与装配计划防护。"""
        zeros = np.zeros(16, dtype=np.float64)
        self.assertEqual(_spearman_corr_fast(zeros, zeros), 0.0)
        x_t = np.array([1, 1, 2, 2, 3, 3, 4, 4, 5, 5], dtype=np.float64)
        self.assertAlmostEqual(_spearman_corr_fast(x_t, x_t), 1.0, places=12)

        # w = 1e-16 < 1e-12 时，无量纲 h = w*lev = 0.25，不应被误判临界或按 1e-12 截断
        w = np.array([1.0e-16, 1.0e2], dtype=np.float64)
        lev = np.array([0.25e16, 0.25e-2], dtype=np.float64)
        res = np.array([2.0e8, 2.0e-1], dtype=np.float64)
        rn, crit = compute_normalized_residuals_for_bad_data(res, w, lev, shrinkage_gamma=0.0)
        self.assertFalse(bool(crit[0]))
        expected = 2.0 / math.sqrt(0.75)
        self.assertAlmostEqual(float(rn[0]), expected, places=9)
        self.assertAlmostEqual(float(rn[1]), expected, places=9)

        # 装配计划：拓扑不匹配抛 ValueError，scale=0.0 遇 Inf 残差不产生 NaN
        H1 = csr_matrix(np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64))
        H2 = csr_matrix(np.array([[1.0, 1.0], [0.0, 1.0]], dtype=np.float64))
        plan_full = NormalEquationAssemblyPlan.from_jacobian(H1)
        plan_low = LowerNormalEquationCscPlan.from_jacobian(H1)
        with self.assertRaises(ValueError):
            plan_full.assemble(H2, np.ones(2), np.ones(2))
        with self.assertRaises(ValueError):
            plan_low.assemble(H2, np.ones(2), np.ones(2))
        g0, r0 = plan_full.assemble(H1, np.array([np.inf, -np.inf]), np.zeros(2), uniform_weight=0.0)
        self.assertTrue(np.all(g0 == 0.0) and np.all(r0 == 0.0))
        gl0, rl0 = plan_low.assemble(H1, np.array([np.inf, -np.inf]), np.zeros(2), uniform_weight=0.0)
        self.assertTrue(np.all(gl0 == 0.0) and np.all(rl0 == 0.0))

    def test_p1_p1_p3_pf1_pardiso_and_prefilter(self) -> None:
        """[P1-P1/P3/PF1] PARDISO 拒绝负阻尼/兼容只读右端；流体预过滤规范化带空白小写类型名。"""
        params = SimpleNamespace(
            enable_measurement_prefilter=True,
            prefilter_dead_island_zero_tol=1e-3,
            prefilter_pressure_min=0.0,
            prefilter_pressure_max=100.0,
        )
        reason = check_single_fluid_measurement_prefilter(
            meas_type="  pressure ",
            value=-5.0,
            weight=100.0,
            valid=True,
            status=MEAS_STATUS_NORMAL,
            is_dead_or_inactive=False,
            params=params,
        )
        self.assertTrue(bool(reason))

        if is_mkl_pardiso_available():
            ia = np.array([0, 1, 2], dtype=np.int32)
            ja = np.array([0, 1], dtype=np.int32)
            fac = MKLPardisoFactor(2, ia, ja)
            try:
                with self.assertRaises(ValueError):
                    fac.factorize_inplace(np.array([4.0, 9.0]), damping=float("nan"))
                fac.factorize_inplace(np.array([4.0, 9.0]), damping=0.0)
                with self.assertRaises(ValueError):
                    fac.update_damping_and_factorize(-1.0)
                rhs_ro = np.array([8.0, 27.0], dtype=np.float64)
                rhs_ro.flags.writeable = False
                sol = fac.solve(rhs_ro)
                np.testing.assert_allclose(sol, np.array([2.0, 3.0]), atol=1e-12)
            finally:
                fac.close()

    def test_p0_e1_e2_e3_e5_electric_bdr_and_tangent_kkt(self) -> None:
        """[P0-E1/E2 & P1-E1/E3/E5] Woodbury 事务快照、瞬态切片缓存隔离、切空间 KKT 与配额覆写。"""
        st = WoodburyAnchorState()
        st.factor = object()
        st.factor_version = 7
        st.H = csr_matrix(np.eye(2))
        st.weights = np.array([1.0, 2.0])
        st.x = np.array([1.0, 0.0])
        st.leverage = np.array([0.5, 0.5])
        st.removed_rows = [1]
        st.u_cache[(0, 1)] = np.ones(2)
        snap = st.snapshot()
        st.clear()
        self.assertIsNone(st.factor)
        self.assertEqual(st.removed_rows, [])
        self.assertEqual(st.u_cache, {})
        st.restore(snap)
        self.assertEqual(st.factor_version, 7)
        self.assertEqual(st.removed_rows, [1])
        self.assertIn((0, 1), st.u_cache)

        # rebind_estimator_caches=False 必须保留外层 _last_factor_snapshot 并挂载瞬态快照
        H_full = csr_matrix(np.eye(2))
        tbl = MeasurementTable(
            idx=np.array([1, 2], dtype=np.int64),
            name=np.array(["m1", "m2"], dtype=object),
            device_type=np.array(["ACNode", "ACNode"], dtype=object),
            device_name=np.array(["n1", "n2"], dtype=object),
            meas_type=np.array(["V", "V"], dtype=object),
            value=np.array([1.0, 1.0], dtype=np.float64),
            weight=np.array([10.0, 10.0], dtype=np.float64),
            valid=np.array([True, True], dtype=bool),
            angle_mask=np.array([False, False], dtype=bool),
            device_type_code=np.array([1, 1], dtype=np.int16),
            meas_type_code=np.array([1, 1], dtype=np.int16),
            status_code=np.array([MEAS_STATUS_NORMAL, MEAS_STATUS_NORMAL], dtype=np.int16),
        )
        dummy_fac = SimpleNamespace(_closed=False, _factorized=True, _numeric_version=1)
        outer_snap = make_factor_snapshot(H_full, None, dummy_fac, is_unscaled_undamped=True)
        est = SimpleNamespace(
            params=SimpleNamespace(targeted_pseudo_measurement_max=2000),
            targeted_pseudo_measurement_max=5,
            _last_estimate_cholmod_factor=(id(H_full), dummy_fac),
            _last_estimate_linear_factor=(id(H_full), dummy_fac),
            _last_factor_snapshot=outer_snap,
        )
        self.assertEqual(resolve_estimator_pseudo_quota_max(est), 5)
        cur_res = EstimateResult(
            converged=True,
            iterations=1,
            objective=0.0,
            max_correction=0.0,
            residual_inf=0.0,
            x=np.array([1.0, 1.0]),
            z_est=np.array([1.0, 1.0]),
            residual=np.array([0.0, 0.0]),
            H=H_full,
            gain=None,
            measurements=[],
            observability=ObservabilityResult(True, 2, 2, 2, 0, np.array([]), []),
            measurement_table=tbl,
        )
        fin_tmp, _ = finalize_masked_electric_result(
            est,
            cur_res,
            dummy_fac,
            None,
            need_slice_finalize=True,
            active_mask=np.array([True, True], dtype=bool),
            n_base=2,
            masked_weights=np.array([10.0, 10.0]),
            masked_values=None,
            weight_boosted=False,
            slice_container_fn=lambda keep: (tbl, None, []),
            run_terminal_alm=False,
            rebind_estimator_caches=False,
        )
        self.assertIs(est._last_factor_snapshot, outer_snap)
        self.assertIs(getattr(fin_tmp, "_transient_exact_factor", None), dummy_fac)

        # verify_tangent_kkt_converged：强耦合零注入下表面梯度小但切空间步长巨大 -> False
        H_tan = csr_matrix(np.array([[1.0, 1.0], [1.0, 1.0 + 1.0e-3]], dtype=np.float64))
        w_tan = np.array([1.0e6, 1.0], dtype=np.float64)
        # 构造切空间方向 dx = [1, -1] 对应的残差 r = H dx = [0, -1e-3]
        rhs_tan = np.asarray(H_tan.T @ (w_tan * np.array([0.0, -1.0e-3])), dtype=np.float64).ravel()
        ok_tan, dx_tan = verify_tangent_kkt_converged(
            np.array([1.0, 1.0]),
            rhs_tan,
            H_tan,
            w_tan,
            np.array([0, 1], dtype=np.intp),
            0.1,
            1.9,
            tol=1.0e-6,
        )
        self.assertFalse(ok_tan)
        self.assertGreater(dx_tan, 0.5)

    def test_p0_f1_f2_fluid_iter_guard_and_bounds_isolation(self) -> None:
        """[P0-F1/F2 & P2-F1] 流体 _cur_solve_iter 非 None、耦合注流关闭硬上界与边界只读隔离。"""
        net = SimpleNamespace(
            prepare=lambda: net,
            prepared=True,
            potential_power=1,
            prefix="Water",
            thermal=False,
            steam=False,
            nodes=[SimpleNamespace(idx=1, pressure=5.0), SimpleNamespace(idx=2, pressure=5.0)],
            edges=[],
            controllers=[],
            heat_exchangers=[],
            storages=[],
            sources=[SimpleNamespace(idx=1)],
            source_is_pressure_controlled=np.array([True], dtype=bool),
            source_pressure_set=np.array([5.0], dtype=np.float64),
            regulated_edge_pos=np.empty(0, dtype=np.int64),
            demand=np.array([0.0, 1.0], dtype=np.float64),
            fixed_injection=np.zeros(2, dtype=np.float64),
            node_pressure=np.array([5.0, 5.0], dtype=np.float64),
        )
        se_params = StateEstimationParameters(
            tol=1e-6,
            max_iter=50,
            diff_step=1e-6,
            flat_start=True,
            bad_threshold=3.0,
            max_remove=10,
            targeted_pseudo_measurement_max=100,
            targeted_pseudo_measurement_redundancy_ratio=0.0,
            targeted_pseudo_measurement_step=10,
            voltage_floor=0.1,
            min_current_voltage=0.05,
            power_flow_tol=1e-6,
            power_flow_max_iter=30,
            power_flow_min_voltage=0.1,
        )
        est = FluidStateEstimator(net, measurements=[], parameters=se_params)
        self.assertEqual(est._cur_solve_iter, 99)
        est.n_potential = 2
        est.n_regulated = 0
        est.state_count = 2
        est.base_regulated_flow = 2
        est.end_regulated_flow = 2
        est.base_passive_flow = 2
        est.n_passive_flow = 0
        est.base_supply_temperature = 2
        est.base_temperature = 2
        est.base_enthalpy = 2
        est.active_measurements = MeasurementList()
        # 默认无注流耦合时存在 pressure_upper
        env_default = est._maximum_principle_envelope()
        self.assertIn("pressure_upper", env_default)
        # 挂载注流耦合器或存在负负荷时关闭压力硬上界
        est._has_coupling_injection = True
        self.assertNotIn("pressure_upper", est._maximum_principle_envelope())
        est._has_coupling_injection = False
        net.demand = np.array([0.0, -2.0], dtype=np.float64)
        self.assertNotIn("pressure_upper", est._maximum_principle_envelope())

        # state_bounds 拷贝隔离
        net.demand = np.array([0.0, 1.0], dtype=np.float64)
        est.state_base_scales = lambda: np.ones(2, dtype=np.float64)
        lo1, hi1 = est.state_bounds()
        orig_hi0 = float(hi1[0])
        hi1[0] = -999.0
        _, hi2 = est.state_bounds()
        self.assertAlmostEqual(float(hi2[0]), orig_hi0, places=9)

    def test_p0_l1_l2_zero_branch_dsu_and_converter_signature(self) -> None:
        """[P0-L1/L2] 跨中间节点零阻抗冲突报错、同值冗余放行及换流器设定值纳入拓扑签名。"""
        with tempfile.TemporaryDirectory() as td:
            model_hdr = "<Model>\n@ p_base u_unit p_unit i_unit\n# 100 kV MW kA\n</Model>\n"
            # 1. DC 跨中间节点 (1 --0-- 2 --0-- 3) 短接不同电压定压源 -> ValueError
            dc_conflict = Path(td) / "dc_conflict.e"
            dc_conflict.write_text(
                model_hdr
                + "<DCNode>\n@ idx name vbase run_stat\n# 1 n1 10 1\n# 2 n2 10 1\n# 3 n3 10 1\n</DCNode>\n"
                "<DCGenerator>\n@ idx name node control_type v_set p_set run_stat\n"
                "# 1 g1 1 V 10.0 0.0 1\n# 2 g2 3 V 10.5 0.0 1\n</DCGenerator>\n"
                "<DCZeroBranch>\n@ idx name i_node j_node run_stat\n# 1 z1 1 2 1\n# 2 z2 2 3 1\n</DCZeroBranch>\n",
                encoding="utf-8",
            )
            pf_params = PowerFlowParameters(
                tol=1e-6,
                max_iter=30,
                min_voltage=0.1,
                divergence_threshold=1e3,
            )
            ppc_dc_bad = build_dc_ppc_from_e_file(dc_conflict)
            calc_dc = DCPowerFlowCalc(ppc_dc_bad, parameters=pf_params)
            # 关闭拓扑预缩并，强制走显式零阻抗电位法 + 跨中间节点定压源 DSU 校验路径
            orig_prep_topo = calc_dc._prepare_direct_ppc_topology

            def _keep_all_dc_nodes() -> None:
                orig_prep_topo()
                calc_dc._topology_arrays = None
                calc_dc.N = 3
                calc_dc.alive_bus_idx = np.array([1, 2, 3], dtype=np.int32)
                calc_dc.alive_bus_pos = np.array([0, 1, 2], dtype=np.int32)
                calc_dc._topology_terminal_solver_positions = lambda *a, **k: None
                calc_dc._topology_single_solver_positions = lambda *a, **k: None
                calc_dc._alive_node_lookup_array = lambda: np.array([-1, 0, 1, 2], dtype=np.int32)

            calc_dc._prepare_direct_ppc_topology = _keep_all_dc_nodes
            with self.assertRaises(ValueError):
                calc_dc.prepare()

            # 2. AC 跨中间节点短接相角差 360° (2π 模等价) 且同电压的两台平衡机 -> 冗余跳过并正常收敛
            ac_2pi = Path(td) / "ac_2pi.e"
            ac_2pi.write_text(
                model_hdr
                + "<ACNode>\n@ idx name vbase run_stat\n# 1 n1 10 1\n# 2 n2 10 1\n# 3 n3 10 1\n</ACNode>\n"
                "<ACGenerator>\n@ idx name node control_type v_set theta_set p_set q_set run_stat\n"
                "# 1 g1 1 PH 10.0 0.0 0.0 0.0 1\n# 2 g2 3 PH 10.0 360.0 0.0 0.0 1\n</ACGenerator>\n"
                "<ACZeroBranch>\n@ idx name i_node j_node run_stat\n# 1 z1 1 2 1\n# 2 z2 2 3 1\n</ACZeroBranch>\n",
                encoding="utf-8",
            )
            ppc_ac_ok = build_ac_ppc_from_e_file(ac_2pi)
            calc_ac = ACPowerFlowCalc(ppc_ac_ok, parameters=pf_params)
            calc_ac.prepare()
            self.assertEqual(calc_ac.run(), 0)

        # 3. 换流器 v_ac_set / v_dc_set 变更必须引起签名变化
        dcac_a = np.zeros((1, 20), dtype=np.float64)
        dcac_a[0, 1] = 1.0
        dcac_b = dcac_a.copy()
        from model.hybrid_array_model import DCAC_COLS

        dcac_a[0, DCAC_COLS["v_ac_set"]] = 1.00
        dcac_b[0, DCAC_COLS["v_ac_set"]] = 1.05
        self.assertNotEqual(
            _hybrid_converter_topology_signature({"dcac": dcac_a}),
            _hybrid_converter_topology_signature({"dcac": dcac_b}),
        )

    def test_p1_l6_l7_l8_l9_p2_l2_meas_efile_params_ca(self) -> None:
        """[P1-L6/L7/L8/L9 & P2-L2] 测量表/透明化/E-file 解析/参数覆写与 CA 别名清洗。"""
        with tempfile.TemporaryDirectory() as td:
            # 多 <Measurement> 尾空块不应报错
            mf = Path(td) / "multi_meas.meas"
            mf.write_text(
                "<Measurement>\n"
                "@ idx name dev_type dev_name meas_type weight valid value\n"
                "# 1 m1 ACNode n1 V 100 1 1.0\n"
                "</Measurement>\n"
                "<Measurement>\n"
                "</Measurement>\n",
                encoding="utf-8",
            )
            mppc = build_meas_ppc_from_e_file(mf)
            self.assertEqual(len(mppc["idx_array"]), 1)

            # meas_ppc_active_mask 过滤 NaN 且支持 exclude_angle=True
            mppc["value_array"] = np.array([1.0, np.nan, 0.5], dtype=np.float64)
            mppc["weight_array"] = np.array([10.0, 10.0, 10.0], dtype=np.float64)
            mppc["valid_array"] = np.array([True, True, True], dtype=bool)
            mppc["status_array"] = np.array([MEAS_STATUS_NORMAL] * 3, dtype=np.int16)
            mppc["angle_mask_array"] = np.array([False, False, True], dtype=bool)
            mppc.pop("meas", None)
            self.assertEqual(meas_ppc_active_mask(mppc).tolist(), [True, False, True])
            self.assertEqual(meas_ppc_active_mask(mppc, exclude_angle=True).tolist(), [True, False, False])

            # 未闭合 <Block 抛 SyntaxError；行内空白分隔 '#' 回退逐行解析
            bad_e = Path(td) / "unclosed.e"
            bad_e.write_text("<ACNode\n@ idx name\n# 1 n1\n", encoding="utf-8")
            with self.assertRaises(SyntaxError):
                EBook(bad_e)
            with self.assertRaises(SyntaxError):
                _read_efile_rows(bad_e)

            hash_e = Path(td) / "inline_hash.e"
            hash_e.write_text("<T>\n@ idx name\n# 1 a # b\n</T>\n", encoding="utf-8")
            rows_h = _read_efile_rows(hash_e)
            self.assertEqual(len(rows_h["T"]["rows"]), 1)

            # 参数文件去引号、_parse_opt_int 保留 0 拒绝负值、with_overrides 安全解析字符串布尔与 5 个补齐字段
            para_f = Path(td) / "test.para"
            para_f.write_text(
                "<StateEstimationParameter>\n@ name value\n"
                "# tol '1e-6'\n# max_iter 50\n# diff_step 1e-6\n# flat_start 'false'\n"
                "# bad_threshold 3.0\n# max_remove 0\n# targeted_pseudo_measurement_max 10\n"
                "# targeted_pseudo_measurement_redundancy_ratio 0.0\n# targeted_pseudo_measurement_step 5\n"
                "# voltage_floor 0.1\n# min_current_voltage 0.05\n# power_flow_tol 1e-6\n"
                "# power_flow_max_iter 30\n# power_flow_min_voltage 0.1\n"
                "</StateEstimationParameter>\n",
                encoding="utf-8",
            )
            p_loaded = load_se_parameters(para_f)
            self.assertFalse(p_loaded.flat_start)
            self.assertEqual(p_loaded.max_remove, 0)
            p_ov = p_loaded.with_overrides(flat_start="false", voltage_floor=0.25, power_flow_max_iter=45)
            self.assertFalse(p_ov.flat_start)
            self.assertAlmostEqual(p_ov.voltage_floor, 0.25)
            self.assertEqual(p_ov.power_flow_max_iter, 45)

            para_neg = Path(td) / "neg.para"
            para_neg.write_text(
                para_f.read_text(encoding="utf-8").replace("# max_remove 0", "# max_remove -3"),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_se_parameters(para_neg)

        # normalize_pseudo_measurement_object 缺 code 时回退字符串；透明化排除 T1_CONTROL / COUPLING_STATE_PRIOR
        m_v = Measurement(1, "pv", "ACNode", "n1", "V", 10.0, True, 0.5, status=MEAS_STATUS_PSEUDO, meas_type_code=0)
        normalize_pseudo_measurement_object(m_v, weight_v=0.1, weight_pq=0.01)
        self.assertEqual(m_v.value, 1.0)
        self.assertAlmostEqual(m_v.weight, 0.1)

        tbl_tr = MeasurementTable(
            idx=np.array([1, 2, 3], dtype=np.int64),
            name=np.array(["r1", "c1", "c2"], dtype=object),
            device_type=np.array(["ACNode", "E2H", "E2H"], dtype=object),
            device_name=np.array(["n1", "e1", "e2"], dtype=object),
            meas_type=np.array(["V", "T1_CONTROL", "COUPLING_STATE_PRIOR"], dtype=object),
            value=np.array([1.0, 1.0, 1.0], dtype=np.float64),
            weight=np.array([100.0, 1e-7, 1e-7], dtype=np.float64),
            valid=np.array([True, True, True], dtype=bool),
            angle_mask=np.array([False, False, False], dtype=bool),
            device_type_code=np.array([1, 0, 0], dtype=np.int16),
            meas_type_code=np.array([1, 0, 0], dtype=np.int16),
            status_code=np.array([MEAS_STATUS_NORMAL, MEAS_STATUS_PSEUDO, MEAS_STATUS_PSEUDO], dtype=np.int16),
        )
        obs_tr = enrich_observability_transparency(
            ObservabilityResult(True, 1, 1, 3, 0, np.array([]), []),
            measurement_table=tbl_tr,
        )
        self.assertEqual(obs_tr.pseudo_filled_state_count, 0)

        # CA 别名对齐与引号负荷名剥离
        self.assertIn(("AC3WTransformer", "ACThreeWindingTransformer"), _CONTINGENCY_TABLES)
        self.assertEqual(_normalize_load_name(7, "'L_7'"), "L_7")
        self.assertEqual(_normalize_load_name(7, "''"), "load_7")


if __name__ == "__main__":
    unittest.main()
