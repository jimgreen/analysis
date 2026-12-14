"""第 64 轮全仓超深水四路审计 27 项缺陷专项回归单元测试。"""

from __future__ import annotations

import io
import math
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
from scipy.sparse import csc_matrix, csr_matrix

from algorithm_parameters import PowerFlowParameters, StateEstimationParameters
from drawcore.station_svg import _as_optional_int, _book_rows_for_table
from efile_read import EBook, _read_efile_rows
from lfcore.ac_lf import ACPowerFlowCalc
from lfcore.fluid_lf import FluidPowerFlowCalc
from model.ac_array_model import BRANCH_COLS, SWITCH_COLS
from model.ppc_topology import build_ac_ppc_with_topology_from_e_file
from model.ac_model import _coerce_ac_rows
from model.dc_model import _coerce_dc_rows
from model.effective_state import _online, propagate_composite_run_states
from model.fluid_model import FluidEdge, FluidLoad, FluidMedium, FluidNetwork, FluidNode, FluidSource
from model.hybrid_array_model import _voltage_set_column as _hyb_voltage_set_column
from model.meas_model import (
    VOLTAGE_PSEUDO_MEAS_TYPE_CODES,
    Measurement,
    MeasurementTableView,
    ObservabilityResult,
    measurement_from_table_row,
    measurement_table_from_measurements,
)
from model.multi_energy_model import _float as _me_float, _int as _me_int, build_multi_energy_context_from_rows
from secore.dc_se import DCStateEstimator
from secore.fluid_se import FluidStateEstimator
from secore.se_bdr_engine import (
    WoodburyAnchorState,
    apply_electric_bdr_screen_outcome,
    run_fast_bdr_screen_stage,
    try_refresh_aat_factor_inplace,
)
from secore.se_electric_base import BaseElectricStateEstimator, print_observability
from secore.se_math import (
    CholmodAAtNormalEquationSolver,
    NielsenTrustRegionController,
    _estimate_leverage_hybrid_superlu,
    clean_sparse_explicit_zeros,
    mask_inactive_csr_rows,
    scale_csr_transpose_to_csc_safe,
    sparse_structural_rank,
)
from secore.se_wls_solver import verify_tangent_kkt_converged


def _make_se_params() -> StateEstimationParameters:
    return StateEstimationParameters(
        tol=1e-8,
        max_iter=100,
        diff_step=1e-6,
        flat_start=True,
        bad_threshold=3.0,
        max_remove=20,
        targeted_pseudo_measurement_max=2000,
        targeted_pseudo_measurement_redundancy_ratio=1.2,
        targeted_pseudo_measurement_step=10,
        voltage_floor=0.05,
        min_current_voltage=0.05,
        power_flow_tol=1e-8,
        power_flow_max_iter=50,
        power_flow_min_voltage=0.05,
    )


def _make_lf_params() -> PowerFlowParameters:
    return PowerFlowParameters(
        tol=1e-8,
        max_iter=50,
        min_voltage=0.05,
        divergence_threshold=1e6,
    )


class TestRound64DeepAuditFixes(unittest.TestCase):
    """覆盖第 64 轮 P0 / P1 / P2 核心修复。"""

    def test_p0_1_fluid_phys_eval_cache_mask_invalidation(self):
        """P0-1: _frozen_restore_mask / _pipe_law_cliff_guard 变更与回滚必须失效物理缓存。"""
        net = FluidNetwork(
            prefix="Water",
            potential_power=1,
            medium=FluidMedium(density=1000.0, heat_capacity=4.186),
            nodes=[
                FluidNode(idx=1, name="n1", pressure=10.0),
                FluidNode(idx=2, name="n2", pressure=9.0),
            ],
            pipes=[
                FluidEdge(idx=1, name="p12", kind="PIPE", i_node=1, j_node=2, conductance=10.0),
            ],
            sources=[
                FluidSource(idx=1, name="s1", node=1, pressure_set=10.0, flow_set=10.0, control_type="PRESSURE"),
            ],
            loads=[
                FluidLoad(idx=1, name="l2", node=2, flow_set=10.0),
            ],
        ).prepare()
        meas = [
            Measurement(1, "m_p1", "WaterNode", "n1", "PRESSURE", 100.0, True, 10.0),
            Measurement(2, "m_p2", "WaterNode", "n2", "PRESSURE", 100.0, True, 9.0),
            Measurement(3, "m_q12", "WaterPipe", "p12", "FLOW", 100.0, True, 10.0),
        ]
        est = FluidStateEstimator(network=net, measurements=meas, parameters=_make_se_params())
        est.prepare()
        est._configure_state_layout(mixed=True)
        x = est.initial_state()
        x[est.base_passive_flow] += 5.0

        est._frozen_restore_mask = np.zeros(est.n_passive_flow, dtype=bool)
        z_false = est.evaluate(x, meas)
        H_false = est.jacobian_sparse(x, meas).toarray()

        est._frozen_restore_mask = np.ones(est.n_passive_flow, dtype=bool)
        z_true_cached = est.evaluate(x, meas)
        H_true_cached = est.jacobian_sparse(x, meas).toarray()

        est._fluid_phys_eval_cache = None
        z_true_ref = est.evaluate(x, meas)
        H_true_ref = est.jacobian_sparse(x, meas).toarray()

        self.assertLess(float(np.max(np.abs(z_true_cached - z_true_ref))), 1e-12)
        self.assertLess(float(np.max(np.abs(H_true_cached - H_true_ref))), 1e-12)
        self.assertGreater(float(np.max(np.abs(z_true_ref - z_false))), 1.0)
        self.assertGreater(float(np.max(np.abs(H_true_ref - H_false))), 0.5)

        # restore_runtime_state 回滚同样不得命中回滚前的脏缓存
        snap = est.snapshot_runtime_state()
        est._frozen_restore_mask = np.zeros(est.n_passive_flow, dtype=bool)
        _ = est.evaluate(x, meas)
        est.restore_runtime_state(snap)
        self.assertIsNone(getattr(est, "_fluid_phys_eval_cache", None))
        z_restored = est.evaluate(x, meas)
        self.assertLess(float(np.max(np.abs(z_restored - z_true_ref))), 1e-12)

    def test_p0_2_and_p1_1_steam_load_and_source_mixing_temperature(self):
        """P0-2 & P1-1: SteamLoad 列表路径无越界且精确；混流 SteamSource TEMPERATURE 用参考点而非环境点。"""
        medium = FluidMedium(
            density=2.5,
            heat_capacity=2.08,
            reference_temperature=100.0,
            reference_enthalpy=2676.0,
            ambient_temperature=20.0,
            ambient_enthalpy=419.0,
        )
        net = FluidNetwork(
            prefix="Steam",
            potential_power=2,
            steam=True,
            medium=medium,
            nodes=[
                FluidNode(idx=1, name="sn1", pressure=10.0, enthalpy=2790.0),
                FluidNode(idx=2, name="sn2", pressure=9.5, enthalpy=2780.0),
                FluidNode(idx=3, name="sn3", pressure=9.0, enthalpy=2770.0),
            ],
            pipes=[
                FluidEdge(idx=1, name="sp12", kind="PIPE", i_node=1, j_node=2, conductance=10.0),
                FluidEdge(idx=2, name="sp13", kind="PIPE", i_node=1, j_node=3, conductance=10.0),
            ],
            sources=[
                FluidSource(
                    idx=1,
                    name="ss1",
                    node=1,
                    pressure_set=10.0,
                    flow_set=20.0,
                    enthalpy_set=2800.0,
                    control_type="PRESSURE",
                ),
            ],
            loads=[
                FluidLoad(idx=1, name="sl1", node=2, flow_set=10.0),
                FluidLoad(idx=2, name="sl2", node=3, flow_set=10.0),
            ],
        ).prepare()
        meas_list = [
            Measurement(1, "m_sh", "SteamSource", "ss1", "TEMPERATURE", 100.0, True, 159.6),
            Measurement(2, "m_lh1", "SteamLoad", "sl1", "ENTHALPY", 100.0, True, 2780.0),
            Measurement(3, "m_lh2", "SteamLoad", "sl2", "ENTHALPY", 100.0, True, 2770.0),
            Measurement(4, "m_lt2", "SteamLoad", "sl2", "TEMPERATURE", 100.0, True, 145.0),
        ]
        est = FluidStateEstimator(network=net, measurements=meas_list, parameters=_make_se_params())
        est.prepare()
        x = est.initial_state()
        x[0] = 100.0
        x[1] = 90.0
        x[2] = 80.0
        x[est.base_enthalpy + 0] = 2790.0
        x[est.base_enthalpy + 1] = 2780.0
        x[est.base_enthalpy + 2] = 2770.0

        # 非表列表路径不应抛 IndexError，且 SteamLoad 精确取节点焓与导数
        vals = est.evaluate(x, list(meas_list))
        H = est.jacobian_sparse(x, list(meas_list)).toarray()

        expected_src_t = 100.0 + (2800.0 - 2676.0) / 2.08
        expected_l2_t = 100.0 + (2770.0 - 2676.0) / 2.08
        self.assertAlmostEqual(float(vals[0]), expected_src_t, places=6)
        self.assertAlmostEqual(float(vals[1]), 2780.0, places=6)
        self.assertAlmostEqual(float(vals[2]), 2770.0, places=6)
        self.assertAlmostEqual(float(vals[3]), expected_l2_t, places=6)
        self.assertAlmostEqual(float(H[1, est.base_enthalpy + 1]), 1.0, places=9)
        self.assertAlmostEqual(float(H[2, est.base_enthalpy + 2]), 1.0, places=9)
        self.assertAlmostEqual(float(H[3, est.base_enthalpy + 2]), 1.0 / 2.08, places=9)

    def test_p0_3_sparse_structural_rank_explicit_zeros(self):
        """P0-3: sparse_structural_rank 与 clean_sparse_explicit_zeros 剥离显式 0.0 与非有限项。"""
        H_zero = csr_matrix(
            (np.array([1.0, 0.0, 0.0]), np.array([0, 0, 1]), np.array([0, 1, 3])),
            shape=(2, 2),
        )
        self.assertEqual(sparse_structural_rank(H_zero), 1)
        H_clean = clean_sparse_explicit_zeros(H_zero)
        self.assertEqual(H_clean.nnz, 1)

        H_nan = csr_matrix(
            (np.array([1.0, np.nan]), np.array([0, 1]), np.array([0, 1, 2])),
            shape=(2, 2),
        )
        self.assertEqual(sparse_structural_rank(H_nan), 1)

    def test_p0_4_and_p1_5_dc_unanchored_voltage_island(self):
        """P0-4 & P1-5: 纯功率无压锚直流岛不得误认证为 observable=True，且参考母线属性正确暴露。"""
        e_text = """<PowerBase>
@ idx name p_base u_unit p_unit i_unit
# 1 pb 100 kV MW kA
</PowerBase>
<DCNode>
@ idx name vbase voltage isl run_stat
# 1 dc1 10 10 1 1
# 2 dc2 10 10 1 1
</DCNode>
<DCBranch>
@ idx name i_node j_node r run_stat
# 1 b12 1 2 0.02 1
</DCBranch>
<DCGenerator>
@ idx name node control_type p_set v_set i_set run_stat
# 1 g1 1 V 10.0 10.0 0.0 1
# 2 g2 2 P -10.0 10.0 0.0 1
</DCGenerator>
"""
        meas_text = """<Measurement>
@ idx name dev_type dev_name meas_type value weight valid
# 1 m1 DCBranch b12 P_FROM 0.1 100 1
# 2 m2 DCBranch b12 P_TO -0.1 100 1
# 3 m3 DCGen g1 P 0.1 100 1
# 4 m4 DCGen g2 P -0.1 100 1
</Measurement>
"""
        with tempfile.TemporaryDirectory() as td:
            e_path = Path(td) / "dc2.e"
            m_path = Path(td) / "dc2.meas"
            e_path.write_text(e_text, encoding="utf-8")
            m_path.write_text(meas_text, encoding="utf-8")
            est = DCStateEstimator(
                e_file=e_path,
                meas_file=m_path,
                flat_start=True,
                parameters=_make_se_params(),
            )
            est.prepare()
            self.assertTrue(hasattr(est, "_dc_node_island_pos"))
            self.assertTrue(hasattr(est, "_voltage_ref_nodes"))
            self.assertEqual(int(est._dc_node_island_pos.size), int(est.n_nodes))
            # 剔除所有电压量测（含伪电压），仅保留纯功率行：结构秩=3==n_state，但无压锚直流岛真数值秩=2<3
            src_tbl = est.measurements.table
            keep_p = ~np.isin(np.asarray(src_tbl.meas_type_code, dtype=np.int16), tuple(VOLTAGE_PSEUDO_MEAS_TYPE_CODES))
            keep_rows = [measurement_from_table_row(src_tbl, int(i)) for i in np.flatnonzero(keep_p)]
            pure_p_meas = MeasurementTableView(
                measurement_table_from_measurements(keep_rows),
                normalized=getattr(est.measurements, "normalized", False),
            )
            obs = est.observability_analysis(measurements=pure_p_meas)
            self.assertFalse(obs.observable)
            H_pure_p = est.jacobian_sparse(est.initial_state(), pure_p_meas)
            self.assertEqual(sparse_structural_rank(H_pure_p), est.n_state)
            self.assertFalse(est._has_structural_observability_certificate(H_pure_p, measurements=pure_p_meas))

    def test_p0_5_closed_explicit_return_thermal_loop_full_rank(self):
        """P0-5: 供回水连通成单一水力岛的显式回水热网水力雅可比满秩、潮流收敛无倒灌。"""
        net = FluidNetwork(
            prefix="Heat",
            potential_power=1,
            thermal=True,
            explicit_return=True,
            medium=FluidMedium(density=1000.0, heat_capacity=4.186),
            nodes=[
                FluidNode(idx=1, name="sup1", pressure=6.0, supply_temperature=90.0),
                FluidNode(idx=2, name="sup2", pressure=5.5, supply_temperature=88.0),
                FluidNode(idx=3, name="ret2", pressure=3.0, return_temperature=50.0),
                FluidNode(idx=4, name="ret1", pressure=2.5, return_temperature=48.0),
            ],
            pipes=[
                FluidEdge(idx=1, name="ps12", kind="PIPE", i_node=1, j_node=2, conductance=20.0),
                # 旁通支路将供水侧与回水侧连通成同一水力岛
                FluidEdge(idx=2, name="pbypass", kind="PIPE", i_node=2, j_node=3, conductance=1.0),
                FluidEdge(idx=3, name="pr21", kind="PIPE", i_node=3, j_node=4, conductance=20.0),
            ],
            sources=[
                FluidSource(
                    idx=1,
                    name="hs1",
                    node=1,
                    supply_node=1,
                    return_node=4,
                    pressure_set=6.0,
                    flow_set=10.0,
                    supply_temperature_set=90.0,
                    control_type="PRESSURE",
                ),
            ],
            loads=[
                FluidLoad(
                    idx=1,
                    name="hl1",
                    node=2,
                    supply_node=2,
                    return_node=3,
                    flow_set=10.0,
                    heat_power=1674.4,
                ),
            ],
        ).prepare()
        # 单水力岛闭环必须保留回水节点锚点，确保 balance_node_pos 不覆盖 100% 岛内节点
        self.assertEqual(int(net.island_count), 1)
        self.assertLess(int(net.balance_node_pos.size), int(len(net.nodes)))
        solver = FluidPowerFlowCalc(network=net, parameters=_make_lf_params())
        solver.prepare()
        x0 = solver._initial_hydraulic_state()
        _r, J, _pot, _ef = solver._hydraulic_residual_and_jacobian(x0, return_jacobian=True)
        self.assertEqual(J.shape[0], J.shape[1])
        self.assertEqual(int(np.linalg.matrix_rank(J.toarray())), int(J.shape[1]))
        rc = solver.run()
        self.assertEqual(rc, 0)
        self.assertTrue(solver.converged)
        self.assertGreater(float(solver.network.node_pressure[0]), float(solver.network.node_pressure[3]))

    def test_p1_2_observability_weak_states_tuple_contract(self):
        """P1-2: weak_states 二元组契约可直接被 print_observability 正常打印解包。"""
        obs = ObservabilityResult(
            observable=False,
            rank=2,
            state_count=3,
            measurement_count=3,
            deficiency=1,
            singular_values=np.asarray([], dtype=np.float64),
            weak_states=[(0, 0.0)],
        )
        buf = io.StringIO()
        with redirect_stdout(buf):
            print_observability(obs)
        self.assertIn("Weak/unobservable state candidates", buf.getvalue())

    def test_p1_6_electric_base_bdr_scale_memory_not_forced_true(self):
        """P1-6: BaseElectricStateEstimator.estimate_with_bad_data_removal 不再强制覆写 _bdr_update_scale_memory=True。"""
        observed = []

        class _DummyEst(BaseElectricStateEstimator):
            _bdr_enable_scale_memory = True

            def _estimate_with_bad_data_removal_impl(self, **kwargs):
                observed.append(self._bdr_update_scale_memory)
                return SimpleNamespace(iterations=1, total_iterations=1, bdr_rounds=1), []

        est = _DummyEst.__new__(_DummyEst)
        est.estimate_with_bad_data_removal()
        self.assertEqual(observed, [False])

    def test_p1_7_and_p1_10_fast_bdr_screen_and_electric_invariant(self):
        """P1-7 & P1-10: allow_fast_final_verify=False 必须要求终轮复核；normalized=None 时 full_normalized_valid=False。"""
        H = csr_matrix(np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=np.float64))
        w = np.array([100.0, 100.0, 100.0], dtype=np.float64)
        r = np.array([1e-4, -1e-4, 1e-4], dtype=np.float64)
        prot = np.array([False, False, False], dtype=bool)
        G = (H.T @ (w[:, None] * H.toarray()))
        fac = lambda b: np.linalg.solve(G, b)
        # P1-7: 行门限相对标量门限向下/向上任意偏离时必须要求终轮全量复核（不再仅判单向 >）
        hit, need_verify, items, _norm = run_fast_bdr_screen_stage(
            H=H,
            residual=r,
            weights=w,
            is_protected=prot,
            factor=fac,
            threshold=3.0,
            row_thresholds=np.array([2.5, 3.0, 3.0]),
            max_candidates=2,
            make_bad_item_fn=lambda rp, rn: (rp, rn),
            allow_fast_final_verify=False,
        )
        self.assertTrue(hit)
        self.assertTrue(need_verify)
        self.assertEqual(items, [])

        # P1-10: 未收敛空候选分支 normalized=None 必须配 full_normalized_valid=False
        dummy_res = SimpleNamespace(converged=False, residual=r, H=H, x=np.zeros(2), z_est=np.zeros(3))
        dummy_est = SimpleNamespace(
            _bdr_fast_screen_active=False,
            _last_adaptive_bad_threshold=None,
            _last_leverage_cache=None,
            _last_bad_data_cache=None,
            identify_bad_data=lambda *a, **k: ([], None),
        )
        anchor = WoodburyAnchorState()
        out = apply_electric_bdr_screen_outcome(
            dummy_est,
            result=dummy_res,
            cur_factor=fac,
            cur_leverage=None,
            anchor=anchor,
            add_rows=[],
            prev_x_in=np.zeros(2),
            prev_H_in=H,
            prev_weights_in=w,
            trial_coarse=False,
            used_anchor_wb=False,
            wb_cum_rows=None,
            wb_max_rank=4,
            masked_weights=w,
            active_mask=np.ones(3, dtype=bool),
            base_is_pseudo=prot,
            base_table=None,
            base_measurements=[],
            n_base=3,
            threshold=3.0,
            base_threshold=3.0,
            fast_final_verify=False,
            extract_factor_fn=lambda res: fac,
            current_fast_row_thr_fn=lambda res, w_, m_: None,
            refresh_exact_factor_fn=lambda res: (True, fac),
            finalize_for_identify_fn=lambda res, f: res,
        )
        self.assertIsNone(out["normalized"])
        self.assertFalse(out["full_normalized_valid"])

    def test_p1_8_try_refresh_aat_factor_pattern_mismatch_and_invalidate(self):
        """P1-8: 同 (shape, nnz) 稀疏模式变化必须拒绝原位刷新；异常时失效共享因子缓存。"""
        H1 = csr_matrix(np.array([[1.0, 0.0], [0.0, 2.0]], dtype=np.float64))
        H2 = csr_matrix(np.array([[0.0, 1.0], [2.0, 0.0]], dtype=np.float64))
        plan = SimpleNamespace(
            shape=H1.shape,
            h_indices=H1.indices,
            matches=lambda h: bool(np.array_equal(h.indices, H1.indices) and np.array_equal(h.indptr, H1.indptr)),
            assemble=MagicMock(side_effect=RuntimeError("should not assemble on pattern mismatch")),
        )
        solver = SimpleNamespace(
            last_cholmod_factor=object(),
            refresh_unregularized_factor=MagicMock(return_value=True),
            invalidate_cached_factor=MagicMock(),
        )
        est = SimpleNamespace(profile_enabled=False)
        res_mismatch = SimpleNamespace(H=H2, residual=np.zeros(2))
        self.assertIsNone(
            try_refresh_aat_factor_inplace(
                est,
                res_mismatch,
                shared_aat_solver=solver,
                shared_aat_plan=plan,
                masked_weights=np.ones(2),
            )
        )
        plan.assemble.assert_not_called()

        # 异常分支必须调用 shared_aat_solver.invalidate_cached_factor()
        plan_boom = SimpleNamespace(
            shape=H1.shape,
            h_indices=H1.indices,
            matches=lambda h: True,
            assemble=MagicMock(side_effect=RuntimeError("boom")),
        )
        res_ok = SimpleNamespace(H=H1, residual=np.zeros(2))
        self.assertIsNone(
            try_refresh_aat_factor_inplace(
                est,
                res_ok,
                shared_aat_solver=solver,
                shared_aat_plan=plan_boom,
                masked_weights=np.ones(2),
            )
        )
        solver.invalidate_cached_factor.assert_called_once()

    def test_p1_9_zero_weight_inf_jacobian_no_nan_poison(self):
        """P1-9: 零权停用行雅可比含 Inf/NaN 不得触发 0.0 * Inf = NaN 毒化。"""
        H = csr_matrix(
            np.array(
                [
                    [1.0, 0.0],
                    [0.0, 1.0],
                    [1.0, 1.0],
                    [np.inf, np.nan],
                ],
                dtype=np.float64,
            )
        )
        w = np.array([100.0, 100.0, 100.0, 0.0], dtype=np.float64)
        H_clean = mask_inactive_csr_rows(H, w > 0.0)
        self.assertTrue(np.all(np.isfinite(H_clean.data)))
        A_csc = scale_csr_transpose_to_csc_safe(H, np.sqrt(w))
        self.assertTrue(np.all(np.isfinite(A_csc.data)))

        G_clean = csc_matrix(H_clean.T @ (w[:, None] * H_clean.toarray()))
        lev = _estimate_leverage_hybrid_superlu(H, G_clean, weights=w, residual=np.zeros(4))
        self.assertIsNotNone(lev)
        self.assertTrue(np.all(np.isfinite(lev)))

        ok_kkt, _dx_inf = verify_tangent_kkt_converged(
            x=np.array([1.0, 1.0]),
            rhs=np.array([0.0, 0.0]),
            v_cols=np.array([0, 1], dtype=np.intp),
            v_min=0.5,
            v_max=1.5,
            H=H,
            weight=w,
            tol=1e-6,
        )
        self.assertTrue(ok_kkt)

    def test_p1_11_ac_lf_self_loop_zero_branch_shunt_backfill(self):
        """P1-11: 自环零阻线路(b!=0)与自环单位变比变压器(gt/bt!=0)写回对地功率且不污染同母线闭合开关 KCL。"""
        e_text = """<PowerBase>
@ idx name p_base u_unit p_unit i_unit
# 1 pb 100 kV MW kA
</PowerBase>
<ACNode>
@ idx name vbase voltage angle run_stat
# 1 b1 110 110 0 1
# 2 b2 110 110 0 1
# 3 b3 110 110 0 1
</ACNode>
<ACGenerator>
@ idx name node control_type p_set q_set v_set alpha run_stat
# 1 g1 1 V 0.0 0.0 110.0 1.0 1
</ACGenerator>
<ACLoad>
@ idx name node pbase qbase pv0 pv1 pv2 qv0 qv1 qv2 run_stat
# 1 l3 3 20.0 5.0 1.0 0.0 0.0 1.0 0.0 0.0 1
</ACLoad>
<ACSwitch>
@ idx name i_node j_node closed_status_set run_stat
# 1 sw12 1 2 1 1
</ACSwitch>
<ACBranch>
@ idx name i_node j_node r x b run_stat
# 1 br_self 2 2 0.0 0.0 0.2 1
# 2 br23 2 3 0.01 0.05 0.0 1
</ACBranch>
"""
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "self_loop_ac.e"
            p.write_text(e_text, encoding="utf-8")
            ppc = build_ac_ppc_with_topology_from_e_file(str(p))
            calc = ACPowerFlowCalc(ppc, parameters=_make_lf_params())
            calc.run(result_mode="full")
            self.assertTrue(calc.converged)
            br = calc.result["branch"]
            # 自环零阻线路 b=0.2, V=1.0 -> 每端对地无功 = -0.5 * b * V^2 = -0.1 pu
            self.assertAlmostEqual(float(br[0, BRANCH_COLS["i_q"]]), -0.1, places=5)
            self.assertAlmostEqual(float(br[0, BRANCH_COLS["j_q"]]), -0.1, places=5)
            # 闭合开关 sw12 从 b1 流向 b2 的无功必须精确等于 br23_i_q + br_self 对地无功 (-0.2 pu)
            sw = calc.result["switch"]
            q_sw12 = float(sw[0, SWITCH_COLS["q"]])
            q_br23_i = float(br[1, BRANCH_COLS["i_q"]])
            self.assertAlmostEqual(q_sw12, q_br23_i - 0.2, places=4)

    def test_p1_12_and_p2_7_efile_mixed_close_tags_and_lv_max(self):
        """P1-12 & P2-7: 前短闭合 + 后长闭合不跨块吞表，且同名多块 lv 统一取 max。"""
        e_content = """<ACNode::Part1 lv=1>
@ idx name
# 1 n1
</ACNode>
<ACBranch>
@ idx name
# 10 b1
</ACBranch>
<ACNode::Part1 lv=3>
@ idx name
# 2 n2
</ACNode::Part1>
"""
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "mixed.e"
            p.write_text(e_content, encoding="utf-8")
            rows = _read_efile_rows(str(p))
            self.assertIn("ACBranch", rows)
            self.assertEqual(len(rows["ACBranch"]["rows"]), 1)
            self.assertEqual(len(rows["ACNode"]["rows"]), 2)
            self.assertEqual(int(rows["ACNode"]["lv"]), 3)

            book = EBook(str(p))
            d = book.to_dict()
            self.assertEqual(int(d["ACNode"]["lv"]), 3)

    def test_p1_13_hybrid_dcac_missing_vset_defaults_to_1pu(self):
        """P1-13: DCACConverter 缺失电压设定值直接填 1.0 pu，不得误除 raw_vbase。"""
        rows = [
            ["1", "conv1", ""],
            ["2", "conv2", "-"],
            ["3", "conv3", "0.8"],
        ]
        cols = {"idx": 0, "name": 1, "v_dc_set": 2}
        vset = _hyb_voltage_set_column(
            rows,
            cols,
            "v_dc_set",
            np.array([10, 10, 10], dtype=np.int64),
            {10: 0.8},
            default=1.0,
        )
        np.testing.assert_allclose(vset, np.array([1.0, 1.0, 1.0]), atol=1e-12)

    def test_p1_14_p1_15_p2_6_segmented_tables_and_missing_tokens(self):
        """P1-14, P1-15 & P2-6: 分段表停运传播/多能检测/厂站SVG 与缺失占位符全仓统一。"""
        # P1-14: Table::Part1 与 Table::Part2 均应继承停运父设备状态
        rows_seg = {
            "CompositeParent": {
                "header_list": ["idx", "name", "run_stat", "idx_acbranch"],
                "rows": [["1", "cp1", "0", "20"]],
            },
            "ACBranch::Part1": {
                "header_list": ["idx", "name", "run_stat"],
                "rows": [["10", "br1", "1"]],
            },
            "ACBranch::Part2": {
                "header_list": ["idx", "name", "run_stat"],
                "rows": [["20", "br2", "1"]],
            },
        }
        eff, overrides = propagate_composite_run_states(rows_seg)
        self.assertEqual(str(eff["ACBranch::Part2"]["rows"][0][2]), "0")
        self.assertEqual(len(overrides), 1)

        # P1-15: 分段流体表与站内 SVG 正确剥离 ::Part
        me_rows = {
            "WaterNode::Part1": {
                "header_list": ["idx", "name", "pressure", "run_stat"],
                "rows": [["1", "wn1", "5.0", "1"]],
            }
        }
        me_ctx = build_multi_energy_context_from_rows(me_rows)
        self.assertIn("water", me_ctx.fluid_networks)

        fake_book = SimpleNamespace(
            data={
                "ACNode::Part1 lv=1": SimpleNamespace(data=[{"idx": "1"}]),
                "ACNode::Part2": SimpleNamespace(data=[{"idx": "2"}]),
            }
        )
        self.assertEqual(len(_book_rows_for_table(fake_book, "ACNode")), 2)

        # P2-6: 6 处缺失占位符统一兼容 "--" / "N/A" / "none"
        for tok in ("--", "N/A", "none", "null"):
            self.assertTrue(_online(tok))
            self.assertIsNone(_as_optional_int(tok))
            self.assertEqual(_me_float(SimpleNamespace(x=tok), ("x",), 1.5), 1.5)
            self.assertEqual(_me_int(SimpleNamespace(x=tok), "x", 7), 7)
        ac_norm = _coerce_ac_rows([SimpleNamespace(idx=1, p_set="--")], "ACLoad")
        self.assertEqual(len(ac_norm), 1)
        dc_norm = _coerce_dc_rows([SimpleNamespace(idx=1, p_set="N/A")], "DCLoad")
        self.assertEqual(len(dc_norm), 1)

    def test_p2_4_and_p2_5_nielsen_reset_and_noncanonical_csc(self):
        """P2-4 & P2-5: NielsenTrustRegionController 跨段清零计数；非规范 CSC 对角计算准确。"""
        ctrl = NielsenTrustRegionController()
        ctrl._good_streak = 5
        ctrl._calm_streak = 6
        ctrl._plateau_fullstep_streak = 3
        ctrl.notify_damping_activated(1e-3, current_obj=10.0)
        self.assertEqual((ctrl._good_streak, ctrl._calm_streak, ctrl._plateau_fullstep_streak), (0, 0, 0))

        ctrl._good_streak = 4
        ctrl._calm_streak = 5
        ctrl._plateau_fullstep_streak = 2
        lam_out, _rho = ctrl.update(0.0, np.ones(2), np.ones(2), 1.0, 1.0)
        self.assertEqual(lam_out, 0.0)
        self.assertEqual((ctrl._good_streak, ctrl._calm_streak, ctrl._plateau_fullstep_streak), (0, 0, 0))

        # 非规范 CSC（存在重复行索引）在 auto_scale 求解中必须先合并重复元，与规范格式完全一致
        A_dup = csc_matrix(
            (np.array([1.0, 2.0, 3.0]), np.array([0, 0, 1]), np.array([0, 2, 3])),
            shape=(2, 2),
        )
        A_dup.has_canonical_format = False
        A_canon = A_dup.copy()
        A_canon.sum_duplicates()
        s1 = CholmodAAtNormalEquationSolver(assume_fixed_pattern=False)
        s2 = CholmodAAtNormalEquationSolver(assume_fixed_pattern=False)
        rhs = np.array([1.0, -2.0], dtype=np.float64)
        x1, _d1 = s1.solve(A_dup, rhs, damping=0.1, auto_scale=True)
        x2, _d2 = s2.solve(A_canon, rhs, damping=0.1, auto_scale=True)
        np.testing.assert_allclose(x1, x2, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
