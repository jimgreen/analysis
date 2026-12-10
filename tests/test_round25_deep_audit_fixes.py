"""第 6 轮全库深度漏洞审计（51 项修复）核心定向回归测试。"""

from __future__ import annotations

import math
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csc_matrix, csr_matrix

from algorithm_parameters import (
    PowerFlowParameters,
    StateEstimationParameters,
    load_se_parameters,
)
from drawcore.station_svg import StationEdge, _device_placement
from lfcore.ac_lf import ACPowerFlowCalc
from lfcore.dc_lf import DCPowerFlowCalc
from lfcore.fluid_lf import FluidPowerFlowCalc
from lfcore.hybrid_lf import HybridPowerFlowCalc, _read_lf_network_from_file
from mcpcore.service import _resolve_lf_parameters
from model.ac_array_model import (
    SHUNT_B,
    SHUNT_COLS,
    SHUNT_Q,
    SHUNT_V,
    _load_matpower_case_from_m_file,
    build_ac_ppc_from_model,
    build_matpower_ppc_from_ac_ppc,
)
from model.ac_model import ACBranch, ACGenerator, ACLoad, ACNode, ACShuntCompensator
from model.array_common import EFileTableRows
from model.dc_array_model import build_dc_ppc_from_model
from model.dc_model import DCBranch, DCDCConverter, DCGenerator, DCLoad, DCNode
from model.gas_model import load_gas_network_from_e_file
from model.hybrid_array_model import build_hybrid_ppc_from_model
from model.hybrid_model import DCACConverter
from model.meas_array_model import build_meas_ppc_from_e_file, measurement_table_from_meas_ppc
from model.meas_model import (
    MEAS_STATUS_INVALID,
    MEAS_STATUS_NORMAL,
    MeasurementTable,
)
from model.meas_type import (
    DEVICE_TYPE_ACBranch,
    DEVICE_TYPE_ACNode,
    MEAS_TYPE_I_FROM,
    MEAS_TYPE_V,
)
from model.switching_status import apply_lf_closed_status_boundaries
from model.topology import prepare_ac_topology_ppc
from secore import multi_energy_se
from secore.fluid_se import run_fluid_cli
from secore.meas_prefilter import (
    REASON_DEAD_ISLAND_NONZERO,
    prefilter_electric_measurements,
)
from secore.se_array_plan import concat_measurement_tables, measurement_table_take
from secore.se_bdr_engine import (
    restore_electric_bdr_runtime,
    run_electric_bdr_final_restart,
    run_transactional_post_bdr_re_inclusion,
    snapshot_electric_bdr_runtime,
)
from secore.se_math import (
    CholmodAAtNormalEquationSolver,
    NielsenTrustRegionController,
    SparseJacobianBuilder,
    screen_bad_data_after_removal,
    screen_initial_bad_data_fast,
)
from unit_system import normalize_model_named_units


def _make_simple_meas_table(n: int, *, with_device_pos: bool = True, with_norm_mask: bool = False) -> MeasurementTable:
    tbl = MeasurementTable(
        idx=np.arange(1, n + 1, dtype=np.int64),
        name=np.asarray([f"m{i}" for i in range(n)], dtype=object),
        device_type=np.asarray(["ACNode"] * n, dtype=object),
        device_name=np.asarray([f"N{i}" for i in range(n)], dtype=object),
        meas_type=np.asarray(["V"] * n, dtype=object),
        weight=np.ones(n, dtype=np.float64),
        valid=np.ones(n, dtype=bool),
        value=np.ones(n, dtype=np.float64),
        device_type_code=np.full(n, DEVICE_TYPE_ACNode, dtype=np.int16),
        angle_mask=np.zeros(n, dtype=bool),
        status_code=np.full(n, MEAS_STATUS_NORMAL, dtype=np.int16),
        rows_by_device_type_code=None,
        device_name_id=np.arange(n, dtype=np.int64),
        meas_type_code=np.full(n, MEAS_TYPE_V, dtype=np.int16),
        device_pos=(np.arange(n, dtype=np.int64) if with_device_pos else None),
        device_names=np.asarray([f"N{i}" for i in range(n)], dtype=object),
    )
    if with_norm_mask:
        setattr(tbl, "_normalized_row_mask", np.ones(n, dtype=bool))
    return tbl


def _lf_params() -> PowerFlowParameters:
    return PowerFlowParameters(tol=1e-8, max_iter=50, min_voltage=0.05, divergence_threshold=1e8)


def _se_params(**overrides) -> StateEstimationParameters:
    base = StateEstimationParameters(
        tol=1e-6,
        max_iter=100,
        diff_step=1e-6,
        flat_start=False,
        bad_threshold=3.0,
        max_remove=None,
        targeted_pseudo_measurement_max=200000,
        targeted_pseudo_measurement_redundancy_ratio=0.0,
        targeted_pseudo_measurement_step=10,
        voltage_floor=0.05,
        min_current_voltage=0.1,
        power_flow_tol=1e-6,
        power_flow_max_iter=50,
        power_flow_min_voltage=1e-6,
    )
    return base.with_overrides(**overrides) if overrides else base


class TestRound25DeepAuditFixes(unittest.TestCase):
    """覆盖第 6 轮深度全库审计核心 P0/P1/P2 修复项。"""

    def test_p0_01_02_concat_and_take_preserve_device_pos_and_norm_mask(self):
        t_head = _make_simple_meas_table(3, with_device_pos=True, with_norm_mask=True)
        t_empty = _make_simple_meas_table(0, with_device_pos=False, with_norm_mask=False)
        merged_empty = concat_measurement_tables(t_head, t_empty)
        self.assertIsNotNone(merged_empty.device_pos)
        np.testing.assert_array_equal(merged_empty.device_pos, np.array([0, 1, 2]))
        nm = getattr(merged_empty, "_normalized_row_mask", None)
        self.assertIsNotNone(nm)
        np.testing.assert_array_equal(nm, np.array([True, True, True]))

        t_tail = _make_simple_meas_table(2, with_device_pos=True, with_norm_mask=False)
        merged = concat_measurement_tables(t_head, t_tail)
        nm2 = getattr(merged, "_normalized_row_mask", None)
        self.assertIsNotNone(nm2)
        np.testing.assert_array_equal(nm2, np.array([True, True, True, False, False]))

        sliced = measurement_table_take(merged, [0, 2, 4])
        nm_s = getattr(sliced, "_normalized_row_mask", None)
        self.assertIsNotNone(nm_s)
        np.testing.assert_array_equal(nm_s, np.array([True, True, False]))

    def test_p0_03_solve_with_cached_factor_scaled_handles_damped_unscaled(self):
        rng = np.random.default_rng(42)
        A_dense = rng.normal(size=(8, 16))
        A_csc = csc_matrix(A_dense)
        rhs = rng.normal(size=8)
        beta = 2.0e-2
        solver = CholmodAAtNormalEquationSolver(assume_fixed_pattern=False, ordering_method="auto")
        dx, _ = solver.solve(A_csc, rhs, return_factor_diag=False, damping=beta, auto_scale=True)
        # 常规权重跨度下不会触发列缩放，但带均匀阻尼 (_last_factor_scaled=False, _last_factor_damped=True)
        self.assertFalse(solver._last_factor_scaled)
        self.assertTrue(solver._last_factor_damped)
        dx_cached = solver.solve_with_cached_factor_scaled(rhs)
        self.assertIsNotNone(dx_cached)
        np.testing.assert_allclose(dx_cached, dx, rtol=1e-10, atol=1e-10)
        # 无阻尼专用接口仍应拒绝阻尼因子
        self.assertIsNone(solver.solve_with_cached_factor(rhs))

    def test_p0_04_bdr_runtime_snapshot_version_check_and_final_restart_rollback(self):
        class _DummyFactor:
            def __init__(self, ver: int):
                self._numeric_version = ver
                self._closed = False
                self._factorized = True

        fac = _DummyFactor(1)
        est = SimpleNamespace(
            _last_estimate_cholmod_factor=(100, fac),
            _last_estimate_linear_factor=(200, fac),
            _last_estimate_aat_runtime=("rt", "plan"),
            _last_factor_snapshot=SimpleNamespace(factor=fac),
            _bdr_iter_accum=[10, 2],
            _last_leverage_cache=("lev",),
            _last_adaptive_bad_threshold=(3.0,),
            _last_bad_data_cache=("bd",),
            _bdr_bucket_scale_memory={"g0": {"scale": 1.2}},
        )
        snap = snapshot_electric_bdr_runtime(est)
        # 原地篡改底层因子版本与嵌套字典
        fac._numeric_version = 2
        est._bdr_bucket_scale_memory["g0"]["scale"] = 9.9
        restore_electric_bdr_runtime(est, snap, verify_factor_versions=True)
        # 版本号已变，脏因子必须清零而非挂回
        self.assertIsNone(est._last_estimate_cholmod_factor)
        self.assertIsNone(est._last_estimate_linear_factor)
        self.assertIsNone(est._last_factor_snapshot)
        # 嵌套分桶记忆必须深拷贝恢复
        self.assertAlmostEqual(est._bdr_bucket_scale_memory["g0"]["scale"], 1.2)

        # 验证 run_electric_bdr_final_restart 失败时自动回滚 estimator 状态
        fac2 = _DummyFactor(5)
        est._last_estimate_cholmod_factor = (300, fac2)
        est._bdr_iter_accum = [15, 3]
        base_res = SimpleNamespace(converged=True, residual=np.array([0.1]), objective=1.0)

        def _fail_flat():
            est._last_estimate_cholmod_factor = (999, _DummyFactor(9))
            est._bdr_iter_accum[0] += 28
            return SimpleNamespace(converged=False, residual=np.array([5.0]), objective=100.0)

        adopted, out_res = run_electric_bdr_final_restart(
            base_res,
            flat_seed_estimate_fn=_fail_flat,
            secant_retry_fn=lambda seed, _p: (False, seed),
            estimator=est,
        )
        self.assertFalse(adopted)
        self.assertIs(out_res, base_res)
        self.assertEqual(est._last_estimate_cholmod_factor, (300, fac2))
        self.assertEqual(est._bdr_iter_accum, [15, 3])

    def test_p0_05_multi_energy_imports_meas_status_invalid(self):
        self.assertEqual(multi_energy_se.MEAS_STATUS_INVALID, MEAS_STATUS_INVALID)

    def test_p0_06_07_all_pressure_source_gas_lf_and_hybrid_lf(self):
        gas_e = (
            "<GasNode>\n"
            "@ idx name pressure run_stat\n"
            "# 1 G1 10.0 1\n"
            "# 2 G2 8.0 1\n"
            "</GasNode>\n"
            "<GasPipe>\n"
            "@ idx name i_node j_node conductance run_stat\n"
            "# 1 P1 1 2 1.0 1\n"
            "</GasPipe>\n"
            "<GasSource>\n"
            "@ idx name node control_type pressure_set flow_set alpha flow_min flow_max run_stat\n"
            "# 1 S1 1 PRESSURE 10.0 0.0 1 -100.0 100.0 1\n"
            "# 2 S2 2 PRESSURE 8.0 0.0 1 -100.0 100.0 1\n"
            "</GasSource>\n"
        )
        with tempfile.TemporaryDirectory() as td:
            gp = Path(td) / "gas2.e"
            gp.write_text(gas_e, encoding="utf-8")
            net = load_gas_network_from_e_file(str(gp))
            calc = FluidPowerFlowCalc(net, parameters=_lf_params())
            rc = calc.run()
            self.assertEqual(rc, 0)
            self.assertTrue(calc.converged)
            self.assertAlmostEqual(float(calc.edge_flow[0]), 6.0, places=6)
            self.assertAlmostEqual(float(calc.source_flow[0]), 6.0, places=6)
            self.assertAlmostEqual(float(calc.source_flow[1]), -6.0, places=6)

            # 纯流体全定压源网络经 HybridPowerFlowCalc 同样收敛并正确计算流量
            hnet = _read_lf_network_from_file(str(gp))
            hcalc = HybridPowerFlowCalc(hnet, parameters=_lf_params())
            hrc = hcalc.run()
            self.assertEqual(hrc, 0)
            self.assertTrue(hcalc.converged)
            self.assertEqual(hcalc.fluid_errors, {})
            self.assertAlmostEqual(float(hcalc.fluid_calcs["gas"].edge_flow[0]), 6.0, places=6)

    def test_p0_08_dcdc_loss_infeasible_rejected(self):
        dc_model = SimpleNamespace(
            Model=[SimpleNamespace(p_base=100.0, u_unit="kV", p_unit="kW", i_unit="kA")],
            DCNode=[
                DCNode(1, 10.0, 10.0, run_stat=1),
                DCNode(2, 10.0, 10.0, run_stat=1),
            ],
            DCBranch=[],
            DCGenerator=[
                DCGenerator(1, 1, "V", 0.0, 10.0, 0.0, run_stat=1),
                DCGenerator(2, 2, "V", 0.0, 10.0, 0.0, run_stat=1),
            ],
            DCLoad=[],
            DCDCConverter=[
                DCDCConverter(1, 1, 2, 0.0, 1.0, "P", "NONE", p_set=-50.0, run_stat=1),
            ],
            DCZeroBranch=[],
            DCSwitch=[],
            DCBreak=[],
        )
        dc_net, dc_ppc = build_dc_ppc_from_model(dc_model)
        calc = DCPowerFlowCalc(dc_net, parameters=_lf_params())
        rc = calc.run()
        self.assertNotEqual(rc, 0)
        self.assertFalse(calc.converged)

    def test_p0_09_10_ac_shunt_q_v_writeback_and_no_gen_island(self):
        # P0-09: SHUNT_Q 同时带非零 g_set 与残留 b_set 时，无功严禁双算 +V^2 * b_set
        ac_model = SimpleNamespace(
            Model=[SimpleNamespace(p_base=100.0, u_unit="kV", p_unit="kW", i_unit="kA")],
            ACNode=[
                ACNode(1, 10.0, 10.0, 0.0, run_stat=1),
                ACNode(2, 10.0, 10.0, 0.0, run_stat=1),
            ],
            ACBranch=[ACBranch(1, 1, 2, 0.02, 0.08, 0.0, run_stat=1)],
            ACTransformer=[],
            ACThreeWindingTransformer=[],
            ACGenerator=[ACGenerator(1, 1, "SLACK", 0.0, 0.0, 10.0, run_stat=1)],
            ACLoad=[ACLoad(1, 2, 10.0, 1.0, 0.0, 0.0, 5.0, 1.0, 0.0, 0.0, run_stat=1)],
            ACShuntCompensator=[
                ACShuntCompensator(1, 2, "Q", q_set=10.0, v_set=10.0, g_set=0.05, b_set=0.3, run_stat=1),
            ],
            ACZeroBranch=[],
            ACSwitch=[],
            ACBreak=[],
            ACACConverter=[],
        )
        ac_net, ac_ppc = build_ac_ppc_from_model(ac_model)
        calc = ACPowerFlowCalc(ac_net, parameters=_lf_params())
        self.assertEqual(calc.run(), 0)
        sh_q = float(calc.result["shunt"][0, SHUNT_COLS["q"]])
        self.assertAlmostEqual(sh_q, 0.1, places=6)

        # P2-12: 导出 MATPOWER 时 SHUNT_V 保留非零 g_set
        ac_ppc_v = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in ac_ppc.items()}
        ac_ppc_v["shunt"][0, SHUNT_COLS["control_type"]] = SHUNT_V
        mp = build_matpower_ppc_from_ac_ppc(ac_ppc_v)
        self.assertGreater(float(mp["bus"][1, 4]), 0.0)

        # P0-10: 无交流同步机、由 DCAC(PH) 构网的交流孤岛上 SHUNT_V 无功正确回填非零值
        hyb_model = SimpleNamespace(
            Model=[SimpleNamespace(p_base=100.0, u_unit="kV", p_unit="kW", i_unit="kA")],
            ACNode=[
                ACNode(1, 10.0, 10.0, 0.0, run_stat=1),
                ACNode(2, 10.0, 10.0, 0.0, run_stat=1),
            ],
            ACBranch=[ACBranch(1, 1, 2, 0.01, 0.1, 0.0, run_stat=1)],
            ACTransformer=[],
            ACThreeWindingTransformer=[],
            ACGenerator=[],
            ACLoad=[ACLoad(1, 2, 20.0, 1.0, 0.0, 0.0, 10.0, 1.0, 0.0, 0.0, run_stat=1)],
            ACShuntCompensator=[
                ACShuntCompensator(1, 2, "V", q_set=0.0, v_set=10.5, g_set=0.0, b_set=0.0, run_stat=1),
            ],
            ACZeroBranch=[],
            ACSwitch=[],
            ACBreak=[],
            ACACConverter=[],
            DCNode=[DCNode(1, 10.0, 10.0, run_stat=1)],
            DCBranch=[],
            DCGenerator=[DCGenerator(1, 1, "V", 0.0, 10.0, 0.0, run_stat=1)],
            DCLoad=[],
            DCDCConverter=[],
            DCZeroBranch=[],
            DCSwitch=[],
            DCBreak=[],
            DCACConverter=[
                DCACConverter(1, 1, 1, 0.0, 0.0, "PH", "NONE", 0.0, 0.0, 10.0, 10.0, run_stat=1),
            ],
        )
        hyb_net, hyb_ppc = build_hybrid_ppc_from_model("mem_shunt_v_island", hyb_model)
        hcalc = HybridPowerFlowCalc(hyb_net, parameters=_lf_params())
        self.assertEqual(hcalc.run(), 0)
        sh_v_q = float(hcalc.ac_calc.result["shunt"][0, SHUNT_COLS["q"]])
        self.assertGreater(abs(sh_v_q), 0.1)

    def test_p1_01_direct_scatter_rollback_restores_chunk_cursor(self):
        jb = SparseJacobianBuilder((4, 4))
        jb._assume_fixed_pattern = True
        rows_a = np.array([0, 1], dtype=np.int64)
        cols_a = np.array([0, 1], dtype=np.int64)
        rows_b = np.array([2, 3], dtype=np.int64)
        cols_b = np.array([2, 3], dtype=np.int64)
        jb.add_many(rows_a, cols_a, np.array([1.0, 2.0]))
        jb.add_many(rows_b, cols_b, np.array([3.0, 4.0]))
        jb.to_csr()
        jb.reset()
        claim = jb.try_claim_direct_scatter([(cols_a, None, 2)])
        self.assertIsNotNone(claim)
        self.assertEqual(jb._data_only_chunk_cursor, 1)
        jb.rollback_last_direct_scatter()
        self.assertEqual(jb._add_many_call_cursor, 0)
        self.assertEqual(jb._data_only_chunk_cursor, 0)
        # 回滚后按普通 Python 路径重填不会发生槽位错位或溢出异常
        jb.add_many(rows_a, cols_a, np.array([10.0, 20.0]))
        jb.add_many(rows_b, cols_b, np.array([30.0, 40.0]))
        H_out = jb.to_csr()
        np.testing.assert_allclose(H_out.diagonal(), np.array([10.0, 20.0, 30.0, 40.0]))

    def test_p1_06_nielsen_tr_clears_just_zeroed_on_zero_lam(self):
        ctrl = NielsenTrustRegionController()
        ctrl._just_zeroed = True
        new_lam, _ = ctrl.update(0.0, np.ones(2), np.ones(2), 1.0, 1.0)
        self.assertEqual(new_lam, 0.0)
        self.assertFalse(ctrl._just_zeroed)

    def test_p1_07_screen_bad_data_respects_underdetermined_eff_row_thr(self):
        H = csr_matrix(np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64))
        w = np.ones(4, dtype=np.float64)
        # 欠标定行阈值 0.6，残差 1.1 -> approx_norm ≈ 1.55 > 0.6 但 < 0.5 * 3.5 = 1.75
        res = np.array([1.1, 0.01, -0.01, 0.01], dtype=np.float64)
        G = (H.T @ H).toarray()
        invG = np.linalg.inv(G)
        lev = np.einsum("ij,jk,ik->i", H.toarray(), invG, H.toarray())

        class _SimpleFac:
            def solve(self, rhs):
                return invG @ rhs

            def __call__(self, rhs):
                return invG @ rhs

        fac = _SimpleFac()
        row_thr = np.array([0.6, 3.5, 3.5, 3.5], dtype=np.float64)
        status, _, cand_rows, _ = screen_bad_data_after_removal(
            lev,
            H,
            w,
            np.empty(0, dtype=np.intp),
            fac,
            res,
            H,
            w,
            None,
            fac,
            threshold=3.5,
            row_thresholds=row_thr,
            keep_shape=True,
            allow_fast_final_verify=True,
        )
        self.assertNotEqual(status, "verified_clean")
        if status == "candidates":
            self.assertIn(0, cand_rows.tolist())

        # screen_initial_bad_data_fast 不应将欠标定 0.6 阈值抬高至 3.5
        st_init, init_rows, _ = screen_initial_bad_data_fast(
            res,
            H,
            w,
            None,
            fac,
            threshold=3.5,
            row_thresholds=row_thr,
        )
        self.assertEqual(st_init, "candidates")
        self.assertIn(0, init_rows.tolist())

    def test_p1_08_re_inclusion_respects_strict_threshold(self):
        res_obj = SimpleNamespace(converged=True, x=np.array([1.0]), objective=0.1)
        # 被删行加权残差 sqrt(1.0) * 1.4 = 1.4；在 base_threshold=2.0、ratio=0.55 下门限应为 1.1（不应被误拉到 3.0*0.55=1.65）
        called = {"n": 0}

        def _trial(_rows):
            called["n"] += 1
            return SimpleNamespace(converged=True, residual=np.array([1.4]), objective=1.0)

        ok, _, _, _ = run_transactional_post_bdr_re_inclusion(
            res_obj,
            [0],
            orig_weights=np.array([1.0]),
            orig_z=np.array([2.4]),
            base_threshold=2.0,
            eval_z_post_fn=lambda _x: np.array([1.0]),
            run_trial_fn=_trial,
            extract_trial_residuals_fn=lambda r, idx: r.residual[idx],
            ratio=0.55,
        )
        self.assertFalse(ok)
        self.assertEqual(called["n"], 0)

    def test_p1_09_10_unit_system_limits_and_dead_island_current_prefilter(self):
        # P1-09 & P2-05: 内存模型 ACZeroBranch/ACSwitch/DCBranch 限值标幺化 + "-" 相角跳过 + NaN p_base 拦截
        sw = SimpleNamespace(idx=1, i_node=1, j_node=2, p_max=50.0, i_max=2.0, v_max=11.0)
        nd = SimpleNamespace(idx=1, vbase=10.0, voltage=10.0, angle="-")
        mdl = SimpleNamespace(
            Model=[SimpleNamespace(p_base=100.0, u_unit="kV", p_unit="kW", i_unit="kA")],
            ACNode=[nd],
            ACSwitch=[sw],
        )
        normalize_model_named_units(mdl)
        self.assertAlmostEqual(sw.p_max, 0.5, places=6)
        self.assertAlmostEqual(sw.v_max, 1.1, places=6)
        self.assertAlmostEqual(sw.i_max, 2.0 / (100.0 / (1000.0 * math.sqrt(3.0) * 10.0)), places=6)
        self.assertEqual(nd.angle, "-")

        bad_mdl = SimpleNamespace(Model=[SimpleNamespace(p_base=float("nan"), u_unit="kV", p_unit="kW", i_unit="kA")])
        with self.assertRaises(RuntimeError):
            normalize_model_named_units(bad_mdl)

        # P1-10: 死岛电流按 1/1000 换算，0.05 kA（约 8.66 pu）必须被检出为 dead_island_nonzero
        tbl = MeasurementTable(
            idx=np.array([1], dtype=np.int64),
            name=np.array(["m_i"], dtype=object),
            device_type=np.array(["ACBranch"], dtype=object),
            device_name=np.array(["L_dead"], dtype=object),
            meas_type=np.array(["I_FROM"], dtype=object),
            weight=np.array([1.0], dtype=np.float64),
            valid=np.array([True], dtype=bool),
            value=np.array([0.05], dtype=np.float64),
            device_type_code=np.array([DEVICE_TYPE_ACBranch], dtype=np.int16),
            angle_mask=np.array([False], dtype=bool),
            status_code=np.array([MEAS_STATUS_NORMAL], dtype=np.int16),
            rows_by_device_type_code=None,
            device_name_id=np.array([0], dtype=np.int64),
            meas_type_code=np.array([MEAS_TYPE_I_FROM], dtype=np.int16),
            device_pos=np.array([-1], dtype=np.int64),
            device_names=np.array(["L_dead"], dtype=object),
        )
        params = _se_params(enable_measurement_prefilter=True, prefilter_dead_island_zero_tol=1e-3)
        _, reasons = prefilter_electric_measurements(
            tbl,
            params,
            available_mask=np.array([False], dtype=bool),
            raw_values=np.array([0.05], dtype=np.float64),
            dead_device_names_by_type={DEVICE_TYPE_ACBranch: {"L_dead"}},
            dead_device_scales_by_type={DEVICE_TYPE_ACBranch: {"L_dead": 10.0}},
            dead_power_scale=100.0,
            dead_current_unit_factor=1.0e-3,
            side="ac",
        )
        self.assertEqual(str(reasons[0]), REASON_DEAD_ISLAND_NONZERO)

    def test_p1_11_12_mcp_lf_params_and_station_svg_placement(self):
        with tempfile.TemporaryDirectory() as td:
            lf_para = Path(td) / "lf.para"
            lf_para.write_text(
                "<PowerFlowParameter>\n"
                "@ name value\n"
                "# tol 1e-6\n"
                "# max_iter 30\n"
                "# min_voltage 1e-6\n"
                "# divergence_threshold 1e8\n"
                "# zero_impedance_threshold 2.5e-5\n"
                "</PowerFlowParameter>\n",
                encoding="utf-8",
            )
            p, _ = _resolve_lf_parameters(str(lf_para))
            self.assertAlmostEqual(p.zero_impedance_threshold, 2.5e-5)

        edge = StationEdge(name="SW1", table="ACSwitch", source="a", target="b")
        # 含前置重合点的路径，最优段应在 index=1 (100,0)->(200,0) 而非越界/零长段
        plc = _device_placement(edge, [(0.0, 0.0), (0.0, 0.0), (100.0, 0.0)])
        self.assertIsNotNone(plc)
        self.assertEqual(plc[0], 1)
        self.assertEqual(plc[1], (50.0, 0.0))
        self.assertIsNone(_device_placement(edge, [(0.0, 0.0)]))

    def test_p1_22_24_25_matpower_meas_quotes_topology_and_raw_column(self):
        with tempfile.TemporaryDirectory() as td:
            m_file = Path(td) / "case_cmt.m"
            m_file.write_text(
                "function mpc = case_cmt\n"
                "mpc.version = '2';\n"
                "mpc.baseMVA = 100;\n"
                "% 1=PQ; 2=PV; 3=ref [unit];\n"
                "mpc.bus = [\n"
                "  1 3 0 0 0 0 1 1.0 0 10 1 1.1 0.9\n"
                "  2 1 10 5 0 0 1 1.0 0 10 1 1.1 0.9\n"
                "];\n"
                "mpc.gen = [1 0 0 100 -100 1.0 100 1 100 0];\n"
                "mpc.branch = [1 2 0.01 0.05 0 100 100 100 0 0 1 -360 360];\n",
                encoding="utf-8",
            )
            mp = _load_matpower_case_from_m_file(m_file)
            self.assertEqual(mp["bus"].shape, (2, 13))

            meas_file = Path(td) / "q.meas"
            meas_file.write_text(
                "<Measurement>\n"
                "@ idx name dev_type dev_name meas_type weight valid value status\n"
                "# 1 'bus 1 v' ACNode 'bus 1' V 1.0 1 1.02 NORMAL\n"
                "#2 m2 ACNode bus2 V 1.0 0 1.00 NORMAL\n"
                "</Measurement>\n",
                encoding="utf-8",
            )
            mppc = build_meas_ppc_from_e_file(str(meas_file), include_strings=False)
            mtbl = measurement_table_from_meas_ppc(mppc, include_strings=False)
            self.assertEqual(mtbl.idx.tolist(), [1, 2])
            self.assertFalse(bool(mtbl.valid[1]))
            self.assertEqual(int(mtbl.status_code[1]), MEAS_STATUS_INVALID)

        # P1-25: N-1 断线不命中过期 _topology_input 缓存 + apply_lf_closed_status_boundaries 不污染外部数组
        ac_model = SimpleNamespace(
            Model=[SimpleNamespace(p_base=100.0, u_unit="kV", p_unit="kW", i_unit="kA")],
            ACNode=[ACNode(1, 10.0, 10.0, 0.0, run_stat=1), ACNode(2, 10.0, 10.0, 0.0, run_stat=1)],
            ACBranch=[ACBranch(1, 1, 2, 0.01, 0.05, 0.0, run_stat=1)],
            ACTransformer=[],
            ACThreeWindingTransformer=[],
            ACGenerator=[ACGenerator(1, 1, "SLACK", 0.0, 0.0, 10.0, run_stat=1)],
            ACLoad=[ACLoad(1, 2, 10.0, 1.0, 0.0, 0.0, 5.0, 1.0, 0.0, 0.0, run_stat=1)],
            ACShuntCompensator=[],
            ACZeroBranch=[],
            ACSwitch=[],
            ACBreak=[],
            ACACConverter=[],
        )
        _, ac_ppc = build_ac_ppc_from_model(ac_model)
        topo1 = prepare_ac_topology_ppc(ac_ppc)
        self.assertTrue(bool(topo1.devices["branch"].alive_mask[0]))
        # N-1 断开支路后（行数不变）必须感知状态变化
        ac_ppc["branch"][0, 6] = 0.0  # run_stat
        topo2 = prepare_ac_topology_ppc(ac_ppc)
        self.assertFalse(bool(topo2.devices["branch"].alive_mask[0]))

        # apply_lf_closed_status_boundaries 复制数组且变更时清理 _topology_preverified
        sw_cols = {"status": 0, "closed_status_set": 1, "closed_status": 2}
        orig_sw = np.array([[1.0, 0.0, 1.0]], dtype=np.float64)
        ppc_sw = {"switch": orig_sw, "_topology_preverified": True, "_topology_input": object()}
        apply_lf_closed_status_boundaries(ppc_sw, sw_cols, table_keys=("switch",))
        self.assertEqual(float(orig_sw[0, 2]), 1.0)
        self.assertEqual(float(ppc_sw["switch"][0, 2]), 0.0)
        self.assertNotIn("_topology_preverified", ppc_sw)
        self.assertNotIn("_topology_input", ppc_sw)

        # P2-14: EFileTableRows.raw_column 返回拷贝
        class _RowsWithTokens(list):
            def column_tokens(self, _col):
                return ["a", "b"]

        tr = EFileTableRows(_RowsWithTokens([["a"], ["b"]]), ["h0"])
        arr1 = tr.raw_column(0)
        arr1[0] = "MUTATED"
        arr2 = tr.raw_column(0)
        self.assertEqual(arr2[0], "a")

    def test_p2_04_11_se_params_alignment_and_fluid_cli_none_default(self):
        with tempfile.TemporaryDirectory() as td:
            se_para = Path(td) / "se.para"
            se_para.write_text(
                "<StateEstimationParameter>\n"
                "@ name value\n"
                "# tol 1e-6\n"
                "# max_iter 100\n"
                "# diff_step 1e-6\n"
                "# flat_start false\n"
                "# bad_threshold 3.0\n"
                "# targeted_pseudo_measurement_max 200000\n"
                "# targeted_pseudo_measurement_redundancy_ratio 0.0\n"
                "# targeted_pseudo_measurement_step 10\n"
                "# voltage_floor 0.05\n"
                "# min_current_voltage 0.1\n"
                "# power_flow_tol 1e-6\n"
                "# power_flow_max_iter 50\n"
                "# power_flow_min_voltage 1e-6\n"
                "</StateEstimationParameter>\n",
                encoding="utf-8",
            )
            p_loaded = load_se_parameters(se_para)
            p_cls = _se_params()
            self.assertEqual(p_loaded.enable_cross_measurement_prefilter, p_cls.enable_cross_measurement_prefilter)
            self.assertEqual(p_loaded.prefilter_voltage_conflict_pu, p_cls.prefilter_voltage_conflict_pu)
            self.assertEqual(p_loaded.prefilter_dc_pvi_rel_tol, p_cls.prefilter_dc_pvi_rel_tol)
            self.assertEqual(p_loaded.prefilter_coupling_conflict_ratio, p_cls.prefilter_coupling_conflict_ratio)

        # run_fluid_cli 对 default_case=None/default_meas=None 不会变成字面量 "None"，缺参时应触发 SystemExit(2)
        with self.assertRaises(SystemExit) as cm:
            run_fluid_cli(
                description="test",
                estimator_cls=object,
                loader_fn=lambda p: p,
                default_case=None,
                default_meas=None,
                argv=[],
            )
        self.assertEqual(cm.exception.code, 2)

    def test_underscaled_spatial_decay_tail_and_clean_degeneracy_guard(self):
        """验证欠标定校准对无噪单点粗差空间衰减拖尾（高 Q75/Q50 且无断层孤峰）与纯小高斯无离群场景零误降。"""
        from secore.se_math import compute_adaptive_bad_threshold

        # 1) 空间衰减重尾拖尾：Q75/Q50 > 4 且 max/Q90 <= 3，不应误降阈值
        n = 160
        decay = np.exp(-np.linspace(0.0, 7.5, n)) * 0.095
        w = np.full(n, 25.0, dtype=np.float64)
        res = decay / np.sqrt(w)
        g = np.full(n, 12, dtype=np.int64)
        s_thr, r_thr = compute_adaptive_bad_threshold(
            3.0, n, normalized=decay, weights=w, residual=res, group_ids=g, converged=True
        )
        self.assertEqual(s_thr, 3.0)
        self.assertIsNone(r_thr)

        # 2) 纯小高斯无离群点：退化守恒保持标量阈值不覆写
        rng = np.random.default_rng(20261210)
        clean_res = rng.normal(0.0, 0.05, size=n) / np.sqrt(w)
        clean_norm = np.sqrt(w) * np.abs(clean_res)
        s2, r2 = compute_adaptive_bad_threshold(
            3.0, n, normalized=clean_norm, weights=w, residual=clean_res, group_ids=g, converged=True
        )
        self.assertEqual(s2, 3.0)
        self.assertIsNone(r2)

    def test_native_and_python_meas_parser_invalid_status_parity(self):
        """验证原生 C++ 与纯 Python 批量解析器在 valid=0 且 status=NORMAL 时 status_array 逐位等价。"""
        from model import meas_array_model as mam
        from model.meas_model import MEAS_STATUS_INVALID

        with tempfile.TemporaryDirectory() as td:
            f_m = Path(td) / "test_parity.meas"
            lines = ["<Measurement>", "@ idx name dev_type dev_name meas_type weight valid value status"]
            for i in range(1, 25):
                vld = 0 if (i % 4 == 0) else 1
                lines.append(f"# {i} m_{i} ACNode BUS_{i} V 100.0 {vld} 1.0 NORMAL")
            lines.append("</Measurement>")
            f_m.write_text("\n".join(lines) + "\n", encoding="utf-8")

            ppc_nat = mam._try_parse_meas_ppc_bulk_bytes(f_m, include_strings=False, include_matrix=True)
            orig = mam._NATIVE_PARSE_MEAS_BULK_BYTES
            try:
                mam._NATIVE_PARSE_MEAS_BULK_BYTES = None
                ppc_py = mam._try_parse_meas_ppc_bulk_bytes(f_m, include_strings=False, include_matrix=True)
            finally:
                mam._NATIVE_PARSE_MEAS_BULK_BYTES = orig
            self.assertIsNotNone(ppc_nat)
            self.assertIsNotNone(ppc_py)
            self.assertTrue(np.array_equal(ppc_nat["status_array"], ppc_py["status_array"]))
            self.assertTrue(np.all(ppc_nat["status_array"][~ppc_nat["valid_array"]] == MEAS_STATUS_INVALID))

    def test_heat_tbal_smooth_gate_exact_zero_at_truth_and_me_no_false_loop_clip(self):
        """验证热网自适应零流平滑带宽在真值处残差严格为 0，且多能求解器源码不再盲目 clip 未恢复无源管段爆冲。"""
        import inspect
        from secore.fluid_se import FluidStateEstimator
        from secore.hybrid_se import HybridStateEstimator

        # 构造单节点迎风混合 tbal_plan，验证无论 eps_q/eps_gate 取何正值，在 u_self == u_arr 时残差严格为 0
        tbal_plan = {
            "rows": np.array([0], dtype=np.int32),
            "self_col": np.array([1], dtype=np.int32),
            "he_k": np.array([0], dtype=np.int32),
            "he_edge": np.array([0], dtype=np.int64),
            "he_inflow_sign": np.array([1.0], dtype=np.float64),
            "he_other_col": np.array([0], dtype=np.int32),
            "he_loss": np.array([0.0], dtype=np.float64),
            "he_amb": np.array([20.0], dtype=np.float64),
            "eps_q": 5.0e-3,
            "eps_gate": 5.0e-3,
        }
        x_eq = np.array([90.0, 90.0], dtype=np.float64)
        flow_pos = np.array([0.01], dtype=np.float64)
        r_eq = FluidStateEstimator._eval_thermal_balance_plan(x_eq, flow_pos, tbal_plan)
        self.assertAlmostEqual(float(r_eq[0]), 0.0, places=14)

        me_src = inspect.getsource(HybridStateEstimator._estimate_multi_energy)
        self.assertIn("_restored_pf_mask", me_src)
        self.assertIn("np.percentile(tbal_u, 90.0)", me_src)


if __name__ == "__main__":
    unittest.main()
