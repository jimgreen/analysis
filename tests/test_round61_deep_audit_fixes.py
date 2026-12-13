"""第 61 轮全仓超深水审计修复专项单元测试。"""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csc_matrix, csr_matrix

from algorithm_parameters import PowerFlowParameters
from cacore.hybrid_ca import _contingency_rows, _write_outage_case, read_constraints
from lfcore.ac_lf import ACPowerFlowCalc
from lfcore.common import solve_collapsed_zero_edge_flows
from lfcore.dc_lf import DCPowerFlowCalc
from lfcore.fluid_lf import FluidPowerFlowCalc
from lfcore.hybrid_lf import HybridPowerFlowCalc
from model.ac_array_model import build_ac_ppc_from_efile_rows
from model.dc_array_model import build_dc_ppc_from_efile_rows
from model.fluid_model import (
    FluidEdge,
    FluidLoad,
    FluidNetwork,
    FluidNode,
    FluidSource,
    FluidStorage,
    _parse_storages,
)
from model.meas_array_model import build_meas_ppc_from_table
from model.meas_model import BadDataItem, Measurement, MeasurementTable
from model.meas_type import DEVICE_TYPE_CODES, DEVICE_TYPE_HeatStorage2
from model.multi_energy_model import EnergyCoupling, EnergyTerminal, _parse_couplings
from secore.fluid_se import FluidStateEstimator, _DEVICE_TYPE_ALIASES
from secore.meas_prefilter import REASON_INVALID
from secore.hybrid_se import HybridStateEstimator
from secore.se_bdr_engine import (
    _safe_weighted_sq_sum,
    prioritize_unconverged_candidates,
    run_electric_bdr_final_restart,
    run_fast_bdr_screen_stage,
)
from secore.se_math import (
    CholmodAAtNormalEquationPlan,
    LowerNormalEquationCscPlan,
    NormalEquationAssemblyPlan,
    SparseJacobianBuilder,
    build_normal_equations,
    observability_rank_details,
    sparse_col_sq_sum,
    unanchored_potential_island_state_indices,
)
from unit_system import UnitSettings, normalize_model_named_units


class TestRound61DeepAuditFixes(unittest.TestCase):
    """覆盖第 61 轮 P0/P1/P2 核心修复的不变量与边界回归验证。"""

    def test_p0_1_bdr_scaled_leverage_propagation_coordinate_frame(self):
        """验证标幺增量杠杆传播统一采用当前 sc 坐标系，且 need_full 不回写脏杠杆。"""
        rng = np.random.default_rng(61)
        m, n = 320, 12
        H_dense = rng.standard_normal((m, n))
        H_dense[:, 0] *= 1e-2
        H_dense[:, 1] *= 1e2
        H_prev = csr_matrix(H_dense)
        w_prev = np.full(m, 10.0, dtype=np.float64)
        rem_row = 3
        w_cur = w_prev.copy()
        w_cur[rem_row] = 0.0

        # 精确物理空间前/后杠杆
        G_prev = (H_prev.T.multiply(w_prev) @ H_prev).toarray()
        G_cur = (H_prev.T.multiply(w_cur) @ H_prev).toarray()
        lev_prev = np.einsum("ij,jk,ik->i", H_dense, np.linalg.inv(G_prev), H_dense)
        lev_cur_exact = np.einsum("ij,jk,ik->i", H_dense, np.linalg.inv(G_cur), H_dense)

        # 构造尺度跨度 250 倍（平方差 62500 倍）的 sc_prev vs sc
        sc_prev = np.ones(n, dtype=np.float64)
        sc_cur = np.ones(n, dtype=np.float64)
        sc_cur[0] = 250.0
        sc_cur[1] = 0.004

        H_pu_cur = H_prev.tocsr(copy=True)
        H_pu_cur.data *= sc_cur[H_pu_cur.indices]
        G_pu_cur = (H_pu_cur.T.multiply(w_cur) @ H_pu_cur).toarray()
        G_pu_inv = np.linalg.inv(G_pu_cur)

        class _DenseFactor:
            def __call__(self, rhs):
                return G_pu_inv @ rhs

            def solve(self, rhs):
                return G_pu_inv @ rhs

        # 让 >256 行的严格上界超过阈值，强制进入 Woodbury 增量杠杆传播路径
        r_cur = np.full(m, 0.35, dtype=np.float64)
        r_cur[5] = 2.0  # 明确真坏数据
        r_cur[rem_row] = 0.0
        is_prot = np.zeros(m, dtype=bool)
        row_thr = np.full(m, 3.0, dtype=np.float64)
        fac_obj = _DenseFactor()
        prop_holder = []
        hit, _, items, _ = run_fast_bdr_screen_stage(
            H=H_prev,
            residual=r_cur,
            weights=w_cur,
            is_protected=is_prot,
            factor=fac_obj,
            state_scales=sc_cur,
            threshold=3.0,
            row_thresholds=row_thr,
            max_candidates=16,
            make_bad_item_fn=lambda rp, rn: (rp, rn),
            prev_leverage=lev_prev,
            prev_H=H_prev,
            prev_weights=w_prev,
            prev_factor=fac_obj,
            prev_state_scales=sc_prev,
            removed_local_rows=[rem_row],
            state_delta_vec=np.zeros(n, dtype=np.float64),
            allow_fast_final_verify=False,
            prop_lev_out=prop_holder,
            converged=True,
        )
        self.assertTrue(hit)
        self.assertEqual(len(prop_holder), 1)
        keep_mask = np.ones(m, dtype=bool)
        keep_mask[rem_row] = False
        max_rel_err = float(
            np.max(np.abs(prop_holder[0][keep_mask] - lev_cur_exact[keep_mask]) / np.maximum(lev_cur_exact[keep_mask], 1e-12))
        )
        self.assertLess(max_rel_err, 1e-8)

        # 大位移触发 need_full 时，绝不可将脏 prop_lev 写入 prop_lev_out
        prop_holder_nf = []
        run_fast_bdr_screen_stage(
            H=H_prev,
            residual=np.full(m, 0.35, dtype=np.float64),
            weights=w_cur,
            is_protected=is_prot,
            factor=fac_obj,
            state_scales=sc_cur,
            threshold=3.0,
            row_thresholds=row_thr,
            max_candidates=16,
            make_bad_item_fn=lambda rp, rn: (rp, rn),
            prev_leverage=lev_prev,
            prev_H=H_prev,
            prev_weights=w_prev,
            prev_factor=fac_obj,
            prev_state_scales=sc_prev,
            removed_local_rows=[rem_row],
            state_delta_vec=np.full(n, 1e3, dtype=np.float64),
            allow_fast_final_verify=False,
            prop_lev_out=prop_holder_nf,
            converged=True,
        )
        self.assertEqual(len(prop_holder_nf), 0)

    def test_p0_2_collapsed_zero_edge_flows_ac_and_dc(self):
        """验证闭合开关/断路器拉普拉斯 KCL 反算（单开关精确、并联双断路器均分）及 AC/DC 回填非零。"""
        # 1. 通用反算工具：节点 0 注入 +2.0，经 2 条并联断路器连至节点 1（注入 -2.0）
        f_par = solve_collapsed_zero_edge_flows(
            np.array([0, 0]),
            np.array([1, 1]),
            np.array([2.0 + 1.0j, -2.0 - 1.0j]),
        )
        np.testing.assert_allclose(f_par, np.array([1.0 + 0.5j, 1.0 + 0.5j]), atol=1e-12)

        # 2. 真实 3 节点交流网络：母线 1(平衡机) --闭合开关--> 母线 2 --线路--> 母线 3(负荷 P=0.5, Q=0.2)
        model_hdr = {
            "header_list": ["p_base", "u_unit", "p_unit", "i_unit"],
            "rows": [["1000.0", "kV", "kW", "kA"]],
        }
        efile_rows_ac = {
            "Model": model_hdr,
            "ACNode": {
                "header_list": ["idx", "name", "vbase", "voltage", "angle", "isl", "run_stat"],
                "rows": [
                    ["1", "n1", "10.0", "10.0", "0.0", "1", "1"],
                    ["2", "n2", "10.0", "10.0", "0.0", "1", "1"],
                    ["3", "n3", "10.0", "10.0", "0.0", "1", "1"],
                ],
            },
            "ACGenerator": {
                "header_list": ["idx", "name", "node", "control_type", "p_set", "q_set", "v_set", "run_stat"],
                "rows": [["1", "g1", "1", "SLACK", "0.0", "0.0", "10.0", "1"]],
            },
            "ACLoad": {
                "header_list": ["idx", "name", "node", "pbase", "qbase", "pv0", "qv0", "run_stat"],
                "rows": [["1", "l1", "3", "500.0", "200.0", "1.0", "1.0", "1"]],
            },
            "ACSwitch": {
                "header_list": ["idx", "name", "i_node", "j_node", "closed_status", "run_stat"],
                "rows": [["1", "sw12", "1", "2", "1", "1"]],
            },
            "ACBranch": {
                "header_list": ["idx", "name", "i_node", "j_node", "r", "x", "b", "run_stat"],
                "rows": [["1", "br23", "2", "3", "0.01", "0.05", "0.0", "1"]],
            },
        }
        pf_params = PowerFlowParameters(tol=1e-8, max_iter=50, min_voltage=1e-6, divergence_threshold=1e6)
        ppc_ac = build_ac_ppc_from_efile_rows("synthetic_ac.e", efile_rows_ac)
        calc_ac = ACPowerFlowCalc(ppc_ac, parameters=pf_params)
        rc_ac = calc_ac.run()
        self.assertEqual(rc_ac, 0)
        sw_res = calc_ac.result["switch"]
        br_res = calc_ac.result["branch"]
        from model.ac_array_model import BRANCH_COLS, SWITCH_COLS

        self.assertAlmostEqual(float(sw_res[0, SWITCH_COLS["p"]]), float(br_res[0, BRANCH_COLS["i_p"]]), places=6)
        self.assertAlmostEqual(float(sw_res[0, SWITCH_COLS["q"]]), float(br_res[0, BRANCH_COLS["i_q"]]), places=6)
        self.assertGreater(float(sw_res[0, SWITCH_COLS["current"]]), 0.1)

        # 3. 真实 3 节点直流网络：母线 1(V 源) --闭合断路器--> 母线 2 --直流线路--> 母线 3(负荷)
        efile_rows_dc = {
            "Model": model_hdr,
            "DCNode": {
                "header_list": ["idx", "name", "vbase", "voltage", "isl", "run_stat"],
                "rows": [
                    ["1", "dn1", "10.0", "10.0", "1", "1"],
                    ["2", "dn2", "10.0", "10.0", "1", "1"],
                    ["3", "dn3", "10.0", "10.0", "1", "1"],
                ],
            },
            "DCGenerator": {
                "header_list": ["idx", "name", "node", "control_type", "p_set", "v_set", "run_stat"],
                "rows": [["1", "dg1", "1", "V", "0.0", "10.0", "1"]],
            },
            "DCLoad": {
                "header_list": ["idx", "name", "node", "pbase", "pv0", "run_stat"],
                "rows": [["1", "dl1", "3", "500.0", "1.0", "1"]],
            },
            "DCBreak": {
                "header_list": ["idx", "name", "i_node", "j_node", "closed_status", "run_stat"],
                "rows": [["1", "brk12", "1", "2", "1", "1"]],
            },
            "DCBranch": {
                "header_list": ["idx", "name", "i_node", "j_node", "r", "run_stat"],
                "rows": [["1", "dbr23", "2", "3", "0.02", "1"]],
            },
        }
        ppc_dc = build_dc_ppc_from_efile_rows("synthetic_dc.e", efile_rows_dc)
        calc_dc = DCPowerFlowCalc(ppc_dc, parameters=pf_params)
        rc_dc = calc_dc.run()
        self.assertEqual(rc_dc, 0)
        from model.dc_array_model import BRANCH_COLS as DC_BRANCH_COLS, BREAK_COLS as DC_BREAK_COLS

        self.assertAlmostEqual(
            float(calc_dc.result["break"][0, DC_BREAK_COLS["p"]]),
            float(calc_dc.result["branch"][0, DC_BRANCH_COLS["i_p"]]),
            places=6,
        )
        self.assertGreater(abs(float(calc_dc.result["break"][0, DC_BREAK_COLS["current"]])), 0.1)

    def test_p0_4_observability_rank_details_no_double_count(self):
        """验证 observability_rank_details 对小规模与大规模稀疏未匹配列不重复计秩。"""
        # 2x3 满行秩（秩=2, 缺秩=1）
        H23 = csr_matrix(np.array([[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]]))
        rk, df, _, _ = observability_rank_details(H23, 3)
        self.assertEqual((rk, df), (2, 1))

        # 4x4 秩 3（秩=3, 缺秩=1）
        H44 = csr_matrix(
            np.array(
                [
                    [1.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                    [2.0, 2.0, 0.0, 0.0],
                ]
            )
        )
        rk4, df4, _, _ = observability_rank_details(H44, 4)
        self.assertEqual((rk4, df4), (3, 1))

        # 大规模 n=300（> 256 进稀疏路径）：1 个全零列 + 1 对重复非零列（真实缺秩=2）
        n_big = 300
        rows_b = list(range(n_big - 2))
        cols_b = list(range(n_big - 2))
        vals_b = [1.0] * (n_big - 2)
        # 列 n_big-2 与列 0 完全相同（非零未匹配列，缺秩 +1）；列 n_big-1 全零（缺秩 +1）
        rows_b.append(0)
        cols_b.append(n_big - 2)
        vals_b.append(1.0)
        H_big = csr_matrix((vals_b, (rows_b, cols_b)), shape=(n_big - 2, n_big))
        rk_b, df_b, _, _ = observability_rank_details(H_big, n_big)
        self.assertEqual((rk_b, df_b), (n_big - 2, 2))

    def test_p1_1_secant_degraded_restart_not_short_circuited(self):
        """验证 _secant_degraded_orig_wls=True 时不被 already_flat_origin 早退短路跳过。"""
        res = SimpleNamespace(
            converged=True,
            objective=0.1,
            residual=np.full(16, 0.1, dtype=np.float64),
            _secant_degraded_orig_wls=True,
        )
        called = {"seed": 0}

        def _seed_fn():
            called["seed"] += 1
            return SimpleNamespace(converged=True, objective=0.05)

        ok, out = run_electric_bdr_final_restart(
            res,
            flat_seed_estimate_fn=_seed_fn,
            secant_retry_fn=lambda r, p: (False, r),
            real_mask=np.ones(16, dtype=bool),
            weights=np.ones(16, dtype=np.float64),
            already_flat_origin=True,
        )
        self.assertEqual(called["seed"], 1)
        self.assertTrue(ok)
        self.assertEqual(out.objective, 0.05)

    def test_p1_5_p1_16_zero_weight_inf_no_nan(self):
        """验证零权行含 Inf 时，稠密/稀疏正规方程、三大装配计划、列平方和与目标计算均无 NaN。"""
        H_d = np.array([[1.0, 0.0], [0.0, 2.0], [np.inf, 1.0]], dtype=np.float64)
        H_s = csr_matrix(H_d)
        r = np.array([1.0, 2.0, np.inf], dtype=np.float64)
        w = np.array([4.0, 9.0, 0.0], dtype=np.float64)
        wr = np.array([4.0, 18.0, np.nan], dtype=np.float64)

        # 1. sparse_col_sq_sum 4 路径
        for mat in (H_s.tocsc(), H_s.tocsr(), H_s.tocoo(), H_d):
            cs = sparse_col_sq_sum(mat, w)
            np.testing.assert_allclose(cs, np.array([4.0, 36.0]), atol=1e-12)

        # 2. build_normal_equations 稀疏与稠密（含 weighted_residual 与负/NaN 权重）
        for mat in (H_s, H_d):
            G1, b1 = build_normal_equations(mat, r, w, dense_gain_limit=10)
            np.testing.assert_allclose(G1, np.diag([4.0, 36.0]), atol=1e-12)
            np.testing.assert_allclose(b1, np.array([4.0, 36.0]), atol=1e-12)
            G2, b2 = build_normal_equations(mat, r, w, weighted_residual=wr, dense_gain_limit=10)
            np.testing.assert_allclose(G2, np.diag([4.0, 36.0]), atol=1e-12)
            np.testing.assert_allclose(b2, np.array([4.0, 36.0]), atol=1e-12)

        # 3. 三大稀疏装配计划
        p_full = NormalEquationAssemblyPlan.from_jacobian(H_s)
        Gf, bf = p_full.assemble(H_s, r, w, weighted_residual=wr, dense_gain_limit=10)
        np.testing.assert_allclose(Gf, np.diag([4.0, 36.0]), atol=1e-12)
        np.testing.assert_allclose(bf, np.array([4.0, 36.0]), atol=1e-12)

        p_low = LowerNormalEquationCscPlan.from_jacobian(H_s)
        Gl, bl = p_low.assemble(H_s, r, w, weighted_residual=wr, dense_gain_limit=10)
        np.testing.assert_allclose(Gl, np.diag([4.0, 36.0]), atol=1e-12)
        np.testing.assert_allclose(bl, np.array([4.0, 36.0]), atol=1e-12)

        p_aat = CholmodAAtNormalEquationPlan.from_jacobian(H_s)
        A_aat, ba = p_aat.assemble(H_s, r, w, weighted_residual=wr)
        self.assertTrue(np.all(np.isfinite(A_aat.data)))
        np.testing.assert_allclose(ba, np.array([4.0, 36.0]), atol=1e-12)

        # 4. _safe_weighted_sq_sum
        self.assertAlmostEqual(_safe_weighted_sq_sum(w, r), 40.0, places=12)

    def test_p1_10_heatstorage2_and_fluid_prepare_validation(self):
        """验证 HeatStorage2 全链路别名、停运节点过滤及 FluidNetwork.prepare 非有限校验。"""
        self.assertEqual(DEVICE_TYPE_CODES["HeatStorage2"], DEVICE_TYPE_HeatStorage2)
        self.assertEqual(_DEVICE_TYPE_ALIASES["HeatStorage2"], "HeatStorage")
        self.assertEqual(HybridStateEstimator._FLUID_DEVICE_TYPE_ALIASES["HeatStorage2"], "HeatStorage")

        # 停运节点不应覆盖同名活节点压力；HeatStorage2 必须被解析
        fake_model = SimpleNamespace(
            HeatNode=[
                SimpleNamespace(idx=1, pressure=5.0, run_stat=1),
                SimpleNamespace(idx=1, pressure=99.0, run_stat=0),
            ],
            HeatStorage2=[
                SimpleNamespace(idx=10, name="hs2_1", node=1, control_type="FLOW", run_stat=1),
            ],
        )
        storages = _parse_storages(fake_model, "Heat", True)
        self.assertEqual(len(storages), 1)
        self.assertAlmostEqual(storages[0].pressure_set, 5.0)

        # FluidNetwork.prepare 应拦截非有限 source_flow_set 与 load_condensate_enthalpy
        net_bad = FluidNetwork(
            prefix="Steam",
            potential_power=2,
            nodes=[FluidNode(idx=1, name="sn1", pressure=2.0, run_stat=1)],
            sources=[FluidSource(idx=1, name="ss1", node=1, control_type="PRESSURE", pressure_set=2.0, flow_set=np.nan)],
            loads=[],
            pipes=[],
            valves=[],
            controllers=[],
            steam=True,
        )
        with self.assertRaises(ValueError):
            net_bad.prepare()

        net_bad_l = FluidNetwork(
            prefix="Steam",
            potential_power=2,
            nodes=[FluidNode(idx=1, name="sn1", pressure=2.0, run_stat=1)],
            sources=[FluidSource(idx=1, name="ss1", node=1, control_type="PRESSURE", pressure_set=2.0, flow_set=1.0)],
            loads=[FluidLoad(idx=1, name="sl1", node=1, flow_set=1.0, condensate_enthalpy=np.inf)],
            pipes=[],
            valves=[],
            controllers=[],
            steam=True,
        )
        with self.assertRaises(ValueError):
            net_bad_l.prepare()

    def test_p1_12_p1_13_p1_14_empty_thermal_pump_and_ca_section_suffix(self):
        """验证空热力块不崩 IndexError、电驱泵结果查询以及 CA 剥离 :: 分段后缀。"""
        # 1. 空热力块
        net_h = FluidNetwork(
            prefix="Heat",
            potential_power=1,
            nodes=[
                FluidNode(idx=1, name="hn1", pressure=2.0, run_stat=1),
                FluidNode(idx=2, name="hn2", pressure=1.5, run_stat=1),
            ],
            sources=[
                FluidSource(
                    idx=1,
                    name="hs1",
                    node=None,
                    supply_node=1,
                    return_node=2,
                    control_type="PRESSURE",
                    pressure_set=2.0,
                    run_stat=1,
                )
            ],
            loads=[],
            pipes=[],
            valves=[],
            controllers=[],
            thermal=True,
        ).prepare()
        pf_params_f = PowerFlowParameters(tol=1e-8, max_iter=50, min_voltage=1e-6, divergence_threshold=1e6)
        calc_f = FluidPowerFlowCalc(net_h, parameters=pf_params_f)
        calc_f._prepare_empty_thermal_block({})
        self.assertEqual(len(calc_f.network.pressure_source_groups), 0)
        sf, sj = calc_f.source_flows_and_jacobian(np.empty(0, dtype=np.float64))
        self.assertEqual(sf.size, 0)
        self.assertEqual(sj.shape, (0, 0))

        # 2. _terminal_result_value 支持 *Pump / *Compressor
        dummy_hlf = object.__new__(HybridPowerFlowCalc)
        dummy_edge = SimpleNamespace(idx=7, kind="CONTROLLER")
        dummy_hlf.fluid_calcs = {
            "water": SimpleNamespace(
                network=SimpleNamespace(nodes=[], sources=[], loads=[], edges=[dummy_edge]),
                edge_flow=np.array([12.5]),
            )
        }
        val_p, field_p = dummy_hlf._terminal_result_value(
            SimpleNamespace(domain="water", device_type="WaterPump", device_idx=7)
        )
        self.assertAlmostEqual(val_p, 12.5)
        self.assertEqual(field_p, "flow")

        # 3. CA 剥离 :: 分段后缀
        with tempfile.TemporaryDirectory() as td:
            lim_p = Path(td) / "lim.e"
            lim_p.write_text(
                "<ACNode::area1>\n@ idx v_min v_max\n# 1 0.95 1.05\n</ACNode::area1>\n",
                encoding="utf-8",
            )
            cons = read_constraints(lim_p)
            self.assertIn("ACNode", cons)
            self.assertIn(1, cons["ACNode"])

            case_p = Path(td) / "case.e"
            case_p.write_text(
                "<ACBranch::secA>\n@ idx name run_stat\n# 5 br5 1\n</ACBranch::secA>\n",
                encoding="utf-8",
            )
            rows_c = list(_contingency_rows(case_p))
            self.assertEqual(len(rows_c), 1)
            self.assertEqual(rows_c[0][0], "ACBranch")
            out_p = Path(td) / "out.e"
            _write_outage_case(case_p, out_p, "ACBranch", 5)
            self.assertIn("0", out_p.read_text(encoding="utf-8"))

    def test_p1_15_unanchored_potential_island_single_row_and_partial_rank(self):
        """验证单点行不误标死含多端行的自由子岛，且部分满秩超级根不返回已锚定或冗余根。"""
        # 情况 1: p0=z0 (单点行) + p0+p1-p2=z1 (三元行) -> {1,2} 存在 1 维自由零空间 (0, 1, 1)
        H1 = csr_matrix(np.array([[1.0, 0.0, 0.0], [1.0, 1.0, -1.0]]))
        un1 = unanchored_potential_island_state_indices(H1, 3)
        self.assertEqual(len(un1), 1)
        self.assertIn(un1[0], (1, 2))

        # 情况 2: 4 节点无单点行：p0+p1=0, p0-p1=0 (锁死 p0=p1=0)，p0+p1+p2-p3=0 (仅 1 维自由度 p2=p3)
        H2 = csr_matrix(
            np.array(
                [
                    [1.0, 1.0, 1.0, -1.0],
                    [1.0, 1.0, 0.0, 0.0],
                    [1.0, -1.0, 0.0, 0.0],
                ]
            )
        )
        un2 = unanchored_potential_island_state_indices(H2, 4)
        self.assertEqual(len(un2), 1)
        self.assertIn(un2[0], (2, 3))

    def test_p1_17_p1_18_p2_12_p2_13_p2_14_misc_guards(self):
        """覆盖 unit_system strip、异构 device_name、固定稀疏模式坐标变更检测、负 vbase、耦合校验、圆均值与 NaN 排序。"""
        # 1. unit_system DCDC 控制字带空白
        conv = SimpleNamespace(
            i_node=1, j_node=2, i_control_type=" P ", j_control_type=" V ",
            v_set=20.0, p_set=100.0, i_set=0.0,
        )
        n1 = SimpleNamespace(idx=1, vbase=10.0)
        n2 = SimpleNamespace(idx=2, vbase=20.0)
        unit_std = UnitSettings(p_base=1000.0, u_scale=1.0, p_scale=1.0, i_scale=1.0)
        mdl = SimpleNamespace(
            Model=[SimpleNamespace(p_base=1000.0, u_unit="kV", p_unit="kW", i_unit="kA")],
            DCNode=[n1, n2],
            DCDCConverter=[conv],
        )
        normalize_model_named_units(mdl)
        self.assertAlmostEqual(conv.v_set, 1.0, places=9)

        # 2. 异构 str/int device_name 构建 meas_ppc 不抛 TypeError
        tbl = MeasurementTable(
            idx=np.array([1, 2], dtype=np.int64),
            name=np.array(["m1", "m2"], dtype=object),
            device_type=np.array(["ACNode", "ACNode"], dtype=object),
            device_name=np.array(["bus1", 2], dtype=object),
            meas_type=np.array(["V", "V"], dtype=object),
            weight=np.array([1.0, 1.0], dtype=np.float64),
            valid=np.array([True, True], dtype=bool),
            value=np.array([1.0, 1.0], dtype=np.float64),
            device_type_code=np.array([1, 1], dtype=np.int16),
            meas_type_code=np.array([1, 1], dtype=np.int16),
            angle_mask=np.zeros(2, dtype=bool),
        )
        ppc_m = build_meas_ppc_from_table(tbl)
        self.assertEqual(ppc_m["device_names"].size, 2)

        # 3. SparseJacobianBuilder 固定模式坐标变更必报错，不静默错写
        b = SparseJacobianBuilder((3, 3))
        b._assume_fixed_pattern = True
        b._data_only_refresh_enabled = True
        b[np.array([0, 1]), np.array([0, 1])] = np.array([1.0, 2.0])
        _ = b.to_csr()
        b.reset()
        with self.assertRaises(RuntimeError):
            b[np.array([0, 2]), np.array([0, 2])] = np.array([3.0, 4.0])

        # 4. 负 vbase 不产生负标幺电压
        model_hdr_m = {
            "header_list": ["p_base", "u_unit", "p_unit", "i_unit"],
            "rows": [["1000.0", "kV", "kW", "kA"]],
        }
        ppc_neg_ac = build_ac_ppc_from_efile_rows(
            "neg_ac.e",
            {
                "Model": model_hdr_m,
                "ACNode": {
                    "header_list": ["idx", "name", "vbase", "voltage", "angle", "isl", "run_stat"],
                    "rows": [["1", "n1", "-10.0", "10.0", "0.0", "1", "1"]],
                },
            },
        )
        from model.ac_array_model import BUS_COLS as AC_BUS_COLS

        self.assertGreater(float(ppc_neg_ac["bus"][0, AC_BUS_COLS["voltage"]]), 0.0)
        ppc_neg_dc = build_dc_ppc_from_efile_rows(
            "neg_dc.e",
            {
                "Model": model_hdr_m,
                "DCNode": {
                    "header_list": ["idx", "name", "vbase", "voltage", "isl", "run_stat"],
                    "rows": [["1", "d1", "-10.0", "10.0", "1", "1"]],
                },
            },
        )
        from model.dc_array_model import BUS_COLS as DC_BUS_COLS

        self.assertGreater(float(ppc_neg_dc["bus"][0, DC_BUS_COLS["voltage"]]), 0.0)

        # 5. multi_energy_model 零/负 energy_factor 拒平衡、无效系数 direct_control 置 active=False
        ec_neg = EnergyCoupling(
            table_name="ACGasCoupling",
            idx=1,
            name="c1",
            run_stat=1,
            t1=EnergyTerminal("ac", "ACLoad", 1, "p"),
            t2=EnergyTerminal("gas", "GasSource", 1, "flow"),
            energy_factor=-1.0,
        )
        self.assertFalse(ec_neg.supports_energy_balance)
        fake_me_mdl = SimpleNamespace(
            ACNode=[SimpleNamespace(idx=1, run_stat=1)],
            ACLoad=[SimpleNamespace(idx=1, node=1, run_stat=1)],
            GasNode=[SimpleNamespace(idx=1, run_stat=1)],
            GasSource=[SimpleNamespace(idx=1, node=1, run_stat=1)],
            AcE2Gas=[
                SimpleNamespace(
                    idx=1, name="bad_c", run_stat=1, idx_load_t1=1,
                    idx_source_t2=1, control_type="P", e2g_coeff=0.0,
                )
            ],
        )
        coups, warns = _parse_couplings(fake_me_mdl)
        self.assertEqual(len(coups), 1)
        self.assertFalse(coups[0].active)
        self.assertTrue(len(warns) >= 1)

        # 6. prioritize_unconverged_candidates 含 NaN 不破坏排序弱序
        m_a = Measurement(1, "a", "ACNode", "n1", "V", 1.0, True, 1.0)
        m_b = Measurement(2, "b", "ACNode", "n2", "V", 1.0, True, 1.0)
        m_c = Measurement(3, "c", "ACNode", "n3", "V", 1.0, True, 1.0)
        cands = [
            BadDataItem(m_a, np.nan, 5.0, 1.0, 1.0, row_pos=0),
            BadDataItem(m_b, 2.0, 5.0, 1.0, 1.0, row_pos=1),
            BadDataItem(m_c, 6.0, 8.0, 1.0, 1.0, row_pos=2),
        ]
        res_u = SimpleNamespace(converged=False, residual=np.array([np.nan, 2.0, 6.0]))
        ordered = prioritize_unconverged_candidates(cands, res_u, np.array([1.0, 1.0, 1.0]), 3, 3.0)
        self.assertEqual(ordered[0].row_pos, 2)

    def test_p2_10_p2_11_ac_circular_slack_mean_and_invalid_acac_code(self):
        """验证跨 ±π 双平衡机圆均值不反相 180°，以及非法 ACAC 控制码抛 ValueError。"""
        # 节点 1 与 2 经闭合开关并入同一超级母线，相角分别为 +179.9° 与 -179.9°（相角差仅 0.2°）
        # 用 2 台平衡机在同一母线测试（允许同母线多平衡机圆均值）
        model_hdr_c = {
            "header_list": ["p_base", "u_unit", "p_unit", "i_unit"],
            "rows": [["1000.0", "kV", "kW", "kA"]],
        }
        efile_circ = {
            "Model": model_hdr_c,
            "ACNode": {
                "header_list": ["idx", "name", "vbase", "voltage", "angle", "isl", "run_stat"],
                "rows": [
                    ["1", "n1", "10.0", "10.0", "180.0", "1", "1"],
                    ["2", "n2", "10.0", "10.0", "-180.0", "1", "1"],
                    ["3", "n3", "10.0", "10.0", "180.0", "1", "1"],
                ],
            },
            "ACGenerator": {
                "header_list": ["idx", "name", "node", "control_type", "p_set", "q_set", "v_set", "run_stat"],
                "rows": [
                    ["1", "g1", "1", "SLACK", "0.0", "0.0", "10.0", "1"],
                    ["2", "g2", "2", "SLACK", "0.0", "0.0", "10.0", "1"],
                ],
            },
            "ACLoad": {
                "header_list": ["idx", "name", "node", "pbase", "qbase", "pv0", "qv0", "run_stat"],
                "rows": [["1", "l1", "3", "100.0", "0.0", "1.0", "1.0", "1"]],
            },
            "ACSwitch": {
                "header_list": ["idx", "name", "i_node", "j_node", "closed_status", "run_stat"],
                "rows": [["1", "sw12", "1", "2", "1", "1"]],
            },
            "ACBranch": {
                "header_list": ["idx", "name", "i_node", "j_node", "r", "x", "b", "run_stat"],
                "rows": [["1", "br23", "2", "3", "0.01", "0.05", "0.0", "1"]],
            },
        }
        pf_params_c = PowerFlowParameters(tol=1e-8, max_iter=50, min_voltage=1e-6, divergence_threshold=1e6)
        ppc_c = build_ac_ppc_from_efile_rows("circ_ac.e", efile_circ)
        calc_c = ACPowerFlowCalc(ppc_c, parameters=pf_params_c)
        self.assertEqual(calc_c.run(), 0)
        # 圆均值应接近 ±π，绝不能退化为 0°
        self.assertGreater(abs(float(calc_c.theta_spec[calc_c.slack_node])), 3.1)

        # 非法 ACAC 控制码（99）不得静默兜底 PQ，必须抛 ValueError
        from model.ac_array_model import ACAC_COLS

        ppc_bad_acac = build_ac_ppc_from_efile_rows(
            "bad_acac.e",
            {
                "Model": model_hdr_c,
                "ACNode": {
                    "header_list": ["idx", "name", "vbase", "voltage", "angle", "isl", "run_stat"],
                    "rows": [
                        ["1", "n1", "10.0", "10.0", "0.0", "1", "1"],
                        ["2", "n2", "10.0", "10.0", "0.0", "1", "1"],
                    ],
                },
                "ACGenerator": {
                    "header_list": ["idx", "name", "node", "control_type", "p_set", "q_set", "v_set", "run_stat"],
                    "rows": [
                        ["1", "g1", "1", "SLACK", "0.0", "0.0", "10.0", "1"],
                        ["2", "g2", "2", "SLACK", "0.0", "0.0", "10.0", "1"],
                    ],
                },
                "ACACConverter": {
                    "header_list": ["idx", "name", "i_node", "j_node", "i_control_type", "j_control_type", "run_stat"],
                    "rows": [["1", "ac1", "1", "2", "PQ", "PQ", "1"]],
                },
            },
        )
        ppc_bad_acac["acac"][0, ACAC_COLS["i_control_type"]] = 99
        with self.assertRaises(ValueError):
            ACPowerFlowCalc(ppc_bad_acac, parameters=pf_params_c).prepare()


if __name__ == "__main__":
    unittest.main()
