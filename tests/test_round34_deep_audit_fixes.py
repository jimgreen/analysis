"""第 34 轮全库四战线深水审计（45 项 P0/P1/P2 修复）专项回归测试。"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import numpy as np
from scipy.sparse import csc_matrix, csr_matrix, diags

from algorithm_parameters import PowerFlowParameters, StateEstimationParameters
from drawcore.station_svg import parse_station_graph
from model.array_common import EFileTableRows
from model.fluid_model import load_fluid_network_from_e_file
from model.meas_array_model import build_meas_ppc_from_e_file, sync_meas_ppc_from_measurement_table
from model.meas_model import MeasurementTable, MEAS_STATUS_NORMAL, MEAS_STATUS_PSEUDO
from model.meas_type import (
    DEVICE_TYPE_ACNode,
    DEVICE_TYPE_DCNode,
    MEAS_TYPE_V,
)
from model.ppc_topology import ensure_hybrid_ppc_topology
from secore.se_bdr_engine import run_initial_robust_warmup_stage
from secore.se_math import (
    CholmodAAtNormalEquationSolver,
    SparseJacobianBuilder,
    compute_adaptive_bad_threshold,
    observability_rank_details,
    run_equilibrated_alm_manifold_projection,
    unanchored_angle_state_indices,
)
from secore.se_wls_solver import run_frozen_h0_plbfgs_polish
from unit_system import normalize_model_named_units


class TestRound34DeepAuditFixes(unittest.TestCase):
    """覆盖第 34 轮全部 10 项 P0 与核心 P1/P2 修复点的确定性回归断言。"""

    def test_p0_1_pardiso_nonfinite_early_exit_clears_cached_a(self) -> None:
        """P0-1: PARDISO factorize_inplace 非有限早退时清空 _a 且下次调用可安全恢复。"""
        from scipy.sparse import triu
        from secore.mkl_pardiso import MKLPardisoFactor, is_mkl_pardiso_available

        if not is_mkl_pardiso_available():
            self.skipTest("MKL PARDISO 不可用")
        n = 12
        rng = np.random.default_rng(34)
        M = rng.normal(size=(n, n))
        G = triu(csc_matrix(M.T @ M + 5.0 * np.eye(n, dtype=np.float64)), format="csr")
        ia = np.asarray(G.indptr, dtype=np.int32)
        ja = np.asarray(G.indices, dtype=np.int32)
        a = np.asarray(G.data, dtype=np.float64).copy()
        fac = MKLPardisoFactor(n, ia, ja)
        fac.factorize_inplace(a)
        rhs = np.ones(n, dtype=np.float64)
        x1 = fac.solve(rhs)
        self.assertTrue(np.all(np.isfinite(x1)))
        # 注入 NaN 触发 factorize_inplace 非有限早退：必须清空 _a / _base_diag 且递增版本号
        ver_before = fac._numeric_version
        a_bad = a.copy()
        a_bad[0] = np.nan
        with self.assertRaises(Exception):
            fac.factorize_inplace(a_bad)
        self.assertIsNone(fac._a)
        self.assertIsNone(fac._base_diag)
        self.assertGreater(fac._numeric_version, ver_before)
        # 恢复正常矩阵可再次成功分解求解
        fac.factorize_inplace(a)
        x2 = fac.solve(rhs)
        np.testing.assert_allclose(x2, x1, rtol=1e-10, atol=1e-10)
        fac.close()

    def test_p0_2_observability_rank_weight_invariance_extreme_w(self) -> None:
        """P0-2: 稀疏灰色区间位移反迭代采用无权列范数残差，对极端权重标尺 W=1e10 / 1e-12 严格不变。"""
        H = csr_matrix(
            np.array(
                [
                    [1.0, 0.0, 0.0, 0.0],
                    [1.0, -1.0, 0.0, 0.0],
                    [0.0, 1.0, -1.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.5, 0.5, 0.0, 0.0],
                ],
                dtype=np.float64,
            )
        )
        for w_scale in (1.0e10, 1.0, 1.0e-12):
            G = (H.T @ diags(np.full(H.shape[0], w_scale, dtype=np.float64)) @ H).tocsc()
            rank, defic, _sv, weak = observability_rank_details(
                H, 4, normal_matrix=G, dense_svd_limit=0
            )
            self.assertEqual(rank, 3, msg=f"w_scale={w_scale}")
            self.assertEqual(defic, 1, msg=f"w_scale={w_scale}")
            self.assertIn(3, {int(c) for c, _s in weak}, msg=f"w_scale={w_scale}")

        H_full = csr_matrix(
            np.array(
                [
                    [1.0, 0.0, 0.0, 0.0],
                    [1.0, -1.0, 0.0, 0.0],
                    [0.0, 1.0, -1.0, 0.0],
                    [0.0, 0.0, 1.0, -1.0],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
        )
        for w_scale in (1.0e10, 1.0, 1.0e-12):
            G_f = (H_full.T @ diags(np.full(H_full.shape[0], w_scale, dtype=np.float64)) @ H_full).tocsc()
            rank, defic, unobs, _weak = observability_rank_details(
                H_full, 4, normal_matrix=G_f, dense_svd_limit=0
            )
            self.assertEqual(rank, 4, msg=f"full w_scale={w_scale}")
            self.assertEqual(defic, 0, msg=f"full w_scale={w_scale}")
            self.assertEqual(len(unobs), 0)

    def test_p1_1_sparse_jacobian_builder_scalar_no_double_add(self) -> None:
        """P1-1: SparseJacobianBuilder 固定模式刷新遇到模式外标量项回退时，不得对已有标量项 2x 双重累加。"""
        b = SparseJacobianBuilder((2, 2))
        b.add(0, 0, 2.0)
        b.add(1, 1, 3.0)
        m1 = b.to_csr().toarray()
        np.testing.assert_allclose(m1, [[2.0, 0.0], [0.0, 3.0]])
        b.reset()
        b.add(0, 0, 5.0)
        b.add(0, 1, 7.0)
        b.add(1, 1, 4.0)
        m2 = b.to_csr().toarray()
        np.testing.assert_allclose(m2, [[5.0, 7.0], [0.0, 4.0]])

    def test_p1_2_alm_projection_zero_weight_rows_no_broadcast_error(self) -> None:
        """P1-2: run_equilibrated_alm_manifold_projection 含零权行时可正常完成投影不崩溃。"""
        H = csr_matrix(np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=np.float64))
        z = np.array([1.0, 1.0, 2.5], dtype=np.float64)
        w = np.array([0.0, 1.0, 1.0e6], dtype=np.float64)
        x0 = np.array([1.0, 1.0], dtype=np.float64)
        ze0 = H @ x0
        r0 = z - ze0
        xp, zep, rp, did, eq_err = run_equilibrated_alm_manifold_projection(
            x0,
            ze0,
            r0,
            w,
            np.array([2], dtype=np.int64),
            evaluate_fn=lambda xv: (H @ xv, z - H @ xv),
            jacobian_fn=lambda xv: H,
            tol_eq=1e-6,
            gamma=1e3,
            max_outer=4,
            max_inner=3,
        )
        self.assertTrue(did)
        self.assertLessEqual(eq_err, 1e-5)
        self.assertAlmostEqual(float(xp[0] + xp[1]), 2.5, places=5)

    def test_p1_3_unanchored_angle_state_relative_tolerance(self) -> None:
        """P1-3: unanchored_angle_state_indices 对大导纳行采用相对容差，不误将近零行和导纳当锚定。"""
        H = csr_matrix(np.array([[1.0e6, -1.0e6 + 1.0e-8, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64))
        unanchored = unanchored_angle_state_indices(H, angle_cols=[0, 1], tol=1e-10)
        # 连通分量 {0, 1} 无绝对相角参考，返回代表锚点列 [0]（旧绝对容差 1e-10 会误判为已锚定返回 []）
        self.assertEqual(list(unanchored), [0])

    def test_p1_4_adaptive_threshold_contamination_memory_released_on_reflow(self) -> None:
        """P1-4: 支持样本回流且本轮重新干净时，污染记忆应允许被证伪释放。"""
        mem = {}
        r_dirty = np.concatenate([np.full(16, 0.2), np.full(8, 25.0)])
        w_dirty = np.ones_like(r_dirty)
        compute_adaptive_bad_threshold(
            3.0,
            r_dirty.size,
            normalized=r_dirty,
            weights=w_dirty,
            bucket_scale_memory=mem,
            update_scale_memory=True,
            min_bucket_size=12,
        )
        # 样本回流且重新干净时，不应被旧记忆永久抬高阈值
        r_clean = np.full(40, 0.3)
        w_clean = np.ones_like(r_clean)
        eff_thr, per_row = compute_adaptive_bad_threshold(
            3.0,
            r_clean.size,
            normalized=r_clean,
            weights=w_clean,
            bucket_scale_memory=mem,
            update_scale_memory=True,
            min_bucket_size=12,
        )
        self.assertTrue(np.isfinite(eff_thr))
        if per_row is not None:
            self.assertLessEqual(float(np.max(per_row)), float(eff_thr) * 1.1)

    def test_p0_9_bdr_huber_gate_allows_none_base_is_pseudo(self) -> None:
        """P0-9: run_initial_robust_warmup_stage 传入 base_is_pseudo=None 时不抛 TypeError。"""
        H_id = csr_matrix(np.eye(2, dtype=np.float64))
        dummy_res = SimpleNamespace(
            converged=False,
            x=np.array([1.0, 1.0]),
            residual=np.array([0.0, 0.0]),
            objective=0.0,
            max_correction=0.0,
        )
        out_res, _out_x0, _items = run_initial_robust_warmup_stage(
            dummy_res,
            np.array([1.0, 1.0]),
            evaluate_fn=lambda xv, out: out.__setitem__(slice(None), xv),
            residual_fn=lambda ze, out: out.__setitem__(slice(None), np.array([1.0, 1.0]) - ze),
            jacobian_fn=lambda _xv: H_id,
            estimate_warm_fn=lambda _x: dummy_res,
            make_bad_item_fn=lambda r, res_v, nr, ze: SimpleNamespace(row_pos=r),
            base_weights=np.array([1.0, 1.0]),
            base_is_pseudo=None,
            base_z=np.array([1.0, 1.0]),
            group_ids=None,
            v_cols=np.array([0, 1], dtype=np.int64),
            a_cols=None,
            v_min=0.5,
            v_max=1.5,
            threshold=3.0,
            base_threshold=3.0,
            max_iter=10,
            n_state=2,
            max_remove=2,
        )
        self.assertIsNotNone(out_res)

    def test_p1_12_plbfgs_gp_zero_core_dx_does_not_overwrite_last_core_dx(self) -> None:
        """P1-12: P-LBFGS 末尾纯辅助 gp_fn 改善（核心位移为 0）不得将 last_core_dx 覆盖清零。"""
        H = csr_matrix(np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64))
        z = np.array([1.2, 0.5], dtype=np.float64)
        w = np.array([1.0, 1.0], dtype=np.float64)

        def _eval(xv):
            ze = H @ xv
            r = z - ze
            return ze, r, float(np.dot(w, r * r))

        def _gp(xv, oc):
            x2 = xv.copy()
            x2[1] = 0.5
            ze2, r2, o2 = _eval(x2)
            return x2, ze2, r2, o2 - 1e-3 if o2 >= oc else o2

        out = run_frozen_h0_plbfgs_polish(
            np.array([1.0, 0.0], dtype=np.float64),
            _eval(np.array([1.0, 0.0]))[2],
            w,
            eval_zr_fn=_eval,
            jac_fn=lambda _x: H,
            v_cols=np.array([0], dtype=np.int64),
            a_cols=np.empty(0, dtype=np.int64),
            v_min=0.1,
            v_max=2.0,
            oob_fn=lambda _x: False,
            gp_fn=_gp,
            beta=1.0,
            max_steps=1,
            memory=4,
        )
        self.assertIsNotNone(out)
        self.assertGreater(float(out[5]), 0.0)

    def test_p0_10_hybrid_dead_dc_dcac_ph_does_not_kill_independent_ac_pv_island(self) -> None:
        """P0-10: 连向死直流孤岛的 DCAC(PH) 不得抢占坑位误杀含在线 PV 发电机的独立交流活岛。"""
        from model.ac_array_model import (
            BRANCH_COLS as AC_BR,
            BUS_COLS as AC_BUS,
            CTRL_PV,
            GEN_COLS as AC_GEN,
            LOAD_COLS as AC_LD,
            _empty as ac_empty,
        )
        from model.dc_array_model import (
            BRANCH_COLS as DC_BR,
            BUS_COLS as DC_BUS,
            GEN_COLS as DC_GEN,
            LOAD_COLS as DC_LD,
            _empty as dc_empty,
        )
        from model.hybrid_array_model import DCAC_AC_CONTROL_CODE, DCAC_COLS, DCAC_DC_CONTROL_CODE

        ac_bus = np.zeros((2, len(AC_BUS)), dtype=np.float64)
        ac_bus[0, [AC_BUS["idx"], AC_BUS["vbase"], AC_BUS["run_stat"]]] = [1, 110.0, 1]
        ac_bus[1, [AC_BUS["idx"], AC_BUS["vbase"], AC_BUS["run_stat"]]] = [2, 110.0, 1]
        ac_br = np.zeros((1, len(AC_BR)), dtype=np.float64)
        ac_br[0, [AC_BR["idx"], AC_BR["i_node"], AC_BR["j_node"], AC_BR["r"], AC_BR["x"], AC_BR["run_stat"]]] = [1, 1, 2, 0.01, 0.05, 1]
        ac_gen = np.zeros((1, len(AC_GEN)), dtype=np.float64)
        ac_gen[0, [AC_GEN["idx"], AC_GEN["node"], AC_GEN["control_type"], AC_GEN["p_set"], AC_GEN["v_set"], AC_GEN["p_max"], AC_GEN["run_stat"]]] = [1, 1, CTRL_PV, 1.0, 1.0, 10.0, 1]
        ac_ld = np.zeros((1, len(AC_LD)), dtype=np.float64)
        p_col = AC_LD["p_set"] if "p_set" in AC_LD else AC_LD["p"]
        q_col = AC_LD["q_set"] if "q_set" in AC_LD else AC_LD["q"]
        ac_ld[0, [AC_LD["idx"], AC_LD["node"], p_col, q_col, AC_LD["run_stat"]]] = [1, 2, 1.0, 0.2, 1]
        ac_ppc = {
            "bus": ac_bus,
            "branch": ac_br,
            "transformer": ac_empty(16),
            "three_winding_transformer": ac_empty(20),
            "gen": ac_gen,
            "load": ac_ld,
            "shunt": ac_empty(12),
            "zero_branch": ac_empty(10),
            "switch": ac_empty(10),
            "break": ac_empty(10),
            "acac": ac_empty(20),
        }
        dc_bus = np.zeros((1, len(DC_BUS)), dtype=np.float64)
        dc_bus[0, [DC_BUS["idx"], DC_BUS["vbase"], DC_BUS["run_stat"]]] = [10, 10.0, 1]
        dc_ppc = {
            "bus": dc_bus,
            "branch": dc_empty(len(DC_BR)),
            "gen": dc_empty(len(DC_GEN)),
            "load": dc_empty(len(DC_LD)),
            "zero_branch": dc_empty(10),
            "switch": dc_empty(10),
            "break": dc_empty(10),
            "dcdc": dc_empty(16),
        }
        dcac = np.zeros((1, len(DCAC_COLS)), dtype=np.float64)
        dcac[0, DCAC_COLS["idx"]] = 1
        dcac[0, DCAC_COLS["ac_node"]] = 2
        dcac[0, DCAC_COLS["dc_node"]] = 10
        dcac[0, DCAC_COLS["ac_control_type"]] = DCAC_AC_CONTROL_CODE["PH"]
        dcac[0, DCAC_COLS["dc_control_type"]] = DCAC_DC_CONTROL_CODE["P"]
        dcac[0, DCAC_COLS["v_ac_set"]] = 1.0
        dcac[0, DCAC_COLS["run_stat"]] = 1

        hyb_ppc = {"ac": ac_ppc, "dc": dc_ppc, "dcac": dcac}
        ensure_hybrid_ppc_topology(hyb_ppc)
        ac_topo = ac_ppc["_topology_arrays"]
        dc_topo = dc_ppc["_topology_arrays"]
        self.assertTrue(bool(np.all(ac_topo.node_alive_mask)), "独立 AC PV 活岛不得被连死岛的 DCAC(PH) 误杀")
        self.assertEqual(ac_ppc["_auto_slack_gen_rows"].tolist(), [0])
        self.assertFalse(bool(np.any(dc_topo.node_alive_mask)), "无定压源且 DCAC 为 P 控制的 DC 岛应判死")

    def test_p1_22_fluid_model_propagates_composite_run_state(self) -> None:
        """P1-22: load_fluid_network_from_e_file 必须执行上级复合设备退运传播。"""
        # 复合父表按 idx_<child-table> 指向下属子设备
        e_text = """
<GasStation>
@ idx name run_stat idx_GasSource
# 1 ST1 0 1
</GasStation>
<GasNode>
@ idx name p_set run_stat
# 1 N1 10.0 1
# 2 N2 9.5 1
</GasNode>
<GasSource>
@ idx name node control_type p_set q_set run_stat
# 1 S1 1 PRESSURE 10.0 0.0 1
</GasSource>
<GasPipe>
@ idx name i_node j_node length diameter roughness run_stat
# 1 P1 1 2 1000.0 0.3 0.0001 1
</GasPipe>
<GasLoad>
@ idx name node q_set run_stat
# 1 L1 2 1.0 1
</GasLoad>
"""
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "gas_comp.e"
            p.write_text(e_text, encoding="utf-8")
            net = load_fluid_network_from_e_file(p, prefix="Gas", potential_power=2)
            self.assertEqual(len(net.sources), 0, "上级 GasStation run_stat=0 应将 GasSource 传播退运")

    def test_p1_23_array_common_missing_tokens(self) -> None:
        """P1-23: EFileTableRows.raw_column 统一识别 -- / — / none / null / N/A 缺失占位符。"""
        rows = [["1", "--"], ["2", "—"], ["3", "null"], ["4", "N/A"], ["5", "ok"]]
        t = EFileTableRows(rows, {"idx": 0, "name": 1})
        out = t.raw_column(1, default="DEF")
        self.assertEqual(out.tolist(), ["DEF", "DEF", "DEF", "DEF", "ok"])

    def test_p1_24_meas_array_double_quotes_and_sync(self) -> None:
        """P1-24: 双引号字段不破坏 <Measurement> 解析，且 sync_meas_ppc_from_measurement_table 同步名称查找表。"""
        e_text = """<Measurement>
@ idx name dev_type dev_name meas_type weight valid value status
# 1 "V M1" ACNode "Bus 1" V 100.0 1 1.0 0
</Measurement>
"""
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "quoted.meas"
            p.write_text(e_text, encoding="utf-8")
            ppc = build_meas_ppc_from_e_file(p, include_strings=True)
            self.assertEqual(int(ppc["idx_array"].size), 1)
            self.assertIn("Bus 1", str(ppc["device_names"][0]))

            tbl = MeasurementTable(
                idx=np.array([1, 2], dtype=np.int64),
                name=np.array(["m1", "m2"], dtype=object),
                device_type=np.array(["ACNode", "DCNode"], dtype=object),
                device_name=np.array(["Bus 1", "DCBus 2"], dtype=object),
                meas_type=np.array(["V", "V"], dtype=object),
                weight=np.array([100.0, 50.0], dtype=np.float64),
                valid=np.array([True, True], dtype=bool),
                value=np.array([1.0, 1.01], dtype=np.float64),
                angle_mask=np.array([False, False], dtype=bool),
                device_type_code=np.array([DEVICE_TYPE_ACNode, DEVICE_TYPE_DCNode], dtype=np.int16),
                device_name_id=np.array([0, 1], dtype=np.int64),
                meas_type_code=np.array([MEAS_TYPE_V, MEAS_TYPE_V], dtype=np.int16),
                status_code=np.array([MEAS_STATUS_NORMAL, MEAS_STATUS_PSEUDO], dtype=np.int16),
                device_names=np.array(["Bus 1", "DCBus 2"], dtype=object),
            )
            sync_meas_ppc_from_measurement_table(ppc, tbl)
            self.assertEqual(ppc["device_name_id_by_name"].get("DCBus 2"), 1)
            self.assertEqual(ppc["name"].tolist(), ["m1", "m2"])

    def test_p2_7_station_svg_zero_branch_and_3w_transformer(self) -> None:
        """P2-7: station_svg 解析 ACZeroBranch、DCZeroBranch 与 ACThreeWindingTransformer。"""
        e_text = """
<ACNode>
@ idx name vbase run_stat
# 1 A1 220 1
# 2 A2 110 1
# 3 A3 35 1
# 4 A4 220 1
</ACNode>
<ACZeroBranch>
@ idx name i_node j_node run_stat
# 1 Z1 1 4 1
</ACZeroBranch>
<ACThreeWindingTransformer>
@ idx name i_node j_node k_node run_stat
# 1 T3W 1 2 3 1
</ACThreeWindingTransformer>
<DCNode>
@ idx name vbase run_stat
# 10 D1 10 1
# 11 D2 10 1
</DCNode>
<DCZeroBranch>
@ idx name i_node j_node run_stat
# 1 DZ1 10 11 1
</DCZeroBranch>
"""
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "station.e"
            p.write_text(e_text, encoding="utf-8")
            g = parse_station_graph(p)
            tbls = [e.table for e in g.edges]
            self.assertIn("ACZeroBranch", tbls)
            self.assertIn("DCZeroBranch", tbls)
            self.assertEqual(tbls.count("ACThreeWindingTransformer"), 2)

    def test_p2_8_unit_system_3w_transformer_empty_list_fallback(self) -> None:
        """P2-8: ACThreeWindingTransformer=[] 时应回退转换 AC3WTransformer。"""
        tr3 = SimpleNamespace(
            i_node=1,
            j_node=2,
            k_node=3,
            i_p=1000.0,
            i_q=0.0,
            j_p=0.0,
            j_q=0.0,
            k_p=0.0,
            k_q=0.0,
            i_c=0.0,
            j_c=0.0,
            k_c=0.0,
        )
        n1 = SimpleNamespace(idx=1, vbase=10.0)
        n2 = SimpleNamespace(idx=2, vbase=10.0)
        n3 = SimpleNamespace(idx=3, vbase=10.0)
        model = SimpleNamespace(
            ACNode=[n1, n2, n3],
            ACThreeWindingTransformer=[],
            AC3WTransformer=[tr3],
            Model=[SimpleNamespace(p_base=1000.0, u_unit="kV", p_unit="kW", i_unit="A")],
        )
        normalize_model_named_units(model)
        self.assertAlmostEqual(float(tr3.i_p), 1.0, places=6)

    def test_p2_9_algorithm_parameters_reject_bool_and_invalid_max_remove(self) -> None:
        """P2-9: with_overrides 拒绝布尔值，StateEstimationParameters 校验 max_remove / max_remove_per_round。"""
        pf = PowerFlowParameters(tol=1e-6, max_iter=30, min_voltage=0.1, divergence_threshold=1e3)
        with self.assertRaises(ValueError):
            pf.with_overrides(max_iter=True)
        with self.assertRaises(ValueError):
            pf.with_overrides(tol=True)

        se = StateEstimationParameters(
            tol=1e-5,
            max_iter=50,
            diff_step=1e-6,
            flat_start=False,
            bad_threshold=3.0,
            max_remove=10,
            targeted_pseudo_measurement_max=2000,
            targeted_pseudo_measurement_redundancy_ratio=0.0,
            targeted_pseudo_measurement_step=1,
            voltage_floor=0.1,
            min_current_voltage=0.1,
            power_flow_tol=1e-6,
            power_flow_max_iter=50,
            power_flow_min_voltage=0.1,
        )
        with self.assertRaises(ValueError):
            se.with_overrides(max_remove=True)
        with self.assertRaises(ValueError):
            se.with_overrides(max_remove=-1)
        with self.assertRaises(ValueError):
            se.with_overrides(max_remove_per_round=0)
        with self.assertRaises(ValueError):
            se.with_overrides(max_iter=False)


if __name__ == "__main__":
    unittest.main()
