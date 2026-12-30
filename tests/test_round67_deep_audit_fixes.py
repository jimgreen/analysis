"""第 67 轮全仓四路超深水审计（48 项真缺陷）专项回归测试。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csc_matrix, csr_matrix


class TestRound67DeepAuditFixes(unittest.TestCase):
    """覆盖 P0×9、核心 P1 及关键 P2 修复的自动化回归验证。"""

    def test_01_p0_7_p0_8_canonical_csr_str_readonly_and_fixed_pattern_bounds(self):
        """P0-7/P0-8: build_canonical_csr_fast 可正常 str()、固定模式越界报错且缓存索引只读。"""
        from secore.se_math import SparseJacobianBuilder, build_canonical_csr_fast

        data = np.array([1.0, 2.0], dtype=np.float64)
        indices = np.array([0, 1], dtype=np.int64)
        indptr = np.array([0, 1, 2], dtype=np.int32)
        mat = build_canonical_csr_fast(data, indices, indptr, (2, 2))
        self.assertEqual(mat.indices.dtype, mat.indptr.dtype)
        text = str(mat)
        self.assertIn("1.0", text)
        self.assertIn("2.0", text)

        # 固定模式越界校验与只读防护
        b = SparseJacobianBuilder((3, 3))
        b._assume_fixed_pattern = True
        b.add_many(np.array([0, 1]), np.array([0, 2]), np.array([1.5, 2.5]))
        csr1 = b.to_csr()
        b.reset()
        b.add_many(np.array([0, 1]), np.array([0, 2]), np.array([3.0, 4.0]))
        csr2 = b.to_csr()
        self.assertFalse(csr2.indices.flags.writeable)
        self.assertFalse(csr2.indptr.flags.writeable)
        with self.assertRaises(ValueError):
            csr2.indices[0] = 1
        # 注入越界行列索引必须抛出 ValueError 而非静默写错槽位
        b2 = SparseJacobianBuilder((3, 3))
        b2._assume_fixed_pattern = True
        b2.add_many(np.array([0, 5]), np.array([0, 1]), np.array([1.0, 2.0]))
        with self.assertRaises(ValueError):
            b2.to_csr()
        self.assertEqual(csr1.shape, (3, 3))

    def test_02_p1_13_p1_14_p1_15_superlu_inf_scaled_l2_and_nan_rank_guard(self):
        """P1-13/14/15: SuperLU 拒绝非对角 Inf、大数 1e160 缩放 L2 满秩、NaN 边不欺骗结构满秩。"""
        from secore.se_math import (
            _solve_normal_equations_no_cholmod,
            build_equilibrated_superlu_factor,
            check_active_structural_full_rank,
            compute_active_column_degrees,
            observability_rank_details,
        )

        # 非对角 Inf 必须拒绝
        G_inf = csc_matrix(np.array([[2.0, np.inf], [np.inf, 2.0]], dtype=np.float64))
        self.assertIsNone(build_equilibrated_superlu_factor(G_inf))
        rhs = np.array([1.0, 1.0], dtype=np.float64)
        sol_inf = _solve_normal_equations_no_cholmod(G_inf, rhs, False)
        sol_vec = sol_inf[0] if isinstance(sol_inf, tuple) else sol_inf
        self.assertTrue(sol_vec is None or not np.all(np.isfinite(sol_vec)) or not np.allclose(sol_vec, 0.0))

        # 1e160 缩放 L2 满秩不因平方上溢误判缺秩
        H_big = csr_matrix(np.diag([1.0e160, 1.0e160, 1.0]))
        rank, deficiency, _sv, _weak = observability_rank_details(H_big, 3)
        self.assertEqual(rank, 3)
        self.assertEqual(deficiency, 0)

        # NaN 边不得被计入有效列度或结构满秩
        H_nan = csr_matrix(np.array([[1.0, 0.0], [0.0, np.nan]], dtype=np.float64))
        deg = compute_active_column_degrees(H_nan, np.array([True, True]), np.array([1.0, 1.0]))
        self.assertEqual(int(deg[1]), 0)
        self.assertFalse(
            check_active_structural_full_rank(H_nan, np.array([True, True]), np.array([1.0, 1.0]))
        )

    def test_03_p0_2_p1_1_wls_retract_before_wrap_and_plbfgs_zero_weight_mask(self):
        """P0-2/P1-1: 回拉先于相角包裹；frozen-H0 pL-BFGS 屏蔽零权行毒瘤梯度。"""
        from secore.se_wls_solver import run_frozen_h0_plbfgs_polish, run_tangent_box_newton_polish

        call_order = []

        def retract(_x_old, _x_new):
            call_order.append("retract")

        def wrap(_x_in):
            call_order.append("wrap")
            return False

        # 构造 1 维线性问题：权重 [1.0, 0.0]，零权行放极大毒瘤残差
        H0 = csr_matrix(np.array([[1.0], [1.0e6]], dtype=np.float64))
        w = np.array([1.0, 0.0], dtype=np.float64)

        def eval_zr(x):
            z = np.array([x[0], 1.0e6 * x[0]], dtype=np.float64)
            r = np.array([1.05 - x[0], 1.0e12 - 1.0e6 * x[0]], dtype=np.float64)
            obj = 0.5 * float(np.sum(w * r * r))
            return z, r, obj

        def jac_fn(_x):
            return H0

        x0 = np.array([1.0], dtype=np.float64)
        _, r0, obj0 = eval_zr(x0)
        out_pl = run_frozen_h0_plbfgs_polish(
            x0,
            obj0,
            w,
            eval_zr_fn=eval_zr,
            jac_fn=jac_fn,
            v_cols=np.array([0], dtype=np.int64),
            a_cols=np.empty(0, dtype=np.int64),
            v_min=0.5,
            v_max=1.5,
            oob_fn=lambda _x: False,
            wrap_angles_fn=wrap,
            retract_fn=retract,
            max_steps=15,
        )
        self.assertIsNotNone(out_pl)
        self.assertAlmostEqual(float(out_pl[0][0]), 1.05, places=4)
        self.assertGreaterEqual(len(call_order), 2)
        self.assertEqual(call_order[0], "retract")
        self.assertEqual(call_order[1], "wrap")

        call_order.clear()
        out_tan = run_tangent_box_newton_polish(
            x0,
            r0,
            obj0,
            w,
            eval_zr_fn=eval_zr,
            jac_fn=jac_fn,
            v_cols=np.array([0], dtype=np.int64),
            v_min=0.5,
            v_max=1.5,
            oob_fn=lambda _x: False,
            wrap_angles_fn=wrap,
            retract_fn=retract,
            max_steps=10,
        )
        self.assertIsNotNone(out_tan)
        self.assertAlmostEqual(float(out_tan[0][0]), 1.05, places=4)
        self.assertGreaterEqual(len(call_order), 2)
        self.assertEqual(call_order[0], "retract")
        self.assertEqual(call_order[1], "wrap")

    def test_04_p0_1_p1_2_bdr_dominance_guards(self):
        """P1-2: 异权主导检测对 n_g==3 (2高1低) 与极弱伪量测边界严格守卫。"""
        from secore.se_bdr_engine import detect_general_hetero_weight_dominance_anomaly

        # n_g == 3 中 2 高权 + 1 低权不属于少数高权压制多数，不得误触发
        res_arr = np.array([0.0, 0.0, 50.0], dtype=np.float64)
        w_3 = np.array([1.0e5, 1.0e5, 1.0], dtype=np.float64)
        prot_3 = np.array([False, False, False], dtype=bool)
        grp_3 = np.array([1, 1, 1], dtype=np.int64)
        triggered, _mask = detect_general_hetero_weight_dominance_anomaly(
            res_arr, w_3, prot_3, grp_3, threshold=3.0
        )
        self.assertFalse(bool(triggered))

        # 1 高权 + 3 极弱先验伪量测 (w=1e-4) 不得误判为高权伪造
        res_4 = np.array([0.0, 50.0, 50.0, 50.0], dtype=np.float64)
        w_4 = np.array([1.0e5, 1.0e-4, 1.0e-4, 1.0e-4], dtype=np.float64)
        prot_4 = np.array([False, False, False, False], dtype=bool)
        grp_4 = np.array([1, 1, 1, 1], dtype=np.int64)
        triggered_4, _mask_4 = detect_general_hetero_weight_dominance_anomaly(
            res_4, w_4, prot_4, grp_4, threshold=3.0
        )
        self.assertFalse(bool(triggered_4))

    def test_05_p0_4_steam_source_mixing_node_jacobian_matches_fd(self):
        """P0-4: SteamSource 混流节点 ENTHALPY/TEMPERATURE 解析雅可比与 evaluate 有限差分严格一致。"""
        from efile_read import efile_factory_from_file
        from model.fluid_model import build_fluid_network_from_model
        from secore.fluid_se import FluidStateEstimator

        e_text = "\n".join(
            [
                "<SteamMedium>",
                "@ idx name heat_capacity ambient_temperature ambient_enthalpy ref_temperature ref_enthalpy",
                "# 1 steam 2.1 20.0 100.0 0.0 2500.0",
                "</SteamMedium>",
                "<SteamNode>",
                "@ idx name pressure enthalpy run_stat",
                "# 1 n1 10.0 2900.0 1",
                "# 2 n2 9.5 2850.0 1",
                "# 3 n3 9.0 2800.0 1",
                "</SteamNode>",
                "<SteamSource>",
                "@ idx name node pressure_set enthalpy_set flow_set control_type run_stat",
                "# 1 s1 1 10.0 2950.0 5.0 PRESSURE 1",
                "# 2 s2 1 10.0 2920.0 5.0 FLOW 1",
                "</SteamSource>",
                "<SteamLoad>",
                "@ idx name node flow_set run_stat",
                "# 1 l1 3 10.0 1",
                "</SteamLoad>",
                "<SteamPipe>",
                "@ idx name i_node j_node resistance heat_loss run_stat",
                "# 1 p1 1 2 0.01 0.01 1",
                "# 2 p2 2 3 0.01 0.01 1",
                "</SteamPipe>",
            ]
        )
        m_text = "\n".join(
            [
                "<Measurement>",
                "@ idx name dev_type dev_name meas_type weight valid value",
                "# 1 m1 SteamNode n1 PRESSURE 100.0 1 10.0",
                "# 2 m2 SteamNode n2 PRESSURE 100.0 1 9.5",
                "# 3 m3 SteamNode n3 PRESSURE 100.0 1 9.0",
                "# 4 m4 SteamSource s1 ENTHALPY 100.0 1 2950.0",
                "# 5 m5 SteamSource s1 TEMPERATURE 100.0 1 214.2857",
                "# 6 m6 SteamNode n1 ENTHALPY 100.0 1 2900.0",
                "# 7 m7 SteamNode n2 ENTHALPY 100.0 1 2850.0",
                "# 8 m8 SteamNode n3 ENTHALPY 100.0 1 2800.0",
                "</Measurement>",
            ]
        )
        with tempfile.TemporaryDirectory() as td:
            ep = Path(td) / "steam_mix.e"
            mp = Path(td) / "steam_mix.meas"
            ep.write_text(e_text, encoding="utf-8")
            mp.write_text(m_text, encoding="utf-8")
            from mcpcore.service import _default_se_parameters

            net = build_fluid_network_from_model(
                efile_factory_from_file(ep),
                prefix="Steam",
                potential_power=2,
                steam=True,
            )
            est = FluidStateEstimator(net, measurement_file=str(mp), parameters=_default_se_parameters())
            est.prepare()
            x0 = est.initial_state(flat_start=False)
            H_ana = est.jacobian_sparse(x0).toarray()
            eps = 1.0e-6
            checked = 0
            for row_i, m in enumerate(est.active_measurements):
                if m.device_type == "SteamSource" and m.meas_type in {"ENTHALPY", "TEMPERATURE"}:
                    col_h = est.base_enthalpy + 0
                    xp = x0.copy()
                    xm = x0.copy()
                    xp[col_h] += eps
                    xm[col_h] -= eps
                    fd = (float(est.evaluate(xp)[row_i]) - float(est.evaluate(xm)[row_i])) / (2.0 * eps)
                    self.assertAlmostEqual(float(H_ana[row_i, col_h]), fd, places=6)
                    checked += 1
            self.assertEqual(checked, 2)

    def test_06_p0_6_p1_10_p1_11_hybrid_switch_map_and_meas_model_guards(self):
        """P0-6/P1-10/P1-11: HybridStateEstimator 4 个开关码映射、Measurement valid=False 归一、硬约束字符串回退。"""
        from model.meas_model import (
            MEAS_STATUS_INVALID,
            MEAS_STATUS_PSEUDO,
            Measurement,
            MeasurementTable,
            ObservabilityResult,
            TableBackedMeasurementList,
            enrich_observability_transparency,
            measurement_table_bad_data_protected_mask,
            measurement_table_from_measurements,
        )
        from model.meas_type import (
            DEVICE_TYPE_ACSwitch,
            DEVICE_TYPE_ACSwitchConstraint,
            DEVICE_TYPE_DCSwitch,
            DEVICE_TYPE_DCSwitchConstraint,
            MEAS_TYPE_CODES,
        )
        from secore.hybrid_se import HybridStateEstimator

        side_map = HybridStateEstimator._MEASUREMENT_SIDE_BY_DEVICE_TYPE_CODE
        self.assertEqual(side_map.get(DEVICE_TYPE_ACSwitch), "ac")
        self.assertEqual(side_map.get(DEVICE_TYPE_ACSwitchConstraint), "ac")
        self.assertEqual(side_map.get(DEVICE_TYPE_DCSwitch), "dc")
        self.assertEqual(side_map.get(DEVICE_TYPE_DCSwitchConstraint), "dc")

        # valid=False + MEAS_STATUS_PSEUDO 必须修正为 MEAS_STATUS_INVALID
        m_bad = Measurement(1, "m1", "ACNode", "b1", "V", 10.0, False, 1.0, status=MEAS_STATUS_PSEUDO)
        self.assertFalse(m_bad.valid)
        self.assertEqual(m_bad.status, MEAS_STATUS_INVALID)

        # 字符串回退路径保护全部硬约束
        tbl = MeasurementTable(
            idx=np.array([1, 2, 3], dtype=np.int64),
            name=np.array(["a", "b", "c"], dtype=object),
            device_type=np.array(["ACSwitchConstraint", "WaterPipe", "ACNode"], dtype=object),
            device_name=np.array(["s1", "p1", "n1"], dtype=object),
            meas_type=np.array(["V", "PIPE_LAW", "V"], dtype=object),
            weight=np.array([1e6, 1e6, 10.0], dtype=np.float64),
            valid=np.array([True, True, True], dtype=bool),
            value=np.array([0.0, 0.0, 1.0], dtype=np.float64),
            device_type_code=np.array([0, 0, 0], dtype=np.int16),
            angle_mask=np.array([False, False, False], dtype=bool),
            prefilter_reason=np.array(["", "prefiltered_x", ""], dtype=object),
        )
        prot = measurement_table_bad_data_protected_mask(tbl)
        self.assertTrue(bool(prot[0]))
        self.assertTrue(bool(prot[1]))
        self.assertFalse(bool(prot[2]))

        # TableBackedMeasurementList 合并尾部保留 prefilter_reason
        tl = TableBackedMeasurementList(tbl)
        tl.append(Measurement(4, "d", "ACNode", "n2", "V", 10.0, True, 1.0))
        merged_tbl = measurement_table_from_measurements(tl)
        self.assertIsNotNone(merged_tbl.prefilter_reason)
        self.assertEqual(str(merged_tbl.prefilter_reason[1]), "prefiltered_x")
        self.assertEqual(str(merged_tbl.prefilter_reason[3]), "")

        # enrich_observability_transparency 过滤耦合约束码
        eb_code = MEAS_TYPE_CODES.get("ENERGY_BALANCE")
        if eb_code is not None:
            tbl_eb = MeasurementTable(
                idx=np.array([1], dtype=np.int64),
                name=np.array(["eb"], dtype=object),
                device_type=np.array(["Coupling"], dtype=object),
                device_name=np.array(["c1"], dtype=object),
                meas_type=np.empty(0, dtype=object),
                weight=np.array([1e4], dtype=np.float64),
                valid=np.array([True], dtype=bool),
                value=np.array([0.0], dtype=np.float64),
                device_type_code=np.array([0], dtype=np.int16),
                angle_mask=np.array([False], dtype=bool),
                status_code=np.array([MEAS_STATUS_PSEUDO], dtype=np.int16),
                meas_type_code=np.array([int(eb_code)], dtype=np.int16),
            )
            obs = ObservabilityResult(True, 1, 1, 1, 0, np.asarray([]), [])
            enrich_observability_transparency(obs, measurement_table=tbl_eb)
            self.assertEqual(obs.pseudo_measurement_count, 0)

    def test_07_p0_9_p1_20_p1_21_p1_22_array_common_and_efile_read(self):
        """P0-9/P1-20/21/22: _rows_for 分段合并零 NameError、>2^53 整型不碰撞、错配闭合标签报错、重复@分段、并集键。"""
        from efile_read import EBlock, EBook, _read_efile_rows
        from model.array_common import EFileTableRows, _rows_for

        # _rows_for 合并多段表不报 NameError
        seg_data = {
            "ACNode::1": {"header_list": ["idx", "name"], "rows": [["1", "b1"]]},
            "ACNode::2": {"header_list": ["idx", "vbase"], "rows": [["2", "110"]]},
        }
        cols, merged_rows = _rows_for(seg_data, "ACNode")
        self.assertEqual(len(merged_rows), 2)
        self.assertIn("vbase", cols)

        # > 2^53 大整数 ID 零截断碰撞
        big1 = 9007199254740992
        big2 = 9007199254740993
        etr = EFileTableRows([[str(big1)], [str(big2)]], {"idx": 0})
        col_i = etr.int_column(0)
        self.assertEqual(int(col_i[0]), big1)
        self.assertEqual(int(col_i[1]), big2)
        self.assertNotEqual(int(col_i[0]), int(col_i[1]))

        # EBook._read_dict_ 取所有行键的保序并集
        book = EBook({"ACNode": [{"idx": 1, "name": "b1"}, {"idx": 2, "name": "b2", "vbase": 110.0}]})
        self.assertEqual(book.data["ACNode"].header_list, ["idx", "name", "vbase"])
        self.assertEqual(book.data["ACNode"].data[1]["vbase"], 110.0)

        # EBlock.AddRow 缺尾列补空串，超长抛 TypeError
        blk = EBlock("Test")
        blk.header_list = ["a", "b", "c"]
        blk.AddRow(["1", "2"])
        self.assertEqual(blk.data[0]["c"], "")
        with self.assertRaises(TypeError):
            blk.AddRow(["1", "2", "3", "4"])

        # 双引号单元格不套娃
        self.assertEqual(EBook._format_efile_cell('"bus A"'), "'bus A'")

        # 同块内重复 @ 表头正确切分不丢列
        with tempfile.TemporaryDirectory() as td:
            p_dup = Path(td) / "dup_hdr.e"
            p_dup.write_text(
                "<ACNode>\n@ idx name\n# 1 b1\n@ idx name vbase\n# 2 b2 110\n</ACNode>\n",
                encoding="utf-8",
            )
            eb_dup = EBook(p_dup)
            self.assertEqual(len(eb_dup.data["ACNode"].data), 2)
            self.assertEqual(eb_dup.data["ACNode"].data[1]["vbase"], "110")
            rows_dup = _read_efile_rows(p_dup)
            self.assertEqual(len(rows_dup["ACNode"]["rows"]), 2)
            self.assertIn("vbase", rows_dup["ACNode"]["header_list"])

    def test_08_p1_17_p1_18_p1_19_lf_dcdc_share_and_ppc_isolation(self):
        """P1-17/18/19: 并联 j 侧定压 DCDC 双模式物理等价+FD 雅可比一致；AC/DC LF 不原地篡改输入 ppc。"""
        from lfcore.dc_lf import DCPowerFlowCalc
        from model.ppc_topology import build_dc_ppc_with_topology_from_e_file

        dc_text = "\n".join(
            [
                "<PowerBase>",
                "@ idx p_base u_unit p_unit i_unit",
                "# 1 10.0 kV MW kA",
                "</PowerBase>",
                "<DCNode>",
                "@ idx name vbase voltage run_stat",
                "# 1 n1 10.0 10.0 1",
                "# 2 n2 10.0 10.0 1",
                "# 3 n3 10.0 10.0 1",
                "</DCNode>",
                "<DCGenerator>",
                "@ idx name node control_type p_set v_set run_stat",
                "# 1 g1 1 V 0.0 10.0 1",
                "</DCGenerator>",
                "<DCLoad>",
                "@ idx name node pbase pv0 pv1 pv2 run_stat",
                "# 1 l1 3 5.0 1.0 0.0 0.0 1",
                "</DCLoad>",
                "<DCBranch>",
                "@ idx name i_node j_node r run_stat",
                "# 1 br1 1 2 0.05 1",
                "</DCBranch>",
                "<DCDCConverter>",
                "@ idx name i_node j_node i_control_type j_control_type v_set p_set r1 r2 run_stat",
                "# 1 c1 1 3 NONE V 10.0 0.0 0.01 0.02 1",
                "# 2 c2 2 3 NONE V 10.0 0.0 0.03 0.04 1",
                "</DCDCConverter>",
            ]
        )
        with tempfile.TemporaryDirectory() as td:
            ep = Path(td) / "dc_parallel_dcdc.e"
            ep.write_text(dc_text, encoding="utf-8")
            ppc_orig = build_dc_ppc_with_topology_from_e_file(ep)
            dcdc_before = ppc_orig["dcdc"].copy()
            bus_before = ppc_orig["bus"].copy()

            from unittest.mock import patch
            from mcpcore.service import _default_lf_parameters

            c_elim = DCPowerFlowCalc(ppc_orig, parameters=_default_lf_parameters(), verbose=False)
            c_elim.prepare()
            self.assertTrue(c_elim.dcdc_eliminate_pj)
            # 在非零功率状态点校验解析雅可比与有限差分严格一致
            x_test = c_elim.x.copy()
            x_test[3:] = 0.25
            J_ana = c_elim.get_jacobi(x_test).toarray()
            eps = 1.0e-7
            J_fd = np.zeros_like(J_ana)
            for j in range(x_test.size):
                xp = x_test.copy()
                xm = x_test.copy()
                xp[j] += eps
                xm[j] -= eps
                fp = c_elim.get_f(xp).copy()
                fm = c_elim.get_f(xm).copy()
                J_fd[:, j] = (fp - fm) / (2.0 * eps)
            self.assertLess(float(np.max(np.abs(J_ana - J_fd))), 1.0e-6)
            self.assertEqual(c_elim.run(), 0)

            # 非消元态求解，验证两种模式下 DCDC 受端功率均分结果完全一致
            c_full = DCPowerFlowCalc(ppc_orig, parameters=_default_lf_parameters(), verbose=False)
            with patch.object(c_full, "_should_eliminate_dcdc_j_power", return_value=False):
                c_full.prepare()
                self.assertFalse(c_full.dcdc_eliminate_pj)
                self.assertEqual(c_full.run(), 0)
            np.testing.assert_allclose(c_elim.result["dcdc"], c_full.result["dcdc"], atol=1.0e-6)
            # 验证输入 ppc 未被原地污染
            np.testing.assert_array_equal(ppc_orig["dcdc"], dcdc_before)
            np.testing.assert_array_equal(ppc_orig["bus"], bus_before)

    def test_09_p1_23_p1_24_p1_25_ca_svg_mcp_guards(self):
        """P1-23/24/25: CA 重名负荷累加、SVG 多母线与异常交叉显示、MCP 参数与降采样护栏。"""
        from cacore.hybrid_ca import _active_load_map
        from drawcore.station_svg import (
            StationGraph,
            StationInjection,
            StationNode,
            _layout_station_bays,
            render_station_svg,
        )
        from mcpcore import server as mcp_server
        from mcpcore import service as mcp_service

        # CA 重名同 idx 负荷按功率累加而不静默覆写
        fake_res = SimpleNamespace(
            network=SimpleNamespace(p_base=1.0),
            ac_network=SimpleNamespace(
                loads=[
                    SimpleNamespace(idx=1, name="L1", p=10.0, run_stat=1, is_alive=True),
                    SimpleNamespace(idx=1, name="L1", p=15.0, run_stat=1, is_alive=True),
                ]
            ),
            dc_network=SimpleNamespace(loads=[]),
        )
        lmap = _active_load_map(fake_res)
        self.assertAlmostEqual(lmap[("ac", 1, "L1")], 25.0, places=6)

        # SVG 3 母线布局不重叠 + 多注入宽度防裁切 + crossing_count=-1 友好文本
        g = StationGraph(
            nodes={
                "AC:1": StationNode("AC:1", 1, "B1", "AC", "ACNode", "110.0", 1, True),
                "AC:2": StationNode("AC:2", 2, "B2", "AC", "ACNode", "110.0", 1, True),
                "AC:3": StationNode("AC:3", 3, "B3", "AC", "ACNode", "110.0", 1, True),
                "AC:4": StationNode("AC:4", 4, "Bay1", "AC", "ACNode", "110.0", 1, False),
            },
            edges=[],
            injections=[
                StationInjection(k, f"G{k}", "ACGenerator", "AC:4", "generator", "AC")
                for k in range(6)
            ],
        )
        lay = _layout_station_bays(g)
        min_bus_y = min(lay.positions[k][1] for k in ("AC:1", "AC:2", "AC:3"))
        self.assertLess(lay.positions["AC:4"][1], min_bus_y - 30.0)
        svg_txt = render_station_svg(g, layout=SimpleNamespace(**{**lay.__dict__, "crossing_count": -1}))
        self.assertIn("已跳过（线段过多）", svg_txt)
        self.assertNotIn("检测交叉 -1", svg_txt)

        # MCP 护栏：_clamp_max_rows 拒绝 bool、max_iter 限幅、--port 范围校验
        with self.assertRaises(ValueError):
            mcp_service._clamp_max_rows(True)
        with self.assertRaises(ValueError):
            mcp_service._resolve_lf_parameters(max_iter=999999)
        with self.assertRaises(ValueError):
            mcp_service._resolve_se_parameters(max_iter=999999)
        import contextlib
        import io as _io

        with contextlib.redirect_stderr(_io.StringIO()):
            with self.assertRaises(SystemExit):
                mcp_server.main(["--port", "70000"])

        # 一次调频降采样 max_points=2 必须保留首尾点
        freq_out = mcp_service.simulate_frequency_response(
            system={"rated_power_mw": 100.0, "inertia_s": 5.0, "damping_pu": 1.0},
            disturbance={"deficit_mw": 10.0, "start_time_s": 1.0},
            duration_s=5.0,
            dt_s=0.1,
            max_points=2,
        )
        self.assertEqual(freq_out["summary"]["returned_points"], 2)
        self.assertAlmostEqual(freq_out["series"]["time_s"][0], 0.0, places=6)
        self.assertAlmostEqual(freq_out["series"]["time_s"][-1], 5.0, places=6)

    def test_10_current_magnitude_homotopy_escape(self):
        """验证电流幅值同伦逃逸：非镜像根零触发；命中高权I+多条Q反号指印且目标严格跌超50%时采纳。"""
        from model.meas_type import MEAS_TYPE_I_TO, MEAS_TYPE_Q_FROM, MEAS_TYPE_Q_TO
        from secore.se_bdr_engine import try_current_magnitude_homotopy_escape

        mt = np.array([MEAS_TYPE_I_TO, MEAS_TYPE_Q_FROM, MEAS_TYPE_Q_TO], dtype=np.int16)
        w = np.array([200.0, 2.0, 2.0], dtype=np.float64)
        z = np.array([2.6, 2.5, -2.5], dtype=np.float64)
        x0 = np.array([1.0, 1.0], dtype=np.float64)

        # 1) 正常同号物理根：不触发任何回调
        calls = []
        res_ok = SimpleNamespace(
            converged=True,
            x=np.array([1.08, 1.01]),
            z_est=np.array([2.6, 2.48, -2.49]),
            residual=np.array([0.0, 0.02, -0.01]),
            objective=15.0,
        )
        out_r, out_x, escaped = try_current_magnitude_homotopy_escape(
            res_ok,
            x0,
            meas_type_codes=mt,
            base_weights=w,
            base_z=z,
            threshold=3.0,
            estimate_with_weights_fn=lambda xs, ws, cap: calls.append((xs, ws, cap)),
        )
        self.assertFalse(escaped)
        self.assertEqual(len(calls), 0)
        self.assertIs(out_r, res_ok)

        # 2) 镜像反号伪根（两条 Q 反号超阈值 + 高权 I）：同伦目标暴跌 20 倍时严格采纳
        res_mirror = SimpleNamespace(
            converged=True,
            x=np.array([0.95, 1.02]),
            z_est=np.array([2.6, -2.4, 2.4]),
            residual=np.array([0.0, 4.9, -4.9]),
            objective=270.0,
        )
        res_true = SimpleNamespace(
            converged=True,
            x=np.array([1.08, 1.02]),
            z_est=np.array([2.6, 2.5, -2.5]),
            residual=np.array([0.0, 0.0, 0.0]),
            objective=11.0,
        )
        inv_flag = []

        def _fake_est(xs, ws, cap):
            calls.append(cap)
            if cap is not None:
                return SimpleNamespace(converged=True, x=np.array([1.07, 1.02]), objective=5.0)
            return res_true

        out_r2, out_x2, escaped2 = try_current_magnitude_homotopy_escape(
            res_mirror,
            x0,
            meas_type_codes=mt,
            base_weights=w,
            base_z=z,
            threshold=3.0,
            estimate_with_weights_fn=_fake_est,
            invalidate_factor_fn=lambda: inv_flag.append(1),
        )
        self.assertTrue(escaped2)
        self.assertIs(out_r2, res_true)
        self.assertEqual(inv_flag, [1])
        self.assertAlmostEqual(float(out_x2[0]), 1.08, places=6)

        # 3) 小容量微电网标幺无功反号（|z_Q|=0.25 p.u.，z_Q*z_est_Q=-0.06 > -0.5）：
        #    无量纲相对反号判据应准确触发并逃逸，而近零噪声过零 (|z_Q|=0.005 < q_min_abs) 不误触发。
        from model.meas_type import MEAS_TYPE_I_AC, MEAS_TYPE_Q_AC
        mt_mg = np.array([MEAS_TYPE_I_AC, MEAS_TYPE_Q_AC, MEAS_TYPE_Q_FROM], dtype=np.int16)
        w_mg = np.array([500.0, 100.0, 100.0], dtype=np.float64)
        z_mg = np.array([0.35, 0.25, -0.25], dtype=np.float64)
        res_mg_mirror = SimpleNamespace(
            converged=True,
            x=np.array([0.96, 1.03]),
            z_est=np.array([0.35, -0.23, 0.23]),
            residual=np.array([0.0, 0.48, -0.48]),
            objective=23.04,
        )
        res_mg_true = SimpleNamespace(
            converged=True,
            x=np.array([1.02, 0.97]),
            z_est=np.array([0.35, 0.25, -0.25]),
            residual=np.array([0.0, 0.0, 0.0]),
            objective=0.02,
        )
        mg_calls = []

        def _fake_mg_est(xs, ws, cap):
            mg_calls.append(cap)
            if cap is not None:
                return SimpleNamespace(converged=True, x=np.array([1.01, 0.97]), objective=0.1)
            return res_mg_true

        out_mg, _, esc_mg = try_current_magnitude_homotopy_escape(
            res_mg_mirror,
            x0,
            meas_type_codes=mt_mg,
            base_weights=w_mg,
            base_z=z_mg,
            threshold=3.0,
            estimate_with_weights_fn=_fake_mg_est,
        )
        self.assertTrue(esc_mg)
        self.assertIs(out_mg, res_mg_true)

        # 近零无功随机过零不应误触发
        z_tiny = np.array([0.35, 0.005, -0.005], dtype=np.float64)
        res_tiny = SimpleNamespace(
            converged=True,
            x=np.array([1.0, 1.0]),
            z_est=np.array([0.35, -0.005, 0.005]),
            residual=np.array([0.0, 0.01, -0.01]),
            objective=12.0,
        )
        tiny_calls = []
        _, _, esc_tiny = try_current_magnitude_homotopy_escape(
            res_tiny,
            x0,
            meas_type_codes=mt_mg,
            base_weights=np.array([500.0, 2.0e5, 2.0e5], dtype=np.float64),
            base_z=z_tiny,
            threshold=3.0,
            estimate_with_weights_fn=lambda xs, ws, cap: tiny_calls.append(cap),
        )
        self.assertFalse(esc_tiny)
        self.assertEqual(len(tiny_calls), 0)


if __name__ == "__main__":
    unittest.main()
