# -*- coding: utf-8 -*-
"""第 8 轮全库深水区审计（48 项源码实锤 BUG 修复）定向回归单元测试。"""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csc_matrix


class TestRound27DeepAuditFixes(unittest.TestCase):
    def test_01_native_parse_meas_bulk_bytes_int16_hit(self):
        """验证 parse_meas_bulk_bytes_native 校验 int16 状态数组并真正命中 C++17 解析核。"""
        from model.meas_array_model import build_meas_ppc_from_e_file
        from model.meas_type import DEVICE_TYPE_CODES
        from secore.native_kernels import (
            get_native_fallback_stats,
            is_native_kernels_available,
        )

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "sample.meas"
            p.write_text(
                "<Measurement>\n"
                "@ idx name dev_type dev_name meas_type weight valid value\n"
                "# 1 m1 ACNode bus_1 V 100.0 1 110.5\n"
                "# 2 m2 ACBranch br_1 P_FROM 25.0 1 42.3\n"
                "# 3 m3 HeatSource2 hs_1 T_SUPPLY 50.0 0 95.0\n"
                "</Measurement>\n",
                encoding="utf-8",
            )
            before_fb = int(get_native_fallback_stats().get("parse_meas_bulk_bytes", 0))
            ppc = build_meas_ppc_from_e_file(p)
            after_fb = int(get_native_fallback_stats().get("parse_meas_bulk_bytes", 0))
            if is_native_kernels_available():
                self.assertEqual(
                    after_fb,
                    before_fb,
                    f"C++17 parse_meas_bulk_bytes 不应回退 Python，fallback delta={after_fb - before_fb}",
                )
            self.assertEqual(ppc["status_array"].dtype, np.int16)
            self.assertEqual(ppc["idx_array"].tolist(), [1, 2, 3])
            self.assertEqual(int(ppc["device_type_code_array"][2]), DEVICE_TYPE_CODES["HeatSource2"])
            self.assertAlmostEqual(float(ppc["value_array"][0]), 110.5, places=6)
            self.assertEqual(ppc["valid_array"].tolist(), [True, True, False])

    def test_02_native_assemble_aat_upper_csr_duplicate_csc_rows(self):
        """验证非规范 CSC（同列含重复行索引）在原生与封装路径下 A @ A.T 精确一致。"""
        from secore.mkl_pardiso import build_upper_csr_from_aat
        from secore.native_kernels import assemble_aat_upper_csr_native
        from secore import _native

        # 构造同列含重复行索引的非规范 CSC：col 0 有 (row=0, v=2.0) 与 (row=0, v=3.0) -> 合并值 5.0
        data = np.array([2.0, 3.0, 1.5, 4.0, -1.0], dtype=np.float64)
        indices = np.array([0, 0, 1, 0, 1], dtype=np.int32)
        indptr = np.array([0, 3, 5], dtype=np.int32)
        a_noncanon = csc_matrix((data, indices, indptr), shape=(2, 2))
        a_noncanon.has_canonical_format = False

        ref = (a_noncanon @ a_noncanon.T).toarray()
        ref_upper = np.triu(ref)

        # 建立上三角超集模式 (ia, ja)
        ia, ja, _, _ = build_upper_csr_from_aat(a_noncanon)

        # 1) 直接测试 C++ 扩展 _native.assemble_aat_upper_csr 对非规范输入的防御合并
        a_cpp = np.empty(ja.size, dtype=np.float64)
        ok = bool(
            _native.assemble_aat_upper_csr(
                2,
                a_noncanon.indptr.astype(np.int32),
                a_noncanon.indices.astype(np.int32),
                a_noncanon.data.astype(np.float64),
                ia.astype(np.int32),
                ja.astype(np.int32),
                a_cpp,
                0.0,
            )
        )
        self.assertTrue(ok)
        got_cpp = np.zeros((2, 2), dtype=np.float64)
        for i in range(2):
            for p_idx in range(int(ia[i]), int(ia[i + 1])):
                got_cpp[i, int(ja[p_idx])] = a_cpp[p_idx]
        np.testing.assert_allclose(got_cpp, ref_upper, atol=1e-12)

        # 2) 测试 Python 封装层 assemble_aat_upper_csr_native
        a_wrap = assemble_aat_upper_csr_native(a_noncanon, ia, ja, damping=0.0)
        self.assertIsNotNone(a_wrap)
        got_wrap = np.zeros((2, 2), dtype=np.float64)
        for i in range(2):
            for p_idx in range(int(ia[i]), int(ia[i + 1])):
                got_wrap[i, int(ja[p_idx])] = a_wrap[p_idx]
        np.testing.assert_allclose(got_wrap, ref_upper, atol=1e-12)

    def test_03_versioned_cholmod_factor_and_falsifiable_scale_memory(self):
        """验证 VersionedCholmodFactor 版本隔离与 apply_falsifiable_scale_memory NaN/元组键防护。"""
        from secore.se_math import VersionedCholmodFactor, apply_falsifiable_scale_memory

        class _DummyFac:
            def __init__(self, scale=1.0):
                self.scale = scale

            def cholesky_inplace(self, mat):
                self.scale += 1.0

            def copy(self):
                return _DummyFac(self.scale)

            def __call__(self, rhs):
                return rhs / self.scale

        vf = VersionedCholmodFactor(_DummyFac(2.0), factorized=True)
        v0 = vf._numeric_version
        vf.cholesky_inplace(None)
        v1 = vf._numeric_version
        self.assertGreater(v1, v0)
        vf2 = vf.copy()
        self.assertEqual(vf2._numeric_version, v1)
        vf2.cholesky_inplace(None)
        self.assertEqual(vf._numeric_version, v1)
        self.assertGreater(vf2._numeric_version, v1)

        mem = {}
        # 非有限值 NaN/Inf 不得污染记忆，且返回安全有限默认缩放 1.0
        val_nan = apply_falsifiable_scale_memory(
            mem, ("under_u", 1), float("nan"), 10, update_scale_memory=True
        )
        self.assertTrue(math.isfinite(val_nan))
        self.assertEqual(mem, {})
        val_ok = apply_falsifiable_scale_memory(
            mem, ("under_u", 1), 2.5, 10, update_scale_memory=True, min_store_gate=1.0
        )
        self.assertAlmostEqual(val_ok, 2.5)
        self.assertIn(("under_u", 1), mem)

    def test_04_meas_type_heat2_codes_and_prefilter_kelvin_ambiguity(self):
        """验证 HeatSource2/HeatLoad2 编码注册及双温标歧义区不误杀健康供水表。"""
        from model.meas_type import (
            DEVICE_TYPE_CODES,
            DEVICE_TYPE_HeatLoad2,
            DEVICE_TYPE_HeatNode,
            DEVICE_TYPE_HeatSource2,
            MEAS_TYPE_T_RETURN,
            MEAS_TYPE_T_SUPPLY,
        )
        from secore.meas_prefilter import apply_fluid_cross_measurement_prefilter

        self.assertEqual(DEVICE_TYPE_CODES["HeatSource2"], DEVICE_TYPE_HeatSource2)
        self.assertEqual(DEVICE_TYPE_CODES["HeatLoad2"], DEVICE_TYPE_HeatLoad2)

        # 单节点双温标歧义场景：供水 90℃ (健康) vs 回水 360 K (坏表)，无全网其他温度锚点
        vals = np.array([90.0, 360.0], dtype=np.float64)
        mt_code = np.array([MEAS_TYPE_T_SUPPLY, MEAS_TYPE_T_RETURN], dtype=np.int16)
        dt_code = np.array([DEVICE_TYPE_HeatNode, DEVICE_TYPE_HeatNode], dtype=np.int16)
        device_pos = np.array([0, 0], dtype=np.int32)
        keep = np.array([True, True], dtype=bool)
        reasons = np.full(2, "", dtype=object)
        params = SimpleNamespace(enable_cross_measurement_prefilter=True, prefilter_heat_ts_tr_margin=5.0)

        removed = apply_fluid_cross_measurement_prefilter(
            vals=vals,
            mt_code=mt_code,
            dt_code=dt_code,
            device_pos=device_pos,
            keep=keep,
            reasons=reasons,
            params=params,
        )
        # 在无全网锚点的双温标歧义区不得误杀健康 90℃ 供水表
        self.assertTrue(bool(keep[0]), "双温标歧义区不得误杀 90℃ 健康供水表")
        self.assertEqual(removed, 0)

    def test_05_fluid_lf_empty_network_no_crash(self):
        """验证全死岛/空流体热力网络调用 FluidPowerFlowCalc 不崩溃。"""
        from algorithm_parameters import PowerFlowParameters
        from lfcore.fluid_lf import FluidPowerFlowCalc
        from model.fluid_model import FluidNetwork

        net = FluidNetwork(prefix="Heat", potential_power=1, thermal=True)
        calc = FluidPowerFlowCalc(
            net,
            parameters=PowerFlowParameters(tol=1e-6, max_iter=30, min_voltage=1e-4, divergence_threshold=1e6),
        )
        # 模拟全死岛/空热网进入 _prepare_empty_thermal_block 与 run() 短路，不应缺派生属性或崩溃
        calc.prepared = True
        calc.n_nodes = 0
        calc._prepare_empty_thermal_block({})
        self.assertEqual(calc.network.source_flow_min.size, 0)
        self.assertEqual(calc.network.exchanger_i.size, 0)
        self.assertEqual(calc.supply_temperature.size, 0)
        rc = calc.run()
        self.assertEqual(rc, 0)
        self.assertTrue(calc.converged)

    def test_06_ac_lf_acac_ph_none_control_solves(self):
        """验证 ACPowerFlowCalc 完整支持 ACACConverter(PH, NONE) 跨岛构网控制并精确收敛。"""
        from algorithm_parameters import PowerFlowParameters
        from lfcore.ac_lf import ACPowerFlowCalc
        from model.ac_array_model import build_ac_ppc_from_network
        from model.ac_model import (
            ACACConverter,
            ACBranch,
            ACGenerator,
            ACLoad,
            ACNode,
            ACPowerNetwork,
        )

        net = ACPowerNetwork()
        net.p_base = 100.0
        net.p_base_kW = 100000.0
        net.u_scale = 1.0
        net.p_scale = 1.0
        net.i_scale = 1.0
        # 岛 1（有源）: bus1(SLACK) - bus2
        n1 = ACNode(1, 110.0, voltage=1.02, angle=0.0, run_stat=1); n1.name = "n1"
        n2 = ACNode(2, 110.0, voltage=1.0, angle=0.0, run_stat=1); n2.name = "n2"
        # 岛 2（无本地发电机，由 ACAC j=PH 构网供电）: bus3 - bus4(负荷)
        n3 = ACNode(3, 110.0, voltage=1.0, angle=0.1, run_stat=1); n3.name = "n3"
        n4 = ACNode(4, 110.0, voltage=1.0, angle=0.0, run_stat=1); n4.name = "n4"
        net.nodes = [n1, n2, n3, n4]
        b1 = ACBranch(1, 1, 2, 0.01, 0.04, 0.0, 1); b1.name = "b1"
        b2 = ACBranch(2, 3, 4, 0.01, 0.04, 0.0, 1); b2.name = "b2"
        net.branches = [b1, b2]
        g1 = ACGenerator(1, 1, "SLACK", 0.0, 0.0, 1.02, 1.0, 1); g1.name = "g1"
        net.generators = [g1]
        l1 = ACLoad(1, 4, 0.30, 1.0, 0.0, 0.0, 0.10, 1.0, 0.0, 0.0, 1); l1.name = "l1"
        net.loads = [l1]
        # i=NONE(接岛1 n2), j=PH(构网岛2 n3, 锁定 V=1.05, angle=0.1 rad)
        c1 = ACACConverter(1, 2, 3, 0.01, 0.01, "NONE", "PH", 0.0, 0.0, 0.0, 1.0, 1.05, 1)
        c1.name = "acac_ph"
        net.acac_converters = [c1]
        net.topo()
        self.assertTrue(all(nd.is_alive for nd in net.nodes))

        ppc = build_ac_ppc_from_network(net)
        calc = ACPowerFlowCalc(
            ppc,
            parameters=PowerFlowParameters(tol=1e-8, max_iter=50, min_voltage=1e-4, divergence_threshold=1e6),
            keep_node_objects=False,
            verbose=False,
        )
        calc.prepare()
        rc = calc.run(result_mode="array")
        self.assertEqual(rc, 0)
        bus = calc.result["bus"]
        # n3 对应索引 2：电压锁定 1.05，相角锁定初始参考 0.1 rad
        self.assertAlmostEqual(float(bus[2, 2]), 1.05, places=6)
        self.assertAlmostEqual(float(bus[2, 3]), 0.1, places=6)

    def test_07_topology_converter_dead_island_fixed_point_rejection(self):
        """验证无源死岛间挂接 DCDC(V) / ACAC(PH) / DCAC(V/PH) 经不动点过滤全部判定为死岛。"""
        from model.ac_array_model import build_ac_ppc_from_network
        from model.ac_model import ACACConverter, ACBranch, ACLoad, ACNode, ACPowerNetwork
        from model.dc_array_model import build_dc_ppc_from_network
        from model.dc_model import DCBranch, DCDCConverter, DCLoad, DCNode, DCPowerNetwork
        from model.hybrid_array_model import DCAC_AC_CONTROL_CODE, DCAC_COLS, DCAC_DC_CONTROL_CODE
        from model.hybrid_model import DCACConverter, HybridPowerNetwork
        from model.ppc_topology import ensure_ac_ppc_topology, ensure_dc_ppc_topology, ensure_hybrid_ppc_topology

        # 1) 纯 DC 双死岛 + DCDC(NONE, V) -> 全死
        dc_net = DCPowerNetwork()
        dc_net.p_base = 100.0; dc_net.p_base_kW = 100000.0; dc_net.u_scale = 1.0; dc_net.p_scale = 1.0; dc_net.i_scale = 1.0
        dc_net.nodes = [DCNode(1, 10.0, 1.0, 1), DCNode(2, 10.0, 1.0, 1)]
        dc_net.loads = [DCLoad(1, 2, 0.2, 1.0, 0.0, 0.0, 1)]
        dc_net.dcdc_converters = [DCDCConverter(1, 1, 2, 0.01, 0.01, "NONE", "V", 0.0, 1.0, 0.0, 1)]
        dc_net.topo()
        self.assertFalse(any(nd.is_alive for nd in dc_net.nodes), "纯无源双直流死岛经 DCDC(V) 互联不应复活")
        dc_ppc = build_dc_ppc_from_network(dc_net)
        ensure_dc_ppc_topology(dc_ppc)
        self.assertFalse(bool(np.any(dc_ppc["_topology_arrays"].node_alive_mask)))

        # 2) 纯 AC 双死岛 + ACAC(NONE, PH) -> 全死
        ac_net = ACPowerNetwork()
        ac_net.p_base = 100.0; ac_net.p_base_kW = 100000.0; ac_net.u_scale = 1.0; ac_net.p_scale = 1.0; ac_net.i_scale = 1.0
        ac_net.nodes = [ACNode(1, 110.0, 1.0, 0.0, 1), ACNode(2, 110.0, 1.0, 0.0, 1)]
        ac_net.loads = [ACLoad(1, 2, 0.2, 1.0, 0.0, 0.0, 0.1, 1.0, 0.0, 0.0, 1)]
        ac_net.acac_converters = [ACACConverter(1, 1, 2, 0.01, 0.01, "NONE", "PH", 0.0, 0.0, 0.0, 1.0, 1.0, 1)]
        ac_net.topo()
        self.assertFalse(any(nd.is_alive for nd in ac_net.nodes), "纯无源双交流死岛经 ACAC(PH) 互联不应复活")
        ac_ppc = build_ac_ppc_from_network(ac_net)
        ensure_ac_ppc_topology(ac_ppc)
        self.assertFalse(bool(np.any(ac_ppc["_topology_arrays"].node_alive_mask)))

        # 3) 交直流双死岛互锁 DCAC(ac=PH) + DCAC(dc=V) -> 最小不动点全死
        ac_sub = ACPowerNetwork()
        ac_sub.p_base = 100.0; ac_sub.p_base_kW = 100000.0; ac_sub.u_scale = 1.0; ac_sub.p_scale = 1.0; ac_sub.i_scale = 1.0
        ac_sub.nodes = [ACNode(1, 110.0, 1.0, 0.0, 1), ACNode(2, 110.0, 1.0, 0.0, 1)]
        ac_sub.branches = [ACBranch(1, 1, 2, 0.01, 0.03, 0.0, 1)]
        ac_sub.loads = [ACLoad(1, 2, 0.2, 1.0, 0.0, 0.0, 0.1, 1.0, 0.0, 0.0, 1)]
        dc_sub = DCPowerNetwork()
        dc_sub.p_base = 100.0; dc_sub.p_base_kW = 100000.0; dc_sub.u_scale = 1.0; dc_sub.p_scale = 1.0; dc_sub.i_scale = 1.0
        dc_sub.nodes = [DCNode(10, 10.0, 1.0, 1), DCNode(11, 10.0, 1.0, 1)]
        dc_sub.branches = [DCBranch(1, 10, 11, 0.02, 1)]
        dc_sub.loads = [DCLoad(1, 11, 0.1, 1.0, 0.0, 0.0, 1)]
        c_dc_v = DCACConverter(1, 1, 10, 0.01, 0.01, "PQ", "V", 0.0, 0.0, 1.0, 1.0, 1)
        c_ac_ph = DCACConverter(2, 2, 11, 0.01, 0.01, "PH", "NONE", 0.0, 0.0, 1.0, 1.0, 1)
        hnet = HybridPowerNetwork(ac=ac_sub, dc=dc_sub, dcac_converters=[c_dc_v, c_ac_ph], acac_converters=[])
        hnet.topo()
        self.assertFalse(any(nd.is_alive for nd in hnet.ac.nodes))
        self.assertFalse(any(nd.is_alive for nd in hnet.dc.nodes))

        dcac_arr = np.zeros((2, len(DCAC_COLS)), dtype=np.float64)
        dcac_arr[0, DCAC_COLS["idx"]] = 1
        dcac_arr[0, DCAC_COLS["ac_node"]] = 1
        dcac_arr[0, DCAC_COLS["dc_node"]] = 10
        dcac_arr[0, DCAC_COLS["ac_control_type"]] = DCAC_AC_CONTROL_CODE["PQ"]
        dcac_arr[0, DCAC_COLS["dc_control_type"]] = DCAC_DC_CONTROL_CODE["V"]
        dcac_arr[0, DCAC_COLS["v_dc_set"]] = 1.0
        dcac_arr[0, DCAC_COLS["run_stat"]] = 1
        dcac_arr[1, DCAC_COLS["idx"]] = 2
        dcac_arr[1, DCAC_COLS["ac_node"]] = 2
        dcac_arr[1, DCAC_COLS["dc_node"]] = 11
        dcac_arr[1, DCAC_COLS["ac_control_type"]] = DCAC_AC_CONTROL_CODE["PH"]
        dcac_arr[1, DCAC_COLS["dc_control_type"]] = DCAC_DC_CONTROL_CODE["NONE"]
        dcac_arr[1, DCAC_COLS["v_ac_set"]] = 1.0
        dcac_arr[1, DCAC_COLS["run_stat"]] = 1
        hppc = {
            "ac": build_ac_ppc_from_network(ac_sub),
            "dc": build_dc_ppc_from_network(dc_sub),
            "dcac": dcac_arr,
        }
        ensure_hybrid_ppc_topology(hppc)
        self.assertFalse(bool(np.any(hppc["ac"]["_topology_arrays"].node_alive_mask)))
        self.assertFalse(bool(np.any(hppc["dc"]["_topology_arrays"].node_alive_mask)))

    def test_08_efile_read_merge_blocks_and_detect_short_mid_row(self):
        """验证同名块合并保留、中间行缺列不静默错位、'--' 占位符不阻断数值列推断。"""
        from efile_read import _read_efile_rows, _try_read_efile_rows_bulk_bytes, efile_factory_from_rows

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "dup_blocks.e"
            p.write_text(
                "<ACNode>\n"
                "@ idx name voltage\n"
                "# 1 b1 --\n"
                "</ACNode>\n"
                "<ACNode>\n"
                "@ idx name voltage\n"
                "# 2 b2 1.05\n"
                "</ACNode>\n",
                encoding="utf-8",
            )
            data = _read_efile_rows(p)
            self.assertEqual(len(data["ACNode"]["rows"]), 2)
            model = efile_factory_from_rows(data)
            self.assertEqual(len(model.ACNode), 2)
            self.assertEqual(model.ACNode[0].voltage, "--")
            self.assertAlmostEqual(model.ACNode[1].voltage, 1.05, places=6)

            # 中间行缺列时 bulk_bytes 必须返回 None 回退逐行解析
            bad_mid = (
                b"<ACNode>\n"
                b"@ idx name v\n"
                b"# 1 a 1.0\n"
                b"# 2 b\n"
                b"# 3 c 1.0\n"
                b"</ACNode>\n"
            )
            self.assertIsNone(_try_read_efile_rows_bulk_bytes(bad_mid))

    def test_09_unit_system_safe_float_and_algorithm_parameters_validation(self):
        """验证 unit_system 安全跳过 '-' 占位符及 algorithm_parameters 参数上下界校验。"""
        from algorithm_parameters import PowerFlowParameters, StateEstimationParameters
        from unit_system import UnitSettings, normalize_model_named_units

        m = SimpleNamespace(
            Model=[SimpleNamespace(p_base=100.0, u_unit="kV", p_unit="MW", i_unit="kA")],
            ACNode=[SimpleNamespace(idx=1, vbase=110.0, voltage=110.0, angle=0.0)],
            ACTransformer=[SimpleNamespace(idx=1, i_node=1, j_node=1, b="-")],
            DCNode=[SimpleNamespace(idx=1, vbase="-", voltage=10.0)],
        )
        normalize_model_named_units(m)
        self.assertEqual(m.ACTransformer[0].bt, 0.0)

        with self.assertRaises(ValueError):
            PowerFlowParameters(tol=0.0, max_iter=50, min_voltage=1e-6, divergence_threshold=1e6)
        with self.assertRaises(ValueError):
            PowerFlowParameters(tol=float("nan"), max_iter=50, min_voltage=1e-6, divergence_threshold=1e6)
        with self.assertRaises(ValueError):
            PowerFlowParameters(tol=1e-6, max_iter=0, min_voltage=1e-6, divergence_threshold=1e6)
        with self.assertRaises(ValueError):
            StateEstimationParameters(
                tol=1e-6, max_iter=50, diff_step=1e-6, flat_start=True, bad_threshold=3.0,
                max_remove=0, targeted_pseudo_measurement_max=0,
                targeted_pseudo_measurement_redundancy_ratio=0.0,
                targeted_pseudo_measurement_step=1, voltage_floor=0.05,
                min_current_voltage=0.1, power_flow_tol=1e-6,
                power_flow_max_iter=50, power_flow_min_voltage=1e-6,
                voltage_min=1.5, voltage_max=1.0,
            )
        ok_se = StateEstimationParameters(
            tol=1e-6, max_iter=50, diff_step=1e-6, flat_start=True, bad_threshold=3.0,
            max_remove=0, targeted_pseudo_measurement_max=0,
            targeted_pseudo_measurement_redundancy_ratio=0.0,
            targeted_pseudo_measurement_step=1, voltage_floor=0.05,
            min_current_voltage=0.1, power_flow_tol=1e-6,
            power_flow_max_iter=50, power_flow_min_voltage=1e-6,
            zero_impedance_threshold=0.0,
        )
        self.assertEqual(ok_se.zero_impedance_threshold, 0.0)

    def test_10_mcp_write_whitelist_blocks_source_overwrite(self):
        """验证 MCP 写路径白名单拒绝覆写源码目录与非法后缀，放行临时目录合法输出。"""
        from mcpcore import service
        from paths import PROJECT_ROOT

        with tempfile.TemporaryDirectory() as td:
            ok_e = Path(td) / "out.e"
            resolved = service._validate_mcp_path(
                ok_e, label="输出", resolve_project=False, for_write=True, allowed_suffixes=(".e",)
            )
            self.assertEqual(resolved, ok_e.resolve())

            with self.assertRaises(PermissionError):
                service._validate_mcp_path(
                    Path(td) / "bad.py", label="输出", resolve_project=False, for_write=True, allowed_suffixes=(".e",)
                )
        with self.assertRaises(PermissionError):
            service._validate_mcp_path(
                PROJECT_ROOT / "secore" / "injected.e", label="输出", resolve_project=False, for_write=True
            )
        with self.assertRaises(PermissionError):
            service._validate_mcp_path(
                PROJECT_ROOT / "root_leak.e", label="输出", resolve_project=False, for_write=True
            )

    def test_11_ca_nan_range_check_and_station_svg_layout_bounds(self):
        """验证 CA _check_range 拦截 NaN/Inf 及 station_svg 布局无负纵坐标且设备端点不折返。"""
        from cacore.hybrid_ca import _check_range
        from drawcore.station_svg import StationEdge, StationGraph, StationNode, _device_placement, layout_station_graph

        constraints = {"ACNode": {1: {"v_min": 0.9, "v_max": 1.1}}}
        risks_nan = []
        _check_range(risks_nan, constraints, "ACNode", 1, "bus1", "v", float("nan"), "N-0")
        self.assertEqual(len(risks_nan), 1)
        risks_inf = []
        _check_range(risks_inf, constraints, "ACNode", 1, "bus1", "v", float("inf"), "N-0")
        self.assertEqual(len(risks_inf), 1)
        risks_ok = []
        _check_range(risks_ok, constraints, "ACNode", 1, "bus1", "v", 1.0, "N-0")
        self.assertEqual(len(risks_ok), 0)

        # 短线段设备放置 half_gap 不得超过 0.4 * best_length（杜绝反向折返）
        short_edge = StationEdge(
            name="conv1", table="DCACConverter", source="AC:1", target="DC:2", run_stat=1, status=1,
        )
        placement = _device_placement(short_edge, [(0.0, 0.0), (10.0, 0.0)])
        self.assertIsNotNone(placement)
        _, _, (ax, _), (bx, _), _ = placement
        self.assertGreaterEqual(ax, 0.0)
        self.assertLessEqual(bx, 10.0)
        self.assertLess(ax, bx)

        # 多通道路由向上延伸触发负 y 时统一平移，确保全图 y >= 48.0
        nodes = {
            f"AC:{i}": StationNode(key=f"AC:{i}", idx=i, name=f"n{i}", side="AC", table="ACNode", vbase="110.0", is_bus=(i == 1))
            for i in range(1, 14)
        }
        edges = [
            StationEdge(name=f"e{i}", table="ACBranch", source=f"AC:{i}", target=f"AC:{i+1}", run_stat=1, status=1)
            for i in range(2, 13)
        ] + [
            StationEdge(name=f"c{i}", table="ACBranch", source=f"AC:{2 + (i % 5)}", target=f"AC:{8 + (i % 5)}", run_stat=1, status=1)
            for i in range(12)
        ]
        graph = StationGraph(nodes=nodes, edges=edges, injections=[])
        layout = layout_station_graph(graph)
        for px, py in layout.positions.values():
            self.assertGreaterEqual(py, 48.0 - 1e-6)
        for pts in layout.routes.values():
            for px, py in pts:
                self.assertGreaterEqual(py, 48.0 - 1e-6)


if __name__ == "__main__":
    unittest.main()
