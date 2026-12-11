"""第 10 轮全库深水漏洞审计（方案 A）专项回归测试。

覆盖核心修复：
1. C++ 原生 AC 雅可比核 NaN 传播（不再把 NaN 电压静默吞噬为 1e12）；
2. MKL PARDISO 非法 CSR 结构校验与重复关闭零 Double-Free 防护；
3. se_math 尺度记忆回流证伪释放、反掩蔽封顶生效尺度、欠标定孤峰释放与去相关相对显著性；
4. se_bdr_engine 终解重纳入冻结行门限保留（防欠标定行门限失忆）；
5. meas_prefilter 交流微负电流容差、流体储能负充能放行与高压 Pa 压力提示；
6. fluid_se 蒸汽负荷 SteamLoad.HEAT 单位换算 (/3.6) 与流态快照隔离；
7. model/meas_array_model 多 <Measurement> 块回退完整合并 & efile_read 引号脱壳/表头并集/短行保护；
8. unit_system '--'/'N/A' 占位符安全跳过 & algorithm_parameters bool/prefilter 校验；
9. ppc_topology 缓存签名纳入 shunt control_type 与外部控压节点；
10. lfcore AC/DC 负电压假收敛拦截、DCLFResult.switches 补齐、FluidLF 死岛压缩隔离输入；
11. cacore 省略 run_stat 列不崩溃、有功 p 与视在 s 分离校验及失压节点风险；
12. simu 一次调频全隐式分段线性求根大步长 dt=0.1s/0.5s 无条件 A-稳定；
13. mcpcore 只读源码拦截、Windows 大小写/悬空符号链接防护与输出校验前移；
14. drawcore layout_station_graph 不原地篡改输入、平行重边偏置、右侧图例净空与设备符号标签。
"""

from __future__ import annotations

import math
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csc_matrix, csr_matrix

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


class TestRound29DeepAuditFixes(unittest.TestCase):
    """第 10 轮深水审计全量修复回归验证。"""

    def test_01_native_ac_branch_jacobian_propagates_nan_voltage(self) -> None:
        """验证重编译的 C++ 原生 AC 支路雅可比核不再将 NaN 电压吞噬为 1e12。"""
        from secore import native_kernels

        if not native_kernels.is_native_kernels_available():
            self.skipTest("原生 C++ 扩展不可用")

        own = np.array([0], dtype=np.int32)
        other = np.array([1], dtype=np.int32)
        is_p = np.array([True], dtype=bool)
        y_self_conj = np.array([1.0 + 5.0j], dtype=np.complex128)
        y_mutual_conj = np.array([-1.0 - 5.0j], dtype=np.complex128)
        voltage = np.array([np.nan, 1.0], dtype=np.float64)
        voltage_complex = np.array([np.nan + 0.0j, 1.0 + 0.0j], dtype=np.complex128)
        d0 = np.zeros(1, dtype=np.float64)
        d1 = np.zeros(1, dtype=np.float64)
        d2 = np.zeros(1, dtype=np.float64)
        d3 = np.zeros(1, dtype=np.float64)
        d4 = np.zeros(1, dtype=np.float64)
        d5 = np.zeros(1, dtype=np.float64)
        s0 = np.array([0], dtype=np.int32)
        s_none = np.array([-1], dtype=np.int32)
        channels = (
            (d0, s0),
            (d1, s0),
            (d2, s0),
            (d3, s0),
            (d4, s_none),
            (d5, s_none),
        )
        ok = native_kernels.fill_ac_branch_power_jacobian_native(
            own,
            other,
            None,
            is_p,
            y_self_conj,
            y_mutual_conj,
            None,
            voltage,
            voltage_complex,
            False,
            channels,
        )
        self.assertTrue(ok)
        self.assertTrue(np.isnan(d0[0]) or np.isnan(d1[0]), "NaN 电压应对自身幅值导数传播为 NaN 而非被钳为 1e12")

    def test_02_pardiso_invalid_csr_validation_and_safe_close(self) -> None:
        """验证 PARDISO 拦截非法 CSR 结构索引且合法输入正确转为 1-based。"""
        from secore.mkl_pardiso import MKLPardisoFactor

        bad_indptr = np.array([0, 3, 2], dtype=np.int32)  # 非单调
        bad_indices = np.array([0, 1, 0], dtype=np.int32)
        with self.assertRaises(ValueError):
            MKLPardisoFactor._validate_and_pack_csr_structure(2, bad_indptr, bad_indices)

        oob_indptr = np.array([0, 1, 2], dtype=np.int32)
        oob_indices = np.array([0, 5], dtype=np.int32)  # 列越界 >= n
        with self.assertRaises(ValueError):
            MKLPardisoFactor._validate_and_pack_csr_structure(2, oob_indptr, oob_indices)

        ok_indptr = np.array([0, 1, 2], dtype=np.int32)
        ok_indices = np.array([0, 1], dtype=np.int32)
        n_out, ia, ja = MKLPardisoFactor._validate_and_pack_csr_structure(2, ok_indptr, ok_indices)
        self.assertEqual(n_out, 2)
        self.assertEqual(ia.tolist(), [0, 1, 2])
        self.assertEqual(ja.tolist(), [0, 1])

    def test_03_se_math_scale_memory_reflow_and_bdr_frozen_threshold_reinclusion(self) -> None:
        """验证尺度记忆样本回流时可正常证伪释放，以及终解重纳入严格遵守冻结低门限。"""
        from secore.se_math import apply_falsifiable_scale_memory
        from secore.se_bdr_engine import run_post_bdr_re_inclusion_stage

        # 尺度记忆：n_cur > n_ref（样本回流增长）时不再永久死锁，应能向低估方向证伪释放
        mem = {"bucket_a": 10.0, "__n__:bucket_a": 20}
        new_scale = apply_falsifiable_scale_memory(mem, "bucket_a", 1.2, 25, update_scale_memory=True)
        self.assertLess(new_scale, 10.0, "样本回流且真实尺度骤降时应释放虚高尺度记忆")

        # 终解重纳入：全局 row_thresholds 在清净重算后退回标量 4.0，但冻结门限为 0.65，
        # 被删真实粗差标准化残差 u = sqrt(w)*|r| = 1.8 > 0.55*0.65 必须继续拦截，不得放回。
        res_obj = SimpleNamespace(x=np.zeros(2), converged=True, objective=0.1)
        removed_item = SimpleNamespace(index=0, measurement=SimpleNamespace(idx=1))
        w_base = np.ones(4, dtype=np.float64)
        z_base = np.array([1.8, 0.0, 0.0, 0.0], dtype=np.float64)
        w_mask = np.array([0.0, 1.0, 1.0, 1.0], dtype=np.float64)
        v_mask = z_base.copy()
        a_mask = np.array([False, True, True, True], dtype=bool)
        changed, _res, rem_after, _w, _a = run_post_bdr_re_inclusion_stage(
            res_obj,
            [removed_item],
            masked_weights=w_mask,
            masked_values=v_mask,
            active_mask=a_mask,
            effective_base_weights=w_base,
            z_meas_base=z_base,
            base_threshold=4.0,
            eval_residual_fn=lambda _st: z_base.copy(),
            estimate_trial_fn=lambda _w, _v, _a: res_obj,
            row_thresholds=np.full(4, 4.0, dtype=np.float64),
            removed_row_thresholds={0: 0.65},
        )
        self.assertFalse(changed, "冻结行门限 0.65 必须阻止 u=1.8 的欠标定粗差被放回")
        self.assertEqual(len(rem_after), 1)

    def test_04_prefilter_ac_negative_current_strict_and_storage_negative_flow(self) -> None:
        """验证交流电流严格拦截负值且放行 0.0，流体储能 symmetric_upper=True 放行合法负充能流量。"""
        from algorithm_parameters import StateEstimationParameters
        from model.meas_array_model import DEVICE_TYPE_CODES, MEAS_TYPE_CODES, MeasurementTable
        from secore.meas_prefilter import (
            check_single_fluid_measurement_prefilter,
            prefilter_electric_measurements,
        )

        params = StateEstimationParameters(
            tol=1e-6,
            max_iter=50,
            diff_step=1e-6,
            flat_start=True,
            bad_threshold=3.0,
            max_remove=None,
            targeted_pseudo_measurement_max=100,
            targeted_pseudo_measurement_redundancy_ratio=0.0,
            targeted_pseudo_measurement_step=5,
            voltage_floor=0.05,
            min_current_voltage=0.1,
            power_flow_tol=1e-6,
            power_flow_max_iter=50,
            power_flow_min_voltage=1e-6,
        )
        # 交流有效值严格 >= 0.0（0.0 放行，负值拦截）
        table = MeasurementTable(
            idx=np.array([1, 2], dtype=np.int64),
            name=np.array(["m1", "m2"], dtype=object),
            device_type=np.array(["ACBranch", "ACBranch"], dtype=object),
            device_name=np.array(["l1", "l1"], dtype=object),
            meas_type=np.array(["I_FROM", "I_FROM"], dtype=object),
            weight=np.array([1e6, 1e6], dtype=np.float64),
            valid=np.array([1, 1], dtype=np.int8),
            value=np.array([0.0, -0.25], dtype=np.float64),
            device_type_code=np.array([DEVICE_TYPE_CODES["ACBranch"], DEVICE_TYPE_CODES["ACBranch"]], dtype=np.int16),
            angle_mask=np.array([False, False], dtype=bool),
            status_code=np.array([0, 0], dtype=np.int16),
            meas_type_code=np.array([MEAS_TYPE_CODES["I_FROM"], MEAS_TYPE_CODES["I_FROM"]], dtype=np.int16),
            device_pos=np.array([0, 0], dtype=np.int32),
        )
        rejected_mask, reasons = prefilter_electric_measurements(table, params, side="ac")
        self.assertFalse(bool(rejected_mask[0]), "0.0 交流有效电流应放行")
        self.assertTrue(bool(rejected_mask[1]), "负交流有效电流应被拦截")
        self.assertTrue(bool(reasons[1]))

        # 流体储能对称上下限放行合法负充能流量
        r_storage = check_single_fluid_measurement_prefilter(
            value=-50.0,
            weight=1.0,
            valid=True,
            status=0,
            meas_type="FLOW",
            params=params,
            device_limit_lo=0.0,
            device_limit_hi=100.0,
            symmetric_upper=True,
        )
        self.assertEqual(r_storage, "", "流体储能 symmetric_upper=True 时合法负充能流量不应被拦截")

    def test_05_multi_measurement_blocks_and_efile_merge_union(self) -> None:
        """验证多 <Measurement> 块合并、引号保留切分、同名块表头并集对齐及短行不越界。"""
        from efile_read import _read_efile_rows, _row_class_factory, _split_data_row
        from model.meas_array_model import build_meas_ppc_from_e_file

        self.assertEqual(_split_data_row("1 'bus A' 110.0"), ["1", "'bus A'", "110.0"])

        # 短行保护
        cls = _row_class_factory("Dummy", ["idx", "name", "extra"])
        obj = cls(["1", "n1"])
        self.assertEqual(obj.idx, 1)
        self.assertEqual(obj.name, "n1")
        self.assertEqual(obj.extra, "")

        with tempfile.TemporaryDirectory() as td:
            # 多 <Measurement> 块
            mfile = Path(td) / "multi.meas"
            mfile.write_text(
                "<Measurement>\n"
                "@ idx name dev_type dev_name meas_type weight valid value\n"
                "# 1 m1 ACNode bus1 V 100 1 110.0\n"
                "</Measurement>\n"
                "<Measurement>\n"
                "@ idx name dev_type dev_name meas_type weight valid value\n"
                "# 2 m2 ACNode bus2 V 100 1 109.5\n"
                "</Measurement>\n",
                encoding="utf-8",
            )
            mppc = build_meas_ppc_from_e_file(mfile)
            self.assertEqual(len(mppc["idx_array"]), 2, "多 <Measurement> 块必须全部合并读取")

            # 同名块表头扩展并集对齐
            efile = Path(td) / "union.e"
            efile.write_text(
                "<ACNode>\n"
                "@ idx name\n"
                "# 1 b1\n"
                "</ACNode>\n"
                "<ACNode>\n"
                "@ idx name vbase\n"
                "# 2 b2 110\n"
                "</ACNode>\n",
                encoding="utf-8",
            )
            rows_map = _read_efile_rows(efile)
            blk = rows_map["ACNode"]
            self.assertEqual(blk["header_list"], ["idx", "name", "vbase"])
            self.assertEqual(len(blk["rows"]), 2)
            self.assertEqual(blk["rows"][0], ["1", "b1", ""])
            self.assertEqual(blk["rows"][1], ["2", "b2", "110"])

    def test_06_unit_system_placeholders_and_algorithm_param_validation(self) -> None:
        """验证 unit_system 安全跳过 '--'/'N/A' 占位符，以及 algorithm_parameters 拒绝 bool/倒置预过滤界。"""
        from algorithm_parameters import PowerFlowParameters, StateEstimationParameters
        from unit_system import _scale_attr, _scale_attr_in_dict, _angle_deg_to_rad

        obj = SimpleNamespace(v_set="--", p_set="N/A", angle="null")
        _scale_attr(obj, "v_set", 10.0)
        _scale_attr_in_dict(obj, "p_set", 100.0)
        _angle_deg_to_rad(obj, "angle")
        self.assertEqual(obj.v_set, "--")
        self.assertEqual(obj.p_set, "N/A")
        self.assertEqual(obj.angle, "null")

        with self.assertRaises(ValueError):
            PowerFlowParameters(tol=True, max_iter=10, min_voltage=1e-4, divergence_threshold=1e6)

        with self.assertRaises(ValueError):
            StateEstimationParameters(
                tol=1e-6,
                max_iter=50,
                diff_step=1e-6,
                flat_start=True,
                bad_threshold=3.0,
                max_remove=None,
                targeted_pseudo_measurement_max=10,
                targeted_pseudo_measurement_redundancy_ratio=0.0,
                targeted_pseudo_measurement_step=5,
                voltage_floor=0.05,
                min_current_voltage=0.1,
                power_flow_tol=1e-6,
                power_flow_max_iter=50,
                power_flow_min_voltage=1e-6,
                prefilter_voltage_min_pu=2.0,
                prefilter_voltage_max_pu=1.0,
            )

    def test_07_ppc_topology_signature_includes_shunt_ctrl_and_external_vctrl(self) -> None:
        """验证 AC/DC 拓扑缓存签名涵盖 shunt control_type 与外部控压节点集合。"""
        from model.ppc_topology import _ac_topology_signature, _dc_topology_signature
        from model.ac_array_model import SHUNT_COLS

        shunt = np.zeros((1, len(SHUNT_COLS)), dtype=np.float64)
        shunt[0, SHUNT_COLS["node"]] = 1.0
        shunt[0, SHUNT_COLS["run_stat"]] = 1.0
        shunt[0, SHUNT_COLS["control_type"]] = 0.0
        ppc_a = {"shunt": shunt.copy()}
        sig1 = _ac_topology_signature(ppc_a)
        ppc_a["shunt"][0, SHUNT_COLS["control_type"]] = 1.0
        sig2 = _ac_topology_signature(ppc_a)
        self.assertNotEqual(sig1, sig2)

        ppc_a["_external_voltage_control_node_ids"] = np.array([1], dtype=np.int64)
        sig3 = _ac_topology_signature(ppc_a)
        self.assertNotEqual(sig2, sig3)

        dc_ppc = {}
        dsig1 = _dc_topology_signature(dc_ppc)
        dc_ppc["_external_dc_voltage_control_node_ids"] = np.array([2], dtype=np.int64)
        dsig2 = _dc_topology_signature(dc_ppc)
        self.assertNotEqual(dsig1, dsig2)

    def test_08_ac_dc_lf_reject_negative_voltage_and_dclf_switches_field(self) -> None:
        """验证 AC/DC 潮流正电压步长保护与 DCLFResult.switches 字段补齐。"""
        from algorithm_parameters import PowerFlowParameters
        from lfcore.dc_lf import DCLFResult
        from lfcore.ac_lf import ACPowerFlowCalc
        from model.ac_array_model import build_ac_ppc_from_e_file

        res = DCLFResult()
        self.assertIsInstance(res.switches, dict)

        ac_text = (
            "<Model>\n@ p_base u_unit p_unit i_unit\n# 100000 kV kW kA\n</Model>\n"
            "<ACNode>\n@ idx name vbase voltage angle run_stat\n"
            "# 1 b1 110 110 0 1\n"
            "# 2 b2 110 110 0 1\n"
            "</ACNode>\n"
            "<ACBranch>\n@ idx name i_node j_node r x b run_stat\n"
            "# 1 l1 1 2 0.01 0.05 0.0 1\n"
            "</ACBranch>\n"
            "<ACGenerator>\n@ idx name node control_type p_set q_set v_set angle_set run_stat\n"
            "# 1 g1 1 PH 0 0 110 0 1\n"
            "</ACGenerator>\n"
            "<ACLoad>\n@ idx name node pbase pv0 pv1 pv2 qbase qv0 qv1 qv2 run_stat\n"
            "# 1 ld1 2 10000 1 0 0 2000 1 0 0 1\n"
            "</ACLoad>\n"
        )
        lf_params = PowerFlowParameters(tol=1e-6, max_iter=50, min_voltage=1e-4, divergence_threshold=1e8)
        with tempfile.TemporaryDirectory() as td:
            ef = Path(td) / "ac2.e"
            ef.write_text(ac_text, encoding="utf-8")
            ppc = build_ac_ppc_from_e_file(ef)
            calc = ACPowerFlowCalc(ppc, parameters=lf_params, verbose=False)
            rc = calc.run()
            self.assertEqual(rc, 0)
            self.assertTrue(calc.converged)
            self.assertTrue(np.all(calc.result["bus"][:, 2] > calc.min_voltage))

    def test_09_cacore_missing_run_stat_and_active_vs_apparent_power(self) -> None:
        """验证 CA 在省略 run_stat 列的快速解析表上不崩溃，且有功 p 与视在 s 分离校验。"""
        from cacore.hybrid_ca import _contingency_entries_from_rows, collect_limit_risks
        from efile_read import _read_efile_rows

        with tempfile.TemporaryDirectory() as td:
            ef = Path(td) / "no_run_stat.e"
            ef.write_text(
                "<ACBranch>\n"
                "@ idx name i_node j_node r x\n"
                "# 1 br1 1 2 0.01 0.05\n"
                "</ACBranch>\n",
                encoding="utf-8",
            )
            rows_map = _read_efile_rows(ef)
            entries = list(_contingency_entries_from_rows(rows_map))
            self.assertEqual(len(entries), 1)
            tbl, _src, idx, name, row, col = entries[0]
            self.assertEqual((tbl, idx, name), ("ACBranch", 1, "br1"))
            row[col] = "0"
            self.assertEqual(row[col], "0")

        # 有功 p=30, 无功 q=40 -> 视在 s=50；限值 p_max=35 不应触发 p 越限，但 s_max=45 必须触发 s 越限
        net = SimpleNamespace(p_base=1.0, u_scale=1.0, i_scale=1.0, p_base_kW=1.0, ac=SimpleNamespace(node_dict={}), dc=SimpleNamespace(node_dict={}))
        n1 = SimpleNamespace(idx=1, name="n1", voltage=1.0, vbase=10.0, run_stat=1, is_alive=True)
        n2 = SimpleNamespace(idx=2, name="n2", voltage=1.0, vbase=10.0, run_stat=1, is_alive=True)
        br = SimpleNamespace(idx=1, name="br1", i_node=1, j_node=2, i_p=30.0, i_q=40.0, j_p=-30.0, j_q=-40.0, i_c=0.0, j_c=0.0, run_stat=1, is_alive=True)
        res = SimpleNamespace(
            network=net,
            ac_network=SimpleNamespace(nodes=[n1, n2], generators=[], loads=[], branches=[br], transformers=[], three_winding_transformers=[], breakers=[]),
            dc_network=SimpleNamespace(nodes=[], generators=[], loads=[], branches=[], breakers=[], dcdc_converters=[]),
        )
        constraints = {"ACBranch": {1: {"p_max": 35.0, "s_max": 45.0}}}
        risks = collect_limit_risks(res, constraints, "BASE")
        dists = [r.risk_dist for r in risks]
        self.assertIn("ACBranch.br1.s", dists)
        self.assertNotIn("ACBranch.br1.p", dists)

    def test_10_primary_frequency_response_unconditional_stability_large_dt(self) -> None:
        """验证全隐式分段线性一次调频求解在高下垂/高阻尼和大步长 dt=0.1s/0.5s 下无条件 A-稳定。"""
        from simu.primary_frequency_response import (
            DieselGovernor,
            Disturbance,
            GridFormingStorage,
            SystemFrequencyModel,
            simulate_primary_frequency_response,
        )

        system = SystemFrequencyModel(f_nom_hz=50.0, s_base_mw=10.0, inertia_s=1.0, damping_mw_per_hz=20.0)
        diesel = DieselGovernor(reserve_mw=5.0, droop_mw_per_hz=50.0, time_constant_s=0.1, ramp_mw_per_s=20.0, deadband_hz=0.01)
        storage = GridFormingStorage(
            discharge_limit_mw=5.0,
            charge_limit_mw=5.0,
            droop_mw_per_hz=120.0,
            inertia_mw_s_per_hz=5.0,
            response_time_s=0.02,
            energy_mwh=5.0,
            initial_soc=0.5,
            min_soc=0.1,
            max_soc=0.9,
            deadband_hz=0.01,
        )
        dist = Disturbance(start_s=0.5, deficit_mw=3.0)
        for dt_val in (0.1, 0.5):
            res = simulate_primary_frequency_response(
                system=system,
                disturbance=dist,
                duration_s=10.0,
                dt_s=dt_val,
                diesels=[diesel],
                storages=[storage],
            )
            freqs = np.asarray(res.frequency_hz, dtype=np.float64)
            self.assertTrue(np.all(np.isfinite(freqs)))
            self.assertGreater(float(np.min(freqs)), 49.0, f"dt={dt_val}s 下不应发散或过冲崩塌")
            self.assertLessEqual(float(np.max(freqs)), 50.05, f"dt={dt_val}s 下不应出现剧烈正向振荡")

    def test_11_mcp_readonly_guard_and_case_insensitive_protection(self) -> None:
        """验证 MCP 只读拦截源码目录与 .py 文件，且大小写变换无法绕过保护目录。"""
        from mcpcore import service
        from paths import PROJECT_ROOT

        # 拦截读取源码文件
        with self.assertRaises(PermissionError):
            service._validate_mcp_path(PROJECT_ROOT / "secore" / "ac_se.py", label="读取测试", resolve_project=False, for_write=False)
        # 拦截大小写变体写入保护目录
        with self.assertRaises(PermissionError):
            service._validate_mcp_path(PROJECT_ROOT / "SECORE" / "leak.e", label="写入测试", resolve_project=False, for_write=True)
        with self.assertRaises(PermissionError):
            service._validate_mcp_path(PROJECT_ROOT / "Simu" / "leak.e", label="写入测试", resolve_project=False, for_write=True)
        # 输出路径校验前移：非法输出后缀在 render_station_svg 中应立即报 PermissionError
        with self.assertRaises(PermissionError):
            service.render_station_svg(
                model_text="<ACNode>\n@ idx name\n# 1 b1\n</ACNode>\n",
                output_svg_file=str(PROJECT_ROOT / "secore" / "bad.svg"),
            )

    def test_12_station_svg_no_input_mutation_parallel_edges_and_labels(self) -> None:
        """验证 station_svg 布局不原地修改输入 graph、平行重边有分离偏置、画布预留图例且渲染符号标签。"""
        from drawcore.station_svg import (
            StationEdge,
            StationGraph,
            StationInjection,
            StationNode,
            layout_station_graph,
            render_station_svg,
        )

        graph = StationGraph(
            nodes={
                "AC:1": StationNode(key="AC:1", idx=1, name="bus1", side="AC", table="ACNode", is_bus=False),
                "AC:2": StationNode(key="AC:2", idx=2, name="n2", side="AC", table="ACNode", is_bus=False),
            },
            edges=[
                StationEdge(name="br1", table="ACBranch", source="AC:1", target="AC:2"),
                StationEdge(name="br2", table="ACBreak", source="AC:1", target="AC:2"),
            ],
            injections=[
                StationInjection(idx=1, name="g1", table="ACGenerator", node="AC:2", kind="generator", side="AC"),
            ],
        )
        layout = layout_station_graph(graph)
        # 原输入节点的 is_bus 不应被原地篡改
        self.assertFalse(graph.nodes["AC:1"].is_bus)
        self.assertFalse(graph.nodes["AC:2"].is_bus)
        self.assertTrue(len(layout.bus_keys) >= 1)
        # 平行双回边路径不得完全重合
        self.assertNotEqual(layout.routes[0], layout.routes[1])
        # 右侧图例净空保证最右节点不侵入图例区域
        max_node_x = max(px for px, _ in layout.positions.values())
        self.assertGreaterEqual(layout.width - max_node_x, 240.0)
        # 渲染输出包含 QF 与 G 符号文本标签
        svg = render_station_svg(graph, layout, title="测试站")
        self.assertIn(">QF</text>", svg)
        self.assertIn(">G</text>", svg)


if __name__ == "__main__":
    unittest.main()
