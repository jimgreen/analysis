# -*- coding: utf-8 -*-
"""第 32 轮全库穿透式深水审计 37 项修复专项回归单测。"""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace
import unittest
import tempfile

import numpy as np
from scipy.sparse import csc_matrix, csr_matrix

from cacore.hybrid_ca import _cell as ca_format_cell
from efile_read import EBook, efile_factory
from lfcore.hybrid_lf import _PpcConverterList
from mcpcore import service as mcp_service
from model.meas_array_model import (
    attach_device_pos_from_name_arrays,
    build_meas_ppc_from_e_file,
    build_meas_ppc_from_table,
)
from model.meas_model import MeasurementTable, MEAS_STATUS_INVALID, MEAS_STATUS_NORMAL
from secore import _native
from secore.mkl_pardiso import (
    MKLPardisoFactor,
    MKLPardisoFactorizationError,
    build_upper_csr_from_aat,
    is_mkl_pardiso_available,
)
from secore.se_math import (
    AndersonAccelerator,
    CholmodAAtNormalEquationPlan,
    SparseJacobianBuilder,
    _normal_equation_structural_pattern,
    observability_rank_details,
    observability_weak_direction,
)
from secore.se_wls_solver import PreconditionedLBFGS, clamp_favorable_lm_drop
from simu.primary_frequency_response import (
    DieselGovernor,
    Disturbance,
    GridFormingStorage,
    SystemFrequencyModel,
    simulate_primary_frequency_response,
)
from unit_system import normalize_model_named_units


class TestRound32DeepAuditFixes(unittest.TestCase):
    """覆盖第 32 轮 P0/P1/P2 核心修复的精准断言测试。"""

    def test_p0_underdetermined_dense_svd_nullspace_direction(self):
        """P0-1: 欠定系统 (m < n) 稠密 SVD 必须完整提取右零空间而非误取行空间。"""
        H = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        rank, deficiency, _sv, weak_states = observability_rank_details(H, 4)
        self.assertEqual(rank, 2)
        self.assertEqual(deficiency, 2)
        score_by_idx = dict(weak_states)
        self.assertGreater(score_by_idx.get(2, 0.0), 0.5)
        self.assertGreater(score_by_idx.get(3, 0.0), 0.5)
        self.assertLess(score_by_idx.get(0, 1.0), 1e-12)
        self.assertLess(score_by_idx.get(1, 1.0), 1e-12)

        wdir = observability_weak_direction(H, 4)
        self.assertLess(abs(float(wdir[0])), 1e-12)
        self.assertLess(abs(float(wdir[1])), 1e-12)
        self.assertGreater(math.hypot(float(wdir[2]), float(wdir[3])), 0.99)

    def test_p0_pardiso_nonfinite_and_slice_ownership_guards(self):
        """P0-2 & P0-3: PARDISO 拦截 +Inf/NaN 对角元、非有限阻尼，且切片视图不写穿调用方缓冲。"""
        if not is_mkl_pardiso_available():
            self.skipTest("MKL PARDISO 不可用")
        A = csc_matrix(np.array([[2.0, 0.5, 0.0], [0.0, 2.0, 0.5], [0.0, 0.0, 2.0]], dtype=np.float64))
        ia, ja, a_val, _pat = build_upper_csr_from_aat(A, damping=0.0)
        fac = MKLPardisoFactor(3, ia, ja)
        fac.factorize_inplace(a_val, damping=0.0)
        try:
            # 1. 非有限矩阵元素必须抛出分解失败，严禁产出全有限假解
            bad_a = a_val.copy()
            bad_a[0] = float("inf")
            with self.assertRaises(MKLPardisoFactorizationError):
                fac.factorize_inplace(bad_a, damping=0.0)
            self.assertFalse(fac._factorized)

            # 2. 非有限阻尼与负阻尼原位更新必须抛 ValueError
            with self.assertRaises(ValueError):
                fac.factorize_inplace(a_val, damping=float("nan"))
            with self.assertRaises(ValueError):
                fac.update_damping_and_factorize(-1.0)

            # 3. 传入超长外部缓冲区切片时，原位阻尼更新严禁写穿外部数组
            ext_buf = np.concatenate([a_val, np.array([999.0], dtype=np.float64)])
            ext_snap = ext_buf.copy()
            fac.factorize_inplace(ext_buf, damping=0.0)
            self.assertFalse(fac._a_owned)
            fac.update_damping_and_factorize(10.0)
            np.testing.assert_array_equal(ext_buf, ext_snap)
        finally:
            fac.close()

    def test_p0_native_supernodal_inf_diag_and_ia0_guard(self):
        """P0-4 & P2-6: C++ 超节点选元求逆在 w>16 遇 +Inf 主元返回 False，且 cached 核拒绝 ia[0]!=0。"""
        from secore.native_kernels import is_native_kernels_available

        self.assertTrue(is_native_kernels_available())
        w = 20
        indptr = np.zeros(w + 1, dtype=np.int64)
        rows_list = []
        vals_list = []
        for c in range(w):
            col_rows = np.arange(c, w, dtype=np.int32)
            col_vals = np.zeros(w - c, dtype=np.float64)
            col_vals[0] = float("inf") if c == 0 else 2.0
            rows_list.append(col_rows)
            vals_list.append(col_vals)
            indptr[c + 1] = indptr[c] + (w - c)
        indices = np.concatenate(rows_list)
        ldata = np.concatenate(vals_list)
        zdata = np.zeros_like(ldata)
        ok = _native.supernodal_selected_inverse(w, indptr, indices, ldata, zdata)
        self.assertFalse(ok)

        # ia[0] != 0 必须被 C++ 入口拒绝
        with self.assertRaises(ValueError):
            _native.assemble_aat_upper_csr_cached(
                2,
                np.array([0, 1, 2], dtype=np.int64),
                np.array([0, 1], dtype=np.int32),
                np.array([1.0, 1.0], dtype=np.float64),
                np.array([0, 1, 2], dtype=np.int64),
                np.array([0, 1], dtype=np.int32),
                np.array([0, 1], dtype=np.int64),
                np.array([1, 2, 3], dtype=np.int32),
                np.array([0, 0, 1], dtype=np.int32),
                np.zeros(3, dtype=np.float64),
                0.0,
                1,
            )

    def test_p1_sparse_builder_pattern_cache_and_accel_guards(self):
        """P1-3/4/5/7 & P2-1: 校验标量不抹除向量块、可写模式不脏读、clamp_lm 无 1e-12 硬下界、LBFGS/AA 维度切换。"""
        # 1. SparseJacobianBuilder 固定模式同槽标量不抹除向量块
        b = SparseJacobianBuilder((2, 2))
        b._assume_fixed_pattern = True
        b._data_only_refresh_enabled = True
        b.add_many(np.array([0, 1]), np.array([0, 1]), np.array([10.0, 5.0]))
        m1 = b.to_csr()
        self.assertAlmostEqual(float(m1[0, 0]), 10.0)
        b.reset()
        b.add_many(np.array([0, 1]), np.array([0, 1]), np.array([10.0, 5.0]))
        b.add(0, 0, 3.0)
        m2 = b.to_csr()
        self.assertAlmostEqual(float(m2[0, 0]), 13.0)

        # 2. _normal_equation_structural_pattern 可写数组原地变更 indices 不得命中脏缓存
        H = csr_matrix((np.array([1.0, 1.0]), np.array([0, 1]), np.array([0, 1, 2])), shape=(2, 3))
        p1 = _normal_equation_structural_pattern(H)
        H.indices[1] = 2
        p2 = _normal_equation_structural_pattern(H)
        self.assertNotEqual(tuple(p1.indices.tolist()), tuple(p2.indices.tolist()))

        # 3. clamp_favorable_lm_drop 对低 diag_reg 不施加 1e-12 硬下界且免疫 NaN
        rhs = np.array([1.0, 1.0])
        dx = np.array([1.0, 1.0])
        d_low = np.array([1e-14, float("nan")])
        clamped = clamp_favorable_lm_drop(100.0, rhs, dx, d_low, step_scale=1.0, step_damping=1e4, half_obj=False)
        self.assertAlmostEqual(clamped, 2.0 + 1e-10, places=6)

        # 4. PreconditionedLBFGS & AndersonAccelerator 维度切换不抛 ValueError，次正规/NaN 安全隔离
        lb = PreconditionedLBFGS(memory=4)
        lb.observe(np.array([0.0, 0.0]), np.array([1.0, 1.0]))
        lb.observe(np.array([1.0, 0.0]), np.array([2.0, 1.0]))
        lb.observe(np.array([0.0, 0.0, 0.0]), np.array([1.0, 1.0, 1.0]))
        self.assertEqual(lb.pair_count, 0)
        lb.observe(np.array([0.0, 0.0]), np.array([0.0, 0.0]))
        lb.observe(np.array([1e-10, 0.0]), np.array([1e-305, 0.0]))
        self.assertTrue(all(math.isfinite(r) for r in lb._rho))

        aa = AndersonAccelerator(m=3)
        aa.update_and_propose(np.zeros(2), np.ones(2), step_ratio=0.9, damping=0.0)
        aa.update_and_propose(np.ones(2), 2.0 * np.ones(2), step_ratio=0.9, damping=0.0)
        self.assertIsNone(aa.update_and_propose(np.zeros(3), np.ones(3), step_ratio=0.9, damping=float("nan")))
        self.assertIsNone(aa._last_damping)

        # 5. CholmodAAtNormalEquationPlan 负权重 A 与 rhs 一致归零
        H_csr = csr_matrix(np.eye(2, dtype=np.float64))
        plan = CholmodAAtNormalEquationPlan.from_jacobian(H_csr)
        A_neg, rhs_neg = plan.assemble(H_csr, np.array([2.0, 3.0]), np.array([-1.0, -1.0]), weights_are_uniform=True)
        np.testing.assert_allclose(A_neg.toarray(), 0.0)
        np.testing.assert_allclose(rhs_neg, 0.0)

    def test_p0_ppc_converter_list_alive_uses_node_ids_and_alive_mask(self):
        """P0-11: _PpcConverterList 必须读取 GridTopologyArrays.node_ids/node_alive_mask，恢复 DCACConverter.is_alive。"""
        ac_topo = SimpleNamespace(
            node_ids=np.array([101, 102], dtype=np.int64),
            node_alive_mask=np.array([True, False], dtype=bool),
        )
        dc_topo = SimpleNamespace(
            node_ids=np.array([201, 202], dtype=np.int64),
            node_alive_mask=np.array([True, True], dtype=bool),
        )
        cols = {"idx": 0, "ac_node": 1, "dc_node": 2, "run_stat": 3}
        dcac_arr = np.array(
            [
                [1.0, 101.0, 201.0, 1.0],
                [2.0, 102.0, 202.0, 1.0],
            ],
            dtype=np.float64,
        )
        ppc = {
            "dcac": dcac_arr,
            "dcac_name": np.array(["conv_alive", "conv_dead_ac"], dtype=object),
            "ac": {"_topology_arrays": ac_topo},
            "dc": {"_topology_arrays": dc_topo},
        }
        lst = _PpcConverterList(ppc, "dcac", "dcac_name", cols, {}, ())
        self.assertTrue(lst[0].is_alive)
        self.assertFalse(lst[1].is_alive)

    def test_p1_mcp_list_files_blocks_source_and_py(self):
        """P1-15 & R33 P0-12: MCP list_project_data_files 禁止扫描项目顶层源码根，并在数据目录严禁枚举 .py/.env/.key 后缀。"""
        with self.assertRaises(PermissionError):
            mcp_service.list_project_data_files(directory=".", extensions=[".py", ".env", ".key"])
        res = mcp_service.list_project_data_files(extensions=[".py", ".env", ".key"])
        self.assertEqual(res["total_files"], 0)
        self.assertEqual(res["files"], [])

    def test_p1_meas_valid_token_consistency_and_table_to_ppc(self):
        """P0-6 & P1-15 & P2-10: 量测快/慢路径 valid 语义统一、重名 first-wins、MeasurementTable 转 meas_ppc。"""
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "valid_comment.meas"
            p.write_text(
                "// 注释触发慢路径\n"
                "<Measurement>\n"
                "@ idx name dev_type dev_name meas_type weight valid value\n"
                "# 1 m1 ACNode bus_1 V 100.0 1.0 110.0\n"
                "# 2 m2 ACNode bus_2 V 100.0 true 109.5\n"
                "# 3 m3 ACNode bus_3 V 100.0 True 109.0\n"
                "</Measurement>\n",
                encoding="utf-8",
            )
            ppc = build_meas_ppc_from_e_file(p)
            self.assertTrue(bool(np.all(ppc["valid_array"])))

        # attach_device_pos_from_name_arrays 快路径与慢路径重名均 first-wins
        tbl = MeasurementTable(
            idx=np.array([1], dtype=np.int64),
            name=np.array(["m1"], dtype=object),
            device_type=np.array(["ACNode"], dtype=object),
            device_name=np.array(["dup_bus"], dtype=object),
            meas_type=np.array(["V"], dtype=object),
            weight=np.array([100.0], dtype=np.float64),
            valid=np.array([True], dtype=bool),
            value=np.array([1.0], dtype=np.float64),
            device_type_code=np.array([1], dtype=np.int16),
            meas_type_code=np.array([1], dtype=np.int16),
            angle_mask=np.array([False], dtype=bool),
            status_code=np.array([MEAS_STATUS_NORMAL], dtype=np.int16),
        )
        mppc = build_meas_ppc_from_table(tbl, normalized=True)
        dp = attach_device_pos_from_name_arrays(mppc, {1: np.array(["dup_bus", "dup_bus"], dtype=object)})
        self.assertEqual(int(dp[0]), 0)

    def test_p1_efile_multiline_factory_unit_and_freq_guards(self):
        """P1-15 & P2-10: E-file/CA 剥离换行、efile_factory 多行推断、重复 idx 标幺化、一次调频大步长与极小步长。"""
        self.assertNotIn("\n", EBook._format_efile_cell("err\nline2"))
        self.assertNotIn("\n", ca_format_cell("err\r\nline2"))

        obj = efile_factory(
            {
                "Sample": {
                    "header_list": ["idx", "val"],
                    "data": [
                        {"idx": "1", "val": "TBD"},
                        {"idx": "2", "val": "12.5"},
                        {"idx": "3", "val": "15.0"},
                    ],
                }
            }
        )
        self.assertIsInstance(obj.Sample[1].val, float)
        self.assertAlmostEqual(obj.Sample[1].val, 12.5)

        # 重复 idx 节点均应完成标幺化
        n1 = SimpleNamespace(idx=1, vbase=110.0, voltage=110.0, angle=30.0)
        n2 = SimpleNamespace(idx=1, vbase=110.0, voltage=110.0, angle=30.0)
        model = SimpleNamespace(
            Model=[SimpleNamespace(p_base=100.0, u_unit="kV", p_unit="MW", i_unit="kA")],
            ACNode=[n1, n2],
            DCNode=[],
        )
        normalize_model_named_units(model)
        self.assertAlmostEqual(n1.voltage, 1.0, places=6)
        self.assertAlmostEqual(n2.voltage, 1.0, places=6)
        self.assertAlmostEqual(n1.angle, math.radians(30.0), places=6)

        # 一次调频仿真在 dt >= T 下有限且保持向后欧拉惯性平滑（非无惯性纯阶跃）
        sim_res = simulate_primary_frequency_response(
            system=SystemFrequencyModel(s_base_mw=100.0, inertia_s=4.0, damping_mw_per_hz=2.0),
            diesel=DieselGovernor(reserve_mw=10.0, droop_mw_per_hz=20.0, time_constant_s=0.02, ramp_mw_per_s=50.0, deadband_hz=0.05),
            storage=GridFormingStorage(discharge_limit_mw=5.0, charge_limit_mw=5.0, droop_mw_per_hz=10.0, inertia_mw_s_per_hz=1.0, response_time_s=0.02, energy_mwh=5.0),
            disturbance=Disturbance(start_s=0.0, deficit_mw=5.0),
            duration_s=0.5,
            dt_s=0.05,
        )
        self.assertTrue(all(math.isfinite(f) for f in sim_res.frequency_hz))

    def test_p0_dc_and_ac_table_input_normalized_prefilter_and_reprepare(self):
        """P0-6/7/8: DC/AC 传入 MeasurementTable 不清零真实测点、normalized=True 仍拦截 NaN/越界、重复 prepare 不崩溃。"""
        from algorithm_parameters import StateEstimationParameters
        from model.meas_model import TableBackedMeasurementList
        from secore.dc_se import DCStateEstimator
        from secore.ac_se import ACStateEstimator

        se_params = StateEstimationParameters(
            tol=1e-6,
            max_iter=30,
            diff_step=1e-6,
            flat_start=True,
            bad_threshold=3.0,
            max_remove=10,
            pseudo_measurement_weight_v=0.1,
            pseudo_measurement_weight_pq=0.01,
            targeted_pseudo_measurement_max=50,
            targeted_pseudo_measurement_redundancy_ratio=0.0,
            targeted_pseudo_measurement_step=10,
            voltage_floor=0.1,
            min_current_voltage=1e-3,
            power_flow_tol=1e-8,
            power_flow_max_iter=50,
            power_flow_min_voltage=0.1,
        )

        dc_e_text = (
            "<Model>\n@ p_base u_unit p_unit i_unit\n# 100.0 kV MW kA\n</Model>\n"
            "<DCNode>\n@ idx name vbase voltage isl run_stat\n"
            "# 1 dc1 10.0 10.0 1 1\n# 2 dc2 10.0 9.9 1 1\n</DCNode>\n"
            "<DCBranch>\n@ idx name i_node j_node r run_stat\n# 1 dbr1 1 2 0.01 1\n</DCBranch>\n"
            "<DCGenerator>\n@ idx name node control_type p_set v_set i_set run_stat\n"
            "# 1 dgen1 1 V 0.0 10.0 0.0 1\n</DCGenerator>\n"
            "<DCLoad>\n@ idx name node pbase pv0 pv1 pv2 run_stat\n"
            "# 1 dld1 2 5.0 1.0 0.0 0.0 1\n</DCLoad>\n"
        )
        ac_e_text_small = (
            "<Model>\n@ p_base u_unit p_unit i_unit\n# 100.0 kV MW kA\n</Model>\n"
            "<ACNode>\n@ idx name vbase voltage angle isl run_stat\n"
            "# 1 bus1 110.0 110.0 0.0 1 1\n# 2 bus2 110.0 109.0 0.0 1 1\n</ACNode>\n"
            "<ACBranch>\n@ idx name i_node j_node r x b run_stat\n"
            "# 1 br1 1 2 0.01 0.04 0.01 1\n</ACBranch>\n"
            "<ACGenerator>\n@ idx name node control_type p_set q_set v_set alpha run_stat\n"
            "# 1 g1 1 SLACK 0.0 0.0 110.0 1.0 1\n</ACGenerator>\n"
            "<ACLoad>\n@ idx name node pbase pv0 pv1 pv2 qbase qv0 qv1 qv2 run_stat\n"
            "# 1 l1 2 10.0 1.0 0.0 0.0 3.0 1.0 0.0 0.0 1\n</ACLoad>\n"
        )
        with tempfile.TemporaryDirectory() as td:
            dc_e = Path(td) / "dc2.e"
            dc_e.write_text(dc_e_text, encoding="utf-8")
            from model.meas_type import DEVICE_TYPE_CODES, MEAS_TYPE_CODES

            # 1. DC 传入已标幺化 MeasurementTable（含合法点 + NaN + 999 pu 越界）
            tbl_dc = MeasurementTable(
                idx=np.array([1, 2, 3, 4], dtype=np.int64),
                name=np.array(["v1", "v2", "v_nan", "v_oob"], dtype=object),
                device_type=np.array(["DCNode", "DCNode", "DCNode", "DCNode"], dtype=object),
                device_name=np.array(["dc1", "dc2", "dc1", "dc2"], dtype=object),
                meas_type=np.array(["V", "V", "V", "V"], dtype=object),
                weight=np.array([100.0, 100.0, 100.0, 100.0], dtype=np.float64),
                valid=np.array([True, True, True, True], dtype=bool),
                value=np.array([1.0, 0.99, float("nan"), 999.0], dtype=np.float64),
                device_type_code=np.full(4, DEVICE_TYPE_CODES["DCNode"], dtype=np.int16),
                meas_type_code=np.full(4, MEAS_TYPE_CODES["V"], dtype=np.int16),
                angle_mask=np.zeros(4, dtype=bool),
                status_code=np.full(4, MEAS_STATUS_NORMAL, dtype=np.int16),
            )
            orig_valid_snap = tbl_dc.valid.copy()
            meas_list_dc = TableBackedMeasurementList(tbl_dc, normalized=True)
            dc_est = DCStateEstimator(e_file=dc_e, measurements=meas_list_dc, parameters=se_params, flat_start=True)
            # 原外部表不得被原地污染
            np.testing.assert_array_equal(tbl_dc.valid, orig_valid_snap)
            # 合法测点保留 valid=True，NaN 与 999 pu 必须被预过滤置为 valid=False
            mt_dc = dc_est.measurement_table
            self.assertTrue(bool(mt_dc.valid[0]))
            self.assertTrue(bool(mt_dc.valid[1]))
            self.assertFalse(bool(mt_dc.valid[2]))
            self.assertFalse(bool(mt_dc.valid[3]))

            # 2. AC 重复 prepare 切换更小网络不抛 IndexError
            ac_e1 = Path(td) / "ac2.e"
            ac_e1.write_text(ac_e_text_small, encoding="utf-8")
            ac_m1 = Path(td) / "ac2.meas"
            ac_m1.write_text(
                "<Measurement>\n@ idx name dev_type dev_name meas_type weight valid value\n"
                "# 1 m1 ACNode bus1 V 100.0 1 110.0\n"
                "# 2 m2 ACNode bus2 V 100.0 1 109.0\n"
                "# 3 m3 ACBranch br1 P_FROM 25.0 1 10.0\n"
                "# 4 m4 ACBranch br1 Q_FROM 25.0 1 3.0\n"
                "</Measurement>\n",
                encoding="utf-8",
            )
            ac_est = ACStateEstimator(e_file=ac_e1, meas_file=ac_m1, parameters=se_params, flat_start=True)
            ac_est.estimate()
            ac_est.prepare(measurements=build_meas_ppc_from_e_file(ac_m1))
            self.assertIsNone(ac_est.estimate_result)

    def test_sparse_shifted_inverse_iteration_nullspace_and_ruiz_rank(self):
        """稀疏数值缺秩（二分图满匹配但存在线性相关列）必须通过位移反迭代精准锁定零空间列，且 Ruiz 均衡严格保秩。"""
        from scipy.sparse import lil_matrix
        from secore.hybrid_se import HybridStateEstimator
        from secore.se_math import observability_rank_details

        n = 300
        # 1) 构造 300 维稀疏阵：每个状态都有独立对角覆盖，但 260 与 261 两列完全线性相关（模拟并联管段数值零空间）
        H_num = lil_matrix((n + 2, n), dtype=np.float64)
        for i in range(n):
            if i in (260, 261):
                continue
            H_num[i, i] = 1.0
        # 令第 260、261 行在 (260, 261) 两列上构成秩 1 块，且保持二分图满匹配
        H_num[260, 260] = 1.0
        H_num[260, 261] = 1.0
        H_num[261, 260] = 2.0
        H_num[261, 261] = 2.0
        H_csr = H_num.tocsr()
        # Ruiz 均衡后所有列范数均为 1.0，旧 argsort(diag) 会按浮点噪声误报无辜列；位移反迭代必须精准命中 260/261
        obs_res = HybridStateEstimator._local_observability_result(
            H_csr, n, H_csr.shape[0], weights=np.ones(H_csr.shape[0], dtype=np.float64)
        )
        self.assertFalse(obs_res.observable)
        self.assertEqual(obs_res.deficiency, 1)
        top2_cols = {int(item[0]) for item in obs_res.weak_states[:2]}
        self.assertEqual(top2_cols, {260, 261})

        # 2) 大尺差满秩稀疏矩阵（行权/条目跨 1e8 与 1e-4 共 12 个量级）Ruiz 均衡后必须精确判满秩
        H_full = lil_matrix((n, n), dtype=np.float64)
        for i in range(n):
            H_full[i, i] = 1.0e-4 if (i % 2 == 0) else 1.0e4
        obs_full = HybridStateEstimator._local_observability_result(
            H_full.tocsr(), n, n, weights=np.where(np.arange(n) % 2 == 0, 1.0e-4, 1.0e8)
        )
        self.assertTrue(obs_full.observable)
        self.assertEqual(obs_full.deficiency, 0)

        # 3) 存在真实全零列时必须精确判缺秩并命中该列
        H_zero = H_full.copy()
        H_zero[77, 77] = 0.0
        rank_z, def_z, _, weak_z = observability_rank_details(H_zero.tocsr(), n)
        self.assertEqual(def_z, 1)
        self.assertEqual(rank_z, n - 1)
        self.assertEqual(int(weak_z[0][0]), 77)

    def test_no_arbitrary_scale_cutoffs_in_core_logic(self):
        """源码契约：核心正确性路径不得残留人为规模/节点数硬编码截断。"""
        root = Path(__file__).resolve().parent.parent
        se_math_src = (root / "secore" / "se_math.py").read_text(encoding="utf-8")
        me_src = (root / "secore" / "multi_energy_se.py").read_text(encoding="utf-8")
        fl_src = (root / "secore" / "fluid_se.py").read_text(encoding="utf-8")
        ac_src = (root / "secore" / "ac_se.py").read_text(encoding="utf-8")

        self.assertNotIn("state_count <= 25000", se_math_src)
        self.assertNotIn("int(H.shape[1]) <= 50_000", se_math_src)
        self.assertNotIn("_th_vp_cols.size <= 4000", me_src)
        self.assertNotIn("global_obs_ok and state_len >= 5000", me_src)
        self.assertNotIn("_st_len_rk >= 5000", me_src)
        self.assertNotIn("multi_energy_state_count) < 500_000", me_src)
        self.assertNotIn("self.state_count < 500_000", fl_src)
        self.assertNotIn("net.thermal and n_nodes >= 64", fl_src)
        self.assertNotIn("len(net.nodes) >= 64", fl_src)
        self.assertNotIn("self.n_nodes >= 100", ac_src)

    def test_unanchored_potential_loop_island_detection(self):
        """零行和失锚势能闭环（结构满匹配但代数平移零空间）必须被 O(nnz) 精准检出，含绝对压力锚则不误报。"""
        from scipy.sparse import lil_matrix
        from secore.se_math import unanchored_potential_island_state_indices

        # 节点 0,1,2 构成无压测三角形闭环；节点 3 有压测且通过自由桥管(col 3, nnz=1) 连向节点 0
        # 混合布局: 4 个压势列 (0..3), 4 个被动流量列 (4..7)
        H = lil_matrix((8, 8), dtype=np.float64)
        # 3 条三角形内部 PIPE_LAW + 3 条 FLOW_FROM（使 col 4,5,6 的 nnz=2）
        H[0, 0], H[0, 1], H[0, 4] = 10.0, -10.0, -1.0
        H[1, 1], H[1, 2], H[1, 5] = 10.0, -10.0, -1.0
        H[2, 2], H[2, 0], H[2, 6] = 10.0, -10.0, -1.0
        H[3, 4] = 1.0
        H[4, 5] = 1.0
        H[5, 6] = 1.0
        # 桥接管 (0 <-> 3) 的 PIPE_LAW：其流量列 7 仅出现 1 次 (自由桥管)
        H[6, 0], H[6, 3], H[6, 7] = 10.0, -10.0, -1.0
        # 外部节点 3 的绝对压力量测
        H[7, 3] = 1.0

        unanch = unanchored_potential_island_state_indices(
            H.tocsr(), 4, base_passive_flow=4, base_thermal=8
        )
        self.assertEqual(unanch, [0])

        # 为节点 2 补 1 条绝对压力伪量测后，三角形闭环应立即完全锚定
        H2 = lil_matrix((9, 8), dtype=np.float64)
        H2[:8, :] = H
        H2[8, 2] = 1.0
        unanch2 = unanchored_potential_island_state_indices(
            H2.tocsr(), 4, base_passive_flow=4, base_thermal=8
        )
        self.assertEqual(unanch2, [])


if __name__ == "__main__":
    unittest.main()
