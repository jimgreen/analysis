# -*- coding: utf-8 -*-
"""第 33 轮全库四战线深水审计 46 项漏洞与隐藏 BUG 专项回归测试。"""

from __future__ import annotations

import math
import tempfile
import unittest
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csc_matrix, csr_matrix, lil_matrix

from cacore import hybrid_ca
from drawcore import station_svg
from efile_read import EBook
from lfcore import hybrid_lf
from mcpcore import service as mcp_service
from model import array_common
from model.meas_array_model import (
    build_meas_ppc_from_table,
    sync_meas_ppc_from_measurement_table,
)
from model.meas_model import (
    MEAS_STATUS_INVALID,
    MEAS_STATUS_NORMAL,
    MEAS_STATUS_PSEUDO,
    MeasurementTable,
)
from model.meas_type import (
    DEVICE_TYPE_ACGenerator,
    DEVICE_TYPE_ACNode,
    DEVICE_TYPE_DCPowerBalance,
    MEAS_TYPE_P_GEN,
    MEAS_TYPE_V,
)
from secore import mkl_pardiso, se_bdr_engine, se_math, se_wls_solver
from secore.dc_se import DCStateEstimator
from secore.meas_prefilter import (
    evaluate_fluid_measurement_prefilter,
    prefilter_electric_measurements,
)
import unit_system


class TestRound33DeepAuditFixes(unittest.TestCase):
    """覆盖第 33 轮全库四战线深水审计核心 P0/P1/P2 修复契约。"""

    def test_p0_1_cholmod_supernodal_selected_inverse_python_fallback(self):
        """P0-1: _supernodal_selected_inverse_from_cholmod 纯 Python 回退路径不得触发 UnboundLocalError 且选逆精确。"""
        # 构造对称正定三对角矩阵并验证 CHOLMOD 选逆纯 Python 回退路径
        if se_math.CHOLMOD_CHOLESKY is None:
            self.skipTest("scikit-sparse CHOLMOD unavailable")
        n = 18
        mat = lil_matrix((n, n), dtype=np.float64)
        for i in range(n):
            mat[i, i] = 4.0 + 0.1 * (i % 3)
            if i + 1 < n:
                mat[i, i + 1] = -1.0
                mat[i + 1, i] = -1.0
        G_csc = mat.tocsc()
        fac = se_math.CHOLMOD_CHOLESKY(G_csc)
        G_inv = np.linalg.inv(G_csc.toarray())

        orig_native = getattr(se_math, "supernodal_selected_inverse_native", None)
        try:
            se_math.supernodal_selected_inverse_native = None
            Z = se_math._supernodal_selected_inverse_from_cholmod(fac)
            self.assertIsNotNone(Z)
            Z_arr = Z.toarray()
            # 对角元与原始非零位置上的选逆元素必须与稠密精确逆一致
            np.testing.assert_allclose(np.diag(Z_arr), np.diag(G_inv), rtol=1e-10, atol=1e-10)
            nz_r, nz_c = G_csc.nonzero()
            np.testing.assert_allclose(Z_arr[nz_r, nz_c], G_inv[nz_r, nz_c], rtol=1e-10, atol=1e-10)
        finally:
            se_math.supernodal_selected_inverse_native = orig_native

    def test_p0_2_adaptive_bad_threshold_zero_residual_and_nonfinite_weight(self):
        """P0-2: compute_adaptive_bad_threshold 在 gam_p=0/s_pm=0 与非有限权重下不得除零产出 inf/NaN。"""
        n = 40
        res = np.zeros(n, dtype=np.float64)
        res[0] = 1e-15
        norm = np.zeros(n, dtype=np.float64)
        norm[0] = 1e-12
        weights = np.full(n, 100.0, dtype=np.float64)
        weights[1] = np.nan
        weights[2] = np.inf
        active = np.ones(n, dtype=bool)
        active[1] = False
        active[2] = False
        gids = np.ones(n, dtype=np.int32)
        gids[20:] = 2
        thr_scalar, thr_vec = se_math.compute_adaptive_bad_threshold(
            base_threshold=3.0,
            n_effective=int(np.count_nonzero(active)),
            normalized=norm,
            residual=res,
            weights=weights,
            active_mask=active,
            group_ids=gids,
        )
        self.assertTrue(math.isfinite(float(thr_scalar)))
        self.assertGreaterEqual(float(thr_scalar), 3.0)
        if thr_vec is not None:
            self.assertTrue(np.all(np.isfinite(thr_vec)))
            self.assertTrue(np.all(thr_vec >= 3.0))

    def test_p0_3_observability_rank_grey_zone_multi_nullspace_and_dense(self):
        """P0-3: 灰色区间免平方奇异值校验、多维零空间块反迭代以及稠密矩阵兼容。"""
        # 1) 构造 3 维数值零空间（3 个互不相交的秩 1 2x2 块），块位移反迭代必须命中全部 3 个块的代表列
        n = 60
        H = lil_matrix((n, n), dtype=np.float64)
        for i in range(n):
            H[i, i] = 1.0
        blocks = [(10, 11), (26, 27), (44, 45)]
        for a, b in blocks:
            H[a, a] = 1.0
            H[a, b] = 1.0
            H[b, a] = 2.0
            H[b, b] = 2.0
        H_csr = H.tocsr()
        rank, deficiency, _, weak = se_math.observability_rank_details(H_csr, n)
        self.assertEqual(deficiency, 3)
        self.assertEqual(rank, n - 3)
        top_cols = {int(item[0]) for item in weak[:6]}
        # 每个缺秩块至少有 1 列进入前 6 候选（实际应全部命中）
        for a, b in blocks:
            self.assertTrue((a in top_cols) or (b in top_cols), f"漏检缺秩块 {(a, b)}，weak={weak[:6]}")

        # 2) 稠密矩阵输入 observability_rank_details 与 unanchored_potential_island_state_indices 不得崩溃
        H_dense = np.array(
            [
                [1.0, -1.0, 0.0],
                [0.0, 1.0, -1.0],
                [-1.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        r_d, d_d, _, _ = se_math.observability_rank_details(H_dense, 3)
        self.assertEqual(r_d, 2)
        self.assertEqual(d_d, 1)
        islands = se_math.unanchored_potential_island_state_indices(H_dense, 3)
        self.assertEqual(len(islands), 1)
        self.assertIn(int(islands[0]), {0, 1, 2})

    def test_p0_4_mkl_pardiso_structure_validation_and_lifecycle(self):
        """P0-4: MKLPardisoFactor 校验上三角/升序不变量，初始化异常不触发 __del__ AttributeError，且拦截非法阻尼。"""
        if not mkl_pardiso.is_mkl_pardiso_available():
            self.skipTest("MKL PARDISO unavailable")
        ia = np.array([0, 2, 3], dtype=np.int32)
        # 1) 下三角越界列号 ja < row 必须报错且析构不得抛 AttributeError
        ja_bad_lower = np.array([0, 1, 0], dtype=np.int32)  # 行 1 含列 0 (< 1)
        with self.assertRaises(ValueError):
            mkl_pardiso.MKLPardisoFactor(2, ia, ja_bad_lower)

        # 2) 同行未严格递增（含重复列）必须报错
        ja_unsorted = np.array([1, 0, 1], dtype=np.int32)
        with self.assertRaises(ValueError):
            mkl_pardiso.MKLPardisoFactor(2, ia, ja_unsorted)

        # 3) 合法结构但非有限 damping 必须被拦截；update_damping_and_factorize 拒绝负阻尼
        ia_ok = np.array([0, 2, 3], dtype=np.int32)
        ja_ok = np.array([0, 1, 1], dtype=np.int32)
        fac = mkl_pardiso.MKLPardisoFactor(2, ia_ok, ja_ok)
        try:
            a_ok = np.array([4.0, -1.0, 4.0], dtype=np.float64)
            with self.assertRaises(ValueError):
                fac.factorize_inplace(a_ok, damping=float("nan"))
            fac.factorize_inplace(a_ok, damping=0.1)
            with self.assertRaises(ValueError):
                fac.update_damping_and_factorize(-0.5)
        finally:
            fac.close()

    def test_p0_5_native_dc_branch_duplicate_rows_and_meas_bulk_2d_guard(self):
        """P0-5: C++ 原生核重复行号无 OpenMP 数据竞争，且 2D bytes 视图安全拒绝。"""
        try:
            from secore import _native
        except Exception:
            self.skipTest("secore._native unavailable")

        # 1) 构造大量重复行号的 DC 支路功率求值，多次重复应确定性一致
        n_rows = 2000
        v = np.array([1.02, 0.99, 0.97, 1.01], dtype=np.float64)
        rows = np.array([0, 1, 0, 1] * (n_rows // 4), dtype=np.int64)
        i_pos = np.full(n_rows, 0, dtype=np.int64)
        j_pos = np.full(n_rows, 1, dtype=np.int64)
        g = np.linspace(0.5, 2.0, n_rows, dtype=np.float64)
        out = np.zeros(4, dtype=np.float64)
        _native.eval_dc_branch_power_values(out, rows, i_pos, j_pos, g, v, 0)
        # 最后一个写入 row=0 的是索引 n_rows-2，最后一个写入 row=1 的是索引 n_rows-1
        exp0 = v[0] * (v[0] - v[1]) * g[n_rows - 2]
        exp1 = v[0] * (v[0] - v[1]) * g[n_rows - 1]
        self.assertAlmostEqual(float(out[0]), float(exp0), places=12)
        self.assertAlmostEqual(float(out[1]), float(exp1), places=12)

        # 2) 2D uint8 视图必须被 py_parse_meas_bulk_bytes 拒绝
        arr_2d = np.zeros((4, 4), dtype=np.uint8)
        with self.assertRaises(ValueError):
            _native.parse_meas_bulk_bytes(
                arr_2d,
                8, 0, 1, 2, 3, 4, 5, 6, -1, 0, 1, 2,
                {}, {}, {},
                np.zeros(1, dtype=np.int64),
                np.zeros(1, dtype=np.float64),
                np.zeros(1, dtype=np.float64),
                np.zeros(1, dtype=np.uint8),
                np.zeros(1, dtype=np.int16),
                np.zeros(1, dtype=np.int16),
                np.zeros(1, dtype=np.int16),
                np.zeros(1, dtype=np.int32),
            )

    def test_p0_6_lbfgs_nan_guard_anderson_zero_scale_and_bdr_runtime_snapshot(self):
        """P0-6: L-BFGS 非活跃分量 NaN 不穿透、Anderson 全零状态无除零、BDR 快照防脏杠杆缓存。"""
        # 1) L-BFGS 在非活跃分量含 NaN/Inf 时仍能于活跃子空间返回有限下降方向
        lbfgs = se_wls_solver.PreconditionedLBFGS(memory=4)
        lbfgs.observe(np.array([1.0, 2.0, 3.0]), np.array([0.8, 1.0, 0.0]))
        lbfgs.observe(np.array([0.7, 1.5, 3.0]), np.array([0.5, 0.6, 0.0]))
        lbfgs.observe(np.array([0.5, 1.2, 3.0]), np.array([0.2, 0.25, 0.0]))
        g_cur = np.array([0.1, 0.12, np.inf], dtype=np.float64)
        active = np.array([True, True, False], dtype=bool)
        d = lbfgs.compute_direction(g_cur, lambda q: 0.5 * q, active_mask=active)
        self.assertIsNotNone(d)
        self.assertTrue(np.all(np.isfinite(d[:2])))
        self.assertEqual(float(d[2]), 0.0)

        # 2) Anderson 外推在 dyn_scale 全零数组下不得除零抛异常
        aa_accel = se_math.AndersonAccelerator()
        res_aa = se_wls_solver.try_anderson_extrapolation_step(
            aa_accel,
            np.zeros(3, dtype=np.float64),
            np.zeros(3, dtype=np.float64),
            cur_objective=0.0,
            step_ratio=0.5,
            damping=0.0,
            eval_obj_fn=lambda x_try: 0.0,
            dyn_scale=np.zeros(3, dtype=np.float64),
        )
        self.assertIsNone(res_aa)

        # 3) snapshot/restore_electric_bdr_runtime 在因子版本变动后自动清空脏杠杆缓存
        fake_fac = SimpleNamespace(_numeric_version=1)
        est = SimpleNamespace(
            _last_estimate_cholmod_factor=(10, fake_fac),
            _last_estimate_linear_factor=(10, fake_fac),
            _last_factor_snapshot=None,
            _last_leverage_cache=(10, 1, fake_fac, np.array([0.5])),
        )
        snap = se_bdr_engine.snapshot_electric_bdr_runtime(est)
        # 模拟试探分解原地更新了 fake_fac 的数值版本
        fake_fac._numeric_version = 2
        se_bdr_engine.restore_electric_bdr_runtime(est, snap)
        self.assertIsNone(est._last_leverage_cache[2])

    def test_p0_7_meas_ppc_preserves_device_names_and_source_row_isolation(self):
        """P0-7: build_meas_ppc_from_table 保留压缩表词典不污染原表，sync 补 source_row 且隔离 buffer。"""
        tbl = MeasurementTable(
            idx=np.array([1, 2], dtype=np.int64),
            name=np.array(["m1", "m2"], dtype=object),
            device_type=np.array(["ACNode", "ACNode"], dtype=object),
            device_name=np.array(["bus_1", "bus_2"], dtype=object),
            meas_type=np.array(["V", "V"], dtype=object),
            value=np.array([110.0, 109.5], dtype=np.float64),
            weight=np.array([100.0, 100.0], dtype=np.float64),
            valid=np.array([True, True], dtype=bool),
            angle_mask=np.array([False, False], dtype=bool),
            device_type_code=np.array([DEVICE_TYPE_ACNode, DEVICE_TYPE_ACNode], dtype=np.int16),
            meas_type_code=np.array([MEAS_TYPE_V, MEAS_TYPE_V], dtype=np.int16),
            device_name_id=np.array([0, 1], dtype=np.int64),
            device_names=np.array(["bus_1", "bus_2"], dtype=object),
            status_code=np.array([MEAS_STATUS_NORMAL, MEAS_STATUS_NORMAL], dtype=np.int16),
        )
        # 将展开态 device_name 置空以验证压缩词典路径
        tbl.device_name = None
        ppc = build_meas_ppc_from_table(tbl)
        self.assertIsNone(tbl.device_name)  # 不得原地回写污染外部 table
        self.assertEqual(ppc["device_names"].tolist(), ["bus_1", "bus_2"])

        sync_meas_ppc_from_measurement_table(ppc, tbl)
        self.assertEqual(ppc["meas"].shape, (2, 10))
        self.assertEqual(ppc["meas"][:, 9].tolist(), [0.0, 1.0])
        self.assertEqual(ppc["device_name_id_array"].dtype, np.int64)
        # 修改 tbl.value 不应串改已同步的 ppc 内部数组
        tbl.value[0] = 999.0
        self.assertAlmostEqual(float(ppc["value_array"][0]), 110.0)

    def test_p0_8_prefilter_allow_pseudo_and_dc_power_balance_scale(self):
        """P0-8: 预过滤支持 allow_pseudo=True 放行伪量测状态，无效行同步状态码；DC 量纲涵盖 DCPowerBalance。"""
        tbl = MeasurementTable(
            idx=np.array([1, 2, 3], dtype=np.int64),
            name=np.array(["m_ok", "m_pseudo", "m_bad"], dtype=object),
            device_type=np.array(["ACNode", "ACNode", "ACNode"], dtype=object),
            device_name=np.array(["b1", "b2", "b3"], dtype=object),
            meas_type=np.array(["V", "V", "V"], dtype=object),
            value=np.array([1.0, 1.0, 99.0], dtype=np.float64),
            weight=np.array([100.0, 1e-4, 100.0], dtype=np.float64),
            valid=np.array([True, True, True], dtype=bool),
            angle_mask=np.array([False, False, False], dtype=bool),
            device_type_code=np.array([DEVICE_TYPE_ACNode, DEVICE_TYPE_ACNode, DEVICE_TYPE_ACNode], dtype=np.int16),
            meas_type_code=np.array([MEAS_TYPE_V, MEAS_TYPE_V, MEAS_TYPE_V], dtype=np.int16),
            status_code=np.array([MEAS_STATUS_NORMAL, MEAS_STATUS_PSEUDO, MEAS_STATUS_NORMAL], dtype=np.int16),
        )
        inv_mask, _ = prefilter_electric_measurements(
            tbl,
            params=SimpleNamespace(
                enable_measurement_prefilter=True,
                prefilter_voltage_min_pu=0.2,
                prefilter_voltage_max_pu=2.0,
            ),
            side="ac",
            values_already_pu=True,
            allow_pseudo=True,
        )
        self.assertTrue(bool(tbl.valid[0]))
        self.assertTrue(bool(tbl.valid[1]))
        self.assertFalse(bool(tbl.valid[2]))
        self.assertTrue(bool(inv_mask[2]))
        self.assertEqual(int(tbl.status_code[2]), MEAS_STATUS_INVALID)

        # 流体预过滤同步支持 allow_pseudo=True
        keep_fl, _ = evaluate_fluid_measurement_prefilter(
            values=np.array([1.0, 1.0], dtype=np.float64),
            weights=np.array([10.0, 1e-4], dtype=np.float64),
            raw_valid=np.array([True, True], dtype=bool),
            raw_status=np.array([MEAS_STATUS_NORMAL, MEAS_STATUS_PSEUDO], dtype=np.int16),
            meas_type_code=np.array([MEAS_TYPE_V, MEAS_TYPE_V], dtype=np.int16),
            params=SimpleNamespace(enable_measurement_prefilter=True),
            allow_pseudo=True,
        )
        self.assertEqual(keep_fl.tolist(), [True, True])

        # DCStateEstimator._measurement_scale_for_codes 涵盖 DEVICE_TYPE_DCPowerBalance
        from model.meas_type import MEAS_TYPE_P_BALANCE
        dummy_dc = DCStateEstimator.__new__(DCStateEstimator)
        dummy_dc.p_base = 100.0
        dummy_dc.n_voltage = 1
        dummy_dc._node_voltage_file_base_by_pos = np.array([10.0], dtype=np.float64)
        dummy_dc._raw_node_solver_pos_alive = np.array([0], dtype=np.int64)
        dummy_dc._branch_current_file_base_by_pos = np.array([10.0], dtype=np.float64)
        dummy_dc._zero_branch_current_file_base_by_pos = np.empty(0, dtype=np.float64)
        dummy_dc._switch_current_file_base_by_pos = np.empty(0, dtype=np.float64)
        dummy_dc._break_current_file_base_by_pos = np.empty(0, dtype=np.float64)
        dummy_dc._dcdc_i_current_file_base_by_pos = np.empty(0, dtype=np.float64)
        dummy_dc._dcdc_j_current_file_base_by_pos = np.empty(0, dtype=np.float64)
        for _attr in (
            "_branch_i_pos", "_branch_j_pos", "_zero_branch_i_pos", "_zero_branch_j_pos",
            "_switch_i_pos", "_switch_j_pos", "_break_i_pos", "_break_j_pos",
            "_dcdc_i_pos", "_dcdc_j_pos", "_gen_node_pos", "_load_node_pos",
            "_generator_pos", "_load_pos",
        ):
            setattr(dummy_dc, _attr, np.empty(0, dtype=np.int64))
        avail_dc, scales_dc, _fp_dc, _tp_dc = dummy_dc._measurement_scale_for_codes(
            np.array([DEVICE_TYPE_DCPowerBalance], dtype=np.int16),
            np.array([0], dtype=np.int64),
            np.array([MEAS_TYPE_P_BALANCE], dtype=np.int16),
        )
        self.assertTrue(bool(avail_dc[0]))
        self.assertAlmostEqual(float(scales_dc[0]), 100.0)

    def test_p0_10_and_p0_11_hybrid_lf_dc_ctrl_i_and_fluid_restore(self):
        """P0-10 & P0-11 & P2-3: hybrid_lf 补齐 DC_CTRL_I 导入与初值计算，且流体固定端点覆写支持无损恢复。"""
        self.assertTrue(hasattr(hybrid_lf, "DC_CTRL_I"))
        calc = hybrid_lf.HybridPowerFlowCalc.__new__(hybrid_lf.HybridPowerFlowCalc)
        calc.dc_calc = SimpleNamespace(x=np.array([1.05], dtype=np.float64))
        gen_tbl = np.array([[0.0, float(hybrid_lf.DC_CTRL_I), 2.0]], dtype=np.float64)
        ep = SimpleNamespace(
            domain="dc",
            kind="source",
            table=gen_tbl,
            row=0,
            solver_pos=0,
            columns={"p_set": 0, "control_type": 1, "i_set": 2},
        )
        sp = calc._energy_endpoint_setpoint(ep)
        self.assertAlmostEqual(sp, 2.10, places=12)

        # 验证流体端点覆写与恢复不永久污染原网络
        load_obj = SimpleNamespace(flow_set=5.0)
        net = SimpleNamespace(
            load_flow_set=np.array([5.0], dtype=np.float64),
            demand=np.array([5.0], dtype=np.float64),
            loads=[load_obj],
        )
        calc.fluid_calcs = {"gas": SimpleNamespace(network=net)}
        f_ep = SimpleNamespace(domain="gas", kind="load", device_pos=0, solver_pos=0)
        calc._set_fixed_fluid_endpoint_value(f_ep, 12.5)
        self.assertAlmostEqual(float(net.load_flow_set[0]), 12.5)
        self.assertAlmostEqual(float(net.demand[0]), 12.5)
        calc._restore_fixed_fluid_endpoint_values()
        self.assertAlmostEqual(float(net.load_flow_set[0]), 5.0)
        self.assertAlmostEqual(float(net.demand[0]), 5.0)
        self.assertAlmostEqual(float(load_obj.flow_set), 5.0)

    def test_p0_12_mcp_blocks_env_hidden_and_project_root_files(self):
        """P0-12: MCP 路径校验严禁通过 .env/点文件/无后缀文件或项目顶层源码根绕过。"""
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # 1) .env / .env.local / 无后缀文件在临时目录下同样必须被拦截
            for bad_name in (".env", ".env.local", "prod.env", "id_rsa", "secret.pem", "evil.py"):
                bad_f = td_p / bad_name
                bad_f.write_text("SECRET=1\n", encoding="utf-8")
                with self.assertRaises(PermissionError, msg=f"应拦截只读访问 {bad_name}"):
                    mcp_service._validate_mcp_path(bad_f, label="测试文件")

            # 2) 隐藏子目录下的合法后缀同样必须被拦截
            hid_dir = td_p / ".hidden_cfg"
            hid_dir.mkdir()
            hid_e = hid_dir / "leak.e"
            hid_e.write_text("<Model>\n</Model>\n", encoding="utf-8")
            with self.assertRaises(PermissionError):
                mcp_service._validate_mcp_path(hid_e, label="隐藏目录文件")

            # 3) 正常数据后缀 .e / .meas 在临时目录下允许通过
            ok_e = td_p / "valid.e"
            ok_e.write_text("<Model>\n</Model>\n", encoding="utf-8")
            resolved_ok = mcp_service._validate_mcp_path(ok_e, label="模型文件")
            self.assertEqual(resolved_ok, ok_e.resolve())

        # 4) 项目根目录下的非默认参数文件（如 pyproject.toml / README.md / .env）禁止读取
        for root_file in ("pyproject.toml", ".env"):
            with self.assertRaises(PermissionError):
                mcp_service._validate_mcp_path(mcp_service.PROJECT_ROOT / root_file, label="项目根文件")

    def test_p1_p2_ca_efile_array_common_unit_system_and_station_svg(self):
        """P1/P2: CA ACShuntCompensator 与带属性块名、EBook 闭合标签、array_common NaN 基准、unit_system 负 vbase、station_svg 非开关状态。"""
        # 1) CA 表包含 ACShuntCompensator 且 _cell 转义引号与 // 注释
        self.assertIn(("ACShuntCompensator", "ACShunt"), hybrid_ca._CONTINGENCY_TABLES)
        self.assertEqual(hybrid_ca._cell("//note"), "'//note'")
        self.assertEqual(hybrid_ca._cell("a'b"), "'a_b'")

        # 2) EBook 带属性块名 <ACNode lv=1> 写出标准 </ACNode> 且可无损回读
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "attr_block.e"
            dst = Path(td) / "attr_block_out.e"
            src.write_text(
                "<ACNode lv=1>\n@ idx name run_stat\n# 1 bus_1 1\n</ACNode>\n",
                encoding="utf-8",
            )
            book = EBook(src)
            book.apply_to_file(dst)
            out_txt = dst.read_text(encoding="utf-8")
            self.assertIn("</ACNode>\n", out_txt)
            self.assertNotIn("</ACNode lv=1>", out_txt)
            book2 = EBook(dst)
            self.assertEqual(len(book2.data), 1)
            # CA 读限值与 N-1 开断同样兼容带属性块名
            lim = hybrid_ca.read_constraints(src)
            self.assertIn("ACNode", lim)
            self.assertIn(1, lim["ACNode"])

        # 3) model/array_common._base_from_rows 拒绝 NaN / Inf p_base
        bad_data = {
            "Model": {
                "header_list": ["p_base", "u_unit", "p_unit", "i_unit"],
                "rows": [["nan", "kV", "MW", "kA"]],
            }
        }
        with self.assertRaises(RuntimeError):
            array_common._base_from_rows(bad_data)

        # 4) unit_system._scale_voltage_attr 忽略负值或 NaN vbase，不产生负电压或 NaN
        obj = SimpleNamespace(v_set=1.0)
        settings = unit_system.UnitSettings(p_base=100.0, u_scale=1.0, p_scale=1.0, i_scale=1.0, p_unit="MW", u_unit="kV", i_unit="kA")
        unit_system._scale_voltage_attr(obj, "v_set", SimpleNamespace(vbase=-110.0), settings)
        self.assertEqual(obj.v_set, 1.0)
        unit_system._scale_voltage_attr(obj, "v_set", SimpleNamespace(vbase=float("nan")), settings)
        self.assertEqual(obj.v_set, 1.0)

        # 5) drawcore/station_svg._add_edge 非开关支路不受无关 status=0 字段误丢弃，开关表优先遵循 closed_status_set
        g = station_svg.StationGraph(
            nodes={
                "ac:1": station_svg.StationNode(key="ac:1", side="ac", idx=1, name="n1", table="ACNode", vbase=110.0),
                "ac:2": station_svg.StationNode(key="ac:2", side="ac", idx=2, name="n2", table="ACNode", vbase=110.0),
            }
        )
        station_svg._add_edge(
            g,
            "ACBranch",
            {"idx": 1, "name": "br1", "i_node": 1, "j_node": 2, "run_stat": 1, "status": 0},
            "ac",
            "i_node",
            "ac",
            "j_node",
        )
        self.assertEqual(len(g.edges), 1)
        # 开关表若 closed_status_set=0 即使旧 status=1 也应判定为断开不建边
        station_svg._add_edge(
            g,
            "ACSwitch",
            {"idx": 2, "name": "sw1", "i_node": 1, "j_node": 2, "run_stat": 1, "closed_status_set": 0, "status": 1},
            "ac",
            "i_node",
            "ac",
            "j_node",
        )
        self.assertEqual(len(g.edges), 1)

    def test_r34_huber_warmup_does_not_poison_healthy_x0_or_result(self):
        """R34-2: 当初估已处健康盆地且 Huber 热启重算目标恶化被拒时，严禁覆写 x0 或下发漂移假离群点。"""
        from model.meas_model import EstimateResult, ObservabilityResult

        x_healthy = np.array([0.0, 1.0, 1.0], dtype=np.float64)
        z_base = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64)
        w_base = np.array([100.0, 100.0, 100.0, 100.0], dtype=np.float64)
        is_pseudo = np.zeros(4, dtype=bool)
        obs = ObservabilityResult(True, 3, 3, 4, 0, np.array([]), [])
        res_cur = EstimateResult(
            converged=False,
            iterations=15,
            objective=5.0,
            max_correction=0.02,
            residual_inf=0.1,
            x=x_healthy.copy(),
            z_est=np.array([1.0, 1.0, 1.0, 0.9], dtype=np.float64),
            residual=np.array([0.0, 0.0, 0.0, 0.1], dtype=np.float64),
            H=csr_matrix(np.eye(4, 3)),
            gain=None,
            measurements=[],
            observability=obs,
        )
        res_cur._iter_capped = False

        # 模拟 Huber IRLS 漂移到劣质盆地（r_hub 极大，warm_res 恶化至 objective=5000）
        orig_huber = se_bdr_engine.run_huber_irls_warmup
        orig_screen = se_bdr_engine.screen_huber_warmup_outliers
        try:
            x_bad_hub = np.array([0.5, 1.0, 1.0], dtype=np.float64)
            r_bad_hub = np.array([10.0, 10.0, 0.0, 0.0], dtype=np.float64)
            z_bad_hub = z_base - r_bad_hub
            se_bdr_engine.run_huber_irls_warmup = lambda *a, **kw: (x_bad_hub, r_bad_hub, z_bad_hub)
            se_bdr_engine.screen_huber_warmup_outliers = lambda *a, **kw: (
                np.array([0, 1], dtype=np.int64),
                np.array([100.0, 100.0], dtype=np.float64),
            )
            bad_warm = EstimateResult(
                converged=False,
                iterations=20,
                objective=5000.0,
                max_correction=0.5,
                residual_inf=10.0,
                x=x_bad_hub.copy(),
                z_est=z_bad_hub.copy(),
                residual=r_bad_hub.copy(),
                H=csr_matrix(np.eye(4, 3)),
                gain=None,
                measurements=[],
                observability=obs,
            )
            new_res, new_x0, hub_items = se_bdr_engine.run_initial_robust_warmup_stage(
                res_cur,
                x_healthy.copy(),
                evaluate_fn=lambda xv, out_z: out_z.__setitem__(slice(None), z_base),
                residual_fn=lambda ze, out_r: out_r.__setitem__(slice(None), z_base - ze),
                jacobian_fn=lambda xv: csr_matrix(np.eye(4, 3)),
                estimate_warm_fn=lambda seed: bad_warm,
                make_bad_item_fn=lambda rp, rv, scv, zv: (rp, rv, scv, zv),
                base_weights=w_base,
                base_is_pseudo=is_pseudo,
                base_z=z_base,
                group_ids=None,
                v_cols=np.array([1, 2], dtype=np.intp),
                a_cols=np.array([0], dtype=np.intp),
                v_min=0.5,
                v_max=1.5,
                threshold=3.0,
                base_threshold=3.0,
                max_iter=50,
                n_state=3,
                max_remove=10,
                severe_init_state=False,
            )
            # 严禁被毒化：x0 必须保持原健康值，result 必须保持原健康目标 5.0，且不采信漂移假离群点
            np.testing.assert_allclose(new_x0, x_healthy)
            self.assertAlmostEqual(float(new_res.objective), 5.0)
            self.assertIsNone(hub_items)
        finally:
            se_bdr_engine.run_huber_irls_warmup = orig_huber
            se_bdr_engine.screen_huber_warmup_outliers = orig_screen

    def test_r34_observability_transparency_pseudo_quota_and_numeric_deficiency(self):
        """R34-4: 可观测性透明化快速路径与终态切片必须准确计算并保留 pseudo_quota_exceeded 与 numeric_deficiency。"""
        from model.meas_model import EstimateResult, ObservabilityResult

        tbl = MeasurementTable(
            idx=np.array([1, 2, 3, 4], dtype=np.int64),
            name=np.array(["m1", "p1", "p2", "p3"], dtype=object),
            device_type=np.array(["ACNode"] * 4, dtype=object),
            device_name=np.array(["b1", "b2", "b3", "b4"], dtype=object),
            meas_type=np.array(["V"] * 4, dtype=object),
            value=np.ones(4, dtype=np.float64),
            weight=np.array([100.0, 1e-4, 1e-4, 1e-4], dtype=np.float64),
            valid=np.ones(4, dtype=bool),
            angle_mask=np.zeros(4, dtype=bool),
            device_type_code=np.full(4, DEVICE_TYPE_ACNode, dtype=np.int16),
            meas_type_code=np.full(4, MEAS_TYPE_V, dtype=np.int16),
            status_code=np.array([MEAS_STATUS_NORMAL, MEAS_STATUS_PSEUDO, MEAS_STATUS_PSEUDO, MEAS_STATUS_PSEUDO], dtype=np.int16),
        )
        est_stub = SimpleNamespace(
            n_state=3,
            targeted_observability_pseudo_count=3,
            params=SimpleNamespace(targeted_pseudo_measurement_max=2),
            _last_estimate_cholmod_factor=None,
            _last_estimate_linear_factor=None,
            _last_factor_snapshot=None,
        )
        fast_obs = se_wls_solver.build_fast_full_rank_observability(
            est_stub,
            effective_n_meas=4,
            measurement_table=tbl,
            use_targeted_pseudo_count=True,
        )
        self.assertTrue(fast_obs.pseudo_quota_exceeded)
        self.assertEqual(fast_obs.pseudo_filled_state_count, 3)

        # 验证 finalize_masked_electric_result 切片后保留 numeric_deficiency / structural_certified / pseudo_quota_exceeded
        orig_obs = ObservabilityResult(
            observable=True,
            rank=3,
            state_count=3,
            measurement_count=4,
            deficiency=0,
            singular_values=np.array([]),
            weak_states=[],
            numeric_deficiency=2,
            structural_certified=True,
            pseudo_quota_exceeded=True,
        )
        cur_res = EstimateResult(
            converged=True,
            iterations=2,
            objective=0.0,
            max_correction=1e-9,
            residual_inf=0.0,
            x=np.ones(3, dtype=np.float64),
            z_est=np.ones(4, dtype=np.float64),
            residual=np.zeros(4, dtype=np.float64),
            H=csr_matrix(np.ones((4, 3), dtype=np.float64)),
            gain=None,
            measurements=(),
            observability=orig_obs,
        )
        sliced_tbl = MeasurementTable(
            idx=tbl.idx[1:].copy(),
            name=tbl.name[1:].copy(),
            device_type=tbl.device_type[1:].copy(),
            device_name=tbl.device_name[1:].copy(),
            meas_type=tbl.meas_type[1:].copy(),
            value=tbl.value[1:].copy(),
            weight=tbl.weight[1:].copy(),
            valid=tbl.valid[1:].copy(),
            angle_mask=tbl.angle_mask[1:].copy(),
            device_type_code=tbl.device_type_code[1:].copy(),
            meas_type_code=tbl.meas_type_code[1:].copy(),
            status_code=tbl.status_code[1:].copy(),
        )
        fin_res, _ = se_bdr_engine.finalize_masked_electric_result(
            est_stub,
            cur_res,
            None,
            None,
            need_slice_finalize=True,
            active_mask=np.array([False, True, True, True], dtype=bool),
            n_base=4,
            masked_weights=np.array([0.0, 1e-4, 1e-4, 1e-4], dtype=np.float64),
            masked_values=None,
            weight_boosted=False,
            slice_container_fn=lambda keep: (sliced_tbl, None, ()),
            run_terminal_alm=False,
        )
        self.assertEqual(fin_res.observability.numeric_deficiency, 2)
        self.assertTrue(fin_res.observability.structural_certified)
        self.assertTrue(fin_res.observability.pseudo_quota_exceeded)


if __name__ == "__main__":
    unittest.main()
