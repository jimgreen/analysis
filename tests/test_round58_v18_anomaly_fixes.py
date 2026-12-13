#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 58 轮 V18 异常根治与隐藏缺陷专项回归测试。"""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csc_matrix, csr_matrix

from secore.ac_se import ACStateEstimator
from secore.fluid_se import FluidStateEstimator
from model.meas_array_model import MEAS_STATUS_NORMAL
from secore.se_math import compute_adaptive_bad_threshold
from secore.se_wls_solver import run_tangent_box_newton_polish, verify_tangent_kkt_converged


class TestRound58V18AnomalyFixes(unittest.TestCase):
    """覆盖第 58 轮 4 项核心数学修复与隐藏缺陷修复的确定性单元回归。"""

    def test_signed_antisymmetric_common_mode_drag_unmasks_dual_zero_pressure_outliers(self) -> None:
        """同权重压力桶含 2 条归零粗差拖拽 9 条健康表同号共模偏移时，必须精准放行粗差且零误杀健康表。"""
        # 11 条同权压力量测（复现 seu_hs1_35 真实残差分布：2 条 z=0 巨型负残差 + 9 条正残差健康表）
        norms = np.array([0.03, 0.03, 7.44, 7.45, 7.50, 7.53, 9.54, 9.79, 9.81, 29.35, 30.37], dtype=np.float64)
        res = np.array([0.01, 0.01, 2.11, 2.12, 2.13, 2.14, 2.62, 2.69, 2.70, -8.07, -8.62], dtype=np.float64)
        z_val = np.array([10.75, 10.75, 10.72, 10.73, 10.74, 10.75, 10.69, 10.76, 10.77, 0.0, 0.0], dtype=np.float64)
        z_est = np.array([10.74, 10.74, 8.61, 8.61, 8.61, 8.61, 8.07, 8.07, 8.07, 8.07, 8.62], dtype=np.float64)
        # 追加 20 条其它分组正常量测，确保 n_valid >= 20 触发显式分桶路径
        n_extra = 20
        norms_all = np.concatenate([norms, np.full(n_extra, 0.2, dtype=np.float64)])
        res_all = np.concatenate([res, np.full(n_extra, 0.01, dtype=np.float64)])
        z_all = np.concatenate([z_val, np.full(n_extra, 5.0, dtype=np.float64)])
        ze_all = np.concatenate([z_est, np.full(n_extra, 4.99, dtype=np.float64)])
        w_all = np.concatenate([np.full(norms.size, 10.0), np.full(n_extra, 10.0)])
        g_all = np.concatenate([np.full(norms.size, 1, dtype=np.int64), np.full(n_extra, 2, dtype=np.int64)])

        eff_thr, per_row_thr = compute_adaptive_bad_threshold(
            3.0,
            int(norms_all.size),
            normalized=norms_all,
            weights=w_all,
            residual=res_all,
            active_mask=np.ones(norms_all.size, dtype=bool),
            group_ids=g_all,
            z_values=z_all,
            z_est=ze_all,
            min_bucket_size=8,
        )
        self.assertIsNotNone(per_row_thr)
        p_thr = per_row_thr[: norms.size]
        hits = np.flatnonzero(norms > p_thr)
        # 仅精准命中两条 z=0.0 巨型粗差（索引 9, 10），9 条被拖拽至 7.44~9.81 的健康压力表 100% 零误杀
        self.assertEqual(hits.tolist(), [9, 10])
        self.assertGreater(float(p_thr[8]), float(norms[8]))
        self.assertGreaterEqual(float(eff_thr), 3.0)

    def test_signed_antisymmetric_guard_dormant_under_symmetric_heavy_noise(self) -> None:
        """零均值对称重尾高噪（如 4σ 欠标定）下，正负分布对称，反对称共模拖拽判据严禁误降门限。"""
        rng = np.random.default_rng(2026)
        # 对称分布：正负各半，最大幅值均在 24~26 左右
        signed = np.array(
            [-25.0, -14.0, -9.0, -6.5, -4.0, -2.0, 2.5, 4.5, 6.0, 9.5, 14.5, 22.0],
            dtype=np.float64,
        )
        norms = np.abs(signed)
        res = signed * 0.25
        z_est = np.full(norms.size, 10.0, dtype=np.float64)
        z_val = z_est + res
        n_extra = 16
        norms_all = np.concatenate([norms, np.full(n_extra, 0.3)])
        res_all = np.concatenate([res, rng.normal(0.0, 0.05, size=n_extra)])
        z_all = np.concatenate([z_val, np.full(n_extra, 5.0)])
        ze_all = np.concatenate([z_est, np.full(n_extra, 5.0)])
        w_all = np.full(norms_all.size, 10.0, dtype=np.float64)
        g_all = np.concatenate([np.full(norms.size, 1, dtype=np.int64), np.full(n_extra, 2, dtype=np.int64)])

        _, per_row_thr = compute_adaptive_bad_threshold(
            3.0,
            int(norms_all.size),
            normalized=norms_all,
            weights=w_all,
            residual=res_all,
            active_mask=np.ones(norms_all.size, dtype=bool),
            group_ids=g_all,
            z_values=z_all,
            z_est=ze_all,
            min_bucket_size=8,
        )
        self.assertIsNotNone(per_row_thr)
        # 对称高噪场景（同号占比 50% > 30% 且反号极大值 22.0 接近 25.0）保持原欠标定保护，不误触发
        self.assertGreater(float(per_row_thr[0]), 25.0)

    def test_fluid_identify_bad_data_supports_array_only_and_dense_gain(self) -> None:
        """FluidStateEstimator.identify_bad_data 在 array_only（measurements=[]）与稠密 gain 矩阵下无崩溃。"""
        n_m = 4
        n_s = 2
        H = csr_matrix(np.array([[1.0, 0.0], [0.0, 1.0], [1.0, -1.0], [1.0, 0.0]], dtype=np.float64))
        w = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64)
        dense_gain = (H.T @ H).toarray()  # 刻意使用稠密 np.ndarray 验证不抛 .tocsc() AttributeError
        tbl = SimpleNamespace(
            idx=np.arange(1, n_m + 1, dtype=np.int64),
            meas_type=np.full(n_m, "P", dtype=object),
            meas_type_code=np.full(n_m, 39, dtype=np.int16),
            device_type_code=np.zeros(n_m, dtype=np.int16),
            device_pos=np.array([0, 1, 0, 0], dtype=np.int64),
            value=np.array([10.0, 10.0, 0.0, 20.0], dtype=np.float64),
            weight=w,
            valid=np.ones(n_m, dtype=bool),
            status_code=np.full(n_m, MEAS_STATUS_NORMAL, dtype=np.int16),
        )
        fake_meas = [
            SimpleNamespace(idx=i + 1, value=float(tbl.value[i]), weight=1.0, valid=True, meas_type="P_NODE", status=0)
            for i in range(n_m)
        ]
        res = SimpleNamespace(
            measurements=[],  # array_only_estimate_result=True 场景下为空列表
            measurement_table=tbl,
            H=H,
            gain=dense_gain,
            x=np.array([10.0, 10.0], dtype=np.float64),
            z_est=np.array([10.0, 10.0, 0.0, 10.0], dtype=np.float64),
            residual=np.array([0.0, 0.0, 0.0, 10.0], dtype=np.float64),
            converged=True,
        )

        fe = object.__new__(FluidStateEstimator)
        fe.bad_threshold = 3.0
        fe.state_count = n_s
        fe.n_potential = n_s
        fe.network = SimpleNamespace(thermal=False, steam=False)
        fe.result = res
        fe.active_measurements = fake_meas
        fe._raw_input_max_idx = 100
        fe._fluid_reanchored_pseudo_ids = set()
        fe._last_aat_solver_entry = None
        fe._last_linear_factor_entry = None
        fe._bdr_bucket_scale_memory = None
        fe._bdr_update_scale_memory = False
        fe.state_base_scales = lambda: np.ones(n_s, dtype=np.float64)
        fe._apply_bdr_secant_floor_to_jacobian = lambda H_in, *a, **kw: (H_in, False)
        fe.apply_fluid_potential_to_flow_envelope = lambda per_row_thr, *a, **kw: per_row_thr

        bad_items, norm_r = fe.identify_bad_data(res, threshold=3.0)
        self.assertEqual(norm_r.size, n_m)
        self.assertGreaterEqual(len(bad_items), 1)
        self.assertEqual(bad_items[0].row_pos, 3)

    def test_ac_ghost_branch_escape_builder_low_only_decouples_high_voltage_cluster(self) -> None:
        """_build_ac_ghost_branch_escape_state(anom_mode='low_only') 仅翻转低压分岔节点，不受高压节点拖累。"""
        ac = object.__new__(ACStateEstimator)
        ac.n_nodes = 4
        ac.n_angle = 3
        ac.n_voltage = 4
        ac.n_state = 7
        ac.voltage_min = 0.1
        ac.voltage_max = 1.8
        ac._effective_voltage_min = lambda: 0.1
        ac._angle_unpack_nodes = np.array([1, 2, 3], dtype=np.int64)
        ac._angle_unpack_cols = np.array([0, 1, 2], dtype=np.int64)
        ac._voltage_unpack_nodes = np.array([0, 1, 2, 3], dtype=np.int64)
        ac._voltage_unpack_cols = np.array([0, 1, 2, 3], dtype=np.int64)
        ac._unpack_state = lambda xv: (
            np.array([0.0, xv[0], xv[1], xv[2]], dtype=np.float64),
            np.asarray(xv[3:7], dtype=np.float64),
        )
        # 拓扑：node 0(正常1.0) 连接 node 1(正常1.02)、node 2(低压0.10) 与 node 3(高压1.78)
        Y = csr_matrix(
            np.array(
                [
                    [3.0 - 30.0j, -1.0 + 10.0j, -1.0 + 10.0j, -1.0 + 10.0j],
                    [-1.0 + 10.0j, 1.0 - 10.0j, 0.0, 0.0],
                    [-1.0 + 10.0j, 0.0, 1.0 - 10.0j, 0.0],
                    [-1.0 + 10.0j, 0.0, 0.0, 1.0 - 10.0j],
                ],
                dtype=np.complex128,
            )
        )
        ac.Y = Y
        x0 = np.array([0.01, -0.50, 0.20, 1.00, 1.02, 0.10, 1.78], dtype=np.float64)

        built_both = ac._build_ac_ghost_branch_escape_state(x0, anom_mode="both")
        built_low = ac._build_ac_ghost_branch_escape_state(x0, anom_mode="low_only")
        self.assertIsNotNone(built_both)
        self.assertIsNotNone(built_low)
        self.assertEqual(sorted(built_both[1]), [2, 3])
        self.assertEqual(built_low[1], [2])
        # low_only 模式仅修正 node 2，node 3 高压保持原值 1.78 不动
        self.assertAlmostEqual(float(built_low[0][3 + 2]), 1.00, places=3)
        self.assertAlmostEqual(float(built_low[0][3 + 3]), 1.78, places=6)

    def test_verify_tangent_kkt_certifies_quasi_island_rigid_nullmode_and_blocks_false_large_obj(self) -> None:
        """准孤岛刚体相角近零空间模（一阶梯度极微且能量降幅 < 1e-4）应认证驻点，真大目标非驻点仍须严格拦截。"""
        # 2 个强内部耦合节点（x0 - x1 = 0 权重 100）仅以极弱外部锚（x0 = 0 权重 1e-6）连主网：
        # 刚体平移 [1, 1] 具有极大对角元 G_jj ~ 100 但特征值 lambda_min ~ 5e-7
        H = csr_matrix(np.array([[1.0, -1.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64))
        w = np.array([100.0, 1.0e-6, 1.0e-6], dtype=np.float64)
        # 在刚体方向给微小残差 r = [0, 0.5, 0.5] -> 无阻尼步 dx = [0.5, 0.5] (> 0.05),
        # 但一阶缩放梯度 g_proj = 5e-7 / sqrt(100) = 5e-8 << 2e-4，且 pred_drop = 2.5e-7 << 1e-4
        rhs_qi = np.asarray(H.T @ (w * np.array([0.0, 0.5, 0.5])), dtype=np.float64).ravel()
        ok_qi, dx_qi = verify_tangent_kkt_converged(
            np.array([0.0, 0.0]),
            rhs_qi,
            H,
            w,
            np.empty(0, dtype=np.intp),
            0.1,
            1.9,
            tol=1.0e-8,
            obj_cur=10.0,
        )
        self.assertTrue(ok_qi)
        self.assertLess(dx_qi, 1.0e-3)

        # 真未收敛场景（强差模残差 r = [1.0, 0, 0]，pred_drop = 50 >> drop_tol）必须严格拦截
        rhs_bad = np.asarray(H.T @ (w * np.array([1.0, 0.0, 0.0])), dtype=np.float64).ravel()
        ok_bad, _ = verify_tangent_kkt_converged(
            np.array([0.0, 0.0]),
            rhs_bad,
            H,
            w,
            np.empty(0, dtype=np.intp),
            0.1,
            1.9,
            tol=1.0e-8,
            obj_cur=1000.0,
        )
        self.assertFalse(ok_bad)

    def test_tangent_polish_micro_ridge_escapes_quasi_island_ghost_step(self) -> None:
        """无阻尼步受准孤岛刚体近零空间非线性过冲卡死时，微量岭阻尼应快速推进真物理梯度并收敛。"""
        # 变量 [th1, th2, x_real]：th1 与 th2 组成弱锚定准孤岛（sin(th1 - th2) 强约束 + 1e-7 弱锚），
        # x_real 是独立强观测正常变量（目标 (x_real - 1.0)^2）
        w = np.array([100.0, 1.0e-7, 10.0], dtype=np.float64)

        def _eval(xv: np.ndarray):
            h = np.array([np.sin(xv[0] - xv[1]), np.sin(xv[0]), xv[2]], dtype=np.float64)
            z = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            r = z - h
            return h, r, 0.5 * float(np.dot(w, r * r))

        def _jac(xv: np.ndarray):
            c12 = float(np.cos(xv[0] - xv[1]))
            c1 = float(np.cos(xv[0]))
            return csr_matrix(
                np.array(
                    [
                        [c12, -c12, 0.0],
                        [c1, 0.0, 0.0],
                        [0.0, 0.0, 1.0],
                    ],
                    dtype=np.float64,
                )
            )

        # 初值在 th1 = pi/2 - 1e-3 附近（cos(th1) 极小，无阻尼步会将刚体相角踹飞 > 100 rad！）
        x0 = np.array([1.56, 1.56, 0.2], dtype=np.float64)
        _, r0, o0 = _eval(x0)
        pol = run_tangent_box_newton_polish(
            x0,
            r0,
            o0,
            w,
            eval_zr_fn=_eval,
            jac_fn=_jac,
            v_cols=np.empty(0, dtype=np.intp),
            v_min=0.1,
            v_max=1.9,
            tol=1.0e-8,
            max_steps=15,
        )
        self.assertIsNotNone(pol)
        xf, _, _, of, steps, _dx, conv = pol
        self.assertTrue(conv)
        self.assertAlmostEqual(float(xf[2]), 1.0, places=5)
        self.assertLess(of, 1.0e-5)
        self.assertLessEqual(steps, 10)


if __name__ == "__main__":
    unittest.main()
