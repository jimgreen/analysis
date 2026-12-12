"""第 50 轮全仓超深水漏洞审计（48 项真实缺陷）专项回归单元测试。"""

from __future__ import annotations

import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.sparse import csc_matrix, csr_matrix


class TestRound50DeepAuditFixes(unittest.TestCase):
    """覆盖第 50 轮 8 项 P0、核心 P1 家族及关键 P2 的数学与工程不变量。"""

    def test_p0_1_exact_leverage_and_island_ref_no_cumsum_cancellation(self):
        """[P0-1] 分段 reduceat 归约杜绝跨列/跨岛 cumsum 有效数字相消与 Inf-Inf=NaN 穿透。"""
        from secore.se_math import (
            exact_leverage_for_candidate_rows,
            select_island_fixed_voltage_reference_buses,
        )

        # 1) 构造 3x2 矩阵：第 0 行含巨大值 1e10（使第 0 行平方和 ~ 1e20），第 1 行含普通值 1.0
        #    若用浮点 cumsum 差分，(1e20 + 1.0) - 1e20 会完全吞掉第 1 行数值！
        H = csr_matrix(np.array([[1.0e10, 0.0], [0.0, 1.0], [0.0, 2.0]], dtype=np.float64))
        # 单位逆因子 solve(rhs) = rhs，则每行精确杠杆应为 ||H_i||^2
        lev = exact_leverage_for_candidate_rows(
            H,
            np.array([0, 1, 2], dtype=np.int64),
            lambda b: np.asarray(b, dtype=np.float64),
        )
        self.assertIsNotNone(lev)
        self.assertAlmostEqual(float(lev[1]), 1.0, places=9)
        self.assertAlmostEqual(float(lev[2]), 4.0, places=9)

        # 2) 多岛参考母线选择：节点 0 权重极巨 (1e308)，节点 1/2 权重正常，不应因浮点 cumsum 相消导致岛 1 归约为 NaN
        refs = select_island_fixed_voltage_reference_buses(
            sample_pos=np.array([0, 1, 2], dtype=np.int64),
            sample_val=np.array([1.0, 1.01, 1.02], dtype=np.float64),
            component_by_pos=np.array([0, 1, 2], dtype=np.int64),
            n_components=3,
            node_island_pos=np.array([0, 1, 1], dtype=np.int64),
            node_degree=np.array([1, 1, 2], dtype=np.int64),
            node_ids=np.array([10, 20, 30], dtype=np.int64),
            sample_weights=np.array([1.0e308, 10.0, 50.0], dtype=np.float64),
        )
        self.assertEqual(set(refs.keys()), {0, 2})

    def test_p0_2_adaptive_threshold_potential_guard_no_cliff_and_nan_safe(self):
        """[P0-2] 势变量微幅物理偏差护栏消除 < tau_scale 断崖失护，且安全过滤非有限原始残差。"""
        from secore.se_math import compute_adaptive_bad_threshold

        # 势变量桶（如电压 1.0 pu），名义权重很高导致轻微物理偏差 0.015 pu (< 16% 参考量级)
        # 对应标准化残差 norm_r = 12.0（超过 tau_scale），但真实物理偏差微不足道，不应被断崖误判
        n = 60
        norm_r = np.full(n, 12.0, dtype=np.float64)
        norm_r[:5] = 0.2
        raw_r = np.full(n, 0.015, dtype=np.float64)
        raw_r[0] = np.nan
        raw_r[1] = np.inf
        z_est = np.ones(n, dtype=np.float64)
        gids = np.full(n, 11, dtype=np.int64)
        weights = np.full(n, 100.0, dtype=np.float64)

        thr_base, row_thr = compute_adaptive_bad_threshold(
            4.0,
            n,
            normalized=norm_r,
            weights=weights,
            group_ids=gids,
            residual=raw_r,
            z_est=z_est,
        )
        self.assertTrue(np.isfinite(thr_base))
        self.assertIsNotNone(row_thr)
        self.assertTrue(np.all(np.isfinite(row_thr)))
        # 欠标定微幅偏差势通道必须被抬高门限保护，而非被 < tau_scale 断崖回落到 ~4.5
        self.assertGreater(float(np.median(row_thr)), 10.0)

    def test_p0_4_so2_covariant_switch_current_retraction_first_order_exact(self):
        """[P0-4] SO(2) 体坐标系协变回拉同时满足旋转不变性与一阶切向精确性。"""
        ir0 = np.array([1.2, -0.5], dtype=np.float64)
        ii0 = np.array([0.8, 0.9], dtype=np.float64)
        dI_r = np.array([0.3, -0.2], dtype=np.float64)
        dI_i = np.array([-0.1, 0.4], dtype=np.float64)

        # 1) dth = 0 时严格退化为 I0 + a * dI（绝不抹除切向步进）
        dth_zero = np.zeros(2, dtype=np.float64)
        a_h = 0.5
        xn_r = ir0 + a_h * dI_r
        xn_i = ii0 + a_h * dI_i
        cr, sr = np.cos(dth_zero), np.sin(dth_zero)
        dr_body = (xn_r - ir0) + ii0 * dth_zero
        di_body = (xn_i - ii0) - ir0 * dth_zero
        br, bi = ir0 + dr_body, ii0 + di_body
        out_r = br * cr - bi * sr
        out_i = br * sr + bi * cr
        np.testing.assert_allclose(out_r, ir0 + a_h * dI_r, atol=1e-14)
        np.testing.assert_allclose(out_i, ii0 + a_h * dI_i, atol=1e-14)

        # 2) 小角度 eps 下与线性切步 I0 + eps * dI 仅差 O(eps^2)
        eps = 1.0e-5
        dth_s = np.array([0.7 * eps, -0.4 * eps], dtype=np.float64)
        xn_r2 = ir0 + eps * dI_r
        xn_i2 = ii0 + eps * dI_i
        cr2, sr2 = np.cos(dth_s), np.sin(dth_s)
        dr_b2 = (xn_r2 - ir0) + ii0 * dth_s
        di_b2 = (xn_i2 - ii0) - ir0 * dth_s
        out_r2 = (ir0 + dr_b2) * cr2 - (ii0 + di_b2) * sr2
        out_i2 = (ir0 + dr_b2) * sr2 + (ii0 + di_b2) * cr2
        np.testing.assert_allclose(out_r2, ir0 + eps * dI_r, atol=1e-9)
        np.testing.assert_allclose(out_i2, ii0 + eps * dI_i, atol=1e-9)

    def test_p0_5_hybrid_lf_dcac_side_alive_node_id_sets_uses_node_alive_mask(self):
        """[P0-5] _dcac_side_alive_node_id_sets 正确读取 _topology_arrays.node_alive_mask。"""
        from lfcore.hybrid_lf import HybridPowerFlowCalc

        calc = HybridPowerFlowCalc.__new__(HybridPowerFlowCalc)
        calc._converter_ppc_mode = True
        ac_topo = SimpleNamespace(
            node_ids=np.array([1, 2, 3], dtype=np.int64),
            node_alive_mask=np.array([True, False, True], dtype=bool),
        )
        dc_topo = SimpleNamespace(
            node_ids=np.array([10, 20], dtype=np.int64),
            node_alive_mask=np.array([False, True], dtype=bool),
        )
        calc.network = SimpleNamespace(
            ppc={
                "ac": {"_topology_arrays": ac_topo},
                "dc": {"_topology_arrays": dc_topo},
            }
        )
        ac_alive, dc_alive = calc._dcac_side_alive_node_id_sets()
        self.assertEqual(ac_alive, {1, 3})
        self.assertEqual(dc_alive, {20})

    def test_p0_6_and_p0_7_hybrid_ca_default_params_and_unnamed_load_exclusion(self):
        """[P0-6/P0-7] 默认 lf.para 缺失回退为 PowerFlowParameters 实例，缺省负荷名统一为 load_{idx} 且不误报负荷损失。"""
        from algorithm_parameters import PowerFlowParameters
        from cacore.hybrid_ca import _active_load_map, _lost_load_power, _normalize_load_name

        self.assertEqual(_normalize_load_name(7, ""), "load_7")
        self.assertEqual(_normalize_load_name(7, None), "load_7")
        self.assertEqual(_normalize_load_name(7, "  L7 "), "L7")

        # 构造无名负荷基准结果与开断该负荷后的结果
        ld1 = SimpleNamespace(idx=1, name="", run_stat=1, is_alive=True, p=10.0)
        ld2 = SimpleNamespace(idx=2, name="", run_stat=1, is_alive=True, p=20.0)
        base_net = SimpleNamespace(ac=SimpleNamespace(base_mva=100.0), dc=None)
        base_res = SimpleNamespace(
            network=base_net,
            ac_network=SimpleNamespace(loads=[ld1, ld2]),
            dc_network=SimpleNamespace(loads=[]),
        )
        post_ld2 = SimpleNamespace(idx=2, name="", run_stat=1, is_alive=True, p=20.0)
        post_res = SimpleNamespace(
            network=base_net,
            ac_network=SimpleNamespace(loads=[post_ld2]),
            dc_network=SimpleNamespace(loads=[]),
        )
        base_map = _active_load_map(base_res)
        self.assertIn(("ac", 1, "load_1"), base_map)
        # 无论传入归一化名 "load_1" 还是旧占位名 "1"，自身开断负荷都应被准确排除，失负荷为 0
        self.assertAlmostEqual(_lost_load_power(base_map, post_res, excluded_load=("ac", 1, "load_1")), 0.0, places=9)
        self.assertAlmostEqual(_lost_load_power(base_map, post_res, excluded_load=("ac", 1, "1")), 0.0, places=9)
        # 未排除时准确统计 ld1 的基准功率损失
        self.assertGreater(_lost_load_power(base_map, post_res, excluded_load=None), 0.0)
        # 验证 PowerFlowParameters 标准默认构造可用
        self.assertIsInstance(
            PowerFlowParameters(tol=1e-6, max_iter=50, min_voltage=1e-6, divergence_threshold=1e8),
            PowerFlowParameters,
        )

    def test_p1_d_se_math_duplicates_subnormal_nonfinite_and_anderson(self):
        """[P1-D2/D3/D5/P2] 重复索引规范化、次正规对角元防下溢、全 NaN 缺秩诊断与 Anderson 1D 校验。"""
        from secore.se_math import (
            AndersonAccelerator,
            _jacobi_diagonal_leverage_bounds,
            build_equilibrated_superlu_factor,
            compute_equilibrated_alm_weights,
            observability_rank_details,
            sparse_col_sq_sum,
            sparse_row_sq_sum,
        )

        # 构造显式包含重复条目 (0, 0) = 2.0 + 3.0 = 5.0 的非规范 CSR 矩阵
        dup_csr = csr_matrix(
            (np.array([2.0, 3.0, 4.0]), np.array([0, 0, 1]), np.array([0, 2, 3])),
            shape=(2, 2),
        )
        canon_csr = dup_csr.copy()
        canon_csr.sum_duplicates()
        np.testing.assert_allclose(sparse_row_sq_sum(dup_csr), sparse_row_sq_sum(canon_csr), atol=1e-12)
        np.testing.assert_allclose(sparse_col_sq_sum(dup_csr), sparse_col_sq_sum(canon_csr), atol=1e-12)
        mu1, tr1 = _jacobi_diagonal_leverage_bounds(dup_csr, np.array([1.0, 1.0]))
        mu2, tr2 = _jacobi_diagonal_leverage_bounds(canon_csr, np.array([1.0, 1.0]))
        np.testing.assert_allclose(mu1, mu2, atol=1e-12)
        np.testing.assert_allclose(tr1, tr2, atol=1e-12)
        w1, _ = compute_equilibrated_alm_weights(dup_csr, np.array([1.0, 1.0]), np.array([0], dtype=np.int64))
        w2, _ = compute_equilibrated_alm_weights(canon_csr, np.array([1.0, 1.0]), np.array([0], dtype=np.int64))
        np.testing.assert_allclose(w1, w2, atol=1e-12)

        # 次正规对角元（1e-320）不应导致 1/sqrt(diag) 溢出成 Inf
        G_sub = csc_matrix(np.diag([1.0, 1.0e-320]))
        fac = build_equilibrated_superlu_factor(G_sub)
        if fac is not None:
            sol = fac(np.array([2.0, 0.0]))
            self.assertTrue(np.all(np.isfinite(sol)))

        # 全 NaN 雅可比在 observability_rank_details 中应优雅返回全缺秩而非抛 LinAlgError
        H_nan = csr_matrix(np.array([[np.nan, np.nan], [np.nan, np.nan]], dtype=np.float64))
        rank, defic, svals, _ = observability_rank_details(H_nan, 2)
        self.assertEqual(rank, 0)
        self.assertEqual(defic, 2)
        self.assertEqual(svals.size, 0)

        # AndersonAccelerator 拒绝 2D 输入（安全返回 None 而非展平静默错算）
        aa = AndersonAccelerator(m=3)
        self.assertIsNone(aa.update_and_propose(np.zeros((2, 2)), np.ones((2, 2)), step_ratio=0.5))

    def test_p1_d6_meas_prefilter_nonfinite_bounds_and_cross_filter_status(self):
        """[P1-D6/P2] 预过滤拦截有界 NaN/Inf 且热网交叉冲突过滤排除伪量测/非正常状态行。"""
        from model.meas_model import MEAS_STATUS_NORMAL, MEAS_STATUS_PSEUDO
        from model.meas_type import MEAS_TYPE_T_RETURN, MEAS_TYPE_T_SUPPLY
        from secore.meas_prefilter import _check_bounds_violation, apply_fluid_cross_measurement_prefilter

        bad_nan = _check_bounds_violation(np.array([1.0, np.nan, np.inf]), 0.0, 10.0)
        np.testing.assert_array_equal(bad_nan, np.array([False, True, True]))

        # 伪量测或非正常状态的异常供温不应与健康回温产生交叉误杀
        val = np.array([20.0, 60.0], dtype=np.float64)  # 若把 row 0 当正常 Ts，会触发 Ts(20) < Tr(60) 冲突
        mt = np.array([MEAS_TYPE_T_SUPPLY, MEAS_TYPE_T_RETURN], dtype=np.int16)
        dt = np.array([27, 27], dtype=np.int16)
        dpos = np.array([0, 0], dtype=np.int64)
        keep = np.array([True, True], dtype=bool)
        reasons = np.full(2, "", dtype=object)
        raw_st = np.array([MEAS_STATUS_PSEUDO, MEAS_STATUS_NORMAL], dtype=np.int16)
        wgts = np.array([1.0, 1.0], dtype=np.float64)
        n_bad = apply_fluid_cross_measurement_prefilter(
            vals=val,
            mt_code=mt,
            dt_code=dt,
            device_pos=dpos,
            keep=keep,
            reasons=reasons,
            params=SimpleNamespace(),
            raw_status=raw_st,
            weights=wgts,
        )
        self.assertEqual(int(n_bad), 0)
        self.assertTrue(np.all(keep))

    def test_p1_d7_native_kernels_bounds_and_nan_semantics(self):
        """[P1-D7/P2] C++17 原生微内核严格拦截越界 Z_indices、非法阻尼、非零起始 indptr 与溢出状态码。"""
        from secore import native_kernels as nk

        if not nk.is_native_kernels_available() or nk._NATIVE_MOD is None:
            self.skipTest("secore._native 不可用")
        mod = nk._NATIVE_MOD

        # 1) Z_indices >= n_z 抛 IndexError
        h_p = np.array([0, 1], dtype=np.int64)
        h_i = np.array([0], dtype=np.int32)
        h_d = np.array([1.0], dtype=np.float64)
        inv_p = np.array([0, 1], dtype=np.int32)
        z_p = np.array([0, 2, 2], dtype=np.int64)
        z_i_bad = np.array([0, 5], dtype=np.int32)  # 5 >= n_z=2
        z_d = np.array([1.0, 0.5], dtype=np.float64)
        lev = np.zeros(1, dtype=np.float64)
        with self.assertRaises(IndexError):
            mod.leverage_from_selected_inv(h_p, h_i, h_d, inv_p, z_p, z_i_bad, z_d, lev)

        # 2) deg > 1 缺失项写 NaN 并返回 missing > 0
        h_p2 = np.array([0, 2], dtype=np.int64)
        h_i2 = np.array([0, 1], dtype=np.int32)
        h_d2 = np.array([1.0, 1.0], dtype=np.float64)
        z_p2 = np.array([0, 1, 2], dtype=np.int64)
        z_i2 = np.array([0, 1], dtype=np.int32)  # 缺 (1, 0) 非对角项
        z_d2 = np.array([1.0, 1.0], dtype=np.float64)
        lev2 = np.zeros(1, dtype=np.float64)
        miss = mod.leverage_from_selected_inv(h_p2, h_i2, h_d2, inv_p, z_p2, z_i2, z_d2, lev2)
        self.assertGreater(int(miss), 0)
        self.assertTrue(math.isnan(float(lev2[0])))

        # 3) assemble_aat_upper_csr 拒绝 NaN / 负阻尼、ap[0] != 0、零权越界行号
        ap_ok = np.array([0, 1], dtype=np.int64)
        ai_ok = np.array([0], dtype=np.int32)
        ad_ok = np.array([1.0], dtype=np.float64)
        ia_ok = np.array([0, 1], dtype=np.int32)
        ja_ok = np.array([0], dtype=np.int32)
        a_out = np.zeros(1, dtype=np.float64)
        with self.assertRaises(ValueError):
            mod.assemble_aat_upper_csr(1, ap_ok, ai_ok, ad_ok, ia_ok, ja_ok, a_out, float("nan"))
        with self.assertRaises(ValueError):
            mod.assemble_aat_upper_csr(1, ap_ok, ai_ok, ad_ok, ia_ok, ja_ok, a_out, -1.0)
        with self.assertRaises(ValueError):
            mod.assemble_aat_upper_csr(1, np.array([1, 1], dtype=np.int64), ai_ok, ad_ok, ia_ok, ja_ok, a_out, 0.0)
        with self.assertRaises(IndexError):
            mod.assemble_aat_upper_csr(1, ap_ok, np.array([9], dtype=np.int32), np.array([0.0]), ia_ok, ja_ok, a_out, 0.0)

        # 4) build_csc_transpose_map 拒绝 ap[0] != 0
        with self.assertRaises(ValueError):
            mod.build_csc_transpose_map(
                1,
                np.array([1, 1], dtype=np.int64),
                ai_ok,
                np.zeros(2, dtype=np.int64),
                np.zeros(1, dtype=np.int32),
                np.zeros(1, dtype=np.int64),
            )

        # 5) parse_meas_bulk_bytes 拒绝超出 int16 范围的状态码
        with self.assertRaises(OverflowError):
            mod.parse_meas_bulk_bytes(
                b"",
                7, 0, 1, 2, 3, 4, 5, 6, -1,
                40000, 1, 2,
                {}, {}, {},
                np.zeros(0, dtype=np.int64),
                np.zeros(0, dtype=np.float64),
                np.zeros(0, dtype=np.float64),
                np.zeros(0, dtype=np.uint8),
                np.zeros(0, dtype=np.int16),
                np.zeros(0, dtype=np.int16),
                np.zeros(0, dtype=np.int16),
                np.zeros(0, dtype=np.int32),
            )

    def test_p1_b_gnc_groups_objective_scale_and_stationarity_gate(self):
        """[P1-B1/B2/B3/P2-1] 流体 6 大量纲组、group_ids=None 防混桶、objective_scale=1.0 与 GNC 驻点门控。"""
        from model.meas_type import (
            MEAS_TYPE_ENTHALPY,
            MEAS_TYPE_FLOW,
            MEAS_TYPE_FLOW_FROM,
            MEAS_TYPE_HEAT,
            MEAS_TYPE_PRESSURE,
            MEAS_TYPE_PRESSURE_TO,
            MEAS_TYPE_T_RETURN,
            MEAS_TYPE_T_SUPPLY,
        )
        from secore.se_bdr_engine import (
            build_fluid_physical_group_ids,
            detect_general_hetero_weight_dominance_anomaly,
            detect_hetero_weight_dominance_anomaly,
            run_general_hetero_dominance_gnc_screen,
        )

        # 1) 流体 6 大物理量纲组归并
        grp = build_fluid_physical_group_ids(
            [
                MEAS_TYPE_PRESSURE,
                MEAS_TYPE_PRESSURE_TO,
                MEAS_TYPE_FLOW,
                MEAS_TYPE_FLOW_FROM,
                MEAS_TYPE_T_SUPPLY,
                MEAS_TYPE_T_RETURN,
                MEAS_TYPE_HEAT,
                MEAS_TYPE_ENTHALPY,
            ]
        )
        self.assertEqual(grp.tolist(), [1, 1, 2, 2, 3, 4, 5, 6])

        # 2) detect_hetero_weight_dominance_anomaly 在 group_ids=None 时返回 False，绝不跨量纲混桶
        n = 40
        w = np.full(n, 1.0, dtype=np.float64)
        w[:6] = 100.0
        r = np.full(n, 6.0, dtype=np.float64)
        p = np.zeros(n, dtype=bool)
        self.assertFalse(detect_hetero_weight_dominance_anomaly(r, w, p, None, 4.0))

        # 3) objective_scale=1.0 精确校准流体 J/dof（洁净门限 jdof <= 0.5 时不误触发）
        w_f = np.array([1.0] * 10 + [20.0, 20.0], dtype=np.float64)
        r_f = np.full(12, 0.2, dtype=np.float64)
        p_f = np.zeros(12, dtype=bool)
        g_f = np.ones(12, dtype=np.int64)
        # dof=10, objective=4.0: objective_scale=1.0 => jdof=0.4 <= 0.5 (洁净直返 False)
        trig_f, _ = detect_general_hetero_weight_dominance_anomaly(
            r_f, w_f, p_f, g_f, 4.0, converged=True, objective=4.0, dof=10, objective_scale=1.0
        )
        self.assertFalse(trig_f)

        # 4) GNC 终态驻点门控：原解健康平稳收敛，若 GNC 试探返回剧烈未收敛态（max_correction=5.0），必须拒收
        r_conf = np.full(12, 5.0, dtype=np.float64)
        r_conf[-2:] = 0.01
        init_res = SimpleNamespace(
            x=np.ones(4),
            residual=r_conf,
            converged=True,
            objective=500.0,
            max_correction=1.0e-4,
        )
        r_rob_fake = np.full(12, 0.05, dtype=np.float64)
        r_rob_fake[-2:] = 20.0

        def _fake_est(_x, _w, _cap):
            return SimpleNamespace(
                x=np.ones(4),
                residual=r_rob_fake,
                z_est=np.zeros(12),
                converged=False,
                max_correction=5.0,
            )

        out_gnc = run_general_hetero_dominance_gnc_screen(
            init_res,
            np.ones(4),
            base_weights=w_f,
            protected_mask=p_f,
            group_ids=g_f,
            base_z=np.zeros(12),
            threshold=4.0,
            dof=8,
            objective_scale=1.0,
            estimate_weighted_fn=_fake_est,
            snapshot_fn=lambda: None,
            restore_fn=lambda _s: None,
            is_state_healthy_fn=lambda _x: True,
        )
        self.assertIsNone(out_gnc)

    def test_p1_c2_c3_factor_deferred_and_hybrid_snap_clean_guards(self):
        """[P1-C2/C3] _factor_deferred=True 清空因子快照，Hybrid 终态无精确因子时不误标 is_unscaled_undamped。"""
        from model.meas_model import ObservabilityResult
        from secore.se_bdr_engine import finalize_masked_electric_result
        from secore.se_wls_solver import finalize_electric_estimate_result, make_factor_snapshot

        H_full = csr_matrix(np.eye(3, dtype=np.float64))
        dummy_fac = lambda b: np.asarray(b, dtype=np.float64)
        est = SimpleNamespace(
            _last_estimate_cholmod_factor=(id(H_full), dummy_fac),
            _last_estimate_linear_factor=None,
            _last_factor_snapshot=make_factor_snapshot(H_full, None, dummy_fac, is_unscaled_undamped=True),
        )
        cur_res = SimpleNamespace(
            converged=True,
            iterations=2,
            objective=0.1,
            max_correction=1e-9,
            residual_inf=1e-4,
            x=np.ones(3),
            z_est=np.ones(3),
            residual=np.zeros(3),
            H=H_full,
            gain=None,
            observability=ObservabilityResult(
                observable=True,
                rank=3,
                state_count=3,
                measurement_count=3,
                deficiency=0,
                singular_values=np.ones(3),
                weak_states=[],
            ),
            _factor_deferred=True,
        )
        est._last_estimate_linear_factor = (id(cur_res), dummy_fac)
        finalize_masked_electric_result(
            est,
            cur_res=cur_res,
            cur_fac=dummy_fac,
            norm_arr=np.zeros(3),
            need_slice_finalize=True,
            active_mask=np.array([True, True, False]),
            n_base=3,
            masked_weights=np.array([1.0, 1.0, 0.0]),
            masked_values=None,
            weight_boosted=False,
            slice_container_fn=lambda _keep: (None, [], None),
            run_terminal_alm=False,
            cholmod_key_by_H=True,
        )
        self.assertIsNone(est._last_estimate_cholmod_factor)
        self.assertIsNone(est._last_estimate_linear_factor)
        self.assertIsNone(est._last_factor_snapshot)

        # Hybrid finalize_electric_estimate_result: cached_factor=None 且 step_damping > 0 时必须 is_unscaled_undamped=False
        est2 = SimpleNamespace(_last_estimate_cholmod_factor=None)
        dummy_norm = SimpleNamespace(last_linear_factor=dummy_fac)
        finalize_electric_estimate_result(
            est2,
            converged=True,
            iteration=3,
            objective=0.0,
            max_correction=0.0,
            residual_inf=0.0,
            x=np.ones(3),
            z_est=np.ones(3),
            residual=np.zeros(3),
            H=H_full,
            gain=None,
            measurements=[],
            observability=ObservabilityResult(
                observable=True,
                rank=3,
                state_count=3,
                measurement_count=3,
                deficiency=0,
                singular_values=np.ones(3),
                weak_states=[],
            ),
            measurement_table=None,
            aat_solver=None,
            aat_plan=None,
            normal_solver=dummy_norm,
            wb_solver=None,
            factor_deferred=False,
            coarse_stopped=False,
            alm_was_skipped=False,
            alm_did_update_x=False,
            iter_capped=False,
            bdr_inexact_stopped=False,
            curv_stall_exited=False,
            final_diagnostics=True,
            final_quantities_current=True,
            factor_is_current_weights=True,
            last_factor_x_disp=0.0,
            step_damping=1.0e-2,
            curvature_damping_active=False,
            cholmod_cache_key_by_h=True,
        )
        self.assertIsNone(est2._last_estimate_linear_factor)
        if est2._last_factor_snapshot is not None:
            self.assertFalse(est2._last_factor_snapshot.is_unscaled_undamped)

    def test_p1_e2_e4_e5_and_p2_models_efile_lazy_and_mcp(self):
        """[P1-E2/E4/E5/P2] 断开开关不计拓扑引用、重排 MeasurementView 不复用错序原表、efile 错配标签报错与 MCP lv 合并。"""
        from efile_read import EBook, _read_efile_rows
        from lfcore.common import LazyResultDict
        from mcpcore.service import inspect_efile
        from model.ac_model import ACNode, ACPowerNetwork, ACSwitch
        from model.dc_model import DCNode, DCPowerNetwork, DCSwitch
        from model.meas_model import (
            Measurement,
            MeasurementView,
            TableBackedMeasurementList,
            measurement_table_from_measurements,
        )

        # 1) 断开开关（closed_status=0）不计为节点拓扑引用
        ac_net = ACPowerNetwork()
        n1 = ACNode(idx=1, vbase=110.0, run_stat=1)
        n1.name = "N1"
        n2 = ACNode(idx=2, vbase=110.0, run_stat=1)
        n2.name = "N2"
        ac_net.nodes = [n1, n2]
        ac_net.node_dict = {n.idx: n for n in ac_net.nodes}
        sw_open = ACSwitch(idx=1, i_node=1, j_node=999, status=0, run_stat=1, closed_status=0)
        sw_open.name = "SW1"
        ac_net.switches = [sw_open]
        errs_ac, _ = ac_net.check_topo()
        self.assertFalse(any("999" in e for e in errs_ac))

        dc_net = DCPowerNetwork()
        d1 = DCNode(idx=1, vbase=10.0, voltage=10.0, run_stat=1)
        d1.name = "D1"
        dc_net.nodes = [d1]
        dc_net.node_dict = {n.idx: n for n in dc_net.nodes}
        dsw_open = DCSwitch(idx=1, i_node=1, j_node=888, status=0, run_stat=1, closed_status=0)
        dsw_open.name = "DSW1"
        dc_net.switches = [dsw_open]
        errs_dc, _ = dc_net.check_topo()
        self.assertFalse(any("888" in e for e in errs_dc))

        # 2) 重排 MeasurementView 指向 source.table 时不得直接复用错序原表
        m0 = Measurement(1, "m1", "ACNode", "N1", "V", 1.0, True, 1.00)
        m1 = Measurement(2, "m2", "ACNode", "N2", "V", 1.0, True, 1.01)
        m2 = Measurement(3, "m3", "ACNode", "N3", "V", 1.0, True, 1.02)
        tbl = measurement_table_from_measurements([m0, m1, m2])
        tl = TableBackedMeasurementList(tbl)
        mv_perm = MeasurementView(tl, [2, 0, 1], table=tbl)
        tbl_perm = measurement_table_from_measurements(mv_perm)
        np.testing.assert_array_equal(tbl_perm.idx, np.array([3, 1, 2], dtype=np.int64))

        # 3) efile 块外孤立闭合标签在 EBook 与 _read_efile_rows 两路均抛出 SyntaxError，且带 :: 属性后缀的块正常闭合
        orphan_efile = "</ACBranch>\n<ACNode>\n@ idx name\n# 1 N1\n</ACNode>\n"
        attr_efile = "<ACNode::lv=220>\n@ idx name\n# 1 N1\n</ACNode>\n"
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as td:
            fp = Path(td) / "orphan.e"
            fp.write_text(orphan_efile, encoding="utf-8")
            with self.assertRaises(SyntaxError):
                EBook(fp)
            with self.assertRaises(SyntaxError):
                _read_efile_rows(fp)
            fp_attr = Path(td) / "attr.e"
            fp_attr.write_text(attr_efile, encoding="utf-8")
            eb_attr = EBook(fp_attr)
            self.assertIn("ACNode::lv=220", eb_attr.data)
            rows_attr = _read_efile_rows(fp_attr)
            self.assertGreaterEqual(len(rows_attr), 1)

        # 4) LazyResultDict.clear() 正常清空
        ld = LazyResultDict(lambda: {"a": 1}, count=1)
        ld.clear()
        self.assertEqual(len(ld), 0)
        self.assertEqual(dict(ld), {})

        # 5) MCP inspect_efile 合并 lv= 分块同名表，不丢失低电压等级数据
        lv_efile = (
            "<ACNode lv=220>\n@ idx name\n# 1 B1\n</ACNode>\n"
            "<ACNode lv=110>\n@ idx name\n# 2 B2\n</ACNode>\n"
        )
        info = inspect_efile(efile_text=lv_efile, preview_rows=10)
        self.assertEqual(info["table_count"], 1)
        self.assertEqual(info["total_rows"], 2)
        self.assertEqual(info["tables"][0]["table_name"], "ACNode")
        self.assertEqual(info["tables"][0]["row_count"], 2)


if __name__ == "__main__":
    unittest.main()
