#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""R117 专项回归单元测试（标准 unittest，零外部依赖）：
1. 高压输电网深欠标定率变量子桶（子桶 q75 < 0.25 但全组 q95 >= 0.50、或极低权粗表计子桶 w=0.01~0.02）
   严禁误触发 deep_under_spike_u 解除 0.45 安全底板导致低残差完好测点雪崩误杀；
2. 真实 100 MVA 低压配网（全组 q75 < 0.12 且 q95 < 0.50）深欠标定 20σ 孤峰坏数据仍 100% 检出；
3. 高压大网低幅残差涂抹集群局部保护（>= 8 条非孤峰低幅超限行时保护回 tau_scale，保留强粗差）；
4. ALM 投影否决后（allow_proj_vetoed=True），AC 与 Hybrid 幽灵分岔逃逸均不被饿死并可成功采纳翻转恢复解；
5. 交直流 BDR 挂载临时换流器零锚期间列度保护排除临时尾行，防止偷删临界量测。
"""
from __future__ import annotations

import unittest
from types import SimpleNamespace
import numpy as np
from scipy.sparse import csr_matrix

from secore.se_math import (
    compute_adaptive_bad_threshold,
    compute_active_column_degrees,
    filter_batch_preserving_column_coverage,
)
from secore.ac_se import ACStateEstimator
from secore.hybrid_electric_se import HybridElectricEstimatorMixin


class TestRound117Fixes(unittest.TestCase):
    def test_1_tx_grid_low_subbucket_and_low_weight_no_deep_under_fp(self) -> None:
        """高压输电网全组 q95 >= 0.50 时，轻载负荷子桶与 w=0.01 低权粗表计子桶均不得误触发深欠标定撤地板。"""
        rng = np.random.default_rng(11701)
        n_v = 120
        n_main = 600   # 主流 w=2.0 高压支路（含 15% 重载 >= 1.2 p.u.，全组 q95 > 1.0）
        n_low_w = 200  # 粗糙低权 w=0.01 表计（子桶 q75_mag ~ 0.15 < 0.25）
        n = n_v + n_main + n_low_w

        w = np.concatenate([
            np.full(n_v, 200.0),
            np.full(n_main, 2.0),
            np.full(n_low_w, 0.01),
        ])
        gid = np.concatenate([
            np.full(n_v, 11, dtype=np.int32),
            np.full(n_main + n_low_w, 12, dtype=np.int32),
        ])
        z_est_main = np.concatenate([
            rng.uniform(0.02, 0.20, size=500),
            rng.uniform(0.80, 3.50, size=100),
        ])
        z_est_low = rng.uniform(0.02, 0.22, size=n_low_w)
        z_est = np.concatenate([np.ones(n_v), z_est_main, z_est_low])

        r_v = rng.normal(0.0, 0.0005, size=n_v)
        r_main = rng.normal(0.0, 0.0025, size=n_main)
        r_low = rng.normal(0.0, 0.015, size=n_low_w)
        # 在 w=0.01 低权子桶模拟 15 条局部耦合微偏 |r| ~ 0.12 p.u.（仅 0.012σ 标称噪声！）
        r_low[:15] = 0.12
        # 在主流 w=2.0 子桶也模拟 15 条高压低阻抗耦合微偏 |r| ~ 0.20 p.u.（rn ~ 0.29）
        r_main[:15] = 0.20
        res = np.concatenate([r_v, r_main, r_low])

        s_ii = np.concatenate([
            np.full(n_v, 0.85),
            np.full(n_main, 0.92),
            np.full(n_low_w, 0.95),
        ])
        lev = (1.0 - s_ii) / w
        rn = np.sqrt(w) * np.abs(res) / np.sqrt(s_ii)

        eff_thr, per_row = compute_adaptive_bad_threshold(
            3.0,
            n,
            normalized=rn,
            weights=w,
            group_ids=gid,
            potential_group_ids=(11,),
            rate_group_ids=(12,),
            residual=res,
            z_values=z_est + res,
            z_est=z_est,
            leverage=lev,
        )
        thr_vec = per_row if per_row is not None else np.full(n, eff_thr)
        # w=0.01 低权粗表计子桶绝不能被压到 0.015 导致 15 条 0.012σ 好测点误删
        low_w_hits = int(np.count_nonzero(rn[n_v + n_main :] > thr_vec[n_v + n_main :]))
        self.assertEqual(low_w_hits, 0, f"高压网低权子桶发生深欠标定误杀: hits={low_w_hits}, min_thr={np.min(thr_vec[n_v+n_main:]):.4f}")
        # 主流高压子桶 rn=0.29 < 0.45 绝不能被撤地板误杀
        main_hits = int(np.count_nonzero(rn[n_v : n_v + n_main] > thr_vec[n_v : n_v + n_main]))
        self.assertEqual(main_hits, 0, f"高压网主流子桶 rn=0.29 发生撤地板误杀: hits={main_hits}, min_thr={np.min(thr_vec[n_v:n_v+n_main]):.4f}")

    def test_2_true_lv_dist_grid_deep_under_spike_preserved(self) -> None:
        """真实低压配网（全组 q75 < 0.12 且 q95 < 0.50）深欠标定 20σ 孤峰坏数据必须保持 100% 检出，且纯正常零误报。"""
        rng = np.random.default_rng(11702)
        n_v, n_r = 100, 200
        n = n_v + n_r
        w = np.concatenate([np.full(n_v, 10.0), np.full(n_r, 2.0)])
        gid = np.concatenate([np.full(n_v, 101, dtype=np.int32), np.full(n_r, 201, dtype=np.int32)])
        z_est = np.concatenate([np.ones(n_v), np.full(n_r, 0.005)])
        r_clean = np.concatenate([rng.normal(0.0, 0.0018, size=n_v), rng.normal(0.0, 0.0018, size=n_r)])
        s_ii = np.concatenate([np.full(n_v, 0.60), np.full(n_r, 0.90)])
        lev = (1.0 - s_ii) / w
        rn_clean = np.sqrt(w) * np.abs(r_clean) / np.sqrt(s_ii)

        eff_c, thr_c = compute_adaptive_bad_threshold(
            3.0, n, normalized=rn_clean, weights=w, group_ids=gid,
            potential_group_ids=(101,), rate_group_ids=(201,),
            residual=r_clean, z_values=z_est + r_clean, z_est=z_est, leverage=lev,
        )
        thr_c_vec = thr_c if thr_c is not None else np.full(n, eff_c)
        self.assertEqual(int(np.count_nonzero(rn_clean > thr_c_vec)), 0)

        r_bad = r_clean.copy()
        s_bad = s_ii.copy()
        s_bad[0] = 0.05
        r_bad[0] = 0.05 * 0.16
        r_bad[n_v] = 0.04
        lev_bad = (1.0 - s_bad) / w
        rn_bad = np.sqrt(w) * np.abs(r_bad) / np.sqrt(s_bad)
        _, thr_bad = compute_adaptive_bad_threshold(
            3.0, n, normalized=rn_bad, weights=w, group_ids=gid,
            potential_group_ids=(101,), rate_group_ids=(201,),
            residual=r_bad, z_values=z_est + r_bad, z_est=z_est, leverage=lev_bad,
        )
        self.assertIsNotNone(thr_bad)
        self.assertGreater(rn_bad[0], thr_bad[0], "低压配网高杠杆坏电压不得漏检")
        self.assertGreater(rn_bad[n_v], thr_bad[n_v], "低压配网深欠标定 20σ 支路坏数据不得漏检")

    def test_3_tx_low_non_spike_smear_cluster_guard(self) -> None:
        """高压输电网桶内含 1 条真大粗差 + 12 条低幅涂抹好测点 (rn=0.68~0.85) 时，必须拦住涂抹好测点并保留真大粗差。"""
        rng = np.random.default_rng(11703)
        n_r = 400
        w = np.full(n_r, 2.0)
        gid = np.full(n_r, 12, dtype=np.int32)
        z_est = np.concatenate([rng.uniform(0.05, 0.20, size=320), rng.uniform(0.80, 2.50, size=80)])
        res = rng.normal(0.0, 0.003, size=n_r)
        # 1 条真强粗差（rn ~ 4.2）+ 12 条邻域低幅涂抹好测点（rn ~ 0.68~0.82）
        res[0] = 2.8
        res[1:13] = np.linspace(0.46, 0.56, 12)
        s_ii = np.full(n_r, 0.90)
        lev = (1.0 - s_ii) / w
        rn = np.sqrt(w) * np.abs(res) / np.sqrt(s_ii)

        eff_t, thr_t = compute_adaptive_bad_threshold(
            3.0, n_r, normalized=rn, weights=w, group_ids=gid,
            rate_group_ids=(12,), residual=res, z_values=z_est + res, z_est=z_est, leverage=lev,
        )
        thr_vec = thr_t if thr_t is not None else np.full(n_r, eff_t)
        self.assertGreater(rn[0], thr_vec[0], "真强粗差必须检出")
        smear_hits = int(np.count_nonzero(rn[1:13] > thr_vec[1:13]))
        self.assertEqual(smear_hits, 0, f"12 条低幅涂抹好测点应全部被局部涂抹护栏拦截，实际误击 {smear_hits}")

    def test_4_ac_and_hybrid_ghost_escape_allows_projection_vetoed_state(self) -> None:
        """主循环已收敛但被 ElectricProjectionCheck 否决时，allow_proj_vetoed=True 须允许幽灵分岔翻转并采纳恢复收敛解。"""
        # 构造最小 ACStateEstimator 桩对象测试 _try_ac_low_voltage_ghost_branch_escape
        ac_stub = object.__new__(ACStateEstimator)
        ac_stub._in_ac_ghost_escape = False
        ac_stub.max_iter = 100
        ac_stub._unpack_state = lambda xv: (np.zeros(2), np.asarray(xv, dtype=np.float64))
        ac_stub._build_ac_ghost_branch_escape_state = lambda x, **kw: (
            np.array([1.0, 1.0]), [0], 0.35, 1.65
        )
        old_res = SimpleNamespace(
            converged=False,
            x=np.array([0.10, 1.02]),
            objective=1100.0,
            H=None,
            observability=None,
        )
        good_flip = SimpleNamespace(
            converged=True,
            x=np.array([1.02, 1.02]),
            objective=840.0,
            H=None,
            observability=None,
        )
        ac_stub.estimate = lambda *a, **kw: good_flip

        # 默认 allow_proj_vetoed=False 时不触发
        out_skip = ACStateEstimator._try_ac_low_voltage_ghost_branch_escape(
            ac_stub, old_res, measurement_plan_tables=None, result_table=None, allow_proj_vetoed=False
        )
        self.assertIs(out_skip, old_res)

        # allow_proj_vetoed=True 时应触发翻转并采纳恢复收敛解
        out_ok = ACStateEstimator._try_ac_low_voltage_ghost_branch_escape(
            ac_stub, old_res, measurement_plan_tables=None, result_table=None, allow_proj_vetoed=True
        )
        self.assertIs(out_ok, good_flip)
        self.assertTrue(out_ok.converged)

        # 对称验证 HybridElectricEstimatorMixin._try_hybrid_ac_ghost_branch_escape
        hyb_stub = object.__new__(HybridElectricEstimatorMixin)
        hyb_stub._in_hyb_ghost_escape = False
        hyb_stub.max_iter = 100
        hyb_stub._ac_sub_estimator = SimpleNamespace(
            n_state=2,
            _unpack_state=lambda xv: (np.zeros(2), np.asarray(xv, dtype=np.float64)),
            _build_ac_ghost_branch_escape_state=lambda x, **kw: (np.array([1.0, 1.0]), [0], 0.35, 1.65),
        )
        hyb_stub._dc_sub_estimator = None
        hyb_stub.dc_state_slice = slice(0, 0)
        hyb_stub.estimate = lambda *a, **kw: good_flip

        hyb_skip = HybridElectricEstimatorMixin._try_hybrid_ac_ghost_branch_escape(
            hyb_stub, old_res, measurements=None, allow_proj_vetoed=False
        )
        self.assertIs(hyb_skip, old_res)
        hyb_ok = HybridElectricEstimatorMixin._try_hybrid_ac_ghost_branch_escape(
            hyb_stub, old_res, measurements=None, allow_proj_vetoed=True
        )
        self.assertIs(hyb_ok, good_flip)

    def test_5_temp_conv_reg_excluded_from_column_degree_guard(self) -> None:
        """验证剔除临时换流器零锚尾行后的列度保护可拦截偷删唯一真实观测行。"""
        # 3 个状态列，行 0..2 为真实量测（列 2 仅被行 2 观测），行 3 为临时换流器零锚（也在列 2）
        H = csr_matrix(
            [
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 1.0],  # 唯一真实观测列 2 的行
                [0.0, 0.0, 1.0],  # 临时换流器零锚尾行 (n_orig_base=3)
            ],
            dtype=np.float64,
        )
        active = np.array([True, True, True, True], dtype=bool)
        weights = np.array([2.0, 2.0, 2.0, 1.0e-4], dtype=np.float64)

        # 未剔除临时零锚时，列 2 度为 2，行 2 会被误放行删除
        deg_naive = compute_active_column_degrees(H, active, weights)
        safe_naive, _ = filter_batch_preserving_column_coverage(H, [2], deg_naive)
        self.assertEqual(safe_naive, [0])

        # 剔除临时尾行后计算真实列度：列 2 真实度为 1，行 2 被精准拦截！
        act_no_reg = active.copy()
        act_no_reg[3:] = False
        deg_real = compute_active_column_degrees(H, act_no_reg, weights)
        deg_eff = np.where(deg_real > 0, deg_real, deg_naive)
        safe_eff, _ = filter_batch_preserving_column_coverage(H, [2], deg_eff)
        self.assertEqual(safe_eff, [], "剔除临时换流器零锚后，唯一真实覆盖列 2 的行 2 必须被拦截")

    def test_6_light_tx_q99_and_anti_salami_slicing_guard(self) -> None:
        """R118：轻载高压网 (q75<0.12, q95<0.50 但 q99>=1.0) 及低压配网平滑连续重尾均不得触发香肠切片式深欠标定误杀。"""
        rng = np.random.default_rng(11801)
        # 1) 轻载高压主干网：q75~0.08, q95~0.35 但顶 2% 主干线达 1.2~10 p.u. (q99 >= 1.0)
        n_r = 1000
        w = np.full(n_r, 2.0)
        gid = np.full(n_r, 12, dtype=np.int32)
        z_est = np.concatenate([
            rng.uniform(0.01, 0.08, size=760),
            rng.uniform(0.08, 0.35, size=200),
            rng.uniform(1.10, 8.00, size=40),
        ])
        res = rng.normal(0.0, 0.002, size=n_r)
        # 30 条平滑连续低幅涂抹尾部 (rn ~ 0.06 ~ 0.25)
        res[:30] = np.linspace(0.045, 0.18, 30)
        s_ii = np.full(n_r, 0.92)
        lev = (1.0 - s_ii) / w
        rn = np.sqrt(w) * np.abs(res) / np.sqrt(s_ii)
        eff_t, thr_t = compute_adaptive_bad_threshold(
            3.0, n_r, normalized=rn, weights=w, group_ids=gid,
            rate_group_ids=(12,), residual=res, z_values=z_est + res, z_est=z_est, leverage=lev,
        )
        thr_vec = thr_t if thr_t is not None else np.full(n_r, eff_t)
        self.assertEqual(int(np.count_nonzero(rn[:30] > thr_vec[:30])), 0, "轻载高压网 q99>=1.0 不得误开深欠标定")

        # 2) 真实低压配网 (q75=0.005, q95=0.01, q99=0.02)，但出现连续衰减至背景的无断崖重尾
        z_lv = np.full(n_r, 0.005)
        res_lv = rng.normal(0.0, 0.0012, size=n_r)
        # 50 条几何平滑衰减尾 (0.11 -> 0.005)，相邻比值 ~1.06x，无任何真实自然断崖
        res_lv[:50] = np.geomspace(0.11, 0.005, 50)
        rn_lv = np.sqrt(w) * np.abs(res_lv) / np.sqrt(s_ii)
        eff_lv, thr_lv = compute_adaptive_bad_threshold(
            3.0, n_r, normalized=rn_lv, weights=w, group_ids=gid,
            rate_group_ids=(12,), residual=res_lv, z_values=z_lv + res_lv, z_est=z_lv, leverage=lev,
        )
        thr_lv_vec = thr_lv if thr_lv is not None else np.full(n_r, eff_lv)
        self.assertEqual(int(np.count_nonzero(rn_lv[:50] > thr_lv_vec[:50])), 0, "无断崖连续重尾严禁香肠切片放行 top 12")

        # 3) 真实低压配网出现 30 条高崖真粗差平台（k=30 处存在 >4x 陡峭自然断崖），必须正常放行本轮 top cap_deep_u
        n_lv2 = 2000
        gid2 = np.full(n_lv2, 12, dtype=np.int64)
        w2 = np.full(n_lv2, 2.0, dtype=np.float64)
        z_lv2 = np.full(n_lv2, 0.005, dtype=np.float64)
        res_lv2 = rng.normal(0.0, 0.0005, size=n_lv2)
        res_lv2[:30] = np.linspace(0.075, 0.13, 30)
        s_ii2 = np.full(n_lv2, 0.92, dtype=np.float64)
        lev2 = (1.0 - s_ii2) / w2
        rn_lv2 = np.sqrt(w2) * np.abs(res_lv2) / np.sqrt(s_ii2)
        eff_lv2, thr_lv2 = compute_adaptive_bad_threshold(
            3.0, n_lv2, normalized=rn_lv2, weights=w2, group_ids=gid2,
            rate_group_ids=(12,), residual=res_lv2, z_values=z_lv2 + res_lv2, z_est=z_lv2, leverage=lev2,
        )
        thr_lv2_vec = thr_lv2 if thr_lv2 is not None else np.full(n_lv2, eff_lv2)
        self.assertEqual(
            int(np.count_nonzero(rn_lv2[:30] > thr_lv2_vec[:30])),
            12,
            "真实多点粗差平台存在自然强断崖时必须放行本轮 cap_deep_u=12 条，确保配网满召回",
        )

    def test_7_parallel_converters_shared_kcl_rejects_fast_obs_certificate(self) -> None:
        """R118：并联换流器共享同一母线 KCL 平衡方程且缺乏直接量测时，快速覆盖证书必须返回 False。"""
        from secore.hybrid_electric_se import HybridElectricEstimatorMixin

        class _Bucket:
            def __init__(self, rows, jcol_p):
                self.rows = np.asarray(rows, dtype=np.int64)
                self.jcol_p = np.asarray(jcol_p, dtype=np.int64)

        class _Plan:
            def __init__(self, dcac_q_cols, coupled_q_rows, coupled_q_cols):
                self.dcac_p_dc = _Bucket([0, 1], [10, 13])
                self.dcac_p_ac = _Bucket([2, 3], [11, 14])
                self.dcac_q_ac = _Bucket(list(range(len(dcac_q_cols))), dcac_q_cols)
                self.coupled_dc_i_bal = None
                self.coupled_ac_p_bal = None
                self.coupled_ac_q_bal = _Bucket(coupled_q_rows, coupled_q_cols)

        class _DummyHyb(HybridElectricEstimatorMixin):
            def __init__(self, plan):
                self.hybrid_state_start = 10
                self.hybrid_n_state = 6
                self._active_hybrid_measurement_plan = plan

        # 场景 A：2 台并联换流器 (col 12, 15) 均无直接 Q_ac 量测且共享同一条母线平衡方程 row=100 -> 必须返回 False
        est_parallel_uncov = _DummyHyb(_Plan([], [100, 100], [12, 15]))
        self.assertFalse(
            est_parallel_uncov._hybrid_direct_state_coverage_ok(),
            "2 台无直测并联换流器共享同一母线 Q_BALANCE 时不可签发快速满秩证书",
        )

        # 场景 B：其中 1 台已有直接 Q_ac 量测 (col 12)，剩余 1 台 (col 15) 独占母线方程自由度 -> 返回 True
        est_one_direct = _DummyHyb(_Plan([12], [100, 100], [12, 15]))
        self.assertTrue(
            est_one_direct._hybrid_direct_state_coverage_ok(),
            "母线方程仅余 1 个未直测换流器未知数时可唯一消元满秩",
        )

        # 场景 C：2 台换流器接在不同母线方程 (row=100, row=101) -> 返回 True
        est_diff_bus = _DummyHyb(_Plan([], [100, 101], [12, 15]))
        self.assertTrue(
            est_diff_bus._hybrid_direct_state_coverage_ok(),
            "不同母线平衡方程各自覆盖 1 台换流器时应放行快速证书",
        )


if __name__ == "__main__":
    unittest.main()
