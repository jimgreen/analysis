"""第 63 轮 V17-V19 异常断面数学治本与流体多槽缓存专项回归测试。"""

from __future__ import annotations

import unittest
import numpy as np

from secore.se_math import (
    AndersonAccelerator,
    NielsenTrustRegionController,
    compute_adaptive_bad_threshold,
)
from secore.se_wls_solver import try_anderson_extrapolation_step


class TestRound63V19AnomalyMathFixes(unittest.TestCase):
    """覆盖半正态上尾一致性护栏、信赖域立方死区突破、阻尼 Anderson 回溯与流体多槽物理缓存。"""

    def test_underscaled_heavy_tail_rate_bucket_rejected(self) -> None:
        """上尾主体本身并未欠标定（MAD 坍缩 <=0.30 但连续 Q90/Q95 等价尺度 >0.30）必须拒绝下压门限，避免正常重尾误杀。"""
        rng = np.random.default_rng(2026)
        n = 500
        # 模拟跨量级交流率通道（60% 轻载拉低 MAD~0.08，40% 重载连续上尾使 Q90~0.62, sig_90~0.38 > 0.30，0 坏数据）
        light = np.abs(rng.normal(0.0, 0.04, size=300))
        heavy = np.abs(rng.normal(0.0, 0.55, size=200))
        norm_r = np.clip(np.concatenate([light, heavy]), 1.0e-4, 2.4)
        w = np.full(n, 2.0, dtype=np.float64)
        res = norm_r / np.sqrt(w)
        z_est = np.full(n, 2.0, dtype=np.float64)
        z_val = z_est + res
        gids = np.full(n, 12, dtype=np.int64)  # 交流功率率通道

        sc_thr, per_thr = compute_adaptive_bad_threshold(
            3.0,
            n,
            normalized=norm_r,
            weights=w,
            residual=res,
            group_ids=gids,
            z_values=z_val,
            z_est=z_est,
            leverage=np.full(n, 0.05, dtype=np.float64),
        )
        if per_thr is not None:
            self.assertTrue(
                bool(np.all(per_thr >= sc_thr - 1.0e-12)),
                f"连续上尾非欠标定桶不应下压门限: min(per_thr)={float(np.min(per_thr)):.4f} < sc_thr={sc_thr:.4f}",
            )

    def test_underscaled_true_homoscedastic_gaussian_still_detects_gross(self) -> None:
        """真正同方差欠标定高斯桶叠加孤峰坏数据时，仍须精准检出真坏数据且零误杀。"""
        rng = np.random.default_rng(42)
        n = 150
        norm_r = np.abs(rng.normal(0.0, 0.02, size=n))
        norm_r = np.maximum(norm_r, 1.0e-4)
        # 注入 2 条欠标定真坏数据（nr=2.5, 2.2，物理相对偏离 >50%）
        norm_r[0] = 2.50
        norm_r[1] = 2.20
        w = np.full(n, 10.0, dtype=np.float64)
        res = norm_r / np.sqrt(w)
        z_est = np.ones(n, dtype=np.float64)
        z_val = z_est - res
        gids = np.full(n, 11, dtype=np.int64)  # 电压势通道

        sc_thr, per_thr = compute_adaptive_bad_threshold(
            3.0,
            n,
            normalized=norm_r,
            weights=w,
            residual=res,
            group_ids=gids,
            z_values=z_val,
            z_est=z_est,
            leverage=np.full(n, 0.02, dtype=np.float64),
        )
        self.assertIsNotNone(per_thr)
        assert per_thr is not None
        self.assertGreater(norm_r[0], per_thr[0], "真坏数据 #0 应被欠标定门限检出")
        self.assertGreater(norm_r[1], per_thr[1], "真坏数据 #1 应被欠标定门限检出")
        self.assertEqual(int(np.count_nonzero(norm_r[2:] > per_thr[2:])), 0, "正常测点应 0 误杀")

    def test_nielsen_trust_region_breaks_cubic_deadzone(self) -> None:
        """连续 3 步良态满步落在 rho≈0.53 的三次方死区时，应主动减半阻尼打破停滞。"""
        ctrl = NielsenTrustRegionController()
        lam = 1.4e-4
        rhs = np.array([1.0, 1.0], dtype=np.float64)
        dx = np.array([0.1, 0.1], dtype=np.float64)
        diag_reg = np.array([10.0, 10.0], dtype=np.float64)
        # 构造 pred_drop = 0.5*(rhs·dx + lam * dx^T D dx) ≈ 0.100014，令 actual_drop = 0.53 * pred_drop
        pred_drop = 0.5 * (float(np.dot(rhs, dx)) + lam * float(np.dot(dx * dx, diag_reg)))
        act_drop = 0.53 * pred_drop

        lam1, rho1 = ctrl.update(lam, rhs, dx, act_drop, 1.0, half_obj=True, diag_reg=diag_reg)
        lam2, _ = ctrl.update(lam1, rhs, dx, act_drop, 1.0, half_obj=True, diag_reg=diag_reg)
        lam3, _ = ctrl.update(lam2, rhs, dx, act_drop, 1.0, half_obj=True, diag_reg=diag_reg)
        self.assertGreater(rho1, 0.50)
        self.assertLess(rho1, 0.60)
        self.assertLess(lam3, 0.60 * lam, f"第 3 步未打破立方死区: {lam} -> {lam1} -> {lam2} -> {lam3}")

        # 归零后以 1e-5 微阻尼反弹 2 次时，bounce_floor 应贴近 1e-5，严禁被硬抬 100 倍至 1e-3
        ctrl2 = NielsenTrustRegionController()
        ctrl2._just_zeroed = True
        ctrl2._last_safe_nonzero = 1e-5
        ctrl2.notify_damping_activated(1e-5, 10.0)
        ctrl2._just_zeroed = True
        ctrl2.notify_damping_activated(1e-5, 10.0)
        self.assertLessEqual(ctrl2.bounce_floor, 1e-4, f"微阻尼反弹不应误抬 bounce_floor 至 {ctrl2.bounce_floor}")

    def test_damped_anderson_backtracking_accepts_half_step(self) -> None:
        """弯曲谷中满步 Anderson 外推过冲时，0.5 阻尼折半试探应成功采纳并避免清空窗口。"""
        aa = AndersonAccelerator(m=3, min_slow_streak=2)
        # 注入 3 步缓慢收敛历史，使第 3 步提出外推点 x_prop = [1.0, 0.0]（假设满步跳远过冲）
        pts = [
            (np.array([0.0, 0.0]), np.array([0.10, 0.0])),
            (np.array([0.10, 0.0]), np.array([0.19, 0.0])),
            (np.array([0.19, 0.0]), np.array([0.271, 0.0])),
        ]
        # 构造先降后升的目标：极小点在 x=0.60，x=0.271 处 f=(0.271-0.6)^2=0.108，
        # 外推满步到 x≈1.0 处 f=(1.0-0.6)^2=0.160 > 0.108（过冲拒绝），
        # 但 0.5 折半步到 x≈0.635 处 f≈0.0012 << 0.108（严格下降采纳）！
        def obj_fn(x: np.ndarray) -> float:
            return float((x[0] - 0.60) ** 2 + x[1] ** 2)

        res = None
        for xp, xc in pts:
            res = try_anderson_extrapolation_step(
                aa,
                xp,
                xc,
                cur_objective=obj_fn(xc),
                step_ratio=0.90,
                damping=1e-4,
                eval_obj_fn=obj_fn,
                allow_propose=True,
            )
        self.assertIsNotNone(res, "0.5 阻尼 Anderson 回溯应成功采纳外推点")
        assert res is not None
        x_acc, obj_acc = res
        self.assertLess(obj_acc, obj_fn(pts[-1][1]) * 0.2, f"阻尼外推应大幅降低目标函数: x={x_acc}, obj={obj_acc}")

    def test_fluid_multislot_jac_cache_and_phys_cache_equivalence(self) -> None:
        """流体多槽雅可比缓存与同状态物理内核复用必须与无缓存现算数值严格一致且无抖动。"""
        import tempfile
        from pathlib import Path
        from algorithm_parameters import StateEstimationParameters
        from model.heat_model import load_heat_network_from_e_file
        from model.meas_model import Measurement
        from secore.heat_se import HeatStateEstimator

        e_text = "\n".join(
            [
                "<HeatNode::heat>",
                "@ idx name type p_min p_max",
                "# 1 hn1 1 0.1 2.0",
                "# 2 hn2 2 0.1 2.0",
                "# 3 hn3 2 0.1 2.0",
                "</HeatNode::heat>",
                "<HeatPipe::heat>",
                "@ idx name i_node j_node length diameter roughness heat_transfer_coeff",
                "# 1 hp12 1 2 500 0.2 0.0001 0.2",
                "# 2 hp23 2 3 500 0.2 0.0001 0.2",
                "</HeatPipe::heat>",
                "<HeatSource::heat>",
                "@ idx name node p_set t_supply",
                "# 1 hs1 1 0.8 90.0",
                "</HeatSource::heat>",
                "<HeatLoad::heat>",
                "@ idx name node heat_load t_return",
                "# 1 hl3 3 0.5 50.0",
                "</HeatLoad::heat>",
            ]
        )
        with tempfile.TemporaryDirectory() as td:
            ep = Path(td) / "tiny_heat.e"
            ep.write_text(e_text, encoding="utf-8")
            net = load_heat_network_from_e_file(str(ep))
        meas_list = [
            Measurement(idx=1, name="m1", device_type="HeatNode", device_name="hn1", meas_type="PRESSURE", weight=10.0, valid=1, value=0.8),
            Measurement(idx=2, name="m2", device_type="HeatNode", device_name="hn2", meas_type="PRESSURE", weight=10.0, valid=1, value=0.75),
            Measurement(idx=3, name="m3", device_type="HeatNode", device_name="hn3", meas_type="PRESSURE", weight=10.0, valid=1, value=0.70),
            Measurement(idx=4, name="m4", device_type="HeatPipe", device_name="hp12", meas_type="FLOW", weight=5.0, valid=1, value=2.5),
            Measurement(idx=5, name="m5", device_type="HeatSource", device_name="hs1", meas_type="FLOW", weight=5.0, valid=1, value=2.5),
            Measurement(idx=6, name="m6", device_type="HeatSource", device_name="hs1", meas_type="HEAT", weight=5.0, valid=1, value=0.5),
            Measurement(idx=7, name="m7", device_type="HeatNode", device_name="hn1", meas_type="T_SUPPLY", weight=5.0, valid=1, value=90.0),
            Measurement(idx=8, name="m8", device_type="HeatNode", device_name="hn3", meas_type="T_RETURN", weight=5.0, valid=1, value=50.0),
        ]
        params = StateEstimationParameters(
            tol=1e-6,
            max_iter=50,
            diff_step=1e-6,
            flat_start=True,
            bad_threshold=3.0,
            max_remove=10,
            targeted_pseudo_measurement_max=2000,
            targeted_pseudo_measurement_redundancy_ratio=0.05,
            targeted_pseudo_measurement_step=20,
            voltage_floor=0.5,
            min_current_voltage=0.1,
            power_flow_tol=1e-8,
            power_flow_max_iter=50,
            power_flow_min_voltage=0.5,
        )
        est = HeatStateEstimator(net, measurements=meas_list, parameters=params)
        est.prepare()
        x = est.initial_state()
        full_m = est.active_measurements
        sub_m = list(full_m[:3])

        # 交替调用全量与子集（模拟多能全量 + 端点交替）
        v_full_1 = est.evaluate(x)
        v_sub_1 = est.evaluate(x, sub_m)
        j_full_1 = est.jacobian_sparse(x)
        j_sub_1 = est.jacobian_sparse(x, sub_m)
        # 第二轮再交替（命中多槽 CSR 缓存 + 物理状态缓存）
        v_full_2 = est.evaluate(x)
        v_sub_2 = est.evaluate(x, sub_m)
        j_full_2 = est.jacobian_sparse(x)
        j_sub_2 = est.jacobian_sparse(x, sub_m)

        self.assertTrue(np.allclose(v_full_1, v_full_2, rtol=0.0, atol=1e-14))
        self.assertTrue(np.allclose(v_sub_1, v_sub_2, rtol=0.0, atol=1e-14))
        diff_full = j_full_1 - j_full_2
        diff_sub = j_sub_1 - j_sub_2
        self.assertLess(float(np.max(np.abs(diff_full.data))) if diff_full.nnz else 0.0, 1e-14)
        self.assertLess(float(np.max(np.abs(diff_sub.data))) if diff_sub.nnz else 0.0, 1e-14)
        caches = getattr(est, "_fluid_jac_csr_caches", {})
        self.assertGreaterEqual(len(caches), 2, "全量与端点雅可比应独立分槽缓存，不得互相覆写")


if __name__ == "__main__":
    unittest.main()
