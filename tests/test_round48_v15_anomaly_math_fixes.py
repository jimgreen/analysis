"""第 48 轮 V15 全量异常样本举一反三系统级数学修复专项回归测试。

覆盖本轮 3 大通用数学修复机制：
1. 终端守恒流形投影 `preserve_existing=False` 重冻掩码防跳崖核爆（4 处同源原子回滚 + 总目标防爆守卫）；
2. 势变量桶（PRESSURE/V/T）欠标定下穿物理显著性安全护栏（阻断 `<16%` 亚标称正常/轻扰点误杀，保留极端粗差检出）；
3. 流体单域与多能耦合通用异构高权杠杆霸权去等权化 GNC 红降显影与无副作用事务接口。
"""

from __future__ import annotations

import inspect
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from algorithm_parameters import StateEstimationParameters
from secore.fluid_se import FluidStateEstimator
from secore.hybrid_se import HybridStateEstimator
from secore.se_bdr_engine import (
    detect_general_hetero_weight_dominance_anomaly,
    run_general_hetero_dominance_gnc_screen,
)
from secore.se_math import compute_adaptive_bad_threshold

BENCH = Path(r"D:\codex\se_benchmarks")


def _strict_params() -> StateEstimationParameters:
    return StateEstimationParameters(
        tol=1e-8,
        max_iter=200,
        diff_step=1e-6,
        flat_start=True,
        bad_threshold=4.0,
        max_remove=100,
        max_remove_per_round=10,
        targeted_pseudo_measurement_max=2000,
        targeted_pseudo_measurement_redundancy_ratio=0.0,
        targeted_pseudo_measurement_step=10,
        voltage_floor=0.1,
        min_current_voltage=1e-3,
        power_flow_tol=1e-8,
        power_flow_max_iter=60,
        power_flow_min_voltage=0.1,
        enable_measurement_prefilter=True,
    )


class TestRound48V15AnomalyMathFixes(unittest.TestCase):
    def test_terminal_projection_refreeze_cliff_guard_present_in_all_four_sites(self) -> None:
        """全部 4 处 preserve_existing=False 终端重冻掩码均须具备跳崖/零注入撕裂原子回滚守卫。"""
        for fn in (
            FluidStateEstimator.estimate,
            FluidStateEstimator._apply_terminal_conservation_projection,
            HybridStateEstimator._estimate_multi_energy,
            HybridStateEstimator._apply_multi_energy_terminal_projection,
        ):
            src = inspect.getsource(fn)
            self.assertIn("preserve_existing=False", src)
            self.assertIn("restore_runtime_state", src)

    def test_potential_bucket_underscaled_physical_rel_guard_blocks_subnominal_fp(self) -> None:
        """势变量桶欠标定时，相对偏离 <16% 的亚标称尾点严禁下穿 tau_base，而 >=30% 极端孤峰照常检出。"""
        rng = np.random.default_rng(20261212)
        n = 120
        w = np.full(n, 10.0, dtype=np.float64)
        z_est = np.full(n, 10.0, dtype=np.float64)
        # 构造极度欠标定势变量背景（真实噪声 ~0.005 bar，u ~ 0.015）
        res = rng.normal(0.0, 0.005, size=n)
        # 注入 5 条相对偏离 10%~13% 且标称 u ∈ [3.16, 3.85] < 4.0 的亚标称轻扰点
        res[:5] = np.array([1.00, -1.05, 1.10, -1.15, 1.20], dtype=np.float64)
        z_val = z_est + res
        norm = np.sqrt(w) * np.abs(res)
        groups = np.full(n, 1, dtype=np.int64)  # 势变量组 1 (PRESSURE)

        t_sc, thr = compute_adaptive_bad_threshold(
            4.0,
            n,
            normalized=norm,
            weights=w,
            residual=res,
            active_mask=np.ones(n, dtype=bool),
            protected_mask=np.zeros(n, dtype=bool),
            group_ids=groups,
            z_values=z_val,
            z_est=z_est,
            potential_group_ids=(1,),
            rate_group_ids=(2,),
            converged=True,
        )
        thr_arr = (
            np.full(n, float(t_sc), dtype=np.float64)
            if thr is None
            else np.broadcast_to(np.asarray(thr, dtype=np.float64), (n,))
        )
        # 5 条相对偏离 10%~12% 的亚标称点全部被安全保护在标称 4.0 门限之内
        self.assertTrue(np.all(norm[:5] <= thr_arr[:5]))

        # 再测试存在真实物理大粗差（压力从 10 bar 跌至 2 bar，相对偏离 80%，但权重标小 w=0.05 致 nr=1.79 < 4.0）
        w_ext = np.full(n, 0.05, dtype=np.float64)
        res_ext = rng.normal(0.0, 0.02, size=n)
        res_ext[0] = -8.0
        z_val_ext = z_est + res_ext
        norm_ext = np.sqrt(w_ext) * np.abs(res_ext)
        t_sc_ext, thr_ext = compute_adaptive_bad_threshold(
            4.0,
            n,
            normalized=norm_ext,
            weights=w_ext,
            residual=res_ext,
            active_mask=np.ones(n, dtype=bool),
            protected_mask=np.zeros(n, dtype=bool),
            group_ids=groups,
            z_values=z_val_ext,
            z_est=z_est,
            potential_group_ids=(1,),
            rate_group_ids=(2,),
            converged=True,
        )
        self.assertIsNotNone(thr_ext)
        thr_ext_arr = np.broadcast_to(np.asarray(thr_ext, dtype=np.float64), (n,))
        self.assertGreater(float(norm_ext[0]), float(thr_ext_arr[0]))

    def test_general_hetero_dominance_gnc_screen_exposes_high_weight_bully_and_is_side_effect_free(self) -> None:
        """100x 异构高权霸主拉偏全组时，GNC 显影须精准检出霸主排首位且事务快照零副作用；洁净态直返 None。"""
        n = 16
        w = np.full(n, 10.0, dtype=np.float64)
        w[0] = 1000.0  # 单条 100x 异构高权霸主
        prot = np.zeros(n, dtype=bool)
        groups = np.full(n, 1, dtype=np.int64)
        z = np.full(n, 10.0, dtype=np.float64)
        z[0] = 3.0  # 真凶：偏离 7 bar (221σ)

        # 纯 WLS 被霸主暴力拉偏至 x_wls ≈ 3.91
        x_wls = float(np.dot(w, z) / np.sum(w))
        r_wls = z - x_wls
        init_res = SimpleNamespace(
            converged=True,
            x=np.array([x_wls], dtype=np.float64),
            z_est=np.full(n, x_wls, dtype=np.float64),
            residual=r_wls,
            objective=float(0.5 * np.dot(w, r_wls * r_wls)),
        )

        # 1) 异构冲突检测必触发
        trig, hi_m = detect_general_hetero_weight_dominance_anomaly(
            r_wls, w, prot, groups, 4.0, converged=True, objective=init_res.objective, dof=n - 1
        )
        self.assertTrue(trig)
        self.assertTrue(bool(hi_m[0]))
        self.assertEqual(int(np.count_nonzero(hi_m)), 1)

        # 2) GNC 显影必把霸主行 0 排在首位，且 finally 严格恢复快照
        state_box = {"token": "clean_orig"}

        def _snap():
            return state_box["token"]

        def _restore(s):
            state_box["token"] = s

        def _est_w(x_s, w_ov, _cap):
            state_box["token"] = "mutated_during_gnc"
            xv = float(np.dot(w_ov, z) / max(float(np.sum(w_ov)), 1e-12))
            rv = z - xv
            return SimpleNamespace(
                converged=True,
                x=np.array([xv], dtype=np.float64),
                z_est=np.full(n, xv, dtype=np.float64),
                residual=rv,
                objective=float(0.5 * np.dot(w_ov, rv * rv)),
            )

        out = run_general_hetero_dominance_gnc_screen(
            init_res,
            np.array([10.0], dtype=np.float64),
            base_weights=w,
            protected_mask=prot,
            group_ids=groups,
            base_z=z,
            threshold=4.0,
            dof=n - 1,
            estimate_weighted_fn=_est_w,
            snapshot_fn=_snap,
            restore_fn=_restore,
        )
        self.assertEqual(state_box["token"], "clean_orig")
        self.assertIsNotNone(out)
        x_dom, _, _, cand_rows, _ = out
        self.assertAlmostEqual(float(x_dom[0]), 10.0, delta=0.25)
        self.assertEqual(int(cand_rows[0]), 0)

        # 3) 洁净无冲突态微秒级直返 None
        clean_res = SimpleNamespace(
            converged=True,
            x=np.array([10.0], dtype=np.float64),
            z_est=np.full(n, 10.0, dtype=np.float64),
            residual=np.zeros(n, dtype=np.float64),
            objective=0.0,
        )
        self.assertIsNone(
            run_general_hetero_dominance_gnc_screen(
                clean_res,
                np.array([10.0], dtype=np.float64),
                base_weights=w,
                protected_mask=prot,
                group_ids=groups,
                base_z=np.full(n, 10.0, dtype=np.float64),
                threshold=4.0,
                dof=n - 1,
                estimate_weighted_fn=_est_w,
                snapshot_fn=_snap,
                restore_fn=_restore,
            )
        )

    @unittest.skipUnless(BENCH.exists(), "se_benchmarks 目录不存在，跳过基准回归用例")
    def test_benchmark_regressions_v15_hard_samples(self) -> None:
        """验证 4 项 V15 核心顽疾基准断面 100% 收敛且无目标核爆/亚标称误杀。"""
        params = _strict_params()
        checks = [
            ("gas_net/gaslib_24/scenarios/sc1_heavy_load", "model.meas_4", 1.0, 4),
            ("gas_net/gasmodels_a1/scenarios/sc3_n1_contingency", "model.meas_4", 1.0, 2),
            ("water_net/bwsn_net1_129", "model.meas_5", 1.0, 2),
            ("heat_net/opendhn_verbier_1352/scenarios/sc3_n1_contingency", "model.meas_4", 2.0, 60),
        ]
        for rel, mf, max_jdof, max_rm in checks:
            cdir = BENCH / rel
            if not (cdir / "model.e").exists():
                continue
            est = HybridStateEstimator(str(cdir / "model.e"), str(cdir / mf), parameters=params)
            res, rm = est.estimate_with_bad_data_removal(verbose=False)
            self.assertTrue(res.converged, msg=f"{rel} 未收敛")
            dof = max(1, int(res.residual.size) - len(rm) - int(res.x.size))
            jdof = (2.0 * float(res.objective)) / dof
            self.assertLessEqual(jdof, max_jdof, msg=f"{rel} J/dof={jdof:.2f} > {max_jdof}")
            self.assertLessEqual(len(rm), max_rm, msg=f"{rel} rm={len(rm)} > {max_rm}")


if __name__ == "__main__":
    unittest.main()
