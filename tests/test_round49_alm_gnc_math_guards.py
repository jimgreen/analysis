#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 49 轮全量 4,000 断面体检后举一反三数学修复专项单元测试。

覆盖：
1. `run_equilibrated_alm_manifold_projection` 在温和等式违背 (init_eq_err <= 1e-2) 下
   废除 +1e12 无界放行，拒绝将非等式真实目标（如冻结热平衡）撕裂百倍的破坏性投影步；
2. `run_initial_robust_warmup_stage` 电侧 GNC 终态驻点性硬门控（严禁采纳 max_correction > 0.15
   的未收敛 GNC 半成品状态）；
3. `run_initial_robust_warmup_stage` 规模无关健康判据与 Huber 盆地恶化稳健证伪守卫
   （大网 2,000+ 量测存在 >15 条真坏数据时不误判整网崩盘，且严禁将未证伪且 WLS 目标暴涨 60x
   的 Huber 劣化态覆写回健康初解）；
4. 真实基准回归（若 D:\\codex\\se_benchmarks 存在）：steam_gaslib135_135 [sc3/ext_meas_4]
   与 dhn_5g_mm_221 [sc3/ext_meas_4] 的终端投影零核爆（J/dof < 2.0 且 100% 收敛）。
"""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.sparse import csr_matrix

from algorithm_parameters import StateEstimationParameters
from secore.hybrid_se import HybridStateEstimator
from secore.se_bdr_engine import run_initial_robust_warmup_stage
from secore.se_math import run_equilibrated_alm_manifold_projection


class TestRound49AlmAndGncMathGuards(unittest.TestCase):
    """验证第 49 轮 ALM 滤子防爆与电侧 GNC/Huber 驻点与非退化守卫。"""

    def test_alm_filter_rejects_thermal_explosion_on_mild_eq_violation(self) -> None:
        """温和等式违背 (init_eq_err=1e-3) 下，若满足等式会撕裂非等式目标 1,000 倍，滤子必须拒绝破坏性更新。"""
        # 2 个状态：x[0] 控制等式残差，x[1] 与非等式物理目标强耦合；
        # 当 x[0] 移至 0 闭合 1e-3 的微弱等式违背时，模拟热平衡开关/迎风翻转产生 2000 级残差核爆。
        x0 = np.array([1.0e-3, 0.0], dtype=np.float64)
        z = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        w = np.array([1.0e6, 1.0, 1.0], dtype=np.float64)  # row 0 为紧等式，row 1/2 为非等式热平衡/量测
        eq_rows = np.array([0], dtype=np.int64)

        def eval_fn(x: np.ndarray):
            # 只要 x[0] 离开初点向 0 移动即发生 500 级跳崖（模拟冻结热平衡迎风翻转核爆）
            thermal_jump = 500.0 if abs(float(x[0])) < 9.99999e-4 else 0.5
            ze = np.array([float(x[0]), thermal_jump + float(x[1]), float(x[1])], dtype=np.float64)
            return ze, z - ze

        def jac_fn(x: np.ndarray):
            # 雅可比中行 1 对 x[0] 导数为 0（模拟 sub_tbal_mask 冻结热力交叉导数）
            return csr_matrix(np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]], dtype=np.float64))

        ze0, r0 = eval_fn(x0)
        obj0 = float(np.dot(w[1:], r0[1:] * r0[1:]))
        x_p, ze_p, r_p, did_p, _ = run_equilibrated_alm_manifold_projection(
            x0,
            ze0,
            r0,
            w,
            eq_rows,
            evaluate_fn=eval_fn,
            jacobian_fn=jac_fn,
            eq_scales=np.array([1.0], dtype=np.float64),
            state_scales=np.array([1.0, 1.0], dtype=np.float64),
            tol_eq=1.0e-6,
            gamma=5.0e3,
            max_outer=4,
            max_inner=3,
        )
        obj_non_eq = float(np.dot(w[1:], r_p[1:] * r_p[1:]))
        self.assertFalse(did_p, "导致非等式热平衡 1000 倍核爆的 ALM 步必须被滤子拒绝")
        self.assertLessEqual(obj_non_eq, obj0 + 1.0)
        self.assertTrue(np.allclose(x_p, x0))

    def test_electric_gnc_rejects_unsettled_large_max_dx_state(self) -> None:
        """电侧异构 GNC 末轮若仍处于未收敛剧烈步长态 (max_correction=0.88 > 0.15)，严禁采纳覆写健康初解。"""
        n_m = 40
        n_s = 10
        x0 = np.ones(n_s, dtype=np.float64)
        # 构造异构权重（含 >=16x 跨度）与多点冲突触发 detect_hetero_weight_dominance_anomaly
        w = np.full(n_m, 2.0, dtype=np.float64)
        w[:8] = 200.0
        g_ids = np.full(n_m, 12, dtype=np.int64)
        is_pseudo = np.zeros(n_m, dtype=bool)
        z_base = np.zeros(n_m, dtype=np.float64)

        r_init = np.full(n_m, 1.5, dtype=np.float64)
        r_init[:6] = 2.0
        res_init = SimpleNamespace(
            x=x0.copy(),
            z_est=-r_init.copy(),
            residual=r_init.copy(),
            H=csr_matrix((n_m, n_s)),
            objective=0.5 * float(np.dot(w, r_init * r_init)),
            converged=True,  # 用 converged=True 仅测试 GNC 段门控而不落入后续 Huber
            iterations=10,
            max_correction=1.0e-3,
            _coarse_stopped=False,
        )

        # 伪造一个中位残差看似很低但 max_correction=0.884（未收敛）的 GNC 试探返回
        r_gnc = np.full(n_m, 0.05, dtype=np.float64)
        r_gnc[0] = 20.0
        x_gnc = x0.copy() + 0.05

        def est_weighted(x_seed, w_ov, m_cap, loc_aat):
            return SimpleNamespace(
                x=x_gnc.copy(),
                z_est=-r_gnc.copy(),
                residual=r_gnc.copy(),
                converged=False,
                max_correction=0.884,
                objective=0.5 * float(np.dot(w_ov, r_gnc * r_gnc)),
            )

        def eval_fn(x, out):
            out[:] = 0.0

        def res_fn(ze, out):
            out[:] = z_base - ze

        new_res, new_x0, items = run_initial_robust_warmup_stage(
            res_init,
            x0,
            evaluate_fn=eval_fn,
            residual_fn=res_fn,
            jacobian_fn=lambda x: csr_matrix((n_m, n_s)),
            estimate_warm_fn=lambda xs: res_init,
            make_bad_item_fn=lambda idx, r, sc, ze: (idx, r, sc),
            base_weights=w,
            base_is_pseudo=is_pseudo,
            base_z=z_base,
            group_ids=g_ids,
            v_cols=np.arange(n_s, dtype=np.intp),
            a_cols=np.empty(0, dtype=np.intp),
            v_min=0.5,
            v_max=1.5,
            threshold=4.0,
            base_threshold=4.0,
            max_iter=50,
            n_state=n_s,
            max_remove=20,
            estimate_weighted_fn=est_weighted,
        )
        self.assertIsNone(items, "未收敛 (max_dx=0.884) 的 GNC 试探态严禁生成首轮强删清单")
        self.assertIs(new_res, res_init)
        self.assertTrue(np.allclose(new_x0, x0))

    def test_electric_gnc_allows_rescue_when_wls_diverged(self) -> None:
        """当原 WLS 自身已发散 (max_correction=2.26) 时，即使 GNC 末轮局部孤立自由度仍有抖动，仍须采纳压降残差的 GNC 救命解。"""
        n_m = 40
        n_s = 10
        x0 = np.ones(n_s, dtype=np.float64)
        w = np.full(n_m, 2.0, dtype=np.float64)
        w[:8] = 200.0
        g_ids = np.full(n_m, 12, dtype=np.int64)
        is_pseudo = np.zeros(n_m, dtype=bool)
        z_base = np.zeros(n_m, dtype=np.float64)

        r_init = np.full(n_m, 5.0, dtype=np.float64)
        r_init[:4] = 0.02
        res_init = SimpleNamespace(
            x=x0.copy(),
            z_est=-r_init.copy(),
            residual=r_init.copy(),
            H=csr_matrix((n_m, n_s)),
            objective=0.5 * float(np.dot(w, r_init * r_init)),
            converged=False,
            iterations=28,
            max_correction=2.26,  # 原 WLS 严重发散
            _coarse_stopped=False,
        )

        r_gnc = np.full(n_m, 0.05, dtype=np.float64)
        r_gnc[:4] = 25.0
        x_gnc = x0.copy() + 0.02

        def est_weighted(x_seed, w_ov, m_cap, loc_aat):
            return SimpleNamespace(
                x=x_gnc.copy(),
                z_est=-r_gnc.copy(),
                residual=r_gnc.copy(),
                converged=False,
                max_correction=2.33,
                objective=0.5 * float(np.dot(w_ov, r_gnc * r_gnc)),
            )

        _, _, items = run_initial_robust_warmup_stage(
            res_init,
            x0,
            evaluate_fn=lambda x, out: out.__setitem__(slice(None), 0.0),
            residual_fn=lambda ze, out: out.__setitem__(slice(None), z_base - ze),
            jacobian_fn=lambda x: csr_matrix((n_m, n_s)),
            estimate_warm_fn=lambda xs: res_init,
            make_bad_item_fn=lambda idx, r, sc, ze: (idx, r, sc),
            base_weights=w,
            base_is_pseudo=is_pseudo,
            base_z=z_base,
            group_ids=g_ids,
            v_cols=np.arange(n_s, dtype=np.intp),
            a_cols=np.empty(0, dtype=np.intp),
            v_min=0.5,
            v_max=1.5,
            threshold=4.0,
            base_threshold=4.0,
            max_iter=50,
            n_state=n_s,
            max_remove=20,
            estimate_weighted_fn=est_weighted,
        )
        self.assertIsNotNone(items, "原 WLS 发散时必须采纳压降残差的 GNC 救命解")
        self.assertGreaterEqual(len(items), 4)

    def test_scale_invariant_health_check_and_huber_degradation_guard(self) -> None:
        """大网存在 25 条真坏数据（占比 1.25% < 5%）且首轮 iter_capped 健康时，必须走短程续算而非被 15 条硬门控送去劣化 Huber。"""
        n_m = 2000
        n_s = 100
        x0 = np.ones(n_s, dtype=np.float64)
        w = np.full(n_m, 10.0, dtype=np.float64)
        is_pseudo = np.zeros(n_m, dtype=bool)
        z_base = np.zeros(n_m, dtype=np.float64)

        r_init = np.full(n_m, 0.05, dtype=np.float64)  # 正常背景 u ≈ 0.16
        r_init[:25] = 10.0  # 25 条真坏数据 (u ≈ 31.6 > 16)，但占比仅 1.25%
        res_init = SimpleNamespace(
            x=x0.copy(),
            z_est=-r_init.copy(),
            residual=r_init.copy(),
            H=csr_matrix((n_m, n_s)),
            objective=0.5 * float(np.dot(w, r_init * r_init)),
            converged=False,
            iterations=21,
            max_correction=5.0e-3,
            _iter_capped=True,
            _coarse_stopped=False,
        )

        cont_called = {"n": 0}

        def cont_fn(x_cont):
            cont_called["n"] += 1
            return SimpleNamespace(
                x=x_cont.copy(),
                z_est=-r_init.copy(),
                residual=r_init.copy(),
                H=csr_matrix((n_m, n_s)),
                objective=res_init.objective * 0.99,
                converged=True,
                iterations=5,
                max_correction=1.0e-9,
                _iter_capped=False,
                _coarse_stopped=False,
            )

        def eval_fn(x, out):
            out[:] = 0.0

        def res_fn(ze, out):
            out[:] = z_base - ze

        new_res, _, items = run_initial_robust_warmup_stage(
            res_init,
            x0,
            evaluate_fn=eval_fn,
            residual_fn=res_fn,
            jacobian_fn=lambda x: csr_matrix((n_m, n_s)),
            estimate_warm_fn=lambda xs: res_init,
            make_bad_item_fn=lambda idx, r, sc, ze: (idx, r, sc),
            base_weights=w,
            base_is_pseudo=is_pseudo,
            base_z=z_base,
            group_ids=None,
            v_cols=np.arange(n_s, dtype=np.intp),
            a_cols=np.empty(0, dtype=np.intp),
            v_min=0.5,
            v_max=1.5,
            threshold=4.0,
            base_threshold=4.0,
            max_iter=50,
            n_state=n_s,
            max_remove=50,
            continue_healthy_fn=cont_fn,
        )
        self.assertEqual(cont_called["n"], 1, "大网健康初解在 25 条真坏数据（1.25%）下应优先走 continue_healthy_fn")
        self.assertTrue(new_res.converged)
        self.assertIsNone(items)

    def test_real_benchmark_heat_steam_terminal_projection_no_explosion(self) -> None:
        """实测基准库 steam_gaslib135_135 [sc3] 与 dhn_5g_mm_221 [sc3] 终端投影零目标核爆回归。"""
        bench = Path(r"D:\codex\se_benchmarks")
        targets = [
            ("steam_net/steam_gaslib135_135/scenarios/sc3_n1_contingency", 2.0),
            ("heat_net/dhn_5g_mm_221/scenarios/sc3_n1_contingency", 2.0),
        ]
        params = StateEstimationParameters(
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
        ran = 0
        for rel, max_jdof in targets:
            cdir = bench / rel
            if not (cdir / "model.e").exists() or not (cdir / "model.meas_4").exists():
                continue
            ran += 1
            se = HybridStateEstimator(str(cdir / "model.e"), str(cdir / "model.meas_4"), parameters=params)
            res, rm = se.estimate_with_bad_data_removal(verbose=False)
            self.assertTrue(res.converged, f"{rel} 必须收敛")
            dof = max(1, int(res.residual.size) - len(rm) - int(res.x.size))
            jdof = (2.0 * float(res.objective)) / dof
            self.assertTrue(math.isfinite(jdof) and jdof < max_jdof, f"{rel} J/dof={jdof:.3f} 不得超过 {max_jdof}")
        if ran == 0:
            self.skipTest("未检测到本地 D:\\codex\\se_benchmarks 基准目录")


if __name__ == "__main__":
    unittest.main()
