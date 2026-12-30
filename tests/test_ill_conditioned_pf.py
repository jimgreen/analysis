# -*- coding: utf-8 -*-
"""交直流混联畸形电网与畸形潮流 ESPR-Newton 高可靠算法单元测试与回归测试。"""

from __future__ import annotations

import inspect
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.sparse import csc_matrix

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from algorithm_parameters import PowerFlowParameters
from lfcore.ac_lf import ACPowerFlowCalc
from lfcore.dc_lf import DCPowerFlowCalc
from lfcore.hybrid_lf import HybridPowerFlowCalc
from lfcore.ill_conditioned_solver import (
    ESPRConfig,
    SquareFreeAugmentedSolver,
    restore_hybrid_feasibility_min_cost,
    ruiz_equilibrate_csc,
    screen_hybrid_solvability,
)


LF_PARAMS = PowerFlowParameters(tol=1e-8, max_iter=50, min_voltage=0.05, divergence_threshold=1e6)


def _write_hybrid_case(
    out_dir: Path,
    name: str,
    *,
    ac_nodes: int = 12,
    dc_nodes: int = 6,
    rx_mult: float = 1.0,
    load_scale: float = 1.0,
    dc_load_scale: float = 1.0,
    shift_deg: float = 0.0,
    tap: float = 1.0,
    extreme_z_ratio: bool = False,
    neg_reactance: bool = False,
    zero_switch: bool = False,
    poor_init: bool = False,
    dcac_p_set: float = 0.4,
    dc_r_scale: float = 1.0,
) -> Path:
    """构造可参数化的交直流混联测试算例（支持高 R/X、长短线、负电抗、移相、零阻抗、重载、恶劣初值）。"""
    lines = [
        "<Model>",
        "@ p_base u_unit p_unit i_unit",
        "# 100.0 kV MW kA",
        "</Model>",
        "<ACNode>",
        "@ idx name vbase voltage angle isl run_stat",
    ]
    for i in range(1, ac_nodes + 1):
        v0 = 110.0
        a0 = 0.0
        if poor_init and i > 1:
            v0 = 110.0 * (0.58 + 0.08 * ((i % 3) - 1))
            a0 = -28.0 if (i % 2 == 0) else 22.0
        lines.append(f"# {i} ac_{i} 110.0 {v0:.4f} {a0:.4f} 1 1")
    lines.append("</ACNode>")

    # 交流支路（主链 + 弱环网）
    lines += ["<ACBranch>", "@ idx name i_node j_node r x b run_stat"]
    br_idx = 0
    for i in range(1, ac_nodes):
        if zero_switch and i == 2:
            continue
        br_idx += 1
        r_val = 0.012 * rx_mult
        x_val = 0.045
        if extreme_z_ratio:
            if i == 3:
                r_val, x_val = 2.0e-4, 4.0e-4  # 极短线路（高于 zero_impedance_threshold=1e-4）
            elif i == 4:
                r_val, x_val = 0.35 * rx_mult, 0.85  # 长重阻抗线路
        if neg_reactance and i == 5:
            x_val = -0.025  # 串补等值负电抗
        lines.append(f"# {br_idx} acbr_{br_idx} {i} {i + 1} {r_val:.6f} {x_val:.6f} 0.004 1")
    # 添加一条闭合环路（或移相器）
    if abs(shift_deg) < 1e-9 and abs(tap - 1.0) < 1e-9:
        br_idx += 1
        lines.append(f"# {br_idx} acbr_loop 2 {ac_nodes} {0.02 * rx_mult:.6f} 0.08 0.004 1")
    lines.append("</ACBranch>")

    if abs(shift_deg) >= 1e-9 or abs(tap - 1.0) >= 1e-9:
        lines += [
            "<ACTransformer>",
            "@ idx name i_node j_node r x gt bt tap shift run_stat",
            f"# 1 xf_1 2 {ac_nodes} {0.006 * rx_mult:.6f} 0.05 0.0 0.0 {tap:.4f} {shift_deg:.4f} 1",
            "</ACTransformer>",
        ]

    if zero_switch:
        lines += [
            "<ACZeroBranch>",
            "@ idx name i_node j_node run_stat",
            "# 1 zb_ac_1 2 3 1",
            "</ACZeroBranch>",
        ]

    lines += [
        "<ACGenerator>",
        "@ idx name node control_type p_set q_set v_set alpha run_stat",
        "# 1 acgen_1 1 SLACK 0.0 0.0 112.0 1.0 1",
        f"# 2 acgen_2 {ac_nodes // 2} PV {25.0 * load_scale:.3f} 0.0 110.5 1.0 1",
        "</ACGenerator>",
        "<ACLoad>",
        "@ idx name node pbase pv0 pv1 pv2 qbase qv0 qv1 qv2 run_stat",
    ]
    l_idx = 0
    for i in range(2, ac_nodes + 1):
        if i == ac_nodes // 2:
            continue
        l_idx += 1
        lines.append(
            f"# {l_idx} acload_{l_idx} {i} {8.0 * load_scale:.4f} 1.0 0.0 0.0 {3.2 * load_scale:.4f} 1.0 0.0 0.0 1"
        )
    lines.append("</ACLoad>")

    # 直流子网（多端 MTDC）
    lines += [
        "<DCNode>",
        "@ idx name vbase voltage isl run_stat",
    ]
    for d in range(1, dc_nodes + 1):
        vd0 = 100.0 * (0.62 if (poor_init and d > 1) else 1.0)
        lines.append(f"# {d} dc_{d} 100.0 {vd0:.4f} 1 1")
    lines.append("</DCNode>")

    lines += ["<DCBranch>", "@ idx name i_node j_node r run_stat"]
    dbr = 0
    for d in range(1, dc_nodes):
        dbr += 1
        r_d = 0.015 * dc_r_scale
        if extreme_z_ratio and d == 2:
            r_d = 2.0e-4
        elif extreme_z_ratio and d == 3:
            r_d = 0.40 * dc_r_scale
        lines.append(f"# {dbr} dcbr_{dbr} {d} {d + 1} {r_d:.6f} 1")
    dbr += 1
    lines.append(f"# {dbr} dcbr_loop 1 {dc_nodes} {0.025 * dc_r_scale:.6f} 1")
    lines.append("</DCBranch>")

    lines += [
        "<DCGenerator>",
        "@ idx name node control_type p_set v_set run_stat",
        "# 1 dcgen_1 1 V 0.0 102.0 1",
        "</DCGenerator>",
        "<DCLoad>",
        "@ idx name node pbase pv0 pv1 pv2 run_stat",
    ]
    dl = 0
    for d in range(2, dc_nodes + 1):
        dl += 1
        lines.append(f"# {dl} dcload_{dl} {d} {6.0 * dc_load_scale:.4f} 1.0 0.0 0.0 1")
    lines.append("</DCLoad>")

    # 多端 VSC 换流器（一个 PQ 定功率站，一个定 P_dc/Q_ac 站）
    lines += [
        "<DCACConverter>",
        "@ idx name ac_node dc_node r1 r2 ac_control_type dc_control_type p_ac_set p_dc_set q_ac_set v_ac_set v_dc_set run_stat",
        f"# 1 vsc_1 4 2 0.004 0.004 PQ NONE {dcac_p_set * 100.0:.4f} 0.0 8.0 0.0 0.0 1",
        f"# 2 vsc_2 {ac_nodes - 1} {dc_nodes} 0.005 0.005 NONE P 0.0 {-dcac_p_set * 60.0:.4f} -5.0 0.0 0.0 1",
        "</DCACConverter>",
    ]
    p = out_dir / f"{name}.e"
    p.write_text("\n".join(lines) + "\n", encoding="utf8")
    return p


class TestIllConditionedHybridPowerFlow(unittest.TestCase):
    def test_public_init_signature_consistency(self):
        """验证 AC/DC/Hybrid 三类求解器 __init__ 签名完全一致（回归核心契约）。"""
        classes = (ACPowerFlowCalc, DCPowerFlowCalc, HybridPowerFlowCalc)
        sigs = [
            [(p.name, p.kind) for p in inspect.signature(cls.__init__).parameters.values()]
            for cls in classes
        ]
        self.assertEqual(sigs[0], sigs[1])
        self.assertEqual(sigs[1], sigs[2])

    def test_ruiz_equilibration_and_sqd_solver_accuracy(self):
        """验证 Ruiz 双侧均衡压缩尺度跨度，且免平方化 SQD 增广系统在病态矩阵上大幅优于正规方程。"""
        rng = np.random.default_rng(2026)
        n = 80
        # 构造高条件数 (~1e7) 且行列尺度跨越 1e6 的稀疏非对称矩阵
        rows, cols, vals = [], [], []
        scale_r = 10.0 ** np.linspace(-3, 3, n)
        scale_c = 10.0 ** np.linspace(-2, 4, n)
        for i in range(n):
            rows.append(i)
            cols.append(i)
            vals.append((1.0 if i % 10 != 0 else 1.0e-5) * scale_r[i] * scale_c[i])
            if i + 1 < n:
                rows.append(i)
                cols.append(i + 1)
                vals.append(-0.4 * scale_r[i] * scale_c[i + 1])
                rows.append(i + 1)
                cols.append(i)
                vals.append(0.35 * scale_r[i + 1] * scale_c[i])
        J = csc_matrix((vals, (rows, cols)), shape=(n, n))
        J_eq, d_r, d_c, sp_before, sp_after = ruiz_equilibrate_csc(J, num_iters=4)
        self.assertGreater(sp_before, 1.0e4)
        self.assertLess(sp_after, 50.0)

        # 验证 SQD 增广求解与精确代数等价性及 SOC 零分解复用回代
        rhs = rng.standard_normal(n)
        lam = 1.0e-6
        delta = float(np.sqrt(lam))
        sqd = SquareFreeAugmentedSolver(use_mkl=True)
        try:
            sqd.update_jacobian(J_eq)
            dx_sqd = sqd.factor_and_solve(delta, rhs)
            self.assertIsNotNone(dx_sqd)
            # 校验正规方程残差 ||(J_eq^T J_eq + lam I) dx - J_eq^T rhs||
            res_norm = float(
                np.linalg.norm(J_eq.T.dot(J_eq.dot(dx_sqd)) + lam * dx_sqd - J_eq.T.dot(rhs))
                / max(1.0, float(np.linalg.norm(J_eq.T.dot(rhs))))
            )
            self.assertLess(res_norm, 1.0e-10)
            # 校验零额外分解回代（SOC 机制）
            f_before = sqd.factorizations
            rhs2 = rng.standard_normal(n)
            dx_reused = sqd.solve_reused(rhs2)
            self.assertIsNotNone(dx_reused)
            self.assertEqual(sqd.factorizations, f_before)
            res2 = float(
                np.linalg.norm(J_eq.T.dot(J_eq.dot(dx_reused)) + lam * dx_reused - J_eq.T.dot(rhs2))
                / max(1.0, float(np.linalg.norm(J_eq.T.dot(rhs2))))
            )
            self.assertLess(res2, 1.0e-10)
        finally:
            sqd.close()

    def test_hybrid_normal_and_ill_conditioned_suite(self):
        """测试常规及 6 类典型交直流畸形工况下 ESPR-Newton 的高精度收敛性与解一致性。"""
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            # 1. 常规算例：验证 standard 与 espr 解精确一致
            f_norm = _write_hybrid_case(td, "normal")
            c_std = HybridPowerFlowCalc.from_file_fast(f_norm, parameters=LF_PARAMS, result_mode="array", solver_mode="standard")
            c_espr = HybridPowerFlowCalc.from_file_fast(f_norm, parameters=LF_PARAMS, result_mode="array", solver_mode="espr")
            self.assertEqual(c_std.run(), 0)
            self.assertEqual(c_espr.run(), 0)
            np.testing.assert_allclose(c_std.x, c_espr.x, rtol=1e-7, atol=1e-7)

            # 2. 多种极端交直流畸形工况（全部严格在物理可行域内，含近 SNB 极限工况）
            ill_specs = [
                ("high_rx_10x", dict(rx_mult=10.0, load_scale=0.18, dc_load_scale=0.8, dcac_p_set=0.10)),
                ("extreme_z_and_zero_sw", dict(extreme_z_ratio=True, zero_switch=True, rx_mult=4.0, load_scale=1.0)),
                ("neg_reactance_phase_tap", dict(neg_reactance=True, shift_deg=35.0, tap=1.18, load_scale=1.1)),
                ("poor_init_near_snb", dict(poor_init=True, rx_mult=5.0, shift_deg=25.0, load_scale=0.95)),
                ("heavy_stressed_hybrid", dict(rx_mult=3.0, load_scale=2.2, dc_load_scale=2.2, dcac_p_set=0.6)),
            ]
            for name, kwargs in ill_specs:
                ef = _write_hybrid_case(td, name, **kwargs)
                calc = HybridPowerFlowCalc.from_file_fast(ef, parameters=LF_PARAMS, result_mode="array", solver_mode="espr")
                rc = calc.run()
                self.assertEqual(rc, 0, f"工况 {name} 未收敛: {calc.failure_reason}")
                self.assertTrue(calc.converged)
                self.assertLess(calc.normF, 1e-8)
                self.assertIsNotNone(calc.espr_diagnostics)

    def test_hybrid_unsolvable_snb_certificate(self):
        """验证超越交直流协同静态崩溃极限的真不可解工况，精确检出 SNB 并返回最大承载裕度证书 t_max < 1。"""
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            ef = _write_hybrid_case(
                td,
                "unsolvable_snb",
                rx_mult=6.0,
                load_scale=6.5,
                dc_load_scale=5.0,
                dcac_p_set=0.9,
            )
            calc = HybridPowerFlowCalc.from_file_fast(ef, parameters=LF_PARAMS, result_mode="array", solver_mode="espr")
            rc = calc.run()
            self.assertNotEqual(rc, 0)
            self.assertFalse(calc.converged)
            self.assertIsNotNone(calc.espr_diagnostics)
            self.assertEqual(calc.espr_diagnostics.homotopy_status, "unsolvable_snb")
            self.assertIsNotNone(calc.espr_diagnostics.homotopy_max_loading)
            self.assertGreater(calc.espr_diagnostics.homotopy_max_loading, 0.0)
            self.assertLess(calc.espr_diagnostics.homotopy_max_loading, 1.0)

    def test_fast_solvability_screen_and_min_cost_restoration(self):
        """验证柱石 I（两级快速可解性判据）与柱石 III（SG-MCFR 最小代价可行性恢复）完整闭环。"""
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            # 1) 正常可解工况：Tier-1 毫秒级直接判定 solvable
            ef_ok = _write_hybrid_case(td, "screen_ok", rx_mult=1.0, load_scale=0.8)
            c_ok = HybridPowerFlowCalc.from_file_fast(ef_ok, parameters=LF_PARAMS, result_mode="array", solver_mode="standard")
            c_ok.prepare()
            s_ok = screen_hybrid_solvability(c_ok, tol=1e-8)
            self.assertEqual(s_ok.verdict, "solvable")

            # 2) 超极限不可解交直流工况：快速判别为 unsolvable，并由 SG-MCFR 给出最小代价恢复方案
            ef_un = _write_hybrid_case(
                td, "screen_unsolvable", rx_mult=4.0, load_scale=2.2, dc_load_scale=2.2, dcac_p_set=0.6
            )
            c_un = HybridPowerFlowCalc.from_file_fast(ef_un, parameters=LF_PARAMS, result_mode="array", solver_mode="standard")
            c_un.prepare()
            s_un = screen_hybrid_solvability(c_un, tol=1e-8)
            self.assertEqual(s_un.verdict, "unsolvable")

            rest = restore_hybrid_feasibility_min_cost(c_un, screen_result=s_un, tol=1e-8)
            self.assertTrue(rest.restored, f"最小代价恢复失败: {rest.failure_reason}")
            self.assertTrue(rest.post_espr_converged)
            self.assertLess(rest.restored_residual_norm, 1e-8)
            self.assertGreater(rest.restored_min_v_ac, 0.05)
            self.assertGreater(rest.restored_min_v_dc, 0.05)
            self.assertGreater(rest.total_load_shed_mw + rest.total_vsc_p_adj_mw + rest.total_vsc_q_adj_mvar, 0.0)

    def test_hybrid_reactive_limits_pv_pq_switching(self):
        """验证交直流混联潮流计及发电机无功限值的 PV-PQ 双向切换与电压合规。"""
        from lfcore.ill_conditioned_solver import solve_hybrid_with_q_limits

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            ef = _write_hybrid_case(td, "qlim_hybrid", rx_mult=1.5, load_scale=1.6, dc_load_scale=1.2)
            calc = HybridPowerFlowCalc.from_file_fast(ef, parameters=LF_PARAMS, result_mode="array", solver_mode="standard")
            calc.prepare()
            # 给 PV 机组施加较紧无功上限触发 PV->PQ 切换
            qlim = {1: (-0.20, 0.05)}
            res = solve_hybrid_with_q_limits(calc, q_limits=qlim, tol=1e-8)
            self.assertTrue(res.converged, f"PV-PQ 切换未收敛: {res.message}")
            self.assertEqual(res.status, "solved")
            self.assertGreaterEqual(res.passes, 2)
            self.assertIn(1, res.limited_gen_rows)
            self.assertLess(res.residual_norm, 1e-8)

    def test_pure_ac_and_pure_dc_unified_solvability_and_restoration(self):
        """验证纯交流电网（含 PV-PQ 切换）与纯直流电网（含零阻抗开关）在同一求解器下的可解性判别、求解与恢复。"""
        from lfcore.ill_conditioned_solver import solve_hybrid_with_q_limits

        ac_text = "\n".join([
            "<Model>", "@ p_base u_unit p_unit i_unit", "# 100.0 kV MW kA", "</Model>",
            "<ACNode>", "@ idx name vbase voltage angle isl run_stat",
            "# 1 ac1 110.0 110.0 0.0 1 1",
            "# 2 ac2 110.0 60.0 -50.0 1 1",
            "# 3 ac3 110.0 112.0 0.0 1 1",
            "</ACNode>",
            "<ACBranch>", "@ idx name i_node j_node r x b run_stat",
            "# 1 b1 1 2 0.08 0.04 0.0 1",
            "# 2 b2 2 3 0.05 0.03 0.0 1",
            "</ACBranch>",
            "<ACGenerator>", "@ idx name node control_type p_set q_set v_set alpha run_stat",
            "# 1 g1 1 SLACK 0.0 0.0 110.0 1.0 1",
            "# 2 g2 3 PV 20.0 0.0 112.0 1.0 1",
            "</ACGenerator>",
            "<ACLoad>", "@ idx name node pbase pv0 pv1 pv2 qbase qv0 qv1 qv2 run_stat",
            "# 1 l2 2 60.0 1.0 0.0 0.0 30.0 1.0 0.0 0.0 1",
            "</ACLoad>",
        ])
        dc_text = "\n".join([
            "<Model>", "@ p_base u_unit p_unit i_unit", "# 100.0 kV MW kA", "</Model>",
            "<DCNode>", "@ idx name vbase voltage isl run_stat",
            "# 1 dc1 200.0 200.0 1 1",
            "# 2 dc2 200.0 110.0 1 1",
            "# 3 dc3 200.0 110.0 1 1",
            "# 4 dc4 200.0 110.0 1 1",
            "</DCNode>",
            "<DCBranch>", "@ idx name i_node j_node r run_stat",
            "# 1 db1 1 2 0.04 1",
            "# 2 db2 3 4 0.05 1",
            "# 3 db3 1 4 0.06 1",
            "</DCBranch>",
            "<DCZeroBranch>", "@ idx name i_node j_node run_stat",
            "# 1 dz1 2 3 1",
            "</DCZeroBranch>",
            "<DCGenerator>", "@ idx name node control_type p_set v_set run_stat",
            "# 1 dg1 1 V 0.0 200.0 1",
            "</DCGenerator>",
            "<DCLoad>", "@ idx name node pbase pv0 pv1 pv2 run_stat",
            "# 1 dl2 2 45.0 1.0 0.0 0.0 1",
            "# 2 dl4 4 50.0 1.0 0.0 0.0 1",
            "</DCLoad>",
        ])
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            p_ac = td / "pure_ac.e"
            p_ac.write_text(ac_text, encoding="utf-8")
            c_ac = HybridPowerFlowCalc.from_file_fast(p_ac, parameters=LF_PARAMS, result_mode="array", solver_mode="espr")
            c_ac.prepare()
            s_ac = screen_hybrid_solvability(c_ac, tol=1e-8)
            self.assertEqual(s_ac.verdict, "solvable")
            q_ac = solve_hybrid_with_q_limits(c_ac, q_limits={1: (-0.10, 0.05)}, tol=1e-8)
            self.assertTrue(q_ac.converged)
            self.assertIn(1, q_ac.limited_gen_rows)

            p_ac_u = td / "pure_ac_u.e"
            p_ac_u.write_text(ac_text.replace("60.0", "600.0").replace("30.0", "300.0"), encoding="utf-8")
            c_ac_u = HybridPowerFlowCalc.from_file_fast(p_ac_u, parameters=LF_PARAMS, result_mode="array", solver_mode="standard")
            c_ac_u.prepare()
            s_ac_u = screen_hybrid_solvability(c_ac_u, tol=1e-8)
            self.assertEqual(s_ac_u.verdict, "unsolvable")
            r_ac_u = restore_hybrid_feasibility_min_cost(c_ac_u, screen_result=s_ac_u, tol=1e-8)
            self.assertTrue(r_ac_u.restored)
            self.assertTrue(r_ac_u.post_nr_converged)

            p_dc = td / "pure_dc.e"
            p_dc.write_text(dc_text, encoding="utf-8")
            c_dc = HybridPowerFlowCalc.from_file_fast(p_dc, parameters=LF_PARAMS, result_mode="array", solver_mode="espr")
            c_dc.prepare()
            s_dc = screen_hybrid_solvability(c_dc, tol=1e-8)
            self.assertEqual(s_dc.verdict, "solvable")

            p_dc_u = td / "pure_dc_u.e"
            p_dc_u.write_text(dc_text.replace("45.0", "750.0").replace("50.0", "750.0"), encoding="utf-8")
            c_dc_u = HybridPowerFlowCalc.from_file_fast(p_dc_u, parameters=LF_PARAMS, result_mode="array", solver_mode="standard")
            c_dc_u.prepare()
            s_dc_u = screen_hybrid_solvability(c_dc_u, tol=1e-8)
            self.assertEqual(s_dc_u.verdict, "unsolvable")
            r_dc_u = restore_hybrid_feasibility_min_cost(c_dc_u, screen_result=s_dc_u, tol=1e-8)
            self.assertTrue(r_dc_u.restored)
            self.assertTrue(r_dc_u.post_nr_converged)


if __name__ == "__main__":
    unittest.main(verbosity=2)
