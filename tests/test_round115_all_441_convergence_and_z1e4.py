#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Round 115 专项回归测试：
1. 默认标幺零阻抗阈值调整为 1e-4；
2. 终端流形投影 _polish_electric_projection：Hachtel 增广鞍点系统防高条件数正规方程平方失真、
   合法小步拉格朗日代价预算、自由列 LM 阻尼联合步与大残差非线性二阶曲率修正；
3. finalize_masked_electric_result 透传 projection_* 诊断字段；
4. run_tangent_box_newton_polish Marquardt-Nielsen 自适应信赖域岭阻尼（上限 10.0）与延步；
5. 多能/单流体 GNC 预筛批删可观测性保秩门禁（禁止采纳破坏可观测性的批次）。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

ANALYSIS_ROOT = Path(__file__).resolve().parents[1]
if str(ANALYSIS_ROOT) not in sys.path:
    sys.path.insert(0, str(ANALYSIS_ROOT))

from algorithm_parameters import DEFAULT_ZERO_IMPEDANCE_THRESHOLD
from secore.se_math import ElectricProjectionCheck, _polish_electric_projection
from secore.se_wls_solver import run_tangent_box_newton_polish


def test_default_zero_impedance_threshold_value() -> None:
    assert DEFAULT_ZERO_IMPEDANCE_THRESHOLD == 1e-4


def test_polish_electric_projection_hachtel_handles_ill_conditioned_equality() -> None:
    """验证高条件数等式雅可比下 B B^T 正规方程平方失真时，Hachtel 增广鞍点系统可精确闭合等式至 < tol_eq。"""
    # 构造条件数 ~ 1e7 的 2x3 线性等式系统（B B^T 条件数 ~ 1e14，直接正规方程加 1e-10 阻尼精度显著退化）
    eps = 1.0e-7
    J_eq = np.array(
        [
            [1.0, 1.0, 0.0],
            [1.0, 1.0 + eps, eps],
        ],
        dtype=np.float64,
    )
    # 第 3 行为普通实测（w=1.0），第 0、1 行为零注入等式（w=1e5）
    H_full = csr_matrix(np.vstack([J_eq, np.array([[0.0, 0.0, 1.0]])]))
    weights = np.array([1.0e5, 1.0e5, 1.0], dtype=np.float64)
    eq = np.array([0, 1], dtype=np.intp)
    scales = np.ones(2, dtype=np.float64)
    x_true = np.array([1.0, -1.0, 0.5], dtype=np.float64)
    z_meas = H_full @ x_true

    def evaluate(xv: np.ndarray):
        ze = np.asarray(H_full @ xv, dtype=np.float64)
        return ze, z_meas - ze

    def jacobian(_xv: np.ndarray):
        return H_full

    # 起点偏离等式约 3e-5（位于 tol_eq=1e-6 的精修窗口内）
    x0 = x_true + np.array([3.0e-5, 0.0, 0.0], dtype=np.float64)
    ze0, res0 = evaluate(x0)
    check = ElectricProjectionCheck(eq_tolerance=1.0e-6)

    x1, ze1, res1, err1 = _polish_electric_projection(
        check, x0, ze0, res0, weights, eq, scales, evaluate, jacobian, None, None
    )
    assert err1 <= 1.0e-6
    assert np.all(np.isfinite(x1))
    assert float(np.max(np.abs(x1 - x0))) <= 2.0e-3


def test_polish_electric_projection_nonlinear_curvature_free_drop() -> None:
    """验证当自由列存在强非线性高曲率导致 GN 对角高估可降幅时，细粒度单坐标精修与真实曲率校验能正确收敛。"""
    # x = [x_eq, x_free]，第 0 行为等式 x_eq = 0，第 1 行为非线性残差 r1 = x_free + 500 * x_free^2 - 0.01
    # 在极小点附近 GN 对角显著小于真实二阶导（因大残差项 r * h''），检验可降至 free_relative_drop <= 1e-6
    weights = np.array([1.0e5, 10.0, 10.0], dtype=np.float64)
    eq = np.array([0], dtype=np.intp)
    scales = np.ones(1, dtype=np.float64)

    def evaluate(xv: np.ndarray):
        z0 = xv[0]
        # 构造在 x_free=0 处 r1=-0.5, h1'=0.01, h1''=4000 的高曲率凸谷（真二阶导 >> GN 对角）
        z1 = 0.01 * xv[1] + 2000.0 * (xv[1] ** 2)
        z2 = xv[1]
        ze = np.array([z0, z1, z2], dtype=np.float64)
        z_meas = np.array([0.0, -0.5, 0.0], dtype=np.float64)
        return ze, z_meas - ze

    def jacobian(xv: np.ndarray):
        return csr_matrix(
            np.array(
                [
                    [1.0, 0.0],
                    [0.0, 0.01 + 4000.0 * xv[1]],
                    [0.0, 1.0],
                ],
                dtype=np.float64,
            )
        )

    x0 = np.array([0.0, 1.0e-4], dtype=np.float64)
    ze0, res0 = evaluate(x0)
    check = ElectricProjectionCheck(eq_tolerance=1.0e-6)
    x1, ze1, res1, err1 = _polish_electric_projection(
        check, x0, ze0, res0, weights, eq, scales, evaluate, jacobian, None, None
    )
    assert err1 <= 1.0e-6
    assert check.free_relative_drop <= 1.0e-6


def test_tangent_box_newton_marquardt_ridge_handles_large_residual_curvature() -> None:
    """验证大残差非线性问题中（core_dx <= 0.35 但无阻尼步过冲），Marquardt 自适应岭阻尼能平滑收敛至 KKT 驻点。"""
    # 最小化 0.5 * ( (x0^2 + x1 - 2)^2 + 100 * (x0 - 0.1 * x1^2 - 0.5)^2 + 50 * (x1 + 2.0)^2 )
    w = np.array([1.0, 100.0, 50.0], dtype=np.float64)

    def eval_zr(xv: np.ndarray):
        r = np.array(
            [
                2.0 - (xv[0] ** 2 + xv[1]),
                0.5 - (xv[0] - 0.1 * (xv[1] ** 2)),
                -2.0 - xv[1],
            ],
            dtype=np.float64,
        )
        return -r, r, 0.5 * float(np.dot(w, r * r))

    def jac(xv: np.ndarray):
        return csr_matrix(
            np.array(
                [
                    [2.0 * xv[0], 1.0],
                    [1.0, -0.2 * xv[1]],
                    [0.0, 1.0],
                ],
                dtype=np.float64,
            )
        )

    x0 = np.array([0.2, -1.5], dtype=np.float64)
    _, r0, o0 = eval_zr(x0)
    out = run_tangent_box_newton_polish(
        x0,
        r0,
        o0,
        w,
        eval_zr_fn=eval_zr,
        jac_fn=jac,
        v_cols=np.array([0, 1], dtype=np.intp),
        v_min=-5.0,
        v_max=5.0,
        tol=1.0e-7,
        max_steps=28,
    )
    assert out is not None
    x_fin, _, _, o_fin, _steps, _dx, conv = out
    assert conv is True
    assert o_fin <= o0
    assert np.all(np.isfinite(x_fin))
