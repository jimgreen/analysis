"""R93 三档位深度提速 C++17 原生微内核与热路径优化逐位等价性回归测试。"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import csc_matrix, csr_matrix, hstack as sp_hstack

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.meas_model import Measurement, MeasurementList, measurement_table_from_measurements
from secore.fluid_se import FluidStateEstimator
from secore.mkl_pardiso import build_upper_csr_from_aat
from secore.native_kernels import (
    add_csc_vvt_to_upper_csr_native,
    eval_fluid_classic_passive_flow_native,
    eval_fluid_upwind_mix_full_native,
    is_native_kernels_available,
    jac_fluid_upwind_mix_native,
    row_scale_csr_data_native,
    spearman_corr_fast_native,
)
from secore.se_array_plan import concat_many_measurement_tables, concat_measurement_tables
from secore.se_math import (
    CholmodAAtNormalEquationSolver,
    _average_ranks_1d,
    _row_weighted_sparse_matrix,
    _spearman_corr_fast,
    refine_weighted_step,
)


def _make_sample_tbal_plan(rng: np.random.Generator, k_nodes: int = 18, e_edges: int = 44):
    he_k = rng.integers(0, k_nodes, size=e_edges, dtype=np.int32)
    he_edge = rng.integers(0, 30, size=e_edges, dtype=np.int32)
    he_sign = rng.choice([-1.0, 1.0], size=e_edges).astype(np.float64)
    self_col = np.arange(k_nodes, dtype=np.int32)
    he_other_col = rng.integers(0, k_nodes, size=e_edges, dtype=np.int32)
    he_loss = rng.uniform(0.0, 0.08, size=e_edges).astype(np.float64)
    he_amb = rng.uniform(10.0, 25.0, size=e_edges).astype(np.float64)
    non_inj = (rng.random(k_nodes) < 0.65)
    p_idx = rng.integers(-1, 12, size=e_edges, dtype=np.int64)
    reg_col = np.where(p_idx < 0, rng.integers(0, 6, size=e_edges, dtype=np.int32), -1).astype(np.int32)
    return {
        "rows": np.arange(k_nodes, dtype=np.int32),
        "he_k": he_k,
        "he_row": he_k.copy(),
        "he_edge": he_edge,
        "he_inflow_sign": he_sign,
        "self_col": self_col,
        "he_other_col": he_other_col,
        "he_loss": he_loss,
        "he_amb": he_amb,
        "row_non_injector": non_inj,
        "he_passive_idx": p_idx,
        "he_ei": rng.integers(0, k_nodes, size=e_edges, dtype=np.int32),
        "he_ej": rng.integers(0, k_nodes, size=e_edges, dtype=np.int32),
        "he_reg_col": reg_col,
        "eps_q": 1.0e-3,
        "eps_gate": 1.0e-6,
    }


def test_fluid_upwind_mix_full_and_jac_native_parity():
    if not is_native_kernels_available():
        pytest.skip("native C++17 module unavailable")
    rng = np.random.default_rng(20260401)
    tbal_plan = _make_sample_tbal_plan(rng)
    x = rng.uniform(40.0, 110.0, size=18).astype(np.float64)
    # 同时覆盖正流、过渡带 (0, eps_q)、负流（滞止外流）与精确零流
    flow = rng.uniform(-2.0, 2.0, size=30).astype(np.float64)
    flow[0] = 0.0
    flow[1] = 3.5e-4
    flow[2] = -4.2e-4
    passive_deriv = rng.uniform(0.1, 3.0, size=12).astype(np.float64)
    passive_q_deriv = rng.uniform(0.0, 1.0, size=12).astype(np.float64)

    # 1) 残差对比（启用 native vs 禁用 native 纯 Python 参考路径）
    res_nat = FluidStateEstimator._eval_thermal_balance_plan(x, flow, tbal_plan)
    old_env = os.environ.get("SE_NATIVE_KERNELS")
    try:
        os.environ["SE_NATIVE_KERNELS"] = "off"
        res_py = FluidStateEstimator._eval_thermal_balance_plan(x, flow, tbal_plan)
        r_py, c_py, d_py = FluidStateEstimator._jac_thermal_balance_plan(
            x, flow, passive_deriv, tbal_plan, passive_col_base=18, passive_q_deriv=passive_q_deriv
        )
    finally:
        if old_env is None:
            os.environ.pop("SE_NATIVE_KERNELS", None)
        else:
            os.environ["SE_NATIVE_KERNELS"] = old_env

    r_nat, c_nat, d_nat = FluidStateEstimator._jac_thermal_balance_plan(
        x, flow, passive_deriv, tbal_plan, passive_col_base=18, passive_q_deriv=passive_q_deriv
    )
    np.testing.assert_allclose(res_nat, res_py, rtol=1e-13, atol=1e-13)
    assert len(d_nat) == len(d_py)
    for rn, rp, cn, cp, dn, dp in zip(r_nat, r_py, c_nat, c_py, d_nat, d_py):
        np.testing.assert_array_equal(rn, rp)
        np.testing.assert_array_equal(cn, cp)
        np.testing.assert_allclose(dn, dp, rtol=1e-13, atol=1e-13)

    # 验证 NaN 传播不静默吞噬
    flow_nan = flow.copy()
    flow_nan[tbal_plan["he_edge"][0]] = np.nan
    res_nan = eval_fluid_upwind_mix_full_native(
        x, flow_nan, tbal_plan["he_k"], tbal_plan["he_edge"], tbal_plan["he_inflow_sign"],
        tbal_plan["self_col"], tbal_plan["he_other_col"], tbal_plan["he_loss"], tbal_plan["he_amb"],
        tbal_plan["row_non_injector"], 1e-3, 1e-6, FluidStateEstimator.TBAL_M_REG,
    )
    assert res_nan is not None and np.isnan(res_nan[int(tbal_plan["he_k"][0])])


def test_fluid_classic_passive_flow_native_parity():
    if not is_native_kernels_available():
        pytest.skip("native C++17 module unavailable")
    rng = np.random.default_rng(20260402)
    pot = rng.uniform(1.0, 10.0, size=32).astype(np.float64)
    ei = rng.integers(0, 32, size=50, dtype=np.int32)
    ej = rng.integers(0, 32, size=50, dtype=np.int32)
    cond = rng.uniform(0.01, 5.0, size=50).astype(np.float64)

    # 混合本构模式
    q_s = 1.0e-3
    q_nat, dq_nat = eval_fluid_classic_passive_flow_native(pot, ei, ej, cond, q_s, True)
    delta = pot[ei] - pot[ej]
    c = np.maximum(cond, 1e-12)
    c2 = c * c
    u = c2 * delta
    qs2 = q_s * q_s
    q2 = (2.0 * u * u) / np.maximum(qs2 + np.hypot(qs2, 2.0 * u), 1e-30)
    q_ref = np.sign(u) * np.sqrt(q2)
    dq_ref = (c2 * np.sqrt(q2 + qs2)) / np.maximum(2.0 * q2 + qs2, 1e-30)
    np.testing.assert_allclose(q_nat, q_ref, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(dq_nat, dq_ref, rtol=1e-13, atol=1e-13)

    # 经典势差光滑模式
    delta_s = 1.0e-4
    q_nat0, dq_nat0 = eval_fluid_classic_passive_flow_native(pot, ei, ej, cond, delta_s, False)
    r_h = np.hypot(delta, delta_s)
    sqrt_r = np.sqrt(r_h)
    v_ratio = delta_s / r_h
    np.testing.assert_allclose(q_nat0, cond * (delta / sqrt_r), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(dq_nat0, cond * (0.5 * (1.0 + v_ratio * v_ratio)) / sqrt_r, rtol=1e-13, atol=1e-13)


def test_direct_pardiso_extra_v_csc_matches_hstack():
    rng = np.random.default_rng(20260403)
    n, m = 40, 90
    A_dense = rng.normal(size=(n, m)) * (rng.random((n, m)) < 0.15)
    A_dense[:, :n] += np.eye(n) * 3.0
    A_csc = csc_matrix(A_dense)
    # 构造子集曲率列（与 A 同耦合位）以及带超集外新耦合位的曲率列
    V_sub_dense = np.zeros((n, 10), dtype=np.float64)
    for col in range(10):
        rows_c = A_csc.indices[A_csc.indptr[col] : A_csc.indptr[col + 1]]
        if rows_c.size >= 2:
            V_sub_dense[rows_c[:2], col] = rng.uniform(0.5, 2.0, size=2)
    V_sub = csc_matrix(V_sub_dense)

    rhs = rng.normal(size=n)
    rscale = rng.uniform(0.5, 2.0, size=n)

    ia1, ja1, a1, pat1 = build_upper_csr_from_aat(A_csc, damping=0.1, extra_v_csc=V_sub, extra_v_row_scale=None)
    A_aug = sp_hstack([A_csc, V_sub], format="csc")
    G_ref = (A_aug @ A_aug.T).toarray() + 0.1 * np.eye(n)
    G_got = csr_matrix((a1, ja1, ia1), shape=(n, n)).toarray()
    G_got_full = G_got + np.triu(G_got, 1).T
    np.testing.assert_allclose(G_got_full, G_ref, rtol=1e-12, atol=1e-12)

    # 带行缩放叠加检查
    if is_native_kernels_available():
        a_sc = a1.copy()
        a_sc[:] = 0.0
        assert add_csc_vvt_to_upper_csr_native(V_sub, ia1, ja1, a_sc, row_scale=rscale)
        V_s_ref = (rscale[:, None] * V_sub_dense) @ (rscale[:, None] * V_sub_dense).T
        G_v = csr_matrix((a_sc, ja1, ia1), shape=(n, n)).toarray()
        np.testing.assert_allclose(G_v + np.triu(G_v, 1).T, V_s_ref, rtol=1e-12, atol=1e-12)

    # 求解器端到端等价性检查（含回退超集扩张）
    V_ext_dense = np.zeros((n, 2), dtype=np.float64)
    V_ext_dense[[0, n - 1], 0] = [1.5, -2.0]
    V_ext = csc_matrix(V_ext_dense)
    solver = CholmodAAtNormalEquationSolver(assume_fixed_pattern=False)
    dx_direct, _ = solver.solve(A_csc, rhs, damping=0.05, extra_v_csc=V_ext)
    A_ext_aug = sp_hstack([A_csc, V_ext], format="csc")
    dx_ref = np.linalg.solve((A_ext_aug @ A_ext_aug.T).toarray() + 0.05 * np.eye(n), rhs)
    np.testing.assert_allclose(dx_direct, dx_ref, rtol=1e-10, atol=1e-10)


def test_row_scale_and_spearman_native_parity():
    if not is_native_kernels_available():
        pytest.skip("native C++17 module unavailable")
    rng = np.random.default_rng(20260404)
    H = csr_matrix(rng.normal(size=(80, 40)) * (rng.random((80, 40)) < 0.2))
    w = rng.uniform(0.1, 10.0, size=80)
    w[3] = 0.0
    w[7] = -1.0
    w[11] = np.nan
    H.data[H.indptr[3] : H.indptr[4]] = np.inf  # 验证 0*Inf 不产生 NaN

    out = np.empty(H.nnz, dtype=np.float64)
    assert row_scale_csr_data_native(H.indptr, H.data, w, out)
    H_res = _row_weighted_sparse_matrix(H, w)
    assert np.all(np.isfinite(H_res.data))
    w_clean = np.where(np.isfinite(w) & (w > 0.0), w, 0.0)
    for i in range(80):
        s, e = H.indptr[i], H.indptr[i + 1]
        expected = np.zeros(e - s) if w_clean[i] == 0.0 else H.data[s:e] * w_clean[i]
        np.testing.assert_allclose(out[s:e], expected, rtol=1e-14, atol=1e-14)

    # Spearman 含平局 + NaN 校验
    x = rng.integers(0, 12, size=500).astype(np.float64)
    y = 0.7 * x + rng.normal(scale=2.0, size=500)
    x[10] = np.nan
    y[20] = np.inf
    rho_nat = spearman_corr_fast_native(x, y)
    valid = np.isfinite(x) & np.isfinite(y)
    rx = _average_ranks_1d(x[valid])
    ry = _average_ranks_1d(y[valid])
    rx -= rx.mean()
    ry -= ry.mean()
    rho_ref = float(np.dot(rx, ry) / np.sqrt(np.dot(rx, rx) * np.dot(ry, ry)))
    assert abs(rho_nat - rho_ref) < 1e-13
    assert abs(_spearman_corr_fast(x, y) - rho_ref) < 1e-13


def test_concat_many_measurement_tables_parity():
    t1 = measurement_table_from_measurements(
        MeasurementList([Measurement(idx=1, name="m1", device_type="ACBus", device_name="B1", meas_type="V", weight=100.0, valid=1, value=1.0)])
    )
    t2 = measurement_table_from_measurements(
        MeasurementList([Measurement(idx=2, name="m2", device_type="HeatNode", device_name="H1", meas_type="T_SUPPLY", weight=10.0, valid=1, value=80.0)])
    )
    t3 = measurement_table_from_measurements(
        MeasurementList([Measurement(idx=3, name="m3", device_type="ACBus", device_name="B1", meas_type="P", weight=50.0, valid=1, value=0.5)])
    )
    seq = concat_measurement_tables(concat_measurement_tables(t1, t2), t3)
    many = concat_many_measurement_tables([t1, t2, t3])
    np.testing.assert_array_equal(many.idx, seq.idx)
    np.testing.assert_array_equal(many.value, seq.value)
    np.testing.assert_array_equal(many.device_name_id, seq.device_name_id)
    np.testing.assert_array_equal(many.device_names, seq.device_names)
    np.testing.assert_array_equal(many.meas_type_code, seq.meas_type_code)


def test_refine_weighted_step_orthogonality_fast_exit():
    rng = np.random.default_rng(20260405)
    n, m = 200, 500
    H = csr_matrix(rng.normal(size=(m, n)) * (rng.random((m, n)) < 0.08) + np.vstack([np.eye(n) * 4.0, np.zeros((m - n, n))]))
    w = np.ones(m, dtype=np.float64)
    x_true = rng.normal(size=n)
    noise = rng.normal(scale=1e-4, size=m)
    r = H @ x_true + noise
    # 精确最小二乘解：残差与列空间严格正交
    G = (H.T @ H).toarray()
    step = np.linalg.solve(G, H.T @ r)
    refined = refine_weighted_step(H, w, r, step)
    assert refined is step
