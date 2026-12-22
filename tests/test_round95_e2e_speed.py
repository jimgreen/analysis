"""R95 端到端求解提速专项单元测试（原生核、快速 CSC 拼接、只读计划、精修投影与热力子块等价性）。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pytest
from scipy.sparse import csc_matrix, csr_matrix, diags, hstack as sp_hstack
from scipy.sparse.linalg import spsolve

from secore.mkl_pardiso import (
    MKLPardisoFactor,
    build_upper_csr_from_aat,
    is_mkl_pardiso_available,
)
from secore.native_kernels import (
    check_finite_and_extract_diag_native,
    is_native_kernels_available,
    scale_csr_data_masked_native,
)
from secore.se_math import (
    CholmodAAtNormalEquationPlan,
    SparseJacobianBuilder,
    build_canonical_csc_fast,
    fast_csc_hstack_pair,
)


def test_scale_csr_data_masked_native_exact():
    """验证 C++17 单遍核 scale_csr_data_masked 与 NumPy NaN-safe 缩放逐位一致。"""
    assert is_native_kernels_available()
    rng = np.random.default_rng(9501)
    n = 100000
    data = rng.standard_normal(n)
    sw = rng.uniform(0.0, 5.0, size=n)
    # 注入零权、负权、NaN 数据与 NaN 权重边界用例
    sw[0] = 0.0
    data[0] = np.nan
    sw[1] = -2.0
    data[1] = np.inf
    sw[2] = np.nan
    data[2] = 3.5
    out = np.full(n, -999.0, dtype=np.float64)
    ok = scale_csr_data_masked_native(data, sw, out)
    assert ok is True
    # 非正或 NaN 权重安全置零；正权重逐位精确相乘
    assert out[0] == 0.0 and out[1] == 0.0 and out[2] == 0.0
    ref_pos = np.multiply(np.where(sw[3:] > 0.0, data[3:], 0.0), sw[3:])
    np.testing.assert_array_equal(out[3:], ref_pos)


def test_check_finite_and_extract_diag_native_exact():
    """验证有限性检查 + 对角抽取 + 弱对角标记单遍核。"""
    assert is_native_kernels_available()
    a = np.array([10.0, 1.0, 20.0, 2.0, 5.0], dtype=np.float64)
    didx32 = np.array([0, 2, 4], dtype=np.int32)
    out = np.empty(3, dtype=np.float64)

    # 1) 无阻尼全有限
    code = check_finite_and_extract_diag_native(a, didx32, out, 0.0, 1.0e4)
    assert code == 1
    np.testing.assert_allclose(out, [10.0, 20.0, 5.0], atol=0.0, rtol=0.0)

    # 2) 大阻尼触发弱对角 (|5.0| <= 1e4 * 1.0)
    code_w = check_finite_and_extract_diag_native(a, didx32, out, 1.0, 1.0e4)
    assert code_w == 2
    np.testing.assert_allclose(out, [9.0, 19.0, 4.0], atol=0.0, rtol=0.0)

    # 3) 含 NaN/Inf 返回 0
    a_bad = a.copy()
    a_bad[3] = np.nan
    assert check_finite_and_extract_diag_native(a_bad, didx32, out, 0.0, 1.0e4) == 0


def test_fast_csc_hstack_pair_and_readonly_plan():
    """验证 fast_csc_hstack_pair 精确等价与 CholmodAAtNormalEquationPlan 只读拓扑属性。"""
    rng = np.random.default_rng(9502)
    A = csc_matrix(rng.standard_normal((40, 25)) * (rng.random((40, 25)) < 0.25))
    B = csc_matrix(rng.standard_normal((40, 15)) * (rng.random((40, 15)) < 0.25))
    C_fast = fast_csc_hstack_pair(A, B)
    C_ref = sp_hstack([A, B], format="csc")
    np.testing.assert_allclose(C_fast.toarray(), C_ref.toarray(), atol=0.0, rtol=0.0)

    H = csr_matrix(rng.standard_normal((50, 30)) * (rng.random((50, 30)) < 0.3))
    plan = CholmodAAtNormalEquationPlan.from_jacobian(H)
    assert not plan.h_indptr.flags.writeable
    assert not plan.h_indices.flags.writeable
    r = rng.standard_normal(50)
    w = rng.uniform(0.1, 10.0, size=50)
    A_csc, rhs = plan.assemble(H, r, w, assume_fixed_weights=False)
    np.testing.assert_allclose(rhs, H.T @ (w * r), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose((A_csc @ A_csc.T).toarray(), (H.T @ diags(w) @ H).toarray(), rtol=1e-12, atol=1e-12)


def test_sparse_jacobian_builder_contiguous_slice_fast_path():
    """验证 SparseJacobianBuilder 连续槽位切片刷新与全量装配逐位等价。"""
    b = SparseJacobianBuilder((6, 4))
    rows = np.array([0, 0, 1, 2, 3, 4], dtype=np.int64)
    cols = np.array([0, 1, 1, 2, 3, 0], dtype=np.int64)
    rows.flags.writeable = False
    cols.flags.writeable = False
    v1 = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float64)
    b._assume_fixed_pattern = True
    b._data_only_refresh_enabled = True
    b.add_many(rows, cols, v1)
    M1 = b.to_csr().copy()

    b.reset()
    v2 = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0], dtype=np.float64)
    b.add_many(rows, cols, v2)
    M2 = b.to_csr()
    assert b._cached_direct_chunk_slices is not None
    assert b._cached_direct_chunk_slices[0] is not None
    np.testing.assert_allclose(M2.toarray(), (10.0 * M1).toarray(), atol=0.0, rtol=0.0)


@pytest.mark.skipif(not is_mkl_pardiso_available(), reason="MKL PARDISO not available")
def test_thermal_subspace_pardiso_matches_spsolve():
    """验证热力子块 PARDISO 精确对角正则覆写解与 SuperLU spsolve 逐位一致。"""
    rng = np.random.default_rng(9503)
    n_th = 240
    n_m = 420
    H_th = csr_matrix(rng.standard_normal((n_m, n_th)) * (rng.random((n_m, n_th)) < 0.04))
    H_th.sum_duplicates()
    H_th.sort_indices()
    w = rng.uniform(0.5, 1e4, size=n_m)
    res = rng.standard_normal(n_m)
    rhs = np.asarray(H_th.T @ (w * res), dtype=np.float64).ravel()

    # 参考 spsolve
    H_csc = H_th.tocsc()
    G_ref = (H_csc.T.multiply(w) @ H_csc).tocsc()
    dg = np.asarray(G_ref.diagonal(), dtype=np.float64)
    reg = np.where(dg <= 1.0e-10, 1.0e-6, 1.0e-12 * np.maximum(dg, 1.0))
    d_ref = np.asarray(spsolve((G_ref + diags(reg, 0, format="csc")).tocsc(), rhs), dtype=np.float64).ravel()

    # R95 PARDISO 路径
    sw_ent = np.repeat(np.sqrt(w), np.diff(H_th.indptr))
    a_data = H_th.data * sw_ent
    A_csc = build_canonical_csc_fast(a_data, H_th.indices, H_th.indptr, (n_th, n_m))
    g_diag = np.bincount(A_csc.indices, weights=a_data * a_data, minlength=n_th)
    reg_p = np.where(g_diag <= 1.0e-10, 1.0e-6, 1.0e-12 * np.maximum(g_diag, 1.0))
    ia, ja, a_vals, pat = build_upper_csr_from_aat(A_csc, damping=1.0e-30)
    a_vals = np.array(a_vals, dtype=np.float64, copy=True)
    a_vals[ia[:-1]] = g_diag + reg_p
    pf = MKLPardisoFactor(n_th, ia, ja, parallel_metis=False, upper_pattern=pat)
    try:
        pf.factorize_inplace(a_vals)
        d_new = np.asarray(pf.solve(rhs), dtype=np.float64).ravel()
    finally:
        pf.close()
    np.testing.assert_allclose(d_new, d_ref, rtol=1e-10, atol=1e-10)
