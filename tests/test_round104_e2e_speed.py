"""R104 端到端纯求解提速（0-ULP 逐位等价）回归测试。"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from secore.native_kernels import (
    eval_fluid_classic_passive_flow_native,
    is_native_kernels_available,
    pack_fixed_width_cols_to_csc_native,
)
from secore.se_math import _polish_electric_projection, _row_weighted_sparse_matrix


def test_pack_fixed_width_cols_merges_duplicate_rows_0ulp():
    """验证 pack_fixed_width_cols_to_csc 在含同列重复行号（自环/同端支路）时原位累加合并且与 SciPy COO 逐位一致。"""
    if not is_native_kernels_available():
        pytest.skip("native kernels unavailable")
    rng = np.random.default_rng(10401)
    m = 500
    n_state = 120
    r0 = rng.integers(0, n_state, size=m, dtype=np.int32)
    r1 = rng.integers(0, n_state, size=m, dtype=np.int32)
    r2 = rng.integers(0, n_state, size=m, dtype=np.int32)
    r3 = rng.integers(0, n_state, size=m, dtype=np.int32)
    # 人为构造自环重复行号、三重复行号与负列号
    r1[:50] = r0[:50]
    r2[:15] = r0[:15]
    r3[100:130] = -1

    v0 = rng.standard_normal(m)
    v1 = rng.standard_normal(m)
    v2 = rng.standard_normal(m)
    v3 = rng.standard_normal(m)
    v2[50:60] = 0.0

    nat = pack_fixed_width_cols_to_csc_native((r0, r1, r2, r3), (v0, v1, v2, v3))
    assert nat is not None
    data, indices, indptr = nat
    mat_nat = sp.csc_matrix((data, indices, indptr), shape=(n_state, m))

    # 构造严格参考 COO -> CSC
    rows_2d = np.column_stack((r0, r1, r2, r3))
    vals_2d = np.column_stack((v0, v1, v2, v3))
    keep = (rows_2d >= 0) & np.isfinite(vals_2d) & (vals_2d != 0.0)
    col_2d = np.broadcast_to(np.arange(m, dtype=np.int32)[:, None], rows_2d.shape)
    mat_ref = sp.coo_matrix((vals_2d[keep], (rows_2d[keep], col_2d[keep])), shape=(n_state, m)).tocsc()
    mat_ref.sum_duplicates()
    mat_ref.sort_indices()

    assert np.array_equal(mat_nat.indptr, mat_ref.indptr)
    assert np.array_equal(mat_nat.indices, mat_ref.indices)
    assert np.array_equal(mat_nat.data, mat_ref.data)


def test_eval_fluid_classic_passive_flow_no_deriv_and_openmp_0ulp():
    """验证 eval_fluid_classic_passive_flow 无导数快路径与 m>=4096 OpenMP 并行路径严格 0-ULP 一致。"""
    if not is_native_kernels_available():
        pytest.skip("native kernels unavailable")
    rng = np.random.default_rng(10402)
    n_nodes = 5000
    m = 6000  # 触发 OpenMP m >= 4096
    pot = rng.uniform(1.0, 100.0, size=n_nodes)
    ei = rng.integers(0, n_nodes, size=m, dtype=np.int32)
    ej = rng.integers(0, n_nodes, size=m, dtype=np.int32)
    cond = rng.uniform(0.01, 50.0, size=m)

    for mixed in (True, False):
        param = 1e-4 if mixed else 1e-10
        res_full = eval_fluid_classic_passive_flow_native(pot, ei, ej, cond, param, mixed, need_derivative=True)
        res_q_only = eval_fluid_classic_passive_flow_native(pot, ei, ej, cond, param, mixed, need_derivative=False)
        assert res_full is not None and res_q_only is not None
        q_full, dq_full = res_full
        q_only, dq_only = res_q_only
        assert dq_full is not None and dq_full.shape == (m,)
        assert dq_only is None
        assert np.array_equal(q_full, q_only)


def test_row_weighted_sparse_matrix_canonical_fast_0ulp():
    """验证 _row_weighted_sparse_matrix 零校验构造与标准行缩放逐位一致。"""
    rng = np.random.default_rng(10403)
    H = sp.random(200, 100, density=0.08, format="csr", random_state=rng)
    H.sort_indices()
    H.sum_duplicates()
    w = rng.uniform(0.1, 10.0, size=200)
    w[10:20] = 0.0
    got = _row_weighted_sparse_matrix(H, w)
    ref = (sp.diags(w) @ H).tocsr()
    assert got.has_sorted_indices
    assert got.has_canonical_format
    assert np.array_equal(got.toarray(), ref.toarray())


def test_polish_electric_projection_fixed_pattern_and_cost_cache():
    """验证 _polish_electric_projection 在固定模式与跨步 cur_cost 缓存下精确收敛并保持等式不变。"""
    rng = np.random.default_rng(10404)
    n_state = 60
    n_eq = 10
    n_free = n_state - n_eq
    n_real = 90
    H_eq = sp.hstack([sp.eye(n_eq, format="csr"), sp.csr_matrix((n_eq, n_free))], format="csr")
    H_real = sp.hstack(
        [
            sp.csr_matrix((n_real, n_eq)),
            sp.vstack([sp.eye(n_free, format="csr"), sp.random(n_real - n_free, n_free, density=0.2, format="csr", random_state=rng)], format="csr"),
        ],
        format="csr",
    )
    H_all = sp.vstack([H_real, H_eq], format="csr")
    H_all.sort_indices()
    H_all.sum_duplicates()

    x_true = rng.standard_normal(n_state)
    z = H_all @ x_true
    x0 = x_true.copy()
    x0[n_eq:] += 0.3 * rng.standard_normal(n_free)
    eq = np.arange(n_real, n_real + n_eq, dtype=np.int64)
    w = np.ones(n_real + n_eq, dtype=np.float64)
    w[eq] = 1e6

    class _Check:
        eq_tolerance = 1e-8
        eq_error = 0.0
        free_relative_drop = 1.0

    def eval_fn(xv):
        ze = H_all @ xv
        return ze, z - ze

    ze0, r0 = eval_fn(x0)
    chk = _Check()
    x_out, _ze_out, r_out, eq_err = _polish_electric_projection(
        chk, x0, ze0, r0, w, eq, np.ones(n_eq), eval_fn, lambda _v: H_all, None, None
    )
    assert eq_err <= 1e-12
    assert np.allclose(x_out, x_true, atol=1e-7)
    assert chk.free_relative_drop <= 1e-12
