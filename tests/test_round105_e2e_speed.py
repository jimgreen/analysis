"""R105 端到端提速专项回归测试（严格 0-ULP 逐位等价与边界健壮性）。"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.sparse import csr_matrix, random as sp_random

from secore import mkl_pardiso as mp
from secore import native_kernels as nk
from secore import se_math as sm


def _ensure_native():
    if not nk.is_native_kernels_available():
        pytest.skip("native extension secore._native is unavailable")


def test_r105_upper_csr_from_symmetric_csr_zero_ulp():
    """验证 C++17 upper_csr_from_symmetric_csr 与纯 NumPy 参考实现逐位完全等价（含空行与辅助数组开关）。"""
    _ensure_native()
    rng = np.random.default_rng(10501)
    n = 120
    raw = sp_random(n, n, density=0.08, format="csr", random_state=rng)
    sym = (raw + raw.T).tocsr()
    # 故意清空若干行验证空行边界
    sym.indptr[11] = sym.indptr[10]
    sym = sym.tocsr()
    sym.sum_duplicates()
    sym.sort_indices()

    ia_nat, ja_nat, a_nat, mask_nat, keys_nat = nk.upper_csr_from_symmetric_csr_native(
        n, sym.indptr, sym.indices, sym.data, sorted_rows=True, return_aux=True
    )

    # 纯 NumPy 基准
    indptr = sym.indptr
    nnz = int(indptr[-1])
    indices = sym.indices[:nnz]
    data = sym.data[:nnz]
    row_idx = np.repeat(np.arange(n, dtype=indices.dtype), np.diff(indptr))
    upper_mask = indices >= row_idx
    u_rows = row_idx[upper_mask]
    u_cols = indices[upper_mask]
    ja_ref = np.ascontiguousarray(u_cols, dtype=np.int32)
    a_ref = np.ascontiguousarray(data[upper_mask], dtype=np.float64)
    keys_ref = u_rows.astype(np.int64) * np.int64(n) + u_cols.astype(np.int64)
    csum = np.zeros(upper_mask.size + 1, dtype=np.int64)
    np.cumsum(upper_mask, out=csum[1:])
    ia_ref = np.zeros(n + 1, dtype=np.int32)
    ia_ref[1:] = np.cumsum(csum[indptr[1:]] - csum[indptr[:-1]]).astype(np.int32)

    assert np.array_equal(ia_nat, ia_ref)
    assert np.array_equal(ja_nat, ja_ref)
    assert np.array_equal(a_nat, a_ref)
    assert np.array_equal(mask_nat, upper_mask)
    assert np.array_equal(keys_nat, keys_ref)

    # return_aux=False 不返回 mask/keys，主三数组仍逐位一致
    ia2, ja2, a2, m2, k2 = mp._upper_csr_from_symmetric_csr(sym, return_aux=False)
    assert m2 is None and k2 is None
    assert np.array_equal(ia2, ia_ref)
    assert np.array_equal(ja2, ja_ref)
    assert np.array_equal(a2, a_ref)


def test_r105_csr_col_sq_sum_zero_ulp():
    """验证 C++17 csr_col_sq_sum（无权 / 有权 / NaN 与负权屏蔽）与纯 NumPy bincount 逐位等价。"""
    _ensure_native()
    rng = np.random.default_rng(10502)
    n_rows, n_cols = 300, 180
    M = sp_random(n_rows, n_cols, density=0.06, format="csr", random_state=rng)
    M.sum_duplicates()
    M.sort_indices()

    # 无权对比
    nnz = int(M.indptr[-1])
    ref_unw = np.asarray(np.bincount(M.indices[:nnz], weights=M.data[:nnz] * M.data[:nnz], minlength=n_cols), dtype=np.float64)
    got_unw = sm.sparse_col_sq_sum(M)
    assert np.array_equal(got_unw, ref_unw)

    # 有权 + 零/负/NaN 权重 + 零权行含 NaN 数据（必须安全屏蔽为 0）
    rw = rng.uniform(0.1, 100.0, size=n_rows)
    rw[5] = 0.0
    rw[17] = -3.0
    rw[29] = np.nan
    M_nan = M.copy()
    if M_nan.indptr[6] > M_nan.indptr[5]:
        M_nan.data[M_nan.indptr[5]] = np.nan
    if M_nan.indptr[30] > M_nan.indptr[29]:
        M_nan.data[M_nan.indptr[29]] = np.inf

    rw_safe = np.where(np.isfinite(rw) & (rw > 0.0), rw, 0.0)
    row_ids = np.repeat(np.arange(n_rows, dtype=np.intp), np.diff(M_nan.indptr))
    w_e = rw_safe[row_ids]
    safe_v = np.where(w_e > 0.0, M_nan.data[:nnz], 0.0)
    ref_w = np.asarray(np.bincount(M_nan.indices[:nnz], weights=(safe_v * safe_v) * w_e, minlength=n_cols), dtype=np.float64)
    got_w = sm.sparse_col_sq_sum(M_nan, rw)
    assert np.array_equal(got_w, ref_w)


def test_r105_stable_bucket_partition_zero_ulp_and_fallback():
    """验证稳定计数分桶与 mergesort+unique 逐位一致，以及跨度超限时正确回退。"""
    _ensure_native()
    rng = np.random.default_rng(10503)
    m = 5000
    valid_idx = np.sort(rng.choice(20000, size=m, replace=False)).astype(np.int64)
    # 含负桶键与典型显式分组桶键
    keys = rng.choice(np.array([-32, -5, 0, 12, 704, 736, 768, 1200], dtype=np.int64), size=m)

    s_idx, uniq_k, starts = nk.stable_bucket_partition_native(valid_idx, keys)
    order_ref = np.argsort(keys, kind="mergesort")
    s_idx_ref = valid_idx[order_ref]
    uniq_ref, starts_ref = np.unique(keys[order_ref], return_index=True)

    assert np.array_equal(s_idx, s_idx_ref)
    assert np.array_equal(uniq_k, uniq_ref)
    assert np.array_equal(starts, starts_ref)

    # 跨度超 max_span 时应安全返回 None 触发 Python 回退
    wide_keys = np.array([0, 100000], dtype=np.int64)
    assert nk.stable_bucket_partition_native(np.array([1, 2], dtype=np.int64), wide_keys, max_span=65536) is None

    # 端到端 compute_adaptive_bad_threshold 与纯 Python 回退逐位等价
    norm = np.abs(rng.standard_normal(m)) * 1.8
    weights = rng.choice(np.array([1.0, 100.0, 1e4]), size=m)
    groups = rng.choice(np.array([11, 12, 13, 14], dtype=np.int64), size=m)
    s_nat, arr_nat = sm.compute_adaptive_bad_threshold(
        3.0, m, normalized=norm, weights=weights, group_ids=groups
    )
    old_fn = sm.NATIVE_STABLE_BUCKET_PARTITION
    try:
        sm.NATIVE_STABLE_BUCKET_PARTITION = None
        s_py, arr_py = sm.compute_adaptive_bad_threshold(
            3.0, m, normalized=norm, weights=weights, group_ids=groups
        )
    finally:
        sm.NATIVE_STABLE_BUCKET_PARTITION = old_fn
    assert s_nat == s_py
    if arr_py is None:
        assert arr_nat is None
    else:
        assert np.array_equal(arr_nat, arr_py)


def test_r105_scale_data_by_indices_zero_ulp():
    """验证 scale_data_by_indices 与 data * scale[indices] 逐位等价（含大数组 OpenMP 与越界防护）。"""
    _ensure_native()
    rng = np.random.default_rng(10504)
    for nnz in (0, 37, 70000):
        n_sc = 512
        idx = rng.integers(0, n_sc, size=nnz, dtype=np.int32)
        dat = rng.standard_normal(nnz)
        sc = rng.uniform(0.1, 10.0, size=n_sc)
        got = nk.scale_data_by_indices_native(idx, dat, sc)
        ref = dat * sc[idx]
        assert got is not None
        assert np.array_equal(got, ref)
    # 越界索引必须返回 None 而非崩溃
    assert nk.scale_data_by_indices_native(np.array([0, 5], dtype=np.int32), np.array([1.0, 2.0]), np.array([1.0, 2.0])) is None
