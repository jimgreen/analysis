"""R96 端到端求解提速专项单元测试（单遍对角累加核、单遍小顶堆 Top-K 核、紧凑分桶阈值、多块 CSC 拼接）。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
from scipy.sparse import csc_matrix, hstack as sp_hstack

from secore.native_kernels import (
    aat_diag_and_non_constraint_diag_native,
    is_native_kernels_available,
    weighted_residual_topk_native,
)
from secore.se_math import (
    _bdr_residual_plateau_stop,
    compute_adaptive_bad_threshold,
    fast_csc_hstack_many,
)


def test_aat_diag_and_non_constraint_diag_native_exact():
    """验证单遍对角累加核与两次 np.bincount 逐位一致（含升序与非升序 c_idx）。"""
    assert is_native_kernels_available()
    rng = np.random.default_rng(9601)
    n_st = 500
    nnz = 25000
    a_idx = rng.integers(0, n_st, size=nnz, dtype=np.int32)
    a_data = rng.standard_normal(nnz)
    c_idx_sorted = np.sort(rng.choice(nnz, size=4000, replace=False)).astype(np.int64)

    dg = np.empty(n_st, dtype=np.float64)
    dm = np.empty(n_st, dtype=np.float64)
    ok = aat_diag_and_non_constraint_diag_native(a_idx, a_data, c_idx_sorted, n_st, dg, dm)
    assert ok is True

    sq = a_data * a_data
    dg_ref = np.bincount(a_idx, weights=sq, minlength=n_st)
    sq_m = sq.copy()
    sq_m[c_idx_sorted] = 0.0
    dm_ref = np.bincount(a_idx, weights=sq_m, minlength=n_st)
    np.testing.assert_allclose(dg, dg_ref, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(dm, dm_ref, rtol=1e-14, atol=1e-14)

    # 非升序 c_idx 回退路径同样精确
    c_idx_shuf = c_idx_sorted.copy()
    rng.shuffle(c_idx_shuf)
    dg2 = np.empty(n_st, dtype=np.float64)
    dm2 = np.empty(n_st, dtype=np.float64)
    assert aat_diag_and_non_constraint_diag_native(a_idx, a_data, c_idx_shuf, n_st, dg2, dm2) is True
    np.testing.assert_allclose(dg2, dg_ref, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(dm2, dm_ref, rtol=1e-14, atol=1e-14)


def test_weighted_residual_topk_native_and_plateau_stop():
    """验证单遍 Top-K 小顶堆核与 argpartition 及 _bdr_residual_plateau_stop 一致性。"""
    assert is_native_kernels_available()
    rng = np.random.default_rng(9602)
    m = 5000
    w = rng.uniform(1.0, 100.0, size=m)
    r = rng.standard_normal(m) * 0.5
    # 注入 25 个明确离群峰（避免并列）
    bad_idx = np.arange(10, 260, 10)
    r[bad_idx] = np.linspace(15.0, 40.0, bad_idx.size)
    r[3] = np.nan

    valid_idx = np.flatnonzero(np.isfinite(w) & (w > 2e-3) & (w <= 1e9)).astype(np.int32)
    sw = np.sqrt(w[valid_idx])
    res_tup = weighted_residual_topk_native(valid_idx, sw, r, 20)
    assert res_tup is not None
    top_rows, max_u, n_fin = res_tup
    assert n_fin == m - 1

    # 对照 NumPy argpartition
    fin_mask = np.isfinite(r[valid_idx])
    vi_f = valid_idx[fin_mask]
    u_ref = sw[fin_mask] * np.abs(r[vi_f])
    top_ref = set(int(vi_f[i]) for i in np.argpartition(u_ref, -20)[-20:])
    assert set(top_rows) == top_ref
    assert np.isclose(max_u, float(u_ref.max()), rtol=1e-14, atol=1e-14)

    # 验证 _bdr_residual_plateau_stop 状态机触发
    st = {}
    assert _bdr_residual_plateau_stop(2, 1000.0, r, w, None, 3.0, st) is False
    assert _bdr_residual_plateau_stop(3, 1000.0, r, w, None, 3.0, st) is False
    assert _bdr_residual_plateau_stop(4, 1000.0, r, w, None, 3.0, st) is True


def test_fast_csc_hstack_many_exact():
    """验证多块零校验 CSC 横向拼接与 scipy.sparse.hstack 逐位一致。"""
    rng = np.random.default_rng(9603)
    mats = [
        csc_matrix(rng.standard_normal((30, c)) * (rng.random((30, c)) < 0.3))
        for c in (10, 0, 15, 8)
    ]
    C_fast = fast_csc_hstack_many(mats)
    C_ref = sp_hstack(mats, format="csc")
    np.testing.assert_allclose(C_fast.toarray(), C_ref.toarray(), atol=0.0, rtol=0.0)


def test_compute_adaptive_bad_threshold_compact_buckets():
    """验证紧凑分桶路径在多物理组异构权重场景下返回准确有限阈值。"""
    rng = np.random.default_rng(9604)
    n = 4000
    g_ids = rng.choice([1, 2, 3, 5, 11, 12], size=n)
    weights = np.where(g_ids % 2 == 1, 100.0, 1.0)
    # 注入高噪背景 + 离群尖峰
    residual = rng.standard_normal(n) * np.where(g_ids == 1, 0.3, 2.5)
    norm_r = np.abs(residual) * np.sqrt(weights)
    lev = np.full(n, 0.3) / weights
    tau, per_row = compute_adaptive_bad_threshold(
        3.0,
        n,
        normalized=norm_r,
        weights=weights,
        residual=residual,
        group_ids=g_ids,
        leverage=lev,
    )
    assert np.isfinite(tau) and tau >= 3.0
    assert per_row is not None and per_row.shape == (n,)
    assert np.all(np.isfinite(per_row))
    assert np.all(per_row >= tau - 1e-12)
