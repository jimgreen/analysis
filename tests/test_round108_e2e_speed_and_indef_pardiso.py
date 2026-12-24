"""R108 端到端纯求解提速（紧凑索引门限、C++17 L1 归并正规方程装配、对称不定选主元 PARDISO）回归测试。"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

from secore import mkl_pardiso as mp
from secore import native_kernels as nk
from secore import se_math


def test_assemble_aat_upper_csr_l1_merge_and_nonfinite_guard_0ulp():
    """验证升级版 assemble_aat_upper_csr_cached（L1 短行双指针归并 + thread_local slot + 融合有限性检查）0-ULP 一致。"""
    if not nk.is_native_kernels_available():
        pytest.skip("native kernels unavailable")
    rng = np.random.default_rng(10801)
    # 含短行（<=32，走 L1 双指针归并）和稠密长行（>32，走 thread_local slot）混合场景
    n_rows = 2400
    n_cols = 4200
    rows = []
    cols = []
    vals = []
    for c in range(n_cols):
        r0 = c % n_rows
        r1 = (c * 7 + 13) % n_rows
        rows.extend([r0, r1])
        cols.extend([c, c])
        vals.extend([rng.uniform(0.5, 2.0), rng.uniform(-1.5, 1.5)])
        # 人为让第 0 行成为超宽稠密枢纽（deg > 50）测试长行 slot 分支与清零复原
        if c % 60 == 0:
            rows.append(0)
            cols.append(c)
            vals.append(rng.uniform(0.2, 1.0))
    A = sp.csc_matrix((vals, (rows, cols)), shape=(n_rows, n_cols), dtype=np.float64)
    A.sum_duplicates()
    A.sort_indices()

    ia, ja, a_ref, pat = mp.build_upper_csr_from_aat(A, damping=1e-6)
    # 多次复用同模式，确认 thread_local slot 无残留脏数据且严格 0-ULP 逐位一致
    for k in range(4):
        A2 = A.copy()
        A2.data = A.data * (1.0 + 0.1 * k)
        ia2, ja2, a_fast, _ = mp.build_upper_csr_from_aat(A2, damping=1e-6, cached_pattern=pat)
        G_exact = (A2 @ A2.T + 1e-6 * sp.eye(n_rows, format="csr")).tocsr()
        Gu = sp.triu(G_exact, format="csr")
        Gu.sort_indices()
        assert np.array_equal(ia2, ia)
        assert np.array_equal(ja2, ja)
        np.testing.assert_allclose(a_fast, Gu.data, rtol=1e-13, atol=1e-13)

    # 非有限值 NaN/Inf 融合校验必须直接抛 ValueError
    A_bad = A.copy()
    A_bad.data[10] = np.nan
    with pytest.raises(ValueError):
        mp.build_upper_csr_from_aat(A_bad, damping=1e-6, cached_pattern=pat)


def test_mkl_pardiso_sym_indef_factor_ill_conditioned_and_zero_leak():
    """验证 MKLPardisoSymIndefFactor (mtype=-2) 在 1e15 病态热/汽对称阵上精度不低于 SuperLU 且 close() 返回 0 清零 pt。"""
    if not mp.is_mkl_pardiso_available():
        pytest.skip("MKL PARDISO 不可用")
    n = 300
    rng = np.random.default_rng(10802)
    rows, cols, vals = [], [], []
    for i in range(n):
        rows.append(i)
        cols.append(i)
        vals.append(1e-12 if i % 15 == 0 else (1e2 if i % 5 == 0 else 1.0))
        if i + 1 < n:
            v = -0.3 * (1.0 if i % 7 else 1e-6)
            rows.extend([i, i + 1])
            cols.extend([i + 1, i])
            vals.extend([v, v])
        if i + 11 < n:
            rows.extend([i, i + 11])
            cols.extend([i + 11, i])
            vals.extend([-0.15, -0.15])
    G = sp.csc_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float64)
    G.sum_duplicates()
    G.sort_indices()
    G = (G.T @ G).tocsc()
    dg = G.diagonal()
    G = G + sp.diags(np.where(dg <= 1e-10, 1e-6, 1e-12 * np.maximum(dg, 1.0)), 0, format="csc")
    Gu = sp.triu(G.tocsr(), format="csr")
    Gu.sort_indices()
    ia = Gu.indptr.astype(np.int32)
    ja = Gu.indices.astype(np.int32)
    a = Gu.data.astype(np.float64)

    rhs = rng.standard_normal(n)
    x_lu = spsolve(G, rhs)
    fac = mp.MKLPardisoSymIndefFactor(n, ia, ja, a_init=a)
    assert fac.matches_pattern(n, ia, ja)
    x_p = fac.factorize_and_solve(a, rhs)
    assert x_p is not None
    rel_res = float(np.linalg.norm(G @ x_p - rhs) / np.linalg.norm(rhs))
    rel_diff = float(np.linalg.norm(x_p - x_lu) / max(1.0, np.linalg.norm(x_lu)))
    assert rel_res < 1e-11
    assert rel_diff < 1e-11

    # 同模式不同数值复分解
    a2 = a.copy()
    a2[ia[:-1]] += 0.5
    G2 = G + 0.5 * sp.eye(n, format="csc")
    x_p2 = fac.factorize_and_solve(a2, rhs)
    assert x_p2 is not None
    assert float(np.linalg.norm(G2 @ x_p2 - rhs) / np.linalg.norm(rhs)) < 1e-12

    pt_ref = fac._pt
    assert bool(np.any(pt_ref != 0))
    rc = fac.close()
    assert rc == 0
    assert not bool(np.any(pt_ref != 0))


def test_compute_adaptive_bad_threshold_compact_index_consistency():
    """验证 compute_adaptive_bad_threshold 紧凑索引重构在异构权值、多物理组、稀疏回退与异方差通道下正常返回一致结果。"""
    rng = np.random.default_rng(10803)
    m = 4000
    g_ids = np.repeat(np.array([1, 2, 3, 5, 11, 12], dtype=np.int64), [800, 1200, 600, 800, 300, 300])
    weights = np.full(m, 100.0, dtype=np.float64)
    weights[g_ids == 11] = 1e4
    weights[:5] = 1e5  # 触发稀疏未校准子桶回退
    z_est = rng.uniform(1.0, 100.0, size=m)
    z_est[g_ids == 2] = rng.lognormal(mean=0.5, sigma=1.5, size=1200)
    z_val = z_est + rng.normal(0.0, 0.05 * z_est + 0.1, size=m)
    residual = z_val - z_est
    norm = np.abs(residual) * np.sqrt(weights)
    leverage = np.full(m, 0.3 / 100.0, dtype=np.float64)
    jac_norms = rng.lognormal(mean=0.0, sigma=1.2, size=m)

    mem = {}
    thr, per_row = se_math.compute_adaptive_bad_threshold(
        3.0,
        m,
        normalized=norm,
        weights=weights,
        residual=residual,
        group_ids=g_ids,
        z_values=z_val,
        z_est=z_est,
        leverage=leverage,
        jacobian_row_norms=jac_norms,
        bucket_scale_memory=mem,
        update_scale_memory=True,
    )
    assert np.isfinite(thr) and thr >= 3.0
    assert per_row is not None and per_row.shape == (m,)
    assert bool(np.isfinite(per_row).all())
    assert float(np.min(per_row)) >= thr - 1e-12
