# -*- coding: utf-8 -*-
"""R113 专项单测：进程级只读 CHOLMOD 符号池与 ac_se BDR 热路径符号克隆补漏（100% 0-ULP）。"""

from pathlib import Path
import numpy as np
import pytest
import scipy.sparse as sp

from secore import mkl_pardiso as mp


def _make_tridiag_upper_csr(n: int, diag_val: float = 4.0, off_val: float = -1.0):
    """构造 n×n 严格对角占优对称正定三对角矩阵的上三角 CSR（0-based）。"""
    rows = []
    cols = []
    vals = []
    for i in range(n):
        rows.append(i)
        cols.append(i)
        vals.append(diag_val)
        if i + 1 < n:
            rows.append(i)
            cols.append(i + 1)
            vals.append(off_val)
    csr = sp.csr_matrix((np.asarray(vals, dtype=np.float64), (rows, cols)), shape=(n, n))
    csr.sort_indices()
    return (
        np.ascontiguousarray(csr.indptr, dtype=np.int32),
        np.ascontiguousarray(csr.indices, dtype=np.int32),
        np.ascontiguousarray(csr.data, dtype=np.float64),
    )


def _dense_from_upper_csr(n: int, ia: np.ndarray, ja: np.ndarray, a: np.ndarray) -> np.ndarray:
    """由上三角 CSR 还原稠密对称矩阵供精度校验。"""
    mat = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for k in range(int(ia[i]), int(ia[i + 1])):
            j = int(ja[k])
            mat[i, j] = a[k]
            mat[j, i] = a[k]
    return mat


def test_cholmod_symbolic_cache_hit_isolation_and_clear():
    """验证跨实例同结构 CHOLMOD 符号池命中、副本隔离求解零写穿，以及 clear 统一清空。"""
    if (not mp.is_mkl_pardiso_available()) or (mp.CHOLMOD_ANALYZE is None):
        pytest.skip("MKL PARDISO 或 CHOLMOD 不可用")

    mp.clear_pardiso_symbolic_pool()
    n = 32
    ia, ja, a1 = _make_tridiag_upper_csr(n, diag_val=5.0, off_val=-1.0)
    _, _, a2 = _make_tridiag_upper_csr(n, diag_val=8.5, off_val=-0.5)

    f1 = mp.MKLPardisoFactor(n, ia, ja)
    f2 = mp.MKLPardisoFactor(n, ia, ja)
    try:
        f1.factorize_inplace(a1)
        f2.factorize_inplace(a2)

        stats_before = mp.get_cholmod_symbolic_cache_stats()
        ch1 = f1.materialize_cholmod_factor(ordering_method="nesdis")
        assert ch1 is not None
        stats_after_1 = mp.get_cholmod_symbolic_cache_stats()
        assert stats_after_1["puts"] >= stats_before["puts"] + 1
        assert stats_after_1["size"] >= 1

        ch2 = f2.materialize_cholmod_factor(ordering_method="nesdis")
        assert ch2 is not None
        stats_after_2 = mp.get_cholmod_symbolic_cache_stats()
        assert stats_after_2["hits"] >= stats_after_1["hits"] + 1

        rhs = np.linspace(1.0, 2.0, n, dtype=np.float64)
        A1 = _dense_from_upper_csr(n, ia, ja, a1)
        A2 = _dense_from_upper_csr(n, ia, ja, a2)
        x1 = ch1(rhs)
        x2 = ch2(rhs)
        assert np.allclose(A1 @ x1, rhs, atol=1e-11, rtol=1e-11)
        assert np.allclose(A2 @ x2, rhs, atol=1e-11, rtol=1e-11)
    finally:
        f1.close()
        f2.close()
        mp.clear_pardiso_symbolic_pool()

    assert mp.get_cholmod_symbolic_cache_stats()["size"] == 0


def test_cholmod_symbolic_cache_lru_eviction_and_noncopyable_guard():
    """验证只读 CHOLMOD 缓存 LRU 上限淘汰与不可 copy() 对象拒绝入池护栏。"""
    mp.clear_pardiso_symbolic_pool()
    try:
        class _NoCopyFactor:
            pass

        class _CopyFactor:
            def __init__(self, tag: int):
                self.tag = tag

            def copy(self):
                return _CopyFactor(self.tag)

        ia0, ja0, _ = _make_tridiag_upper_csr(8)
        mp._store_cholmod_symbolic_cache(8, ia0, ja0, "nesdis", _NoCopyFactor(), None)
        assert mp.get_cholmod_symbolic_cache_stats()["size"] == 0

        evicts_0 = mp.get_cholmod_symbolic_cache_stats()["evicts"]
        for k in range(mp._CHOLMOD_SYMBOLIC_CACHE_MAX + 4):
            nk = 10 + k
            iak, jak, _ = _make_tridiag_upper_csr(nk)
            mp._store_cholmod_symbolic_cache(nk, iak, jak, "nesdis", _CopyFactor(k), None)

        st = mp.get_cholmod_symbolic_cache_stats()
        assert st["size"] == mp._CHOLMOD_SYMBOLIC_CACHE_MAX
        assert st["evicts"] >= evicts_0 + 4
    finally:
        mp.clear_pardiso_symbolic_pool()


def test_ac_se_bdr_hotpaths_use_symbolic_clone():
    """回归保护：ac_se BDR 热身、同伦、终轮重解与 Huber 兜底不再漏传 _shared_aat_solver=None。"""
    src = (Path(__file__).resolve().parents[1] / "secore" / "ac_se.py").read_text(encoding="utf-8")
    assert "_shared_aat_solver=None," not in src
