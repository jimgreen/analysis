"""第四轮：PARDISO 跨实例置换缓存与 CHOLMOD 非正定失败保留符号分析的正确性测试。"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from secore import mkl_pardiso, se_math


def _spd_upper(n: int = 60, seed: int = 3):
    """构造随机稀疏对称正定矩阵的 0-based 上三角 CSR (ia, ja, a)。"""
    rng = np.random.default_rng(seed)
    A = sp.random(n, 3 * n, density=0.05, format="csc", random_state=seed)
    G = (A @ A.T + sp.eye(n) * 0.5).tocsr()
    G.sort_indices()
    U = sp.triu(G, format="csr")
    U.sort_indices()
    return U.indptr.astype(np.int32), U.indices.astype(np.int32), U.data.astype(np.float64), G, rng


@pytest.mark.skipif(not mkl_pardiso.is_mkl_pardiso_available(), reason="MKL PARDISO 不可用")
def test_pardiso_perm_cache_reuses_permutation_bitwise(monkeypatch):
    mkl_pardiso.clear_pardiso_perm_cache()
    ia, ja, a, G, rng = _spd_upper()
    n = G.shape[0]
    b = rng.standard_normal(n)
    f1 = mkl_pardiso.MKLPardisoFactor(n, ia, ja)
    f1.factorize_inplace(a)
    x1 = f1.solve(b)
    perm1 = f1._perm.copy()

    # 第二个同模式实例：应命中缓存，以 iparm[4]=1 复用置换
    seen = {}
    orig_call = mkl_pardiso.MKLPardisoFactor._call_pardiso

    def spy(self, phase_val, *args, **kw):
        if phase_val == 11:
            seen.setdefault("iparm4", []).append(int(self._iparm[4]))
        return orig_call(self, phase_val, *args, **kw)

    monkeypatch.setattr(mkl_pardiso.MKLPardisoFactor, "_call_pardiso", spy)
    f2 = mkl_pardiso.MKLPardisoFactor(n, ia.copy(), ja.copy())
    f2.factorize_inplace(a.copy())
    x2 = f2.solve(b)
    assert seen["iparm4"] == [1]
    assert np.array_equal(f2._perm, perm1)
    assert np.array_equal(x1, x2)
    np.testing.assert_allclose(G @ x2, b, rtol=1e-9, atol=1e-9)


@pytest.mark.skipif(not mkl_pardiso.is_mkl_pardiso_available(), reason="MKL PARDISO 不可用")
def test_pardiso_perm_cache_rejects_different_pattern():
    mkl_pardiso.clear_pardiso_perm_cache()
    ia, ja, a, G, _ = _spd_upper(seed=3)
    n = G.shape[0]
    mkl_pardiso.MKLPardisoFactor(n, ia, ja)
    ia2, ja2, a2, G2, rng = _spd_upper(seed=11)
    key2 = mkl_pardiso._perm_cache_key(G2.shape[0], ia2, ja2)
    # 不同模式不得命中
    assert mkl_pardiso._perm_cache_lookup(key2, ia2, ja2) is None
    # 伪造同键不同内容也不得命中（逐元校验）
    key1 = mkl_pardiso._perm_cache_key(n, ia, ja)
    ja_bad = ja.copy()
    ja_bad[0] = ja_bad[0] + 1
    assert mkl_pardiso._perm_cache_lookup(key1, ia, ja_bad) is None
    f = mkl_pardiso.MKLPardisoFactor(G2.shape[0], ia2, ja2)
    f.factorize_inplace(a2)
    b = rng.standard_normal(G2.shape[0])
    np.testing.assert_allclose(G2 @ f.solve(b), b, rtol=1e-9, atol=1e-9)


def test_pardiso_perm_cache_lru_bound():
    mkl_pardiso.clear_pardiso_perm_cache()
    for k in range(mkl_pardiso._PERM_CACHE_MAX_ENTRIES + 3):
        ia = np.array([0, 1, 2 + k % 1], dtype=np.int32)
        ja = np.array([0, k + 1], dtype=np.int32)
        mkl_pardiso._perm_cache_store((k,), ia, ja, np.arange(2, dtype=np.int32))
    assert len(mkl_pardiso._PERM_CACHE) == mkl_pardiso._PERM_CACHE_MAX_ENTRIES
    mkl_pardiso.clear_pardiso_perm_cache()
    assert len(mkl_pardiso._PERM_CACHE) == 0


@pytest.mark.skipif(
    se_math.CHOLMOD_ANALYZE_AAT is None or se_math.CholmodNotPositiveDefiniteError is None,
    reason="CHOLMOD 不可用",
)
def test_cholmod_aat_keeps_symbolic_after_not_pd_failure():
    rng = np.random.default_rng(5)
    n, m = 40, 120
    A = sp.random(n, m, density=0.08, format="csc", random_state=5)
    A = (A + sp.eye(n, m, format="csc")).tocsc()
    rhs = rng.standard_normal(n)
    # 同模式但第 0 行全零（A A^T 奇异）的操作数
    A_bad = A.copy()
    A_bad.data[A_bad.indices == 0] = 0.0
    solver = se_math.CholmodAAtNormalEquationSolver()
    sol_bad, _ = solver.solve(A_bad, rhs, damping=0.0, allow_slow_fallback=False, auto_scale=False)
    assert not np.all(np.isfinite(sol_bad))
    kept = solver._cholmod_factor
    assert kept is not None  # 非正定失败保留符号分析
    assert solver.last_cholmod_factor is None  # 失败因子不对外暴露
    # 清除同模式无阻尼失败预判（第五轮），以便本用例直接验证符号分析复用
    solver._record_undamped_spd_outcome(False)
    sol, _ = solver.solve(A, rhs, damping=0.0, allow_slow_fallback=False, auto_scale=False)
    assert solver._cholmod_factor is kept  # 同模式复用已保留的分析
    fresh, _ = se_math.CholmodAAtNormalEquationSolver().solve(A, rhs, damping=0.0, allow_slow_fallback=False, auto_scale=False)
    assert np.array_equal(sol, fresh)
    np.testing.assert_allclose((A @ A.T) @ sol, rhs, rtol=1e-8, atol=1e-8)
