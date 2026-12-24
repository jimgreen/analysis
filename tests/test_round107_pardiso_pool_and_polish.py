"""R107 PARDISO 进程级 LRU 符号句柄复用池、ALM 精修 Chord-Newton 与多能高频优化专项单测。"""

import numpy as np
import pytest
from scipy.sparse import csc_matrix, diags, triu

from secore import mkl_pardiso as mp
from secore import se_math


def _make_spd_upper_csr(n: int, seed: int = 107):
    """构造严格对称正定带状矩阵并提取上三角 CSR (ia, ja, a) 与稀疏 CSR。"""
    rng = np.random.default_rng(seed)
    off = rng.uniform(-0.15, -0.05, size=n - 1)
    diag = np.full(n, 4.0, dtype=np.float64) + rng.uniform(0.0, 1.0, size=n)
    G = diags([off, diag, off], offsets=[-1, 0, 1], format="csr", dtype=np.float64)
    U = triu(G, format="csr")
    U.sort_indices()
    return G, U.indptr.astype(np.int32), U.indices.astype(np.int32), U.data.astype(np.float64)


def test_pardiso_symbolic_pool_reuse_and_exact_0ulp():
    """验证 MKLPardisoFactor 进程级 LRU 符号句柄池在同结构反复建毁下 100% 命中且解 0-ULP 逐位一致。"""
    if not mp.is_mkl_pardiso_available():
        pytest.skip("MKL PARDISO 不可用")
    mp.clear_pardiso_symbolic_pool()
    n = 1200  # >= _PARDISO_SYMBOLIC_POOL_MIN_N (1000)
    G, ia, ja, a1 = _make_spd_upper_csr(n, seed=1071)
    G2, _, _, a2 = _make_spd_upper_csr(n, seed=1072)
    rhs = np.linspace(1.0, 2.0, n, dtype=np.float64)

    # 首次构造：执行 phase=11 符号分析
    f1 = mp.MKLPardisoFactor(n, ia, ja, two_level_factorization=True)
    f1.factorize_inplace(a1)
    x1_ref = f1.solve(rhs)
    assert f1.release_to_pool() is True

    st_after_put = mp.get_pardiso_symbolic_pool_stats()
    assert st_after_put["size"] >= 1
    hits_before = st_after_put["hits"]

    # 第二次构造同结构矩阵：应直接从池中借出，跳过 phase=11，且对同一数值矩阵解逐位一致
    f2 = mp.MKLPardisoFactor(n, ia, ja, two_level_factorization=True)
    st_after_hit = mp.get_pardiso_symbolic_pool_stats()
    assert st_after_hit["hits"] == hits_before + 1
    f2.factorize_inplace(a1)
    x1_pooled = f2.solve(rhs)
    np.testing.assert_array_equal(x1_pooled, x1_ref)

    # 对同结构不同数值矩阵 a2 也能正确重分解求解
    f2.factorize_inplace(a2)
    x2 = f2.solve(rhs)
    assert float(np.linalg.norm(G2 @ x2 - rhs, np.inf)) < 1e-11
    f2.close()
    mp.clear_pardiso_symbolic_pool()
    assert mp.get_pardiso_symbolic_pool_stats()["size"] == 0


def test_pardiso_symbolic_pool_lru_eviction_bounded():
    """验证进程级 LRU 池严格受最大容量约束，不会无限驻留内存。"""
    if not mp.is_mkl_pardiso_available():
        pytest.skip("MKL PARDISO 不可用")
    mp.clear_pardiso_symbolic_pool()
    cap = mp._PARDISO_SYMBOLIC_POOL_MAX_TOTAL
    for k in range(cap + 3):
        n = 1010 + k
        _, ia, ja, a = _make_spd_upper_csr(n, seed=200 + k)
        fac = mp.MKLPardisoFactor(n, ia, ja, two_level_factorization=False)
        fac.factorize_inplace(a)
        assert fac.release_to_pool() is True
    st = mp.get_pardiso_symbolic_pool_stats()
    assert st["size"] == cap
    assert st["evicts"] >= 3
    mp.clear_pardiso_symbolic_pool()
    assert mp.get_pardiso_symbolic_pool_stats()["size"] == 0


def test_pardiso_symbolic_pool_destroy_returns_zero_and_zeroes_pt():
    """验证被淘汰句柄调用 _destroy_symbolic_payload 时严格返回 MKL 错误码 0 且清空内部指针 pt，杜绝原生内存泄漏。"""
    if not mp.is_mkl_pardiso_available():
        pytest.skip("MKL PARDISO 不可用")
    mp.clear_pardiso_symbolic_pool()
    n = 1024
    _, ia, ja, a = _make_spd_upper_csr(n, seed=307)
    fac = mp.MKLPardisoFactor(n, ia, ja, two_level_factorization=True)
    fac.factorize_inplace(a)
    pt_ref = fac._pt
    assert bool(np.any(pt_ref != 0))
    assert fac.release_to_pool() is True
    # 直接手动弹出并销毁，验证精确返回 err==0 且 pt 清零
    with mp._PARDISO_SYMBOLIC_POOL_LOCK:
        _, bucket = mp._PARDISO_SYMBOLIC_POOL.popitem(last=False)
        payload = bucket.pop()
        mp._PARDISO_SYMBOLIC_POOL_TOTAL -= 1
    rc = mp._destroy_symbolic_payload(payload)
    assert rc == 0
    assert not bool(np.any(pt_ref != 0))


def test_polish_electric_projection_chord_newton_accuracy():
    """验证 _polish_electric_projection 引入 Chord-Newton 与渐近平台早停后仍满足 <= 1e-12 精度契约。"""
    n_eq = 20
    n_free = 900  # >= 800 触发 polish_solver + Chord-Newton 分支
    n = n_eq + n_free
    rng = np.random.default_rng(1073)
    x_true = rng.uniform(0.95, 1.05, size=n)
    x0 = x_true.copy()
    x0[n_eq:] += rng.uniform(-0.02, 0.02, size=n_free)

    # 构造带弱二次非线性的良态自由列观测与线性等式行
    # 自由列测点: z_k = x_k + 0.05 * (x_k - 1)^2 + 0.1 * x_{k+1}
    rows = []
    cols = []
    # 等式行 0..n_eq-1 仅依赖 0..n_eq-1
    eq_idx = np.arange(n_eq, dtype=np.int64)
    z_target = np.empty(n, dtype=np.float64)
    z_target[:n_eq] = x_true[:n_eq]
    z_target[n_eq:] = x_true[n_eq:] + 0.05 * (x_true[n_eq:] - 1.0) ** 2
    z_target[n_eq:-1] += 0.1 * x_true[n_eq + 1 :]

    def eval_fn(xv):
        ze = np.empty(n, dtype=np.float64)
        ze[:n_eq] = xv[:n_eq]
        ze[n_eq:] = xv[n_eq:] + 0.05 * (xv[n_eq:] - 1.0) ** 2
        ze[n_eq:-1] += 0.1 * xv[n_eq + 1 :]
        return ze, z_target - ze

    def jac_fn(xv):
        diag_d = np.ones(n, dtype=np.float64)
        diag_d[n_eq:] += 0.1 * (xv[n_eq:] - 1.0)
        off_d = np.zeros(n - 1, dtype=np.float64)
        off_d[n_eq:] = 0.1
        return diags([diag_d, off_d], offsets=[0, 1], format="csr", dtype=np.float64)

    class _Chk:
        eq_tolerance = 1e-6
        free_relative_drop = 1.0

    chk = _Chk()
    ze0, r0 = eval_fn(x0)
    weights = np.ones(n, dtype=np.float64)
    weights[:n_eq] = 1e6
    scales = np.ones(n_eq, dtype=np.float64)

    x_out, ze_out, r_out, eq_err = se_math._polish_electric_projection(
        chk, x0, ze0, r0, weights, eq_idx, scales, eval_fn, jac_fn, None, None
    )
    assert eq_err <= 1e-12
    assert chk.free_relative_drop <= 1e-12
    assert float(np.max(np.abs(x_out - x_true))) < 1e-6
