"""第八轮：纯 Python 提速路径（A·A^T 乘积项映射装配、盒约束钉住稳定拓扑复用）的逐位一致性与语义回归测试。"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from secore import mkl_pardiso as mp
from secore import se_math


def _se_like_A(n: int, m: int, seed: int) -> sp.csc_matrix:
    rng = np.random.default_rng(seed)
    rows, cols = [], []
    for k in range(m):
        c = int(rng.integers(2, 10)) if rng.random() < 0.3 else 2
        r = np.unique(rng.integers(0, n, size=c))
        rows.append(r)
        cols.append(np.full(r.size, k))
    rr = np.concatenate(rows)
    cc = np.concatenate(cols)
    A = sp.csc_matrix((rng.standard_normal(rr.size), (rr, cc)), shape=(n, m))
    A.sum_duplicates()
    A.sort_indices()
    return A


def _reference_upper(A: sp.csc_matrix, beta: float, ia: np.ndarray, ja: np.ndarray) -> np.ndarray:
    """直接用 SciPy A @ A.T (+ beta I) 计算并按超集 (ia, ja) 取值（缺失位为 0）。"""
    G = A.tocsr() @ A.T
    G = G.tocsr()
    if beta > 0.0:
        G = (G + sp.eye(G.shape[0], format="csr") * beta).tocsr()
    G.sort_indices()
    n = G.shape[0]
    out = np.zeros(ja.size, dtype=np.float64)
    rows = np.repeat(np.arange(n), np.diff(ia))
    sup = rows.astype(np.int64) * n + ja.astype(np.int64)
    gr = np.repeat(np.arange(n), np.diff(G.indptr))
    um = G.indices >= gr
    gk = gr[um].astype(np.int64) * n + G.indices[um].astype(np.int64)
    out[np.searchsorted(sup, gk)] = G.data[um]
    return out


@pytest.mark.parametrize("n,m,seed", [(300, 900, 1), (2500, 7000, 2)])
def test_aat_product_map_is_bitwise_identical_to_scipy(n, m, seed, monkeypatch):
    # 本用例校验纯 NumPy 乘积项映射路径的逐位一致性；原生内核已编译时其累加顺序不同（仅 ~1e-16 相对误差），须显式关闭
    monkeypatch.setattr(mp, "NATIVE_ASSEMBLE_AAT_UPPER_CSR", None)
    monkeypatch.setattr(mp, "NATIVE_BUILD_CSC_TRANSPOSE_MAP", None)
    rng = np.random.default_rng(seed + 100)
    A = _se_like_A(n, m, seed)
    ia, ja, _a0, pat = mp.build_upper_csr_from_aat(A)
    for it in range(3):
        A2 = A.copy()
        A2.data = rng.standard_normal(A2.data.size) * 10.0 ** rng.uniform(-3, 3, A2.data.size)
        if it == 2:
            A2.data[rng.random(A2.data.size) < 0.25] = 0.0
        for beta in (0.0, 1e-8, 2.5):
            ia2, ja2, got, pat2 = mp.build_upper_csr_from_aat(A2, damping=beta, cached_pattern=pat)
            assert pat2 is pat
            assert np.array_equal(got, _reference_upper(A2, beta, ia, ja))
    assert pat.get("aat_product_map") is not None


def test_aat_product_map_rejects_unsorted_columns_and_falls_back():
    A = _se_like_A(200, 600, 7)
    ia, ja, _a, pat = mp.build_upper_csr_from_aat(A)
    # 打乱一列内的行序：上三角键无法保证 i <= j，映射构建须安全失败并回退 SciPy 路径
    A_bad = A.copy()
    c = int(np.argmax(np.diff(A_bad.indptr)))
    s, e = A_bad.indptr[c], A_bad.indptr[c + 1]
    A_bad.indices[s:e] = A_bad.indices[s:e][::-1].copy()
    A_bad.data[s:e] = A_bad.data[s:e][::-1].copy()
    A_bad.has_sorted_indices = False
    assert mp._build_aat_product_map(A_bad, pat["sup_keys"], int(ja.size)) is None


def _box_pinned_problem(n: int, seed: int):
    rng = np.random.default_rng(seed)
    A = _se_like_A(n, 3 * n, seed)
    # 每个状态至少一条量测，保证正定
    extra = sp.csc_matrix((np.full(n, 2.0), (np.arange(n), np.arange(n))), shape=(n, n))
    A = sp.hstack([A, extra], format="csc")
    A.sort_indices()
    return A, rng


@pytest.mark.parametrize("n", [3200])
def test_box_pinned_stable_pattern_reuses_solver_and_matches_fresh_solve(n):
    A, rng = _box_pinned_problem(n, 21)
    cache: dict = {}
    solvers = []
    for t in range(5):
        pinned = np.unique(rng.choice(n, size=int(rng.integers(1, 40)), replace=False))
        rhs = rng.standard_normal(n)
        beta = (0.0, 1e-4)[t % 2]
        dx, ok = se_math.solve_box_pinned_normal_equations(A, None, rhs, pinned, damping=beta, solver_cache=cache)
        ref, ok_ref = se_math.solve_box_pinned_normal_equations(A, None, rhs, pinned, damping=beta, solver_cache={})
        assert ok and ok_ref
        assert np.all(dx[pinned] == 0.0)
        assert np.allclose(dx, ref, rtol=1e-11, atol=1e-12)
        solvers.append(cache["solver"])
    # 大规模下钉住集合变化不再重建求解器
    assert all(s is solvers[0] for s in solvers)


def test_box_pinned_resets_prediction_state_on_pinned_change():
    n = 3200
    A, rng = _box_pinned_problem(n, 22)
    cache: dict = {}
    p1 = np.array([1, 5, 9])
    se_math.solve_box_pinned_normal_equations(A, None, rng.standard_normal(n), p1, solver_cache=cache)
    s = cache["solver"]
    s._undamped_spd_fail_streak = 3
    s._undamped_spd_fail_key = ("k",)
    s._undamped_spd_predict_disabled = True
    # 同一钉住集合：保留状态
    se_math.solve_box_pinned_normal_equations(A, None, rng.standard_normal(n), p1, damping=1e-3, solver_cache=cache)
    assert cache["solver"] is s and s._undamped_spd_predict_disabled is True
    # 钉住集合变化：清空预判状态（与原先每个活跃集新建求解器语义一致）
    se_math.solve_box_pinned_normal_equations(A, None, rng.standard_normal(n), np.array([2, 7]), damping=1e-3, solver_cache=cache)
    assert cache["solver"] is s
    assert s._undamped_spd_predict_disabled is False and s._undamped_spd_fail_key is None


def test_box_pinned_small_systems_keep_per_pinned_set_solver():
    n = 600
    A, rng = _box_pinned_problem(n, 23)
    cache: dict = {}
    se_math.solve_box_pinned_normal_equations(A, None, rng.standard_normal(n), np.array([3]), solver_cache=cache)
    s1 = cache["solver"]
    se_math.solve_box_pinned_normal_equations(A, None, rng.standard_normal(n), np.array([4, 8]), solver_cache=cache)
    assert cache["solver"] is not s1
