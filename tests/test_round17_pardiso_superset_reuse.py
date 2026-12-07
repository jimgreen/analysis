"""第 17 轮：MKL PARDISO 原生子集超集装配、有界单调并集与盒约束求解器跨抖动复用单元测试。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import secore.mkl_pardiso as mp  # noqa: E402
import secore.se_math as sm  # noqa: E402


def _upper_dense_from_csr(n: int, ia: np.ndarray, ja: np.ndarray, a: np.ndarray) -> np.ndarray:
    """将 0-based 上三角 CSR 还原为完整对称稠密矩阵，用于严格数值比对。"""
    u = sp.csr_matrix((a, ja, ia), shape=(n, n)).toarray()
    return u + u.T - np.diag(np.diag(u))


def test_superset_reuse_env_parsing(monkeypatch):
    """环境变量 SE_PARDISO_SUPERSET_REUSE 缺省开启并正确解析开关值。"""
    monkeypatch.delenv("SE_PARDISO_SUPERSET_REUSE", raising=False)
    assert mp.pardiso_superset_reuse_enabled() is True
    for v in ("0", "false", "OFF", "no"):
        monkeypatch.setenv("SE_PARDISO_SUPERSET_REUSE", v)
        assert mp.pardiso_superset_reuse_enabled() is False
    for v in ("1", "true", "on", "yes"):
        monkeypatch.setenv("SE_PARDISO_SUPERSET_REUSE", v)
        assert mp.pardiso_superset_reuse_enabled() is True


def test_build_upper_csr_subset_reuse_and_monotonic_union(monkeypatch):
    """验证稀疏子集直接复用超集模式，以及新增越界项触发单调并集后旧模式不再重建，且数值严格精确。"""
    monkeypatch.setenv("SE_PARDISO_SUPERSET_REUSE", "1")
    rng = np.random.default_rng(2026)
    n, m = 80, 120
    A1 = (sp.random(n, m, density=0.06, random_state=rng, format="csc") + sp.eye(n, m, format="csc")).tocsc()
    beta = 1e-3

    # 1. 初次构建超集模式
    ia1, ja1, a1, pat1 = mp.build_upper_csr_from_aat(A1, damping=beta, cached_pattern=None)
    ref1 = (A1 @ A1.T).toarray() + beta * np.eye(n)
    np.testing.assert_allclose(_upper_dense_from_csr(n, ia1, ja1, a1), ref1, atol=1e-11, rtol=1e-11)

    # 2. 构造稀疏子集（删去若干非零元并更换数值）：必须零重建复用 pat1 且数值完全一致
    A_sub = A1.copy()
    keep_mask = np.arange(A_sub.nnz) % 5 != 0
    A_sub.data[~keep_mask] = 0.0
    A_sub.eliminate_zeros()
    A_sub.data = A_sub.data * 1.37
    ia2, ja2, a2, pat2 = mp.build_upper_csr_from_aat(A_sub, damping=beta, cached_pattern=pat1)
    assert pat2 is pat1
    ref_sub = (A_sub @ A_sub.T).toarray() + beta * np.eye(n)
    np.testing.assert_allclose(_upper_dense_from_csr(n, ia2, ja2, a2), ref_sub, atol=1e-11, rtol=1e-11)

    # 3. 引入新的越界耦合项（新增一列连接两个原先未耦合的行）：触发有界单调超集并集
    A_ext = A_sub.tolil()
    A_ext[0, m - 1] = 2.5
    A_ext[n - 1, m - 1] = -1.8
    A_ext = A_ext.tocsc()
    ia3, ja3, a3, pat3 = mp.build_upper_csr_from_aat(A_ext, damping=beta, cached_pattern=pat2)
    ref_ext = (A_ext @ A_ext.T).toarray() + beta * np.eye(n)
    np.testing.assert_allclose(_upper_dense_from_csr(n, ia3, ja3, a3), ref_ext, atol=1e-11, rtol=1e-11)

    # 4. 回到 A1（含被 A_sub 删掉的旧耦合位）：因 pat3 已做单调并集，必须直接复用 pat3 不再重建
    ia4, ja4, a4, pat4 = mp.build_upper_csr_from_aat(A1, damping=beta, cached_pattern=pat3)
    assert pat4 is pat3
    np.testing.assert_allclose(_upper_dense_from_csr(n, ia4, ja4, a4), ref1, atol=1e-11, rtol=1e-11)


@pytest.mark.skipif(not mp.is_mkl_pardiso_available(), reason="需要 MKL PARDISO")
def test_seed_pardiso_upper_pattern_and_box_pinned_reuse(monkeypatch):
    """验证大维盒约束求解器在 A_csc 微小 nnz 抖动时复用同一求解器实例且数值与关闭开关一致。"""
    n = 3050
    rng = np.random.default_rng(42)
    # 构造带三对角耦合的稀疏正定 A（每列 2 非零）
    rows = np.concatenate([np.arange(n), np.arange(n - 1), np.arange(1, n)])
    cols = np.concatenate([np.arange(n), np.arange(n, 2 * n - 1), np.arange(n, 2 * n - 1)])
    vals = np.concatenate([
        np.full(n, 2.0),
        rng.uniform(0.3, 0.8, size=n - 1),
        -rng.uniform(0.3, 0.8, size=n - 1),
    ])
    A_full = sp.csc_matrix((vals, (rows, cols)), shape=(n, 2 * n - 1))
    A_sub = A_full.copy()
    A_sub.data[n + 5] = 0.0
    A_sub.eliminate_zeros()

    rhs = rng.normal(size=n)
    pinned = np.array([0, 10, 100, 1500, n - 1], dtype=np.intp)

    # 先验证预种接口
    s_seed = sm.CholmodAAtNormalEquationSolver(assume_fixed_pattern=False, ordering_method="amd")
    assert s_seed.seed_pardiso_upper_pattern(A_full) is True
    s_seed._reset_pardiso()

    # 对比开关关闭 vs 开启
    monkeypatch.setenv("SE_PARDISO_SUPERSET_REUSE", "0")
    cache_off: dict = {}
    dx_off_1, ok_o1 = sm.solve_box_pinned_normal_equations(A_full, None, rhs, pinned, damping=1e-3, solver_cache=cache_off, auto_scale=False)
    dx_off_2, ok_o2 = sm.solve_box_pinned_normal_equations(A_sub, None, rhs, pinned, damping=1e-3, solver_cache=cache_off, auto_scale=False)
    assert ok_o1 and ok_o2
    if cache_off.get("solver") is not None:
        cache_off["solver"]._reset_pardiso()

    monkeypatch.setenv("SE_PARDISO_SUPERSET_REUSE", "1")
    cache_on: dict = {}
    dx_on_1, ok_n1 = sm.solve_box_pinned_normal_equations(A_full, None, rhs, pinned, damping=1e-3, solver_cache=cache_on, auto_scale=False)
    solver_1 = cache_on.get("solver")
    dx_on_2, ok_n2 = sm.solve_box_pinned_normal_equations(A_sub, None, rhs, pinned, damping=1e-3, solver_cache=cache_on, auto_scale=False)
    solver_2 = cache_on.get("solver")
    assert ok_n1 and ok_n2
    assert solver_1 is not None and solver_2 is solver_1
    np.testing.assert_allclose(dx_on_1, dx_off_1, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(dx_on_2, dx_off_2, atol=1e-10, rtol=1e-10)
    solver_2._reset_pardiso()
