"""R100 端到端纯求解提速单元测试。"""

from __future__ import annotations

import types
import zlib

import numpy as np
import pytest
from scipy.sparse import csc_matrix, csr_matrix

from secore.fluid_se import FluidStateEstimator
from secore.mkl_pardiso import (
    MKLPardisoFactor,
    MKLPardisoFactorizationError,
    build_upper_csr_from_aat,
    is_mkl_pardiso_available,
)
from secore.se_math import CholmodAAtNormalEquationSolver, _bdr_residual_plateau_stop


@pytest.mark.skipif(not is_mkl_pardiso_available(), reason="MKL PARDISO unavailable")
def test_pardiso_two_level_solve_331_and_fail_fallback():
    """验证 MKLPardisoFactor(two_level_factorization=True) 1D/2D 求解、phase=331 与连续失败自保护降级。"""
    rng = np.random.default_rng(2026100)
    n = 2100
    m = 4600
    r0 = np.arange(n, dtype=np.int32)
    k = m - n
    u = rng.integers(0, n, size=k, dtype=np.int32)
    v = (u + rng.choice([1, 2, 47, 48], size=k)) % n
    cid = np.arange(n, n + k, dtype=np.int32)
    vv = rng.normal(0.0, 1.2, size=k)
    A = csc_matrix(
        (
            np.concatenate([rng.uniform(2.0, 5.0, n), vv, -vv]),
            (np.concatenate([r0, u, v]), np.concatenate([r0, cid, cid])),
        ),
        shape=(n, m),
    )
    A.sum_duplicates()
    A.sort_indices()
    G = (A @ A.T).tocsr()
    G.setdiag(G.diagonal() + 1e-4)
    ia, ja, a_val, pat = build_upper_csr_from_aat(A, damping=1e-4)

    fac = MKLPardisoFactor(n, ia, ja, upper_pattern=pat, two_level_factorization=True)
    try:
        assert fac._two_level_active is True
        assert int(fac._iparm[23]) == 10
        assert int(fac._iparm[4]) == 0
        fac.factorize_inplace(a_val, aat_operand=A, damping=1e-4)

        rhs1 = rng.normal(0.0, 1.0, size=n)
        x1 = fac.solve(rhs1)
        rel1 = float(np.linalg.norm(G @ x1 - rhs1) / np.linalg.norm(rhs1))
        assert rel1 < 1e-13

        rhs3 = rng.normal(0.0, 1.0, size=(n, 3))
        x3 = fac.solve(rhs3)
        rel3 = float(np.linalg.norm(G @ x3 - rhs3) / np.linalg.norm(rhs3))
        assert rel3 < 1e-13

        # phase=331 半边前代 ||y||^2 == rhs^T G^-1 rhs
        y1 = fac.solve_L_unpermuted(rhs1)
        assert np.isclose(float(y1 @ y1), float(rhs1 @ x1), rtol=1e-13, atol=0.0)

        # 触发 2 次奇异非正定失败（零行 -> err=-4）：验证自保护熔断降级至传统模式 iparm[23]=0 且随后能正常求解
        a_bad = a_val.copy()
        a_bad[ia[0] : ia[1]] = 0.0
        with pytest.raises(MKLPardisoFactorizationError):
            fac.factorize_inplace(a_bad, damping=0.0)
        assert fac._two_level_fail_count == 1
        assert fac._two_level_active is True

        with pytest.raises(MKLPardisoFactorizationError):
            fac.factorize_inplace(a_bad, damping=0.0)
        assert fac._two_level_fail_count == 2
        assert fac._two_level_active is False

        # 降级后重新分解原正定矩阵，应走经典模式恢复满精度解
        fac.factorize_inplace(a_val, aat_operand=A, damping=1e-4)
        assert int(fac._iparm[23]) == 0
        x1_after = fac.solve(rhs1)
        rel_after = float(np.linalg.norm(G @ x1_after - rhs1) / np.linalg.norm(rhs1))
        assert rel_after < 1e-13
    finally:
        fac.close()


def test_cholmod_solver_two_level_clone_and_cm_crc_shortcut(monkeypatch):
    """验证 two_level_factorization 随克隆继承，且只读 cm 避免 .ravel() 视图破环 _cm_expand_cache 指针短路。"""
    s = CholmodAAtNormalEquationSolver(assume_fixed_pattern=True, two_level_factorization=True)
    c = s.clone_symbolic_pattern_only()
    assert c.two_level_factorization is True

    rng = np.random.default_rng(20261001)
    n = 40
    m = 80
    A = csc_matrix(
        (
            np.concatenate([np.full(n, 3.0), rng.normal(0.0, 0.5, m - n)]),
            (np.concatenate([np.arange(n), rng.integers(0, n, m - n)]), np.arange(m)),
        ),
        shape=(n, m),
    )
    A.sum_duplicates()
    A.sort_indices()
    A.indptr.flags.writeable = False
    A.indices.flags.writeable = False
    cm = np.zeros(m, dtype=bool)
    cm[:10] = True
    cm.flags.writeable = False
    rhs = rng.normal(0.0, 1.0, size=n)

    # 首次求解建立 _cm_crc_cache 与 _cm_expand_cache
    dx1, _ = s.solve(A, rhs, damping=1e-4, auto_scale=True, constraint_col_mask=cm)
    assert np.all(np.isfinite(dx1))
    assert s._cm_crc_cache is not None and s._cm_crc_cache[0] is cm
    prev_expand = s._cm_expand_cache
    assert prev_expand is not None and prev_expand[3] is cm

    # 第二次求解（更换数据避免命中 _scaled_metric_cache，但保留只读拓扑与只读 cm）：应 0 次调用 zlib.crc32
    A2 = csc_matrix((A.data * 1.1, A.indices, A.indptr), shape=A.shape, copy=False)
    A2.has_sorted_indices = True
    A2.has_canonical_format = True
    crc_calls = []
    orig_crc = zlib.crc32

    def spy_crc(buf, *args, **kwargs):
        crc_calls.append(len(buf))
        return orig_crc(buf, *args, **kwargs)

    monkeypatch.setattr(zlib, "crc32", spy_crc)
    dx2, _ = s.solve(A2, rhs, damping=1e-4, auto_scale=True, constraint_col_mask=cm)
    assert np.all(np.isfinite(dx2))
    assert s._cm_expand_cache is prev_expand
    # 不应对只读 cm 或只读 indptr 再次做大数组 crc32
    assert not any(sz == cm.nbytes for sz in crc_calls)


def test_bdr_plateau_stop_readonly_crc_shortcut(monkeypatch):
    """验证 _bdr_residual_plateau_stop 在只读 weights/non_protected_mask 下第二次调用零 crc32。"""
    n = 64
    w = np.full(n, 100.0, dtype=np.float64)
    w.flags.writeable = False
    npm = np.ones(n, dtype=bool)
    npm.flags.writeable = False
    r = np.linspace(0.01, 5.0, n)
    state = {}

    _bdr_residual_plateau_stop(1, 100.0, r, w, npm, 3.0, state)
    assert "_w_cache" in state

    crc_calls = []
    orig_crc = zlib.crc32
    monkeypatch.setattr(zlib, "crc32", lambda b, *a, **kw: (crc_calls.append(1), orig_crc(b, *a, **kw))[1])
    _bdr_residual_plateau_stop(2, 99.9, r, w, npm, 3.0, state)
    assert len(crc_calls) == 0


def test_fluid_spgemm_static_left_csr_exact_parity():
    """验证 FluidStateEstimator._spgemm_static_left_csr 固定拓扑两段式缓存与标准 A @ B 逐位一致。"""
    rng = np.random.default_rng(20261002)
    # 构造类似真实管网关联矩阵 A（每列边恰连接 2 个不同节点，值为 +1 / -1）
    n_r, n_e, n_c = 15, 25, 30
    e_ids = np.arange(n_e, dtype=np.int32)
    r_from = rng.integers(0, n_r, size=n_e, dtype=np.int32)
    r_to = (r_from + rng.integers(1, n_r, size=n_e, dtype=np.int32)) % n_r
    A = csr_matrix(
        (
            np.concatenate([np.ones(n_e), -np.ones(n_e)]),
            (np.concatenate([r_from, r_to]), np.concatenate([e_ids, e_ids])),
        ),
        shape=(n_r, n_e),
        dtype=np.float64,
    )
    A.sum_duplicates()
    A.sort_indices()

    b_rows = np.repeat(np.arange(n_e, dtype=np.int32), 2)
    b_cols = rng.integers(0, n_c, size=2 * n_e, dtype=np.int32)
    B1 = csr_matrix((rng.normal(0.0, 2.0, size=2 * n_e), (b_rows, b_cols)), shape=(n_e, n_c), dtype=np.float64)
    B1.sum_duplicates()
    B1.sort_indices()
    B1.indptr.flags.writeable = False
    B1.indices.flags.writeable = False

    dummy = types.SimpleNamespace()
    fn = FluidStateEstimator._spgemm_static_left_csr

    # 第 1 次：冷启动建索引模板
    C1 = fn(dummy, "test_slot", A, B1)
    np.testing.assert_allclose(C1.toarray(), (A @ B1).toarray(), rtol=0.0, atol=1e-14)

    # 第 2 次（触发展开计划编译）与第 3 次（命中 O(nnz) 乘积散射，使用只读拓扑 build_canonical_csr_fast）
    from secore.se_math import build_canonical_csr_fast

    for scale in (1.7, -0.35):
        B_next = build_canonical_csr_fast(
            B1.data * scale,
            B1.indices,
            B1.indptr,
            B1.shape,
            has_sorted_indices=True,
            has_canonical_format=True,
        )
        C_next = fn(dummy, "test_slot", A, B_next)
        np.testing.assert_allclose(C_next.toarray(), (A @ B_next).toarray(), rtol=0.0, atol=1e-14)
    assert dummy._spgemm_static_caches["test_slot"]["plan"] not in (None, False)
