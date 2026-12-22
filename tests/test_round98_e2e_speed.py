"""R98 端到端求解提速专项单元测试（100% 数学逐位等价缓存与只读冻结）。

覆盖：
1. `fast_csc_hstack_pair(..., cache=...)` 只读拓扑复用与逐位一致性；
2. `CholmodAAtNormalEquationPlan.from_jacobian`、`LowerNormalEquationCscPlan.from_jacobian` 与 `pad_curvature_columns_to_slots` 输出拓扑的只读冻结与 O(1) 增量有序标记；
3. `CholmodAAtNormalEquationSolver.clone_symbolic_pattern_only()` 继承超集符号模式且完全隔离数值/预判/子图缓存；
4. `build_upper_csr_from_aat` 多槽 `sub_tmaps` LRU 缓存命中（消除交替模式重复构造转置映射）。
"""

import numpy as np
import pytest
from scipy.sparse import csc_matrix, csr_matrix

from secore.mkl_pardiso import build_upper_csr_from_aat, is_mkl_pardiso_available
from secore.se_math import (
    CholmodAAtNormalEquationPlan,
    CholmodAAtNormalEquationSolver,
    LowerNormalEquationCscPlan,
    build_canonical_csc_fast,
    fast_csc_hstack_pair,
    pad_curvature_columns_to_slots,
)


def test_r98_fast_csc_hstack_pair_readonly_cache_reuse():
    """验证 fast_csc_hstack_pair 传入 cache 时只读拓扑复用、数值逐位一致且无别名污染。"""
    a_indptr = np.array([0, 2, 3], dtype=np.int32)
    a_indices = np.array([0, 2, 1], dtype=np.int32)
    a_indptr.flags.writeable = False
    a_indices.flags.writeable = False
    A1 = build_canonical_csc_fast(np.array([1.5, -2.0, 3.0]), a_indices, a_indptr, (4, 2), has_sorted_indices=True, has_canonical_format=True)
    A2 = build_canonical_csc_fast(np.array([4.5, 1.0, -0.5]), a_indices, a_indptr, (4, 2), has_sorted_indices=True, has_canonical_format=True)

    b_indptr = np.array([0, 1, 3], dtype=np.int32)
    b_indices = np.array([3, 0, 2], dtype=np.int32)
    b_indptr.flags.writeable = False
    b_indices.flags.writeable = False
    B1 = build_canonical_csc_fast(np.array([2.5, 0.5, -1.5]), b_indices, b_indptr, (4, 2), has_sorted_indices=True, has_canonical_format=True)
    B2 = build_canonical_csc_fast(np.array([-3.0, 7.0, 8.0]), b_indices, b_indptr, (4, 2), has_sorted_indices=True, has_canonical_format=True)

    cache = {}
    M1 = fast_csc_hstack_pair(A1, B1, cache=cache)
    M2 = fast_csc_hstack_pair(A2, B2, cache=cache)

    assert not M1.indptr.flags.writeable
    assert not M1.indices.flags.writeable
    assert M2.indptr is M1.indptr
    assert M2.indices is M1.indices
    assert M2.data is not M1.data
    np.testing.assert_array_equal(M1.toarray(), np.hstack([A1.toarray(), B1.toarray()]))
    np.testing.assert_array_equal(M2.toarray(), np.hstack([A2.toarray(), B2.toarray()]))


def test_r98_aat_plan_lower_plan_and_curv_slot_readonly_freeze():
    """验证 AAt/Lower 计划与曲率固定槽位模板的稀疏拓扑数组均已只读冻结且 O(1) 维护有序标志。"""
    H = csr_matrix(
        np.array(
            [
                [1.0, 0.0, 2.0],
                [0.0, 3.0, 1.0],
                [2.0, -1.0, 0.0],
            ],
            dtype=np.float64,
        )
    )
    plan = CholmodAAtNormalEquationPlan.from_jacobian(H)
    assert not plan.A.indptr.flags.writeable
    assert not plan.A.indices.flags.writeable
    assert not plan.h_rows.flags.writeable

    lplan = LowerNormalEquationCscPlan.from_jacobian(H)
    assert not lplan.h_indptr.flags.writeable
    assert not lplan.h_indices.flags.writeable

    V = csc_matrix(np.array([[1.0, 0.0], [0.0, 2.0], [3.0, 0.0]], dtype=np.float64))
    V.sort_indices()
    slot_state = {}
    P1 = pad_curvature_columns_to_slots(V, slot_state)
    P2 = pad_curvature_columns_to_slots(V, slot_state)
    assert not P1.indptr.flags.writeable
    assert not P1.indices.flags.writeable
    assert P2.indptr is P1.indptr
    assert P2.indices is P1.indices
    assert slot_state["tmpl_sorted"] is True
    assert slot_state["tmpl_canonical"] is True


def test_r98_clone_symbolic_pattern_only_isolation():
    """验证 clone_symbolic_pattern_only 继承符号超集且与原求解器 100% 状态隔离。"""
    rng = np.random.default_rng(9801)
    n, m = 40, 80
    A_dense = rng.normal(0.0, 1.0, size=(n, m))
    A_dense[np.abs(A_dense) < 1.3] = 0.0
    for i in range(n):
        A_dense[i, i] = 3.0
    A = csc_matrix(A_dense)
    rhs = rng.normal(0.0, 1.0, size=n)

    base_solver = CholmodAAtNormalEquationSolver(assume_fixed_pattern=True)
    x_base, _ = base_solver.solve(A, rhs, damping=1e-6, return_factor_diag=False, auto_scale=False)

    clone = base_solver.clone_symbolic_pattern_only()
    assert clone is not base_solver
    assert clone._pardiso_factor is None
    assert clone._undamped_spd_fail_streak == 0
    if base_solver._pardiso_upper_pattern is not None:
        assert clone._pardiso_upper_pattern is not None
        assert clone._pardiso_upper_pattern is not base_solver._pardiso_upper_pattern
        assert clone._pardiso_upper_pattern["ia"] is base_solver._pardiso_upper_pattern["ia"]
        assert "last_sub_tmap" not in clone._pardiso_upper_pattern
        assert "sub_tmaps" not in clone._pardiso_upper_pattern

    # 在 clone 上故意修改预判计数并求解，验证不影响原求解器
    clone._undamped_spd_fail_streak = 3
    x_clone, _ = clone.solve(A, rhs, damping=1e-6, return_factor_diag=False, auto_scale=False)
    np.testing.assert_allclose(x_clone, x_base, rtol=1e-12, atol=1e-12)
    assert base_solver._undamped_spd_fail_streak == 0
    clone._reset_pardiso()
    # 释放 clone 后原求解器仍能正常复算
    x_base_again, _ = base_solver.solve(A, rhs, damping=1e-6, return_factor_diag=False, auto_scale=False)
    np.testing.assert_allclose(x_base_again, x_base, rtol=1e-12, atol=1e-12)


def test_r98_sub_tmaps_lru_caches_alternating_subpatterns():
    """验证 build_upper_csr_from_aat 的 4 槽 sub_tmaps LRU 能在交替子模式间稳定命中缓存。"""
    if not is_mkl_pardiso_available():
        pytest.skip("MKL PARDISO not available")
    n = 12
    base = np.eye(n, dtype=np.float64)
    A_sup = csc_matrix(np.hstack([base, np.roll(base, 1, axis=0), np.roll(base, 2, axis=0)]))
    _, _, _, pat = build_upper_csr_from_aat(A_sup, damping=1e-3, cached_pattern=None)

    A_sub1 = csc_matrix(np.hstack([base, np.roll(base, 1, axis=0)]))
    A_sub2 = csc_matrix(np.hstack([base, np.roll(base, 2, axis=0)]))
    build_upper_csr_from_aat(A_sub1, damping=1e-3, cached_pattern=pat)
    build_upper_csr_from_aat(A_sub2, damping=1e-3, cached_pattern=pat)
    sub_tmaps = pat.get("sub_tmaps")
    if sub_tmaps is not None:
        assert len(sub_tmaps) == 2
        # 交替再次访问 A_sub1 时应命中并提升至队首，不增加槽位数
        build_upper_csr_from_aat(A_sub1, damping=1e-3, cached_pattern=pat)
        assert len(pat["sub_tmaps"]) == 2
        assert pat["sub_tmaps"][0][0] == A_sub1.shape
