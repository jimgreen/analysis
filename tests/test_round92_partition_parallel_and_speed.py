"""阶段 A+B+C 多核原生内核、去 SuperLU 抛光、盒约束模板缓存及精确舒尔补分区并行回归测试。"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import csc_matrix, diags, eye, hstack

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from secore.mkl_pardiso import MKLPardisoFactor, build_upper_csr_from_aat, is_mkl_pardiso_available
from secore.se_math import (
    CholmodAAtNormalEquationSolver,
    solve_box_pinned_normal_equations,
)
from secore.se_partition_parallel import (
    ExactSchurPartitionSolver,
    discover_bbd_partition,
    get_partition_parallel_mode,
)


def _make_synthetic_bbd_upper_csr(n_blocks: int = 12, blk_sz: int = 80, n_b: int = 24):
    """构造严格块箭头（BBD）对称正定矩阵的上三角 CSR，模拟高压协调边界 + 多个独立配电子区。"""
    rng = np.random.default_rng(2026)
    n_int = n_blocks * blk_sz
    n = n_int + n_b
    rows, cols, vals = [], [], []

    # 1. 各独立子区内部三对角 + 少量环网边（严格 SPD）
    for k in range(n_blocks):
        base = k * blk_sz
        for i in range(blk_sz):
            g = base + i
            rows.append(g)
            cols.append(g)
            vals.append(12.0 + float(rng.uniform(0.5, 3.0)))
            if i + 1 < blk_sz:
                w = float(rng.uniform(-1.5, -0.3))
                rows.append(g)
                cols.append(g + 1)
                vals.append(w)
            if i + 3 < blk_sz and (i % 7 == 0):
                w = float(rng.uniform(-0.4, -0.1))
                rows.append(g)
                cols.append(g + 3)
                vals.append(w)
        # 每个子区连接 3 个协调边界节点
        b_targets = [(k * 2 + j) % n_b for j in range(3)]
        for j, bt in enumerate(b_targets):
            rows.append(base + j)
            cols.append(n_int + bt)
            vals.append(float(rng.uniform(-0.8, -0.2)))

    # 2. 边界自身三对角 SPD
    for bi in range(n_b):
        g = n_int + bi
        rows.append(g)
        cols.append(g)
        vals.append(25.0 + float(rng.uniform(0.5, 2.0)))
        if bi + 1 < n_b:
            rows.append(g)
            cols.append(g + 1)
            vals.append(float(rng.uniform(-1.0, -0.2)))

    from scipy.sparse import csr_matrix

    U = csr_matrix((np.asarray(vals, dtype=np.float64), (rows, cols)), shape=(n, n))
    U.sum_duplicates()
    U.sort_indices()
    sep_hint = np.arange(n_int, n, dtype=np.int32)
    return n, U.indptr.astype(np.int32), U.indices.astype(np.int32), U.data.astype(np.float64), sep_hint


def test_exact_schur_partition_accuracy_and_incremental_reuse():
    """验证无冲突列打包精确舒尔补求解器与稠密/全局精确解误差 < 1e-11 且局部变动触发分片增量复用。"""
    n, ia, ja, a, sep_hint = _make_synthetic_bbd_upper_csr(n_blocks=16, blk_sz=60, n_b=20)
    plan = discover_bbd_partition(
        n,
        ia,
        ja,
        separator_hint=sep_hint,
        min_n=100,
        target_shards=8,
        max_boundary_ratio=0.20,
        max_single_cc_ratio=0.50,
    )
    assert plan is not None
    assert plan.n_shards == 8
    assert plan.n_components == 16
    assert plan.n_boundary == 20

    # 构造精确参考解（对称完整矩阵）
    from scipy.sparse import csr_matrix
    from scipy.sparse.linalg import spsolve

    U = csr_matrix((a, ja, ia), shape=(n, n))
    G_full = (U + U.T - diags(U.diagonal(), 0)).tocsc()
    rng = np.random.default_rng(7)
    rhs = rng.standard_normal(n)
    x_ref = spsolve(G_full, rhs)

    solver = ExactSchurPartitionSolver(n, ia, ja, plan)
    try:
        solver.factorize_upper_csr(a)
        x_sol = solver.solve(rhs)
        rel_err = float(np.linalg.norm(x_sol - x_ref) / np.linalg.norm(x_ref))
        assert rel_err < 1.0e-11, f"Exact Schur rel_err too high: {rel_err}"

        # 仅微调第 0 分片 1 个对角元，其余 7 个分片必须 100% 增量命中复用
        a2 = a.copy()
        n0 = int(plan.shard_nodes[0][0])
        a2[int(ia[n0])] += 1.5
        U2 = csr_matrix((a2, ja, ia), shape=(n, n))
        G2 = (U2 + U2.T - diags(U2.diagonal(), 0)).tocsc()
        x_ref2 = spsolve(G2, rhs)

        hits_before = solver._reuse_shard_hits
        solver.factorize_upper_csr(a2)
        x_sol2 = solver.solve(rhs)
        hits_delta = solver._reuse_shard_hits - hits_before
        rel_err2 = float(np.linalg.norm(x_sol2 - x_ref2) / np.linalg.norm(x_ref2))
        assert hits_delta == plan.n_shards - 1, f"Expected {plan.n_shards - 1} incremental shard hits, got {hits_delta}"
        assert rel_err2 < 1.0e-11, f"Incremental Schur rel_err too high: {rel_err2}"
    finally:
        solver.close()


def test_box_pinned_cached_template_consistency():
    """验证 solve_box_pinned_normal_equations 在缓存 A_pin 结构模板后跨活跃集结果精确一致。"""
    rng = np.random.default_rng(123)
    n_state = 3200
    # 稀疏带状 A_csc (n_state x n_state)
    A = (diags([4.0] * n_state, 0) + diags([-0.5] * (n_state - 1), 1) + diags([-0.3] * (n_state - 1), -1)).tocsc()
    rhs = rng.standard_normal(n_state)
    cm = np.zeros(n_state, dtype=bool)
    cm[::50] = True
    cache = {}
    pinned1 = np.array([10, 50, 200, 1500], dtype=np.intp)
    pinned2 = np.array([10, 80, 999, 2500, 3100], dtype=np.intp)
    try:
        dx1, ok1 = solve_box_pinned_normal_equations(A, None, rhs, pinned1, damping=1e-3, solver_cache=cache, constraint_col_mask=cm)
        dx2, ok2 = solve_box_pinned_normal_equations(A, None, rhs, pinned2, damping=1e-3, solver_cache=cache, constraint_col_mask=cm)
        assert ok1 and ok2
        assert np.all(dx1[pinned1] == 0.0)
        assert np.all(dx2[pinned2] == 0.0)
        # 与无缓存参考逐位比对
        dx2_ref, ok2_ref = solve_box_pinned_normal_equations(A, None, rhs, pinned2, damping=1e-3, solver_cache=None, constraint_col_mask=cm)
        assert ok2_ref
        assert np.max(np.abs(dx2 - dx2_ref)) < 1.0e-11
    finally:
        s = cache.get("solver")
        if s is not None and hasattr(s, "_reset_pardiso"):
            s._reset_pardiso()


def test_partition_parallel_env_switch():
    """验证环境变量 SE_PARTITION_PARALLEL 开关解析行为。"""
    prev = os.environ.get("SE_PARTITION_PARALLEL")
    try:
        os.environ["SE_PARTITION_PARALLEL"] = "off"
        assert get_partition_parallel_mode() == "off"
        os.environ["SE_PARTITION_PARALLEL"] = "on"
        assert get_partition_parallel_mode() == "on"
        os.environ["SE_PARTITION_PARALLEL"] = "auto"
        assert get_partition_parallel_mode() == "auto"
    finally:
        if prev is None:
            os.environ.pop("SE_PARTITION_PARALLEL", None)
        else:
            os.environ["SE_PARTITION_PARALLEL"] = prev


if __name__ == "__main__":
    test_exact_schur_partition_accuracy_and_incremental_reuse()
    test_box_pinned_cached_template_consistency()
    test_partition_parallel_env_switch()
    print("ALL ROUND92 PARTITION & SPEED TESTS PASSED!")
