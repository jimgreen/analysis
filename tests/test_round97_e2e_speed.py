"""R97 端到端求解提速单元测试：原生稀疏散射核、交流只读递归冻结、PARDISO 精确对角透传与欠标定紧凑索引等价性。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pytest
from scipy.sparse import csc_matrix, csr_matrix

from secore.ac_se import ACStateEstimator
from secore.mkl_pardiso import MKLPardisoFactor, build_upper_csr_from_aat, is_mkl_pardiso_available
from secore.native_kernels import (
    is_native_kernels_available,
    scatter_chunk_to_csr_data_native,
)
from secore.se_math import (
    CholmodAAtNormalEquationSolver,
    SparseJacobianBuilder,
    compute_adaptive_bad_threshold,
)


def test_scatter_chunk_to_csr_data_native_exact_direct_and_mixed():
    """验证原生散射核在全唯一槽直写与混合重复槽累加模式下与 NumPy / np.add.at 逐位一致。"""
    assert is_native_kernels_available()
    rng = np.random.default_rng(2026097)

    # 1) 全唯一槽直写模式（int32 与 int64）
    tgt_ref = np.zeros(50, dtype=np.float64)
    tgt_nat = np.zeros(50, dtype=np.float64)
    slots = rng.choice(50, size=30, replace=False).astype(np.int32)
    vals = rng.normal(size=30)
    tgt_ref[slots] = vals
    assert scatter_chunk_to_csr_data_native(tgt_nat, vals, None, slots, None, None)
    np.testing.assert_array_equal(tgt_nat, tgt_ref)

    tgt_nat64 = np.zeros(50, dtype=np.float64)
    assert scatter_chunk_to_csr_data_native(tgt_nat64, vals, None, slots.astype(np.int64), None, None)
    np.testing.assert_array_equal(tgt_nat64, tgt_ref)

    # 2) 混合唯一槽写入 + 重复槽累加模式（严格验证与 np.add.at 逐位浮点一致）
    tgt_ref2 = rng.normal(size=40)
    tgt_nat2 = tgt_ref2.copy()
    vals2 = rng.normal(size=25)
    u_pos = np.array([0, 2, 4, 7, 9, 12], dtype=np.int32)
    u_slots = np.array([1, 5, 8, 13, 21, 33], dtype=np.int32)
    d_pos = np.array([1, 3, 5, 6, 8, 10, 11, 14, 15], dtype=np.int64)
    d_slots = np.array([2, 2, 2, 10, 10, 2, 19, 19, 10], dtype=np.int32)

    tgt_ref2[u_slots] = vals2[u_pos]
    np.add.at(tgt_ref2, d_slots, vals2[d_pos])
    assert scatter_chunk_to_csr_data_native(tgt_nat2, vals2, u_pos, u_slots, d_pos, d_slots)
    np.testing.assert_array_equal(tgt_nat2, tgt_ref2)


def test_sparse_jacobian_builder_fixed_refresh_with_duplicates():
    """验证 SparseJacobianBuilder 固定模式直接刷新接入原生散射核后（含重复槽叠加）逐位一致。"""
    b = SparseJacobianBuilder((6, 5))
    b._assume_fixed_pattern = True
    r1 = np.array([0, 1, 2, 2], dtype=np.int64)
    c1 = np.array([0, 1, 2, 2], dtype=np.int64)
    r1.flags.writeable = False
    c1.flags.writeable = False
    r2 = np.array([2, 3, 4, 5], dtype=np.int64)
    c2 = np.array([2, 3, 4, 0], dtype=np.int64)
    r2.flags.writeable = False
    c2.flags.writeable = False

    v1a = np.array([1.5, -2.0, 3.0, 4.5], dtype=np.float64)
    v2a = np.array([0.25, 5.0, -6.0, 7.0], dtype=np.float64)
    b.add_many(r1, c1, v1a)
    b.add_many(r2, c2, v2a)
    m1 = b.to_csr()
    assert m1[2, 2] == pytest.approx(3.0 + 4.5 + 0.25)

    # 第二轮命中固定模式 data-only 刷新 + 原生散射核
    b.reset()
    v1b = np.array([2.5, 1.0, -1.5, 8.25], dtype=np.float64)
    v2b = np.array([0.75, -3.0, 9.0, 4.0], dtype=np.float64)
    b.add_many(r1, c1, v1b)
    b.add_many(r2, c2, v2b)
    m2 = b.to_csr()
    expected = csr_matrix(
        (
            np.concatenate([v1b, v2b]),
            (np.concatenate([r1, r2]), np.concatenate([c1, c2])),
        ),
        shape=(6, 5),
    )
    np.testing.assert_allclose(m2.toarray(), expected.toarray(), rtol=0.0, atol=1e-15)


def test_freeze_plan_readonly_arrays_recursive():
    """验证交流量测计划递归只读冻结覆盖嵌套 dict/tuple/list 且不冻结 handled_mask。"""
    a1 = np.array([1, 2, 3], dtype=np.int64)
    a2 = np.array([4, 5], dtype=np.int32)
    a3 = np.array([True, False], dtype=bool)
    f1 = np.array([1.0, 2.0], dtype=np.float64)
    hm = np.array([True, True], dtype=bool)
    plan = {
        "rows": a1,
        "handled_mask": hm,
        "vals": f1,
        "nested_tuple": (a2, f1),
        "nested_dict": {"sub_mask": a3},
    }
    ACStateEstimator._freeze_plan_readonly_arrays(plan)
    assert not plan["rows"].flags.writeable
    assert not plan["nested_tuple"][0].flags.writeable
    assert not plan["nested_dict"]["sub_mask"].flags.writeable
    assert plan["handled_mask"].flags.writeable
    assert plan["vals"].flags.writeable


def test_pardiso_factorize_inplace_exact_base_diag_passthrough():
    """验证大阻尼弱对角场景下透传 exact_base_diag 与整矩阵重算结果完全逐位一致。"""
    if not is_mkl_pardiso_available():
        pytest.skip("MKL PARDISO 不可用")
    rng = np.random.default_rng(97)
    n = 40
    m = 80
    A_dense = rng.normal(scale=0.1, size=(n, m))
    # 构造极弱对角列 + 大阻尼以强制触发 need_exact_weak 分支
    A_dense[0, :] *= 1e-6
    A_csc = csc_matrix(A_dense)
    beta = 100.0
    ia, ja, a, pat = build_upper_csr_from_aat(A_csc, damping=beta)
    exact_d = np.asarray((A_csc.multiply(A_csc)).sum(axis=1), dtype=np.float64).ravel()

    f1 = MKLPardisoFactor(n, ia, ja, upper_pattern=pat)
    f2 = MKLPardisoFactor(n, ia, ja, upper_pattern=pat)
    try:
        f1.factorize_inplace(a, aat_operand=A_csc, damping=beta)
        f2.factorize_inplace(a, aat_operand=None, damping=beta, exact_base_diag=exact_d)
        np.testing.assert_allclose(f2._base_diag, f1._base_diag, rtol=1e-14, atol=1e-15)
        rhs = rng.normal(size=n)
        np.testing.assert_allclose(f2.solve(rhs), f1.solve(rhs), rtol=1e-13, atol=1e-13)
    finally:
        f1.close()
        f2.close()


def test_compute_adaptive_bad_threshold_underscaled_compact_indexed():
    """验证欠标定多桶 + 稀疏组 + 记忆提交路径在紧凑索引重构后稳定检出真粗差且零误杀。"""
    rng = np.random.default_rng(202697)
    n_b0 = 200
    n_b1 = 12  # 稀疏权重子桶（样本 < 16），触发按组稀疏欠标定分支
    n_tot = n_b0 + n_b1

    # 模拟 0.05x 欠标定相对权重体系（连续半正态噪声 + 2 条极端真粗差）
    true_noise = np.abs(rng.normal(scale=0.04, size=n_tot))
    weights = np.concatenate([np.full(n_b0, 10.0), np.full(n_b1, 1000.0)])
    group_ids = np.zeros(n_tot, dtype=np.int64)
    z_est = np.linspace(1.0, 5.0, n_tot)
    res = true_noise / np.sqrt(weights)
    # 在主桶与稀疏桶各注入 1 条亚标称真粗差（norm ~ 2.6 < tau_scale=4.5，物理相对偏离 > 35%，触发欠标定下压检出）
    res[5] = 0.85
    res[n_b0 + 2] = 0.085
    z_est[n_b0 + 2] = 0.20
    z_vals = z_est + res
    norm = np.abs(res) * np.sqrt(weights)
    lev = np.full(n_tot, 0.2 / weights)  # 高冗余 (rel_red = 0.8)

    mem = {}
    tau_s, per_row = compute_adaptive_bad_threshold(
        base_threshold=4.5,
        n_effective=n_tot,
        normalized=norm,
        weights=weights,
        residual=res,
        z_values=z_vals,
        z_est=z_est,
        leverage=lev,
        group_ids=group_ids,
        rate_group_ids={0},
        converged=True,
        bucket_scale_memory=mem,
        update_scale_memory=True,
    )
    assert per_row is not None
    assert norm[5] > per_row[5]
    assert norm[n_b0 + 2] > per_row[n_b0 + 2]
    # 正常点不应被误杀
    clean_mask = np.ones(n_tot, dtype=bool)
    clean_mask[[5, n_b0 + 2]] = False
    assert int(np.count_nonzero(norm[clean_mask] > per_row[clean_mask])) == 0
    assert len(mem) > 0
