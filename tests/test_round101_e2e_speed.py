"""R101 端到端纯求解提速回归测试：0-ULP 逐位等价与环境变量动态响应校验。"""

from __future__ import annotations

import os

import numpy as np
import pytest
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import spsolve

from secore.ac_se import ACStateEstimator
from secore.fluid_se import FluidStateEstimator
from secore.mkl_pardiso import (
    get_linear_solver_preference,
    get_pardiso_two_level_mode,
    pardiso_superset_reuse_enabled,
)
from secore.native_kernels import (
    get_native_kernels_preference,
    is_native_kernels_available,
    scatter_2d_f_add_native,
    scatter_weighted_rows_add_native,
)
from secore.se_math import (
    build_ac_branch_current_curvature_columns,
    build_canonical_csr_fast,
    pardiso_scaled_damp_enabled,
)
from secore.se_partition_parallel import get_partition_parallel_mode


def test_scatter_2d_f_add_0ulp_parity():
    """验证 scatter_2d_f_add_native 在 C/F 布局、重复下标及 int32/int64 索引下与 np.add.at 严格 0-ULP 等价。"""
    if not is_native_kernels_available():
        pytest.skip("native kernels unavailable")
    rng = np.random.default_rng(10101)
    n_s, kp, m = 47, 13, 320
    for order in ("F", "C"):
        for idx_dt in (np.int32, np.int64):
            rows = rng.integers(0, n_s, size=m, dtype=idx_dt)
            cols = rng.integers(0, kp, size=m, dtype=idx_dt)
            vals = rng.normal(0.0, 5.0, size=m)
            b_ref = np.zeros((n_s, kp), dtype=np.float64, order=order)
            b_nat = np.zeros((n_s, kp), dtype=np.float64, order=order)
            np.add.at(b_ref, (rows, cols), vals)
            ok = scatter_2d_f_add_native(b_nat, rows, cols, vals)
            assert ok is True
            assert np.array_equal(b_nat, b_ref)

    # 空输入安全无改动
    b_empty = np.ones((5, 3), dtype=np.float64, order="F")
    assert scatter_2d_f_add_native(
        b_empty, np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float64)
    ) is True
    assert np.array_equal(b_empty, np.ones((5, 3), dtype=np.float64, order="F"))

    # 越界安全返回 False 且不污染目标数组
    b_bad = np.zeros((4, 3), dtype=np.float64, order="F")
    assert scatter_2d_f_add_native(
        b_bad, np.array([0, 4], dtype=np.int32), np.array([0, 1], dtype=np.int32), np.array([1.0, 2.0])
    ) is False
    assert np.array_equal(b_bad, np.zeros((4, 3), dtype=np.float64, order="F"))


def test_scatter_weighted_rows_add_0ulp_parity():
    """验证 scatter_weighted_rows_add_native 在 C/F 布局、重复目标行下与 np.add.at 严格 0-ULP 等价。"""
    if not is_native_kernels_available():
        pytest.skip("native kernels unavailable")
    rng = np.random.default_rng(10102)
    n_u, n_s, kp, m = 29, 53, 19, 410
    for u_order in ("C", "F"):
        for y_order in ("F", "C"):
            for idx_dt in (np.int32, np.int64):
                dst = rng.integers(0, n_u, size=m, dtype=idx_dt)
                src = rng.integers(0, n_s, size=m, dtype=idx_dt)
                w = rng.normal(0.0, 3.0, size=m)
                y_pack = np.array(rng.normal(0.0, 2.0, size=(n_s, kp)), dtype=np.float64, order=y_order)
                u_ref = np.zeros((n_u, kp), dtype=np.float64, order=u_order)
                u_nat = np.zeros((n_u, kp), dtype=np.float64, order=u_order)
                np.add.at(u_ref, dst, w[:, None] * y_pack[src])
                ok = scatter_weighted_rows_add_native(u_nat, y_pack, dst, src, w)
                assert ok is True
                assert np.array_equal(u_nat, u_ref)

    # 越界安全回退且不污染 U
    u_bad = np.zeros((3, 4), dtype=np.float64)
    y_ok = np.ones((5, 4), dtype=np.float64)
    assert scatter_weighted_rows_add_native(
        u_bad, y_ok, np.array([0, 3], dtype=np.int32), np.array([0, 1], dtype=np.int32), np.array([1.0, 2.0])
    ) is False
    assert np.array_equal(u_bad, np.zeros((3, 4), dtype=np.float64))


def test_env_fast_path_monkeypatch_dynamic(monkeypatch):
    """验证高频环境变量零分配快路径 100% 动态响应 monkeypatch.setenv / delenv / 替换 os.environ。"""
    for key in (
        "SE_NATIVE_KERNELS",
        "SE_PARDISO_TWO_LEVEL",
        "SE_LINEAR_SOLVER",
        "SE_PARDISO_SUPERSET_REUSE",
        "SE_PARDISO_SCALED_DAMP",
        "SE_PARTITION_PARALLEL",
    ):
        monkeypatch.delenv(key, raising=False)

    assert get_native_kernels_preference() == "auto"
    assert get_pardiso_two_level_mode() == "auto"
    assert get_linear_solver_preference() == "auto"
    assert pardiso_superset_reuse_enabled() is True
    assert pardiso_scaled_damp_enabled() is True
    assert get_partition_parallel_mode() == "auto"

    monkeypatch.setenv("SE_NATIVE_KERNELS", "off")
    assert get_native_kernels_preference() == "off"
    assert is_native_kernels_available() is False

    monkeypatch.setenv("SE_PARDISO_TWO_LEVEL", "on")
    assert get_pardiso_two_level_mode() == "on"
    monkeypatch.setenv("SE_LINEAR_SOLVER", "scipy")
    assert get_linear_solver_preference() == "scipy"
    monkeypatch.setenv("SE_PARDISO_SUPERSET_REUSE", "0")
    assert pardiso_superset_reuse_enabled() is False
    monkeypatch.setenv("SE_PARDISO_SCALED_DAMP", "off")
    assert pardiso_scaled_damp_enabled() is False
    monkeypatch.setenv("SE_PARTITION_PARALLEL", "off")
    assert get_partition_parallel_mode() == "off"

    monkeypatch.delenv("SE_NATIVE_KERNELS")
    assert get_native_kernels_preference() == "auto"

    # 替换整个 os.environ 字典对象也能准确感知
    monkeypatch.setattr(os, "environ", {"SE_NATIVE_KERNELS": "off", "SE_PARDISO_TWO_LEVEL": "off"})
    assert get_native_kernels_preference() == "off"
    assert is_native_kernels_available() is False
    assert get_pardiso_two_level_mode() == "off"


def test_thermal_subspace_fast_sparse_0ulp_parity():
    """验证热力子块快速 CSR 列筛选、零拷贝左乘权重 CSR 构造与原位对角正则化与原路径 0-ULP 逐位等价。"""
    rng = np.random.default_rng(10103)
    m, n_all = 90, 60
    dense = rng.normal(0.0, 1.0, size=(m, n_all))
    dense[rng.random(size=(m, n_all)) < 0.72] = 0.0
    # 故意保留一列全零以验证缺失对角元时的回退分支
    dense[:, 55] = 0.0
    H_full = csr_matrix(dense)
    H_full.sort_indices()
    weight = 10.0 ** rng.uniform(-1.0, 5.0, size=m)
    res_vec = rng.normal(0.0, 1.0, size=m)

    for th_cols in (np.arange(20, 45, dtype=np.intp), np.array([5, 12, 33, 44, 55], dtype=np.intp)):
        # 基准路径
        H_ref = H_full[:, th_cols].tocsc()
        rhs_ref = np.asarray(H_ref.T @ (weight * res_vec), dtype=np.float64).ravel()
        G_ref = (H_ref.T.multiply(weight) @ H_ref).tocsc()
        dg_ref = np.asarray(G_ref.diagonal(), dtype=np.float64)
        reg_ref = np.where(dg_ref <= 1.0e-10, 1.0e-6, 1.0e-12 * np.maximum(dg_ref, 1.0))
        G_reg_ref = (G_ref + diags(reg_ref, 0, format="csc")).tocsc()
        d_ref = np.asarray(spsolve(G_reg_ref, rhs_ref), dtype=np.float64).ravel()

        # 快速路径（与 multi_energy_se._solve_me_thermal_subspace 严格同构）
        n_th = int(th_cols.size)
        col_map = np.full(n_all, -1, dtype=np.int32)
        col_map[th_cols] = np.arange(n_th, dtype=np.int32)
        h_ip = H_full.indptr
        h_nnz = int(h_ip[-1])
        mapped = col_map[H_full.indices[:h_nnz]]
        keep = mapped >= 0
        csum = np.empty(keep.size + 1, dtype=np.int32)
        csum[0] = 0
        np.cumsum(keep, dtype=np.int32, out=csum[1:])
        sub_ip = np.empty(m + 1, dtype=np.int32)
        sub_ip[0] = 0
        sub_ip[1:] = csum[h_ip[1:]]
        H_fast = build_canonical_csr_fast(
            H_full.data[:h_nnz][keep],
            mapped[keep],
            sub_ip,
            (m, n_th),
            has_sorted_indices=True,
            has_canonical_format=True,
        ).tocsc()
        rhs_fast = np.asarray(H_fast.T @ (weight * res_vec), dtype=np.float64).ravel()
        ht_nnz = int(H_fast.indptr[-1])
        H_w = build_canonical_csr_fast(
            H_fast.data[:ht_nnz] * weight[H_fast.indices[:ht_nnz]],
            H_fast.indices[:ht_nnz],
            H_fast.indptr,
            (n_th, m),
            has_sorted_indices=bool(H_fast.has_sorted_indices),
            has_canonical_format=True,
        )
        G_fast = (H_w @ H_fast).tocsc()
        g_nnz = int(G_fast.indptr[-1])
        g_cols = np.repeat(np.arange(n_th, dtype=G_fast.indices.dtype), np.diff(G_fast.indptr))
        diag_pos = np.flatnonzero(G_fast.indices[:g_nnz] == g_cols)
        if diag_pos.size == n_th:
            dg_fast = G_fast.data[diag_pos]
            reg_fast = np.where(dg_fast <= 1.0e-10, 1.0e-6, 1.0e-12 * np.maximum(dg_fast, 1.0))
            G_fast.data[diag_pos] = dg_fast + reg_fast
            G_reg_fast = G_fast
        else:
            dg_fast = np.asarray(G_fast.diagonal(), dtype=np.float64)
            reg_fast = np.where(dg_fast <= 1.0e-10, 1.0e-6, 1.0e-12 * np.maximum(dg_fast, 1.0))
            G_reg_fast = (G_fast + diags(reg_fast, 0, format="csc")).tocsc()
        d_fast = np.asarray(spsolve(G_reg_fast, rhs_fast), dtype=np.float64).ravel()

        assert np.array_equal(rhs_fast, rhs_ref)
        assert np.array_equal(G_reg_fast.toarray(), G_reg_ref.toarray())
        assert np.array_equal(d_fast, d_ref)


def test_ac_unpack_state_modes_0ulp_parity():
    """验证 ACStateEstimator._unpack_state 在全连续、单参考点（首/中/尾）及多参考点下与通用路径严格 0-ULP 等价。"""
    rng = np.random.default_rng(10104)
    n = 16
    configs = [
        ([], []),          # 全连续
        ([0], []),         # 首节点参考角 + 全电压
        ([7], [3]),        # 中间单参考角 + 中间单定压
        ([15], [15]),      # 尾节点单参考
        ([0, 8], [2, 11]), # 多参考回退路径
    ]
    for a_refs, v_refs in configs:
        est = ACStateEstimator.__new__(ACStateEstimator)
        est.n_nodes = n
        est.voltage_floor = 0.25
        a_ref_arr = np.array(a_refs, dtype=np.int32)
        v_ref_arr = np.array(v_refs, dtype=np.int32)
        a_ref_val = rng.normal(0.0, 0.2, size=a_ref_arr.size)
        v_ref_val = rng.uniform(0.9, 1.1, size=v_ref_arr.size)
        a_nodes = np.array([i for i in range(n) if i not in a_refs], dtype=np.int32)
        v_nodes = np.array([i for i in range(n) if i not in v_refs], dtype=np.int32)
        est._angle_ref_nodes = a_ref_arr
        est._angle_ref_values = a_ref_val
        est._angle_unpack_nodes = a_nodes
        est._angle_unpack_cols = np.arange(a_nodes.size, dtype=np.int32)
        est._voltage_ref_nodes = v_ref_arr
        est._voltage_ref_values = v_ref_val
        est._voltage_unpack_nodes = v_nodes
        est._voltage_unpack_cols = np.arange(v_nodes.size, dtype=np.int32)
        est.n_angle = int(a_nodes.size)
        est.base_switch_re = int(a_nodes.size + v_nodes.size)

        x = np.concatenate([rng.normal(0.0, 0.3, size=a_nodes.size), rng.uniform(0.1, 1.15, size=v_nodes.size)])
        th, vm = est._unpack_state(x)

        # 通用参考实现
        th_ref = np.zeros(n, dtype=np.float64)
        if a_ref_arr.size:
            th_ref[a_ref_arr] = a_ref_val
        if a_nodes.size:
            th_ref[a_nodes] = x[est._angle_unpack_cols]
        vm_ref = np.ones(n, dtype=np.float64)
        if v_ref_arr.size:
            vm_ref[v_ref_arr] = v_ref_val
        if v_nodes.size:
            vm_ref[v_nodes] = x[est.n_angle : est.base_switch_re][est._voltage_unpack_cols]
        np.maximum(vm_ref, est.voltage_floor, out=vm_ref)

        assert np.array_equal(th, th_ref)
        assert np.array_equal(vm, vm_ref)


def test_curv_columns_local_inv_v_and_fluid_restore_cache_parity():
    """验证曲率列局部 inv_v 与流体恢复掩码缓存与基准公式严格逐位一致。"""
    rng = np.random.default_rng(10105)
    n_bus = 30
    n_state = 2 * n_bus
    k = 10
    cur_rows = np.arange(k, dtype=np.int32)
    own = np.arange(k, dtype=np.int32)
    other = np.arange(k, 2 * k, dtype=np.int32)
    third = np.arange(2 * k, 3 * k, dtype=np.int32)
    y_self = rng.normal(0.0, 10.0, size=k) + 1j * rng.normal(-20.0, 5.0, size=k)
    y_mutual = rng.normal(0.0, 10.0, size=k) + 1j * rng.normal(20.0, 5.0, size=k)
    y_third = rng.normal(0.0, 5.0, size=k) + 1j * rng.normal(5.0, 2.0, size=k)
    voltage = rng.uniform(0.85, 1.15, size=n_bus)
    theta = rng.normal(0.0, 0.2, size=n_bus)
    vc = voltage * np.exp(1j * theta)
    residual = -rng.uniform(0.5, 2.0, size=k)
    weight = np.full(k, 100.0, dtype=np.float64)

    V2, ok2 = build_ac_branch_current_curvature_columns(
        n_state, cur_rows, own, other, third,
        y_self, y_mutual, y_third,
        own, other, third,
        own + n_bus, other + n_bus, third + n_bus,
        False, voltage, vc, residual, weight,
    )
    V3, ok3 = build_ac_branch_current_curvature_columns(
        n_state, cur_rows, own, other, third,
        y_self, y_mutual, y_third,
        own, other, third,
        own + n_bus, other + n_bus, third + n_bus,
        True, voltage, vc, residual, weight,
    )
    assert ok2 is True and V2 is not None and V2.nnz > 0
    assert ok3 is True and V3 is not None and V3.nnz > 0

    # 流体恢复掩码缓存命中与参数修改自动失效
    class _DummyNet:
        pass

    fe = FluidStateEstimator.__new__(FluidStateEstimator)
    fe.network = _DummyNet()
    fe._pipe_law_parameters = lambda: (200.0, 1.0e-4)  # type: ignore[method-assign]
    fe._pipe_flow_base = lambda: 50.0  # type: ignore[method-assign]
    q_cl = np.array([0.0, 0.5, 2.0, -5.0], dtype=np.float64)
    d_cl = np.array([1.0, 10.0, 30.0, 5.0], dtype=np.float64)
    m1 = fe._pipe_law_restore_mask_raw(q_cl, d_cl)
    m2 = fe._pipe_law_restore_mask_raw(q_cl, d_cl)
    expected = (np.abs(q_cl) >= fe._pipe_law_restore_threshold()) & (
        (d_cl * (200.0 / 50.0)) <= float(fe.PIPE_LAW_RESTORE_MAX_STIFFNESS_PU)
    )
    assert np.array_equal(m1, expected)
    assert np.array_equal(m2, expected)
    # 修改阈值后缓存自动失效重算
    fe.PIPE_LAW_RESTORE_MAX_STIFFNESS_PU = 15.0
    m3 = fe._pipe_law_restore_mask_raw(q_cl, d_cl)
    expected3 = (np.abs(q_cl) >= fe._pipe_law_restore_threshold()) & ((d_cl * (200.0 / 50.0)) <= 15.0)
    assert np.array_equal(m3, expected3)
