"""R103 端到端纯求解提速（0-ULP 逐位等价）回归测试。"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from secore.ac_se import ACStateEstimator
from secore.mkl_pardiso import MKLPardisoFactor, is_mkl_pardiso_available
from secore.native_kernels import (
    complex_voltage_native,
    get_native_scatter_chunk_fn,
    is_native_kernels_available,
    upper_csr_to_sym_csc_map_native,
)
from secore.se_math import SparseJacobianBuilder, run_equilibrated_alm_manifold_projection


def test_upper_csr_to_sym_csc_map_exact_0ulp():
    """验证 C++17 upper_csr_to_sym_csc_map 生成的对称 CSC 与 Gu + triu(Gu, 1).T 逐位完全一致。"""
    if not is_native_kernels_available():
        pytest.skip("native kernels unavailable")
    rng = np.random.default_rng(10301)
    n = 120
    # 构造带显式零与随机稀疏模式的规范上三角 SPD 矩阵
    A = sp.random(n, n, density=0.08, format="csc", random_state=rng)
    G = (A @ A.T + sp.eye(n, format="csc") * 2.5).tocsr()
    Gu = sp.triu(G, k=0, format="csr")
    Gu.sort_indices()
    Gu.sum_duplicates()

    # 显式插入部分零值，验证映射保持全超集结构且数值逐位相等
    a_vals = Gu.data.copy()
    off_diag = []
    for i in range(n):
        for p in range(Gu.indptr[i], Gu.indptr[i + 1]):
            if Gu.indices[p] > i:
                off_diag.append(p)
    if off_diag:
        a_vals[off_diag[0]] = 0.0

    sym_map = upper_csr_to_sym_csc_map_native(n, Gu.indptr.astype(np.int32), Gu.indices.astype(np.int32))
    assert sym_map is not None
    sym_ip, sym_idx, sym_src = sym_map
    assert sym_ip.dtype == np.int32
    assert sym_idx.dtype == np.int32
    assert sym_src.dtype == np.int64

    G_fast = sp.csc_matrix((a_vals[sym_src], sym_idx, sym_ip), shape=(n, n))
    # 验证每列行号严格升序
    for c in range(n):
        col_rows = sym_idx[sym_ip[c] : sym_ip[c + 1]]
        assert np.all(np.diff(col_rows) > 0)

    Gu_ref = sp.csr_matrix((a_vals, Gu.indices, Gu.indptr), shape=(n, n))
    G_ref = (Gu_ref + sp.triu(Gu_ref, k=1).T).tocsc()
    assert np.array_equal(G_fast.toarray(), G_ref.toarray())

    # 校验异常输入安全返回 None
    bad_ja = Gu.indices.copy()
    if off_diag:
        bad_ja[off_diag[0]] = 0  # 破坏 j >= i / 严格递增约束
        assert upper_csr_to_sym_csc_map_native(n, Gu.indptr.astype(np.int32), bad_ja.astype(np.int32)) is None


def test_mkl_pardiso_materialize_cholmod_uses_sym_map():
    """验证 MKLPardisoFactor.materialize_cholmod_factor 缓存并复用对称 CSC 映射，且多轮分解精度一致。"""
    if not is_mkl_pardiso_available():
        pytest.skip("MKL PARDISO unavailable")
    rng = np.random.default_rng(10302)
    n = 64
    A = sp.random(n, n, density=0.12, format="csc", random_state=rng)
    G1 = (A @ A.T + sp.eye(n, format="csc") * 3.0).tocsr()
    Gu1 = sp.triu(G1, k=0, format="csr")
    Gu1.sort_indices()
    Gu1.sum_duplicates()

    fac = MKLPardisoFactor(n, Gu1.indptr, Gu1.indices)
    try:
        fac.factorize_inplace(Gu1.data)
        ch1 = fac.materialize_cholmod_factor()
        if ch1 is None:
            pytest.skip("CHOLMOD unavailable")
        if is_native_kernels_available():
            assert fac._cholmod_sym_csc_map is not None
        rhs = rng.standard_normal(n)
        x_p1 = fac.solve(rhs)
        x_c1 = ch1(rhs)
        assert np.allclose(x_p1, x_c1, rtol=1e-11, atol=1e-11)

        # 原位更新阻尼再次物化，验证映射对象原样复用且新数值生效
        map_ref = fac._cholmod_sym_csc_map
        fac.update_damping_and_factorize(0.5)
        ch2 = fac.materialize_cholmod_factor()
        assert ch2 is not None
        assert fac._cholmod_sym_csc_map is map_ref
        x_p2 = fac.solve(rhs)
        x_c2 = ch2(rhs)
        assert np.allclose(x_p2, x_c2, rtol=1e-11, atol=1e-11)
    finally:
        fac.close()
        assert fac._cholmod_sym_csc_map is None


def test_complex_voltage_threshold_64_and_0ulp():
    """验证 _complex_voltage 在 64 节点以上走原生核且与 NumPy 逐位 0-ULP 一致。"""
    rng = np.random.default_rng(10303)
    for n in (32, 64, 300, 1500):
        th = rng.uniform(-np.pi, np.pi, size=n)
        vm = rng.uniform(0.85, 1.15, size=n)
        got = ACStateEstimator._complex_voltage(th, vm)
        ref = vm * np.exp(1j * th)
        assert np.array_equal(got, ref)
        if is_native_kernels_available() and n >= 64:
            nat = complex_voltage_native(th, vm)
            assert nat is not None
            assert np.array_equal(nat, ref)


def test_scatter_chunk_direct_fn_and_builder_refresh_0ulp():
    """验证预绑定 scatter_chunk C 函数指针及 SparseJacobianBuilder 固定模式刷新 0-ULP 一致。"""
    rng = np.random.default_rng(10304)
    if is_native_kernels_available():
        assert callable(get_native_scatter_chunk_fn())

    n_rows, n_cols = 40, 30
    r1 = np.arange(0, 20, dtype=np.int32)
    c1 = np.arange(0, 20, dtype=np.int32)
    r2 = np.array([0, 0, 1, 2, 2, 5, 5, 10], dtype=np.int32)
    c2 = np.array([0, 0, 1, 2, 2, 5, 5, 10], dtype=np.int32)
    r1.flags.writeable = False
    c1.flags.writeable = False
    r2.flags.writeable = False
    c2.flags.writeable = False

    b = SparseJacobianBuilder((n_rows, n_cols))
    b._assume_fixed_pattern = True
    b._data_only_refresh_enabled = True
    v1_a = rng.standard_normal(r1.size)
    v2_a = rng.standard_normal(r2.size)
    b.add_many(r1, c1, v1_a)
    b.add_many(r2, c2, v2_a)
    m_a = b.to_csr()

    # 固定模式刷新第二轮（直接走 _append_data_only_chunk + c_scatter_fn 热路径）
    v1_b = rng.standard_normal(r1.size)
    v2_b = rng.standard_normal(r2.size)
    b.reset()
    assert b._data_only_direct_active is True
    b.add_many(r1, c1, v1_b)
    b.add_many(r2, c2, v2_b)
    m_b = b.to_csr()

    b_ref = SparseJacobianBuilder((n_rows, n_cols))
    b_ref.add_many(r1, c1, v1_b)
    b_ref.add_many(r2, c2, v2_b)
    m_ref = b_ref.to_csr()

    assert m_a.shape == m_b.shape
    assert np.array_equal(m_b.indptr, m_ref.indptr)
    assert np.array_equal(m_b.indices, m_ref.indices)
    assert np.array_equal(m_b.data, m_ref.data)


def test_alm_manifold_projection_csr_direct_accuracy():
    """验证 run_equilibrated_alm_manifold_projection 消除双转置后精确闭合线性等式流形。"""
    rng = np.random.default_rng(10305)
    n_state = 80
    n_eq = 12
    n_real = 120
    n_meas = n_real + n_eq
    H_real = sp.random(n_real, n_state, density=0.12, format="csr", random_state=rng)
    H_real = H_real + sp.vstack([sp.eye(n_state, format="csr"), sp.csr_matrix((n_real - n_state, n_state))], format="csr")
    H_eq = sp.random(n_eq, n_state, density=0.15, format="csr", random_state=rng)
    H_all = sp.vstack([H_real, H_eq], format="csr")
    H_all.sort_indices()
    H_all.sum_duplicates()

    x_true = rng.standard_normal(n_state)
    z_target = H_all @ x_true
    x0 = x_true + 0.05 * rng.standard_normal(n_state)
    eq_idx = np.arange(n_real, n_meas, dtype=np.int64)
    w_base = np.ones(n_meas, dtype=np.float64)
    w_base[eq_idx] = 1e6

    def eval_fn(xv: np.ndarray):
        ze = H_all @ xv
        return ze, z_target - ze

    def jac_fn(_xv: np.ndarray):
        return H_all

    ze0, res0 = eval_fn(x0)
    x_out, _ze_out, res_out, did_upd, eq_err = run_equilibrated_alm_manifold_projection(
        x0,
        ze0,
        res0,
        w_base,
        eq_idx,
        evaluate_fn=eval_fn,
        jacobian_fn=jac_fn,
        state_scales=np.linspace(0.5, 2.0, n_state),
        tol_eq=1e-9,
        max_outer=6,
        max_inner=4,
    )
    assert did_upd is True
    assert eq_err <= 1e-9
    assert float(np.max(np.abs(res_out[eq_idx]))) <= 1e-9
    assert np.all(np.isfinite(x_out))


def test_openmp_mkl_passive_spin_and_classic_thread_policy(monkeypatch):
    """验证方案 C：传统模式收敛至 <=4 线程避开 E-core 拖尾，显式环境变量仍优先尊重用户设定。"""
    from secore import mkl_pardiso as mp

    monkeypatch.delenv("SE_MKL_NUM_THREADS", raising=False)
    monkeypatch.delenv("MKL_NUM_THREADS", raising=False)
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    assert mp._resolve_mkl_classic_threads(10) == 4
    assert mp._resolve_mkl_classic_threads(1) == 1

    monkeypatch.setenv("SE_MKL_NUM_THREADS", "8")
    assert mp._resolve_mkl_classic_threads(8) == 8

