"""R94 端到端求解提速（AC 电流雅可比、ALM BFS、保护掩码、前瞻 PARDISO、转置 LRU 缓存）逐位等价性回归测试。"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import csc_matrix, csr_matrix

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.meas_model import (
    Measurement,
    MeasurementList,
    measurement_table_bad_data_protected_mask,
    measurement_table_from_measurements,
)
from secore.native_kernels import (
    bfs_active_alm_subspace_native,
    build_csc_transpose_map_native,
    fill_ac_branch_current_jacobian_native,
    is_native_kernels_available,
)
from secore.se_math import newton_lookahead_residual


def test_ac_branch_current_jacobian_native_parity():
    if not is_native_kernels_available():
        pytest.skip("native C++17 module unavailable")
    rng = np.random.default_rng(20260410)
    n_bus = 30
    m = 80
    theta = rng.uniform(-0.6, 0.6, size=n_bus)
    voltage = rng.uniform(0.85, 1.15, size=n_bus)
    voltage[0] = 0.0  # 覆盖 V <= 1e-12 单位相量兜底分支
    vc = voltage * np.exp(1j * theta)

    own = rng.integers(0, n_bus, size=m, dtype=np.int64)
    other = rng.integers(0, n_bus, size=m, dtype=np.int64)
    third = rng.integers(0, n_bus, size=m, dtype=np.int64)
    y_self = rng.normal(size=m) + 1j * rng.normal(size=m)
    y_mutual = rng.normal(size=m) + 1j * rng.normal(size=m)
    y_third = rng.normal(size=m) + 1j * rng.normal(size=m)
    # 故意构造零电流测点检验 |I| <= 1e-14 保护分支
    y_self[5] = 0.0
    y_mutual[5] = 0.0
    y_third[5] = 0.0

    for has_third in (False, True):
        v0 = np.empty(m, dtype=np.float64)
        v1 = np.empty(m, dtype=np.float64)
        v2 = np.empty(m, dtype=np.float64) if has_third else None
        v3 = np.empty(m, dtype=np.float64)
        v4 = np.empty(m, dtype=np.float64)
        v5 = np.empty(m, dtype=np.float64) if has_third else None
        ok = fill_ac_branch_current_jacobian_native(
            own, other, third if has_third else None,
            y_self, y_mutual, y_third if has_third else None,
            theta, voltage, vc, has_third,
            ((v0, None), (v1, None), (v2, None), (v3, None), (v4, None), (v5, None)),
        )
        assert ok

        # Python 参考实现
        pos_v = voltage > 1e-12
        exp_all = np.where(pos_v, vc / np.where(pos_v, voltage, 1.0), np.cos(theta) + 1j * np.sin(theta))
        cur = y_self * vc[own] + y_mutual * vc[other]
        if has_third:
            cur = cur + y_third * vc[third]
        c_abs = np.abs(cur)
        u_conj = np.zeros_like(cur, dtype=np.complex128)
        valid = c_abs > 1e-14
        u_conj[valid] = np.conj(cur[valid]) / np.hypot(c_abs[valid], 1e-7)
        np.testing.assert_allclose(v0, (u_conj * (1j * y_self * vc[own])).real, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(v1, (u_conj * (1j * y_mutual * vc[other])).real, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(v3, (u_conj * (y_self * exp_all[own])).real, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(v4, (u_conj * (y_mutual * exp_all[other])).real, rtol=1e-13, atol=1e-13)
        if has_third:
            np.testing.assert_allclose(v2, (u_conj * (1j * y_third * vc[third])).real, rtol=1e-13, atol=1e-13)
            np.testing.assert_allclose(v5, (u_conj * (y_third * exp_all[third])).real, rtol=1e-13, atol=1e-13)


def test_bfs_active_alm_subspace_native_parity():
    if not is_native_kernels_available():
        pytest.skip("native C++17 module unavailable")
    # 两个连通分量：[0..4] 与 [5..9]，中间插入显式 0.0 边验证严格跳过零值不误连通
    rows = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5]
    cols = [0, 1, 1, 2, 2, 3, 3, 5, 5, 6, 7, 8]
    data = [1.0, 2.0, -1.0, 1.0, 3.0, 1.0, 1.0, 0.0, 2.0, 1.0, 1.0, -2.0]
    H = csr_matrix((data, (rows, cols)), shape=(6, 10))
    eq_idx = np.array([0], dtype=np.int64)
    act_rows = np.array([True, True, True, True, True, True], dtype=bool)
    direct, visited = bfs_active_alm_subspace_native(H, eq_idx, act_rows, 10)
    np.testing.assert_array_equal(np.flatnonzero(direct), [0, 1])
    np.testing.assert_array_equal(np.flatnonzero(visited), [0, 1, 2, 3])


def test_protected_mask_fast_path_with_unknown_code_fallback():
    tbl = measurement_table_from_measurements(
        MeasurementList([
            Measurement(idx=1, name="m1", device_type="ACBus", device_name="B1", meas_type="V", weight=100.0, valid=1, value=1.0),
            Measurement(idx=2, name="m2", device_type="ACPowerBalance", device_name="B1", meas_type="P_BALANCE", weight=1e5, valid=1, value=0.0),
            Measurement(idx=3, name="m3", device_type="HeatNode", device_name="H1", meas_type="ENERGY_BALANCE", weight=1e4, valid=1, value=0.0),
            Measurement(idx=4, name="m4", device_type="ACBus", device_name="B2", meas_type="P", weight=50.0, valid=1, value=0.2),
        ])
    )
    # 模拟未知编码（code=0）但字符串为受保护类型
    tbl.meas_type_code[2] = 0
    mask = measurement_table_bad_data_protected_mask(tbl)
    np.testing.assert_array_equal(mask, [False, True, True, False])


def test_newton_lookahead_pardiso_matches_superlu():
    rng = np.random.default_rng(20260411)
    n, m = 450, 900
    H = csr_matrix(rng.normal(size=(m, n)) * (rng.random((m, n)) < 0.02) + np.vstack([np.eye(n) * 3.0, np.zeros((m - n, n))]))
    w = rng.uniform(1.0, 20.0, size=m)
    r = rng.normal(scale=1e-2, size=m)
    r_fast, inv_fast = newton_lookahead_residual(H, r, w, return_invalid_mask=True)
    from secore.se_math import build_equilibrated_superlu_factor
    H_w = H.multiply(np.sqrt(w)[:, None]).tocsr()
    G_ref = (H_w.T @ H_w).tocsc()
    sup_fac = build_equilibrated_superlu_factor(G_ref)
    r_ref, inv_ref = newton_lookahead_residual(H, r, w, factor=sup_fac, return_invalid_mask=True)
    assert r_fast is not None and r_ref is not None
    np.testing.assert_array_equal(inv_fast, inv_ref)
    np.testing.assert_allclose(r_fast, r_ref, rtol=1e-10, atol=1e-10)


def test_transpose_map_lru_cache_hit_and_isolation():
    if not is_native_kernels_available():
        pytest.skip("native C++17 module unavailable")
    rng = np.random.default_rng(20260412)
    A1 = csc_matrix(rng.normal(size=(200, 600)) * (rng.random((200, 600)) < 0.1))
    assert A1.nnz >= 8192
    t1 = build_csc_transpose_map_native(A1)
    A1_copy = A1.copy()
    t2 = build_csc_transpose_map_native(A1_copy)
    assert t1 is t2
    A2 = A1.copy()
    A2.indices[0] = (A2.indices[0] + 1) % 200
    A2.sort_indices()
    t3 = build_csc_transpose_map_native(A2)
    assert t3 is not t1
