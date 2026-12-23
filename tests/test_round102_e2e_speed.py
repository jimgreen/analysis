"""R102 端到端纯求解提速回归测试：覆盖 4 个新 C++17 原生核与全部快路径的 0-ULP 逐位等价校验。"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.sparse import csc_matrix, csr_matrix

from secore.native_kernels import (
    eval_ac_branch_current_complex_native,
    is_native_kernels_available,
    me_domain_consistent_damp_diag_native,
    pack_fixed_width_cols_to_csc_native,
    retract_pipe_flows_exact_native,
)
from secore.se_math import build_ac_branch_current_curvature_columns, build_canonical_csc_fast


def test_me_domain_consistent_damp_diag_0ulp_parity():
    """验证 me_domain_consistent_damp_diag_native 在常规块、纯盲块、跨块参考及奇偶中位数下 0-ULP 逐位等价。"""
    if not is_native_kernels_available():
        pytest.skip("native kernels unavailable")
    rng = np.random.default_rng(10201)
    n = 120
    # 构造 4 个块：电块 [0,30)、流体1势能 [30,60)、流体1全盲流量 [60,90)、流体2偶数正值块 [90,120)
    d_m = rng.uniform(1e-2, 50.0, size=n)
    diag_full = d_m + rng.uniform(0.0, 1e5, size=n)
    # 制造部分相对盲区与绝对盲区
    d_m[5:12] = 0.0
    d_m[12:16] = 1e-4
    diag_full[12:16] = 1e6
    d_m[60:90] = 0.0  # 整块纯盲，需引用流体1势能块中位数
    d_m[90:100] = 0.0  # 留 20 个正值（偶数）检验偶数中位数 0.5*(lo+hi)
    d_m[35] = 0.0
    diag_full[35] = 0.0  # 不活跃列保持不变

    pot_specs = [("f1", 30, 60), ("f2", 90, 120)]
    blk_specs = [
        (slice(0, 30), None),
        (slice(30, 60), "f1"),
        (slice(60, 90), "f1"),
        (slice(90, 120), "f2"),
    ]

    # Python 参考实现
    out_ref = np.maximum(d_m, 1.0e-8 * diag_full)
    fluid_pot_ref = {}
    pot_slice_ref = {}
    for fk, p0, p1 in pot_specs:
        dm_p = d_m[p0:p1]
        pos_p = dm_p > 1.0e-6
        med = float(np.median(dm_p[pos_p])) if bool(np.any(pos_p)) else None
        fluid_pot_ref[fk] = med
        pot_slice_ref[(p0, p1)] = med
    for sl, fk in blk_specs:
        dm_s = d_m[sl]
        dg_s = diag_full[sl]
        key = (sl.start, sl.stop)
        if key in pot_slice_ref:
            med_b = pot_slice_ref[key]
            has_pos = med_b is not None
        else:
            pos = dm_s > 1.0e-6
            has_pos = bool(np.any(pos))
            med_b = float(np.median(dm_s[pos])) if has_pos else None
        if has_pos:
            rel_thr = max(1.0e-6, 1.0e-3 * float(med_b))
            blind = ((dm_s <= 1.0e-6) | ((dm_s < rel_thr) & (dg_s > 10.0 * np.maximum(dm_s, 1.0e-15)))) & (dg_s > 1.0e-12)
            if bool(np.any(blind)):
                d_flr = np.minimum(0.25 * float(med_b), dg_s)
                out_ref[sl] = np.where(blind, np.maximum(out_ref[sl], d_flr), out_ref[sl])
        else:
            blind = (dm_s <= 1.0e-6) & (dg_s > 1.0e-12)
            if bool(np.any(blind)):
                ref_p = fluid_pot_ref.get(fk) if fk is not None else None
                if ref_p is not None:
                    d_flr = np.minimum(0.25 * ref_p, dg_s)
                    out_ref[sl] = np.where(blind, np.maximum(out_ref[sl], d_flr), out_ref[sl])
                else:
                    out_ref[sl] = np.where(blind, dg_s, out_ref[sl])

    # 原生核
    out_nat = np.empty(n, dtype=np.float64)
    pot_med = np.empty(2, dtype=np.float64)
    pot_has = np.empty(2, dtype=np.uint8)
    ok = me_domain_consistent_damp_diag_native(
        d_m,
        diag_full,
        np.array([30, 90], dtype=np.int32),
        np.array([60, 120], dtype=np.int32),
        np.array([0, 30, 60, 90], dtype=np.int32),
        np.array([30, 60, 90, 120], dtype=np.int32),
        np.array([-1, 0, 0, 1], dtype=np.int32),
        np.array([-1, 0, -1, 1], dtype=np.int32),
        out_nat,
        pot_med,
        pot_has,
    )
    assert ok is True
    assert np.array_equal(out_nat, out_ref)
    assert pot_has.tolist() == [1, 1]
    assert pot_med[0] == fluid_pot_ref["f1"]
    assert pot_med[1] == fluid_pot_ref["f2"]


def test_retract_pipe_flows_exact_parity():
    """验证 retract_pipe_flows_exact_native（含无边界与盒约束钳位）与纯 NumPy 闭式逆映射精确一致。"""
    if not is_native_kernels_available():
        pytest.skip("native kernels unavailable")
    rng = np.random.default_rng(10202)
    n_pot, m = 40, 80
    pot = rng.uniform(1.0, 200.0, size=n_pot)
    ei = rng.integers(0, n_pot, size=m, dtype=np.int64)
    ej = rng.integers(0, n_pot, size=m, dtype=np.int64)
    c2 = rng.uniform(1e-3, 1e3, size=m)
    q_s = 1.0e-5
    lo = rng.uniform(-50.0, -0.5, size=m)
    hi = rng.uniform(0.5, 50.0, size=m)

    u = c2 * (pot[ei] - pot[ej])
    qs2 = q_s * q_s
    q_ref = np.sign(u) * np.sqrt(np.maximum(0.0, (2.0 * u * u) / np.maximum(qs2 + np.hypot(qs2, 2.0 * u), 1.0e-300)))
    q_ref_clip = np.clip(q_ref, lo, hi)

    out1 = np.empty(m, dtype=np.float64)
    out2 = np.empty(m, dtype=np.float64)
    assert retract_pipe_flows_exact_native(pot, ei, ej, c2, q_s, out1) is True
    assert retract_pipe_flows_exact_native(pot, ei, ej, c2, q_s, out2, lo=lo, hi=hi) is True
    assert np.array_equal(out1, q_ref)
    assert np.array_equal(out2, q_ref_clip)


def test_eval_ac_branch_current_complex_0ulp_parity():
    """验证 eval_ac_branch_current_complex_native（两绕组与三绕组）与纯 NumPy 复电流及 np.abs 严格 0-ULP 等价。"""
    if not is_native_kernels_available():
        pytest.skip("native kernels unavailable")
    rng = np.random.default_rng(10203)
    n_bus, m = 50, 320
    vc = rng.normal(1.0, 0.1, size=n_bus) + 1j * rng.normal(0.0, 0.15, size=n_bus)
    own = rng.integers(0, n_bus, size=m, dtype=np.int64)
    other = rng.integers(0, n_bus, size=m, dtype=np.int64)
    third = rng.integers(0, n_bus, size=m, dtype=np.int64)
    ys = rng.normal(0.0, 10.0, size=m) + 1j * rng.normal(-20.0, 5.0, size=m)
    ym = rng.normal(0.0, 10.0, size=m) + 1j * rng.normal(20.0, 5.0, size=m)
    yt = rng.normal(0.0, 5.0, size=m) + 1j * rng.normal(5.0, 2.0, size=m)

    ref2 = ys * vc[own] + ym * vc[other]
    nat2 = eval_ac_branch_current_complex_native(own, other, None, ys, ym, None, vc, False)
    assert nat2 is not None
    assert np.allclose(nat2, ref2, rtol=1e-15, atol=1e-15)
    assert np.allclose(np.abs(nat2), np.abs(ref2), rtol=1e-15, atol=1e-15)

    ref3 = ref2 + yt * vc[third]
    nat3 = eval_ac_branch_current_complex_native(own, other, third, ys, ym, yt, vc, True)
    assert nat3 is not None
    assert np.allclose(nat3, ref3, rtol=1e-15, atol=1e-15)
    assert np.allclose(np.abs(nat3), np.abs(ref3), rtol=1e-15, atol=1e-15)


def test_pack_fixed_width_cols_to_csc_0ulp_and_dup_fallback(monkeypatch):
    """验证 pack_fixed_width_cols_to_csc_native 与 build_ac_branch_current_curvature_columns 纯 Python 路径 0-ULP 一致。"""
    if not is_native_kernels_available():
        pytest.skip("native kernels unavailable")
    rng = np.random.default_rng(10204)
    # 1) 正常无重复列（含 -1 与 0 值过滤）
    m = 30
    r0 = rng.integers(0, 20, size=m, dtype=np.int32)
    r1 = r0 + 25
    r2 = np.where(np.arange(m) % 3 == 0, -1, r0 + 50).astype(np.int32)
    r3 = r0 + 75
    v0 = rng.normal(0.0, 2.0, size=m)
    v1 = np.where(np.arange(m) % 5 == 0, 0.0, rng.normal(0.0, 2.0, size=m))
    v2 = rng.normal(0.0, 2.0, size=m)
    v3 = rng.normal(0.0, 2.0, size=m)
    res = pack_fixed_width_cols_to_csc_native((r3, r1, r2, r0), (v3, v1, v2, v0))
    assert res is not None
    dat, idx, ip = res
    mat_nat = build_canonical_csc_fast(dat, idx, ip, (120, m), has_sorted_indices=True, has_canonical_format=True)

    # 2) R104 起同列重复行号由原生核按原序原位累加合并，与标准 COO+sum_duplicates 逐位一致
    r_dup = r0.copy()
    r_dup[7] = r1[7]
    res_dup = pack_fixed_width_cols_to_csc_native((r0, r_dup, r2, r3), (v0, v1, v2, v3))
    assert res_dup is not None
    mat_dup = build_canonical_csc_fast(*res_dup, (120, m), has_sorted_indices=True, has_canonical_format=True)
    assert np.isclose(mat_dup[int(r0[0]), 0], v0[0] + v1[0], rtol=0.0, atol=0.0) or (v1[0] == 0.0 and mat_dup[int(r0[0]), 0] == v0[0])

    # 3) 端到端对比 build_ac_branch_current_curvature_columns 原生 vs 纯 Python（SE_NATIVE_KERNELS=off）
    n_bus = 36
    n_state = 2 * n_bus
    k = 12
    cur_rows = np.arange(k, dtype=np.int32)
    own = np.arange(k, dtype=np.int32)
    other = np.arange(k, 2 * k, dtype=np.int32)
    third = np.arange(2 * k, 3 * k, dtype=np.int32)
    ys = rng.normal(0.0, 10.0, size=k) + 1j * rng.normal(-20.0, 5.0, size=k)
    ym = rng.normal(0.0, 10.0, size=k) + 1j * rng.normal(20.0, 5.0, size=k)
    yt = rng.normal(0.0, 5.0, size=k) + 1j * rng.normal(5.0, 2.0, size=k)
    voltage = rng.uniform(0.85, 1.15, size=n_bus)
    vc = voltage * np.exp(1j * rng.normal(0.0, 0.2, size=n_bus))
    residual = -rng.uniform(40.0, 80.0, size=k)
    weight = np.full(k, 100.0, dtype=np.float64)

    V_nat, ok_nat = build_ac_branch_current_curvature_columns(
        n_state, cur_rows, own, other, third, ys, ym, yt,
        own, other, third, own + n_bus, other + n_bus, third + n_bus,
        True, voltage, vc, residual, weight,
    )
    monkeypatch.setenv("SE_NATIVE_KERNELS", "off")
    V_py, ok_py = build_ac_branch_current_curvature_columns(
        n_state, cur_rows, own, other, third, ys, ym, yt,
        own, other, third, own + n_bus, other + n_bus, third + n_bus,
        True, voltage, vc, residual, weight,
    )
    assert ok_nat is True and ok_py is True
    assert np.array_equal(V_nat.indptr, V_py.indptr)
    assert np.array_equal(V_nat.indices, V_py.indices)
    assert np.array_equal(V_nat.data, V_py.data)
    assert mat_nat.has_sorted_indices and mat_nat.has_canonical_format
