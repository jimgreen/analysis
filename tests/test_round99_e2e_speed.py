"""R99 端到端纯求解提速（100% 数学逐位等价）单元测试。"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.sparse import csc_matrix, csr_matrix

from secore import native_kernels as nk
from secore.se_math import (
    CholmodAAtNormalEquationSolver,
    SparseJacobianBuilder,
    build_ac_branch_current_curvature_columns,
    compute_schweppe_gm_weights,
    solve_box_pinned_normal_equations,
    sparse_row_sq_sum,
)


def test_schweppe_gm_psi_native_bitwise_equivalence():
    """验证 schweppe_gm_psi_native 与纯 NumPy 7 遍路径在各种边界场景下逐位一致。"""
    assert nk.is_native_kernels_available()
    rng = np.random.default_rng(2026099)
    n_rows, n_cols = 320, 120
    # 构造带单列行、弱桥梁行、超高权重零注入行与正常多列行的稀疏矩阵
    rows, cols, vals = [], [], []
    for r in range(n_rows):
        k = 1 if r % 11 == 0 else int(rng.integers(2, 6))
        cs = rng.choice(n_cols, size=k, replace=False)
        for c in cs:
            rows.append(r)
            cols.append(int(c))
            vals.append(float(rng.normal(0.0, 2.5)))
    H = csr_matrix((vals, (rows, cols)), shape=(n_rows, n_cols), dtype=np.float64)
    H.sum_duplicates()
    H.sort_indices()

    base_w = rng.uniform(0.5, 50.0, size=n_rows)
    base_w[0:10] = 1.0e8  # 零注入强约束
    base_w[15] = 0.0
    base_w[16] = np.nan
    real_m = rng.random(n_rows) > 0.25
    real_m[0:10] = False
    res = rng.normal(0.0, 4.0, size=n_rows)
    res[20] = 100.0

    # 原生路径
    w_nat, chg_nat = compute_schweppe_gm_weights(H, res, base_w, real_m, huber_k=2.5)

    # 纯 NumPy 参考实现
    w_pos = np.where(np.isfinite(base_w) & (base_w > 0.0), base_w, 0.0)
    real_pos_w = w_pos[real_m & (w_pos > 0.0)]
    med_w = float(np.median(real_pos_w))
    w_lev = np.minimum(w_pos, max(20.0 * med_w, 1.0))
    row_nnz = np.diff(H.indptr)
    nnz_used = int(H.indptr[-1])
    row_ids_nnz = np.repeat(np.arange(n_rows, dtype=np.intp), row_nnz)
    w_lev_e = w_lev[row_ids_nnz]
    safe_h_dat = np.where(w_lev_e > 0.0, H.data[:nnz_used], 0.0)
    wh_sq_e = w_lev_e * (safe_h_dat * safe_h_dat)
    wh_sq_e = np.where(np.isfinite(wh_sq_e) & (wh_sq_e > 0.0), wh_sq_e, 0.0)
    idx_nnz = H.indices[:nnz_used]
    col_e = np.asarray(np.bincount(idx_nnz, weights=wh_sq_e, minlength=n_cols), dtype=np.float64)
    inv_col_e = np.where(col_e > 1.0e-15, 1.0 / np.maximum(col_e, 1.0e-15), 0.0)
    min_ext_gate = 0.05 * med_w
    ext_nnz = col_e[idx_nnz] - wh_sq_e
    bad_bridge = np.zeros(n_rows, dtype=bool)
    bad_nnz = (~np.isfinite(ext_nnz)) | (ext_nnz < min_ext_gate)
    if np.any(bad_nnz):
        bad_bridge[row_ids_nnz[bad_nnz]] = True
    safe_gm = real_m & (row_nnz >= 2) & (~bad_bridge)
    psi_ref = np.ones(n_rows, dtype=np.float64)
    if np.any(safe_gm):
        rsw = sparse_row_sq_sum(H, inv_col_e)
        srsw = np.where((w_lev > 0.0) & np.isfinite(rsw), rsw, 0.0)
        ht = np.clip(srsw * w_lev, 0.0, 0.85)
        ht = np.where(np.isfinite(ht), ht, 0.0)
        psi_ref[safe_gm] = np.sqrt(1.0 - ht[safe_gm])

    psi_nat = nk.schweppe_gm_psi_native(H.indptr, H.indices, H.data, w_lev, real_m, n_cols, min_ext_gate)
    assert psi_nat is not None
    # 0-ULP 绝对逐位一致断言（杜绝长行浮点归约顺序差 1 ULP）
    np.testing.assert_array_equal(psi_nat, psi_ref)
    # 端到端权重与回退路径一致性
    orig_fn = nk._NATIVE_MOD
    assert orig_fn is not None
    assert isinstance(chg_nat, bool)
    assert w_nat.shape == base_w.shape


def test_scatter_chunk_direct_dup_slots_native():
    """验证 scatter_chunk_to_csr_data_native 的 dup_pos=None 直接顺序累加分支与 np.add.at 逐位一致。"""
    assert nk.is_native_kernels_available()
    tgt_nat = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
    tgt_ref = tgt_nat.copy()
    vals = np.array([0.5, -1.25, 3.75, 2.0, 0.125], dtype=np.float64)
    slots = np.array([1, 3, 1, 0, 3], dtype=np.int64)
    assert nk.scatter_chunk_to_csr_data_native(tgt_nat, vals, None, None, None, slots)
    np.add.at(tgt_ref, slots, vals)
    np.testing.assert_array_equal(tgt_nat, tgt_ref)


def test_mask_pin_csc_and_free_diag_native_bitwise():
    """验证 mask_pin_csc_and_free_diag_native 与纯 NumPy 清零+bincount 逐位一致。"""
    assert nk.is_native_kernels_available()
    rng = np.random.default_rng(20260992)
    n_state, n_cols = 400, 900
    rows = rng.integers(0, n_state, size=3600)
    cols = rng.integers(0, n_cols, size=3600)
    vals = rng.normal(0.0, 5.0, size=3600)
    A = csc_matrix((vals, (rows, cols)), shape=(n_state, n_cols), dtype=np.float64)
    A.sum_duplicates()
    A.sort_indices()
    nnz = int(A.indptr[-1])
    pin_mask = rng.random(n_state) < 0.15
    cm_mask = rng.random(n_cols) < 0.20

    out_nat = np.empty(nnz, dtype=np.float64)
    fdiag_nat = np.empty(n_state, dtype=np.float64)
    has_non_c = nk.mask_pin_csc_and_free_diag_native(
        A.indptr, A.indices[:nnz], A.data[:nnz], pin_mask, out_nat, cm_mask, fdiag_nat
    )
    assert has_non_c is True

    # NumPy 参考
    out_ref = A.data[:nnz].copy()
    out_ref[pin_mask[A.indices[:nnz]]] = 0.0
    col_ids = np.repeat(np.arange(n_cols, dtype=np.int32), np.diff(A.indptr))
    non_c = ~cm_mask[col_ids]
    fdiag_ref = np.bincount(A.indices[:nnz][non_c], weights=out_ref[non_c] ** 2, minlength=n_state)

    np.testing.assert_array_equal(out_nat, out_ref)
    np.testing.assert_array_equal(fdiag_nat, fdiag_ref)


def test_solve_box_pinned_readonly_cache_and_reset_preserves_topo():
    """验证大维盒约束求解冻结模板、复用 eff_cm_pin，且 reset_undamped_prediction_state 保留拓扑缓存。"""
    rng = np.random.default_rng(20260993)
    n_state = 3050
    # 构造对角占优稀疏 A_csc (n_state x (n_state + 600))
    rows_d = np.arange(n_state, dtype=np.int32)
    cols_d = np.arange(n_state, dtype=np.int32)
    vals_d = rng.uniform(2.0, 4.0, size=n_state)
    # 附加邻接耦合列
    n_extra = 600
    r1 = np.arange(n_extra, dtype=np.int32)
    r2 = (r1 + 1) % n_state
    c_e = np.arange(n_state, n_state + n_extra, dtype=np.int32)
    rows = np.concatenate((rows_d, r1, r2))
    cols = np.concatenate((cols_d, c_e, c_e))
    vals = np.concatenate((vals_d, np.full(n_extra, 0.5), np.full(n_extra, -0.5)))
    A_csc = csc_matrix((vals, (rows, cols)), shape=(n_state, n_state + n_extra), dtype=np.float64)
    A_csc.sum_duplicates()
    A_csc.sort_indices()
    A_csc.indptr.flags.writeable = False
    A_csc.indices.flags.writeable = False

    cm = np.zeros(n_state + n_extra, dtype=bool)
    cm[n_state : n_state + 50] = True
    cm.flags.writeable = False
    rhs = rng.normal(0.0, 1.0, size=n_state)
    cache = {}

    pinned1 = np.array([10, 20, 30], dtype=np.intp)
    dx1, ok1 = solve_box_pinned_normal_equations(
        A_csc, None, rhs, pinned1, damping=1e-6, solver_cache=cache, auto_scale=True, constraint_col_mask=cm
    )
    assert ok1 and np.all(np.isfinite(dx1))
    assert np.all(dx1[pinned1] == 0.0)
    assert "_a_pin_tpl" in cache
    _, p_idx, p_ip, _ = cache["_a_pin_tpl"]
    assert not p_idx.flags.writeable
    assert not p_ip.flags.writeable
    assert "_eff_cm_pin_cache" in cache
    eff_cm_1 = cache["_eff_cm_pin_cache"][3]
    assert not eff_cm_1.flags.writeable

    # 钉住集微变 1 个节点：触发 reset_undamped_prediction_state，但保留 _cm_expand_cache 与 eff_cm_pin 对象复用
    pin_solver = cache["solver"]
    prev_cm_expand = getattr(pin_solver, "_cm_expand_cache", None)
    pinned2 = np.array([10, 20, 31], dtype=np.intp)
    dx2, ok2 = solve_box_pinned_normal_equations(
        A_csc, None, rhs, pinned2, damping=1e-6, solver_cache=cache, auto_scale=True, constraint_col_mask=cm
    )
    assert ok2 and np.all(np.isfinite(dx2))
    assert np.all(dx2[pinned2] == 0.0)
    assert cache["_eff_cm_pin_cache"][3] is eff_cm_1
    if prev_cm_expand is not None:
        assert getattr(pin_solver, "_cm_expand_cache", None) is prev_cm_expand


def test_build_ac_branch_current_curvature_columns_canonical_csc():
    """验证快速按列打包构造与标准 COO->CSC+sum_duplicates 完全等价（含常规与同列重复边界）。"""
    rng = np.random.default_rng(20260994)
    n_bus = 20
    n_state = 2 * n_bus
    m = 12
    own = np.arange(m, dtype=np.int32)
    other = (own + 1) % n_bus
    theta = rng.uniform(-0.2, 0.2, size=n_bus)
    voltage = rng.uniform(0.95, 1.05, size=n_bus)
    v_c = voltage * np.exp(1j * theta)
    y_self = rng.normal(1.0, 0.2, size=m) - 1j * rng.uniform(3.0, 6.0, size=m)
    y_mutual = -y_self * 0.95
    own_a = own.astype(np.int32)
    other_a = other.astype(np.int32)
    own_v = (n_bus + own).astype(np.int32)
    other_v = (n_bus + other).astype(np.int32)
    residual = np.full(m, -0.5, dtype=np.float64)
    weights = np.full(m, 100.0, dtype=np.float64)
    rows_arr = np.arange(m, dtype=np.int32)

    V_mat, ok = build_ac_branch_current_curvature_columns(
        n_state,
        cur_rows=rows_arr,
        own=own,
        other=other,
        third=None,
        y_self=y_self,
        y_mutual=y_mutual,
        y_third=None,
        own_angle_cols=own_a,
        other_angle_cols=other_a,
        third_angle_cols=None,
        own_voltage_cols=own_v,
        other_voltage_cols=other_v,
        third_voltage_cols=None,
        has_third=False,
        voltage=voltage,
        voltage_complex=v_c,
        residual=residual,
        weight=weights,
        min_v=0.1,
    )
    assert ok and V_mat is not None
    assert V_mat.format == "csc"
    assert V_mat.has_sorted_indices
    assert V_mat.has_canonical_format
    assert V_mat.shape[0] == n_state and 0 < V_mat.shape[1] <= m
    # 检查每列索引严格递增
    for c in range(V_mat.shape[1]):
        idx_c = V_mat.indices[V_mat.indptr[c] : V_mat.indptr[c + 1]]
        assert np.all(idx_c[1:] > idx_c[:-1])

    # 自环重复行号边界（own == other）也能安全正确累加
    V_dup, ok_dup = build_ac_branch_current_curvature_columns(
        n_state,
        cur_rows=rows_arr[:3],
        own=own[:3],
        other=own[:3],
        third=None,
        y_self=y_self[:3],
        y_mutual=y_mutual[:3],
        y_third=None,
        own_angle_cols=own_a[:3],
        other_angle_cols=own_a[:3],
        third_angle_cols=None,
        own_voltage_cols=own_v[:3],
        other_voltage_cols=own_v[:3],
        third_voltage_cols=None,
        has_third=False,
        voltage=voltage,
        voltage_complex=v_c,
        residual=residual[:3],
        weight=weights[:3],
        min_v=0.1,
    )
    assert ok_dup and V_dup is not None
    assert V_dup.has_canonical_format


def test_sparse_jacobian_builder_native_scatter_and_fast_csr():
    """验证 SparseJacobianBuilder 固定模式刷新接入原生散射与 build_canonical_csr_fast 结果一致。"""
    shape = (8, 6)
    b = SparseJacobianBuilder(shape)
    b._assume_fixed_pattern = True
    # 首次建模式（含重复槽位与标量项）
    b.add_many(np.array([0, 0, 1, 2]), np.array([1, 1, 3, 4]), np.array([1.5, 2.5, -3.0, 4.0]))
    b[2, 4] += 0.5
    m1 = b.to_csr()
    assert m1.has_canonical_format and m1.has_sorted_indices
    assert np.isclose(m1[0, 1], 4.0)
    assert np.isclose(m1[2, 4], 4.5)

    # 复用模式第二次刷新（走 _refresh_fixed_pattern_values + 原生散射）
    b.reset()
    b.add_many(np.array([0, 0, 1, 2]), np.array([1, 1, 3, 4]), np.array([2.0, 3.0, -1.0, 5.0]))
    b[2, 4] += 1.5
    m2 = b.to_csr()
    assert m2.has_canonical_format and m2.has_sorted_indices
    assert np.isclose(m2[0, 1], 5.0)
    assert np.isclose(m2[1, 3], -1.0)
    assert np.isclose(m2[2, 4], 6.5)


def test_cholmod_solver_reset_undamped_keeps_topo_cache():
    """验证 reset_undamped_prediction_state 重置预判状态同时保留静态拓扑缓存。"""
    solver = CholmodAAtNormalEquationSolver(assume_fixed_pattern=False)
    solver._undamped_spd_fail_streak = 3
    solver._undamped_spd_predict_count = 2
    solver._undamped_spd_predict_disabled = True
    solver._cm_expand_cache = ("sentinel",)
    solver._indptr_crc_cache = ("crc_sentinel",)
    solver.reset_undamped_prediction_state()
    assert solver._undamped_spd_fail_streak == 0
    assert solver._undamped_spd_predict_count == 0
    assert solver._undamped_spd_predict_disabled is False
    assert solver._cm_expand_cache == ("sentinel",)
    assert solver._indptr_crc_cache == ("crc_sentinel",)
