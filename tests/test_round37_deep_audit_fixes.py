"""第 37 轮四路超深水审计 51 项修复专项回归单测。"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.sparse import csc_matrix, csr_matrix

import efile_read
from mcpcore.service import _resolve_lf_parameters, _resolve_se_parameters
from model.effective_state import propagate_composite_run_states
from model.meas_array_model import build_meas_ppc_from_table
from model.meas_model import (
    MEAS_STATUS_NORMAL,
    MEAS_STATUS_PSEUDO,
    MeasurementTable,
    ObservabilityResult,
    enrich_observability_transparency,
    measurement_table_bad_data_protected_mask,
)
from model.meas_type import (
    MEAS_TYPE_AC_ANGLE_IGNORED,
    MEAS_TYPE_CODES,
    MEAS_TYPE_PIPE_LAW,
    MEAS_TYPE_REG_LAW,
)
from secore.meas_prefilter import prefilter_multi_energy_coupling_measurements
from secore.se_bdr_engine import run_transactional_post_bdr_re_inclusion
from secore.se_math import (
    SparseJacobianBuilder,
    _is_strictly_lower_csc,
    decorrelate_bad_data_candidates_one_step,
    observability_rank_details,
    projected_box_kkt_residual,
    unanchored_potential_island_state_indices,
    unmask_pseudo_paired_gross_errors,
)


def test_p0_1_observability_rank_details_structural_shortcut_and_pardiso():
    """P0-1: known_structural_rank 短路、大稀疏阵二分图短路与满秩认证正常且高效。"""
    n = 400
    # 构造带 1 列零覆盖和 1 对线性相关列的稀疏阵
    rows = np.arange(n, dtype=np.int32)
    cols = np.arange(n, dtype=np.int32)
    data = np.ones(n, dtype=np.float64)
    H_full = csr_matrix((data, (rows, cols)), shape=(n, n))
    rank, defic, _, weak = observability_rank_details(H_full, n, dense_svd_limit=128)
    assert rank == n and defic == 0 and weak == []

    # 显式传入 known_structural_rank < n 直接跳过满秩矩阵分解进入缺秩定位
    H_def = csr_matrix((data[:-2], (rows[:-2], cols[:-2])), shape=(n, n))
    rank2, defic2, _, weak2 = observability_rank_details(
        H_def,
        n,
        dense_svd_limit=128,
        known_structural_rank=n - 2,
    )
    assert defic2 >= 2
    assert rank2 <= n - 2
    weak_cols = {c for c, _ in weak2}
    assert (n - 1) in weak_cols and (n - 2) in weak_cols


def test_p0_4_decorrelate_unconverged_caps_output_norm():
    """P0-4: 未收敛状态下 decorrelate_bad_data_candidates_one_step 输出归一化残差不得超过输入上界。"""
    H = csr_matrix(
        np.array(
            [
                [1.0, 0.0],
                [0.0, 1.0],
                [1.0, 1.0],
                [1.0, -1.0],
            ],
            dtype=np.float64,
        )
    )
    w = np.array([100.0, 100.0, 100.0, 100.0], dtype=np.float64)
    G = (H.T @ (H.multiply(w[:, None]))).toarray()
    G_inv = np.linalg.inv(G)
    fac = lambda rhs: G_inv @ rhs  # noqa: E731
    res = np.array([0.8, 0.7, 0.05, 0.05], dtype=np.float64)
    in_rows = [0, 1]
    # 故意给出偏小的保守输入上界
    in_norms = [4.0, 3.8]
    out_rows, out_norms = decorrelate_bad_data_candidates_one_step(
        H,
        res,
        w,
        in_rows,
        in_norms,
        fac,
        threshold=3.0,
        converged=False,
    )
    assert out_rows.size >= 1
    in_map = dict(zip(in_rows, in_norms))
    for r_o, n_o in zip(out_rows.tolist(), out_norms.tolist()):
        assert float(n_o) <= in_map[int(r_o)] + 1e-12


def test_p1_2_transactional_reinclusion_recovers_passing_subset():
    """P1-2: 整批重纳入中混有 1 个真实坏点时，自动对达标子集二次验证并恢复全部健康测点。"""
    # 3 条已删行：row 0, 1 为好点（残差 0.1），row 2 为真实坏点（试算后残差仍 10.0）
    w = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    z = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    res_base = SimpleNamespace(converged=True, x=np.array([1.0]), objective=0.5)

    def eval_res(_x):
        # 终解处三行初筛都落在 ratio*tau 以内，进入试算
        return np.array([0.1, 0.1, 0.5, 0.0], dtype=np.float64)

    def run_trial(sub_rows):
        has_bad = 2 in sub_rows
        r_vec = np.array([0.1, 0.1, 10.0 if has_bad else 0.1, 0.0], dtype=np.float64)
        obj = 0.5 + (50.0 if has_bad else 0.02)
        return SimpleNamespace(converged=True, x=np.array([1.0]), objective=obj, residual=r_vec)

    ok, trial_res, ra_pos, ra_rows = run_transactional_post_bdr_re_inclusion(
        res_base,
        [0, 1, 2],
        orig_weights=w,
        orig_z=z,
        base_threshold=3.0,
        eval_z_post_fn=None,
        eval_residual_fn=eval_res,
        run_trial_fn=run_trial,
        extract_trial_residuals_fn=lambda tr, rr: tr.residual[rr],
        ratio=0.6,
        max_u_ratio=1.0,
    )
    assert ok is True
    assert sorted(ra_rows) == [0, 1]
    assert sorted(ra_pos) == [0, 1]


def test_p1_5_and_p1_8_reg_law_decoupled_and_transparency_excludes_equations():
    """P1-5 & P1-8: 独立 REG_LAW 受 BDR 保护且物理等式不计入补盲伪量测计数。"""
    assert MEAS_TYPE_REG_LAW != MEAS_TYPE_PIPE_LAW
    assert MEAS_TYPE_CODES["REG_LAW"] == MEAS_TYPE_REG_LAW

    tbl = MeasurementTable(
        idx=np.array([1, 2, 3, 4], dtype=np.int64),
        name=np.array(["m1", "c_reg", "c_eb", "pseudo_obs_n2"], dtype=object),
        device_type=np.array(["GasNode", "GasCompressor", "GasHeat", "GasNode"], dtype=object),
        device_name=np.array(["n1", "cmp1", "gh1", "n2"], dtype=object),
        meas_type=np.array(["PRESSURE", "REG_LAW", "ENERGY_BALANCE", "PRESSURE"], dtype=object),
        weight=np.array([100.0, 1e4, 1e4, 1e-4], dtype=np.float64),
        valid=np.array([True, True, True, True], dtype=bool),
        value=np.array([50.0, 0.0, 0.0, 50.0], dtype=np.float64),
        device_type_code=np.array([0, 0, 0, 0], dtype=np.int16),
        angle_mask=np.array([False, False, False, False], dtype=bool),
        status_code=np.array(
            [MEAS_STATUS_NORMAL, MEAS_STATUS_PSEUDO, MEAS_STATUS_NORMAL, MEAS_STATUS_PSEUDO],
            dtype=np.int16,
        ),
        meas_type_code=np.array([34, MEAS_TYPE_REG_LAW, 0, 34], dtype=np.int16),
    )
    prot = measurement_table_bad_data_protected_mask(tbl)
    assert bool(prot[1]) is True   # REG_LAW 不可删
    assert bool(prot[2]) is True   # ENERGY_BALANCE 即使 status=NORMAL 仍不可删
    assert bool(prot[3]) is False  # 常规 PSEUDO 允许由相对冗余度/奇异护栏接管，不全局写死保护
    assert bool(prot[0]) is False

    obs = ObservabilityResult(True, 3, 3, 4, 0, np.array([]), [])
    enrich_observability_transparency(obs, measurement_table=tbl, pseudo_quota_max=1)
    # 仅有 1 条真实补盲伪量测 ps_v，REG_LAW 与 ENERGY_BALANCE 不应被计入伪量测配额
    assert obs.pseudo_filled_state_count == 1
    assert obs.pseudo_quota_exceeded is False


def test_p1_6_unanchored_potential_island_bridge_ratio_vs_loop_gain():
    """P1-6: 树状桥边非单位比例约束不得误判为已锚定；仅闭环增益 != 1 才真正锚定。"""
    # 树状 2 节点，仅有一条变比方程 p1 - 2*p0 = 0：存在 1 维缩放零空间 [1, 2]，未锚定
    H_tree = csr_matrix(np.array([[-2.0, 1.0]], dtype=np.float64))
    unanchored = unanchored_potential_island_state_indices(H_tree, n_potential=2)
    assert len(unanchored) == 1

    # 闭合环路：p1 - 2*p0 = 0 且 p1 - 3*p0 = 0（环路增益 2/3 != 1），强制 p0=p1=0，已锚定
    H_loop = csr_matrix(np.array([[-2.0, 1.0], [-3.0, 1.0]], dtype=np.float64))
    assert unanchored_potential_island_state_indices(H_loop, n_potential=2) == []

    # 闭合环路但增益乘积恰好为 1：p1 = 2*p0, p2 = 0.5*p1, p2 = 1*p0 -> 仍存在 [1, 2, 1] 零空间，未锚定
    H_unit_loop = csr_matrix(
        np.array(
            [
                [-2.0, 1.0, 0.0],
                [0.0, -0.5, 1.0],
                [-1.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
    )
    assert len(unanchored_potential_island_state_indices(H_unit_loop, n_potential=3)) == 1


def test_p1_12_and_p2_sparse_jacobian_builder_mutation_and_shape_reset():
    """P1-12 & P2: 可写坐标数组原地篡改必抛 RuntimeError；修改 shape 后 reset 自动清缓存。"""
    b = SparseJacobianBuilder((3, 3))
    b._assume_fixed_pattern = True
    rows = np.array([0, 1, 2], dtype=np.int32)
    cols = np.array([0, 1, 2], dtype=np.int32)
    vals = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    b.add_many(rows, cols, vals)
    H1 = b.to_csr()
    assert H1.shape == (3, 3)

    # 第二轮原地篡改可写 cols 必须抛 RuntimeError，严禁静默写错旧槽位
    b.reset()
    cols[0] = 2
    with pytest.raises(RuntimeError):
        b.add_many(rows, cols, vals)

    # 维度变更后 reset 自动清除旧模式缓存并正常重建
    b.shape = (4, 4)
    b.reset()
    assert b._cached_pattern_indptr is None
    assert b._data_only_refresh_active is False


def test_p1_13_native_parse_meas_bulk_bytes_case_insensitive_device_type():
    """P1-13: C++ 原生批量解析核对小写/混合大小写 device_type 走 ASCII 小写兜底查找。"""
    from secore.native_kernels import is_native_kernels_available, parse_meas_bulk_bytes_native

    if not is_native_kernels_available() or parse_meas_bulk_bytes_native is None:
        pytest.skip("native extension not built")
    raw = (
        b"# 1 m1 acnode bus1 v 100.0 1 1.02\n"
        b"# 2 m2 HEATPIPE pipe1 flow_from 50.0 1 12.5\n"
    )
    dt_map = {b"ACNode": 11, b"HeatPipe": 22}
    mt_map = {b"V": 1, b"FLOW_FROM": 35}
    st_map = {b"0": 0, b"1": 1}
    n = 2
    idx_arr = np.empty(n, dtype=np.int64)
    w_arr = np.empty(n, dtype=np.float64)
    v_arr = np.empty(n, dtype=np.float64)
    val_arr = np.empty(n, dtype=np.bool_)
    st_arr = np.empty(n, dtype=np.int16)
    dt_arr = np.empty(n, dtype=np.int16)
    mt_arr = np.empty(n, dtype=np.int16)
    dn_id = np.empty(n, dtype=np.int32)
    out = parse_meas_bulk_bytes_native(
        raw,
        9,  # 含前导 '#' 共 9 列
        1,  # idx_pos
        3,  # dev_type_pos
        4,  # dev_name_pos
        5,  # meas_type_pos
        6,  # weight_pos
        7,  # valid_pos
        8,  # value_pos
        -1,  # status_pos
        0,  # status_normal
        1,  # status_invalid
        2,  # status_removed
        dt_map,
        mt_map,
        st_map,
        idx_arr,
        w_arr,
        v_arr,
        val_arr,
        st_arr,
        dt_arr,
        mt_arr,
        dn_id,
    )
    assert out is not None
    assert dt_arr.tolist() == [11, 22]
    assert mt_arr.tolist() == [1, 35]


def test_p1_14_prefilter_coupling_prefers_dir_sign():
    """P1-14: 多能耦合预过滤优先采用 t1_dir_sign * t2_dir_sign 计算双端符号关系。"""
    # 受控端设 +10，方向约定异号 (t1_dir_sign=1, t2_dir_sign=-1)
    # 实测受控端 -10（反向）、从属端 +10（反向，与异号约定自洽），不应被误判为单端极性反接冲突
    plan = SimpleNamespace(
        controlled_measurement_rows=(0,),
        dependent_measurement_rows=(1,),
        coupling=SimpleNamespace(efficiency=1.0),
        t1_scale=1.0,
        t2_scale=1.0,
        controlled_setpoint=10.0,
        dependent_setpoint=10.0,  # 故意与 t1/t2 方向相反以验证优先读 t1_dir_sign * t2_dir_sign
        t1_dir_sign=1.0,
        t2_dir_sign=-1.0,
    )
    z = np.array([-10.0, 10.0], dtype=np.float64)
    w = np.array([10.0, 10.0], dtype=np.float64)
    valid = np.array([True, True], dtype=bool)
    status = np.array([MEAS_STATUS_NORMAL, MEAS_STATUS_NORMAL], dtype=np.int16)
    params = SimpleNamespace(
        enable_measurement_prefilter=True,
        enable_cross_measurement_prefilter=True,
        prefilter_coupling_conflict_ratio=4.0,
    )
    n_drop, _ = prefilter_multi_energy_coupling_measurements(
        [plan], z, w, valid, status, params
    )
    assert n_drop == 0


def test_p1_15_unmask_pseudo_paired_eliminates_explicit_zeros():
    """P1-15: unmask_pseudo_paired_gross_errors 剔除 H 中的显式 0.0 后识别单列先验伪量测。"""
    # 行 0 是真实粗差，行 1 是单列先验伪量测但在列 1 上有显式 0.0（导致原始 nnz=2）
    H = csr_matrix(
        (
            np.array([1.0, 1.0, 0.0], dtype=np.float64),
            np.array([0, 0, 1], dtype=np.int32),
            np.array([0, 1, 3], dtype=np.int32),
        ),
        shape=(2, 2),
    )
    res = np.array([0.001, 50.0], dtype=np.float64)
    w = np.array([100.0, 1e-4], dtype=np.float64)
    lev = np.array([0.0099999, 0.0001], dtype=np.float64)
    norm = np.array([0.0, 0.5], dtype=np.float64)
    crit = np.array([True, False], dtype=bool)
    is_ps = np.array([False, True], dtype=bool)
    unmasked = unmask_pseudo_paired_gross_errors(
        H,
        res,
        w,
        lev,
        norm,
        crit,
        is_pseudo=is_ps,
        z_values=np.array([100.0, 50.0], dtype=np.float64),
    )
    assert 0 in set(unmasked.tolist())


def test_p1_21_effective_state_supports_id_and_uppercase_idx():
    """P1-21: propagate_composite_run_states 第二遍构图兼容 ID/IDX 表头变体。"""
    rows = {
        "CHP": {
            "header_list": ["ID", "name", "run_stat", "idx_acunit"],
            "rows": [["1", "chp1", "0", "10"]],
        },
        "ACGenerator": {
            "header_list": ["IDX", "name", "run_stat"],
            "rows": [["10", "g10", "1"]],
        },
    }
    out_res = propagate_composite_run_states(rows)
    out = out_res[0] if isinstance(out_res, tuple) else out_res
    assert str(out["ACGenerator"]["rows"][0][2]) == "0"


def test_p1_24_efile_split_and_converters():
    """P1-24 & P2: _split_data_row 不因名称中间撇号粘连，混合 nan/int 列保留整型。"""
    toks = efile_read._split_data_row("1 Bus'1 'Sub Station' 10.5")
    assert toks == ["1", "Bus'1", "'Sub Station'", "10.5"]

    convs = efile_read._infer_row_converters(
        ["idx", "flag", "dev_name"],
        [["1", "nan", "1001"], ["2", "3", "1002"]],
    )
    assert convs[0]("5") == 5
    assert math.isnan(convs[1]("nan"))
    assert isinstance(convs[1]("3"), int) and convs[1]("3") == 3
    assert isinstance(convs[2]("1001"), str) and convs[2]("1001") == "1001"


def test_p2_misc_guards():
    """P2: 乱序 vc 的 projected_box_kkt_residual、angle_mask 派生、_is_strictly_lower_csc 切片及 MCP 布尔拦截。"""
    # 乱序全状态 vc 必须按 vc 索引异构边界
    x = np.array([0.8, 1.2], dtype=np.float64)
    rhs = np.array([-10.0, 10.0], dtype=np.float64)
    diag_g = np.array([1.0, 1.0], dtype=np.float64)
    vc = np.array([1, 0], dtype=np.intp)
    core_kkt, all_kkt = projected_box_kkt_residual(
        x,
        rhs,
        diag_g,
        v_cols=vc,
        v_min=np.array([0.8, 0.5]),
        v_max=np.array([1.5, 1.2]),
    )
    assert core_kkt == 0.0 and all_kkt == 0.0

    # angle_mask=None 时由 MEAS_TYPE_AC_ANGLE_IGNORED 派生
    tbl = MeasurementTable(
        idx=np.array([1, 2], dtype=np.int64),
        name=np.array(["a1", "v1"], dtype=object),
        device_type=np.array(["ACNode", "ACNode"], dtype=object),
        device_name=np.array(["n1", "n1"], dtype=object),
        meas_type=np.array(["ANGLE", "V"], dtype=object),
        weight=np.array([1.0, 1.0], dtype=np.float64),
        valid=np.array([True, True], dtype=bool),
        value=np.array([0.1, 1.0], dtype=np.float64),
        device_type_code=np.array([1, 1], dtype=np.int16),
        angle_mask=None,
        meas_type_code=np.array([MEAS_TYPE_AC_ANGLE_IGNORED, 1], dtype=np.int16),
    )
    ppc = build_meas_ppc_from_table(tbl)
    assert ppc["angle_mask_array"].tolist() == [True, False]

    # _is_strictly_lower_csc 容忍超长尾部缓冲
    m_low = csc_matrix(np.array([[2.0, 0.0], [1.0, 2.0]], dtype=np.float64))
    m_low.indices = np.concatenate((m_low.indices, np.array([0, 0], dtype=m_low.indices.dtype)))
    m_low.data = np.concatenate((m_low.data, np.array([0.0, 0.0], dtype=np.float64)))
    assert _is_strictly_lower_csc(m_low) is True

    # MCP 数值参数拒绝 bool
    with pytest.raises(ValueError):
        _resolve_lf_parameters(max_iter=True)
    with pytest.raises(ValueError):
        _resolve_se_parameters(tol=False)
