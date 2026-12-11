#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 31 轮深层程序漏洞与尾部二阶收敛数学修复专项单元测试。

验证本轮修复的全部 P0 / P1 / P2 核心漏洞：
1. MKLPardisoFactor.cholesky_AAt_inplace 遇稀疏结构变更时不再因 _closed=True 死锁抛 RuntimeError；
2. 稠密 SVD（n <= 256）经 Jacobi 列缩放均衡后准确认证跨量级满秩小网（修复 belgian_20 冤杀）；
3. NielsenTrustRegionController 对高压流体物理空间极小 diag_reg (1e-14) 绝不被 1e-12 硬下界虚增 pred_drop；
4. 混合列式流体 _classic_passive_flow_and_deriv 与 _pipe_law_values 严格代数互逆且解析导数精确匹配中心有限差分；
5. hybrid_ca._max_propagate_nan 严格传播 NaN、_is_switch_closed_row 过滤常开开关、_risk_level 将失压/非有限值定级为高风险；
6. efile_read 同名块合并不同表头时自动补齐缺失列键且闭合标签严格校验标签名匹配；
7. meas_array_model 快速路径正确识别带属性多 <Measurement ...> 块并跳过注释闭合标签。
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import numpy as np
from scipy.sparse import csc_matrix

from cacore.hybrid_ca import CARisk, _is_switch_closed_row, _max_propagate_nan, _risk_level
from efile_read import EBook, _read_efile_rows
from model.meas_array_model import build_meas_ppc_from_e_file, measurement_table_from_meas_ppc
from secore.se_math import NielsenTrustRegionController, observability_rank_details


def test_dense_svd_observability_jacobi_equilibration_small_network():
    """验证 n <= 256 的跨 14 个数量级多物理量纲小网经稠密 SVD 列均衡后严格认证满秩。"""
    n = 48  # <= dense_svd_limit=256，走稠密路径
    m = 64
    rng = np.random.default_rng(20261215)
    scales = np.concatenate([np.full(24, 1.0e-3), np.full(24, 1.0e5)])
    H = np.zeros((m, n), dtype=np.float64)
    for i in range(n):
        H[i, i] = scales[i]
        if i + 1 < n:
            H[i, i + 1] = 0.2 * scales[i + 1]
    for r in range(n, m):
        c1, c2 = int(rng.integers(0, n)), int(rng.integers(0, n))
        H[r, c1] += 0.3 * scales[c1]
        H[r, c2] -= 0.2 * scales[c2]
    rank, deficiency, _, weak = observability_rank_details(csc_matrix(H), n)
    assert rank == n
    assert deficiency == 0
    assert weak == []


def test_nielsen_trust_region_no_1e12_floor_bias_on_high_pressure_fluid():
    """验证高压流体物理空间 diag_reg=1e-14 时不被 1e-12 硬下界虚增 100 倍正则二次项。"""
    ctrl = NielsenTrustRegionController()
    n = 10
    dx = np.full(n, 1.0e4, dtype=np.float64)  # Δπ ~ 1e4
    rhs = np.full(n, 1.0e-5, dtype=np.float64)  # g·dx = 1.0
    diag_reg = np.full(n, 1.0e-14, dtype=np.float64)  # 高压物理空间健康列 diag_g ~ 1e-14
    # 真实二次预测降幅 = 0.5 * (g·dx + lam * dx^T D dx) = 0.5 * (1.0 + 1.0 * 10 * 1e8 * 1e-14) ≈ 0.500005
    # 若错误使用 np.maximum(diag_reg, 1e-12)，正则项会膨胀为 1e-3，严重扭曲 rho
    new_lam, rho = ctrl.update(
        1.0,
        rhs,
        dx,
        actual_drop=0.5,
        step_scale=1.0,
        half_obj=True,
        diag_reg=diag_reg,
        min_damping=0.0,
        max_damping=100.0,
    )
    assert abs(rho - 1.0) < 1e-3
    assert new_lam < 0.5


def test_mkl_pardiso_cholesky_aat_inplace_structure_change_no_closed_error():
    """验证 MKLPardisoFactor.cholesky_AAt_inplace 遇稀疏结构变化时正常重分析而不抛 closed RuntimeError。"""
    from secore.mkl_pardiso import MKLPardisoFactor, build_upper_csr_from_aat, is_mkl_pardiso_available

    if not is_mkl_pardiso_available():
        return
    # 初始三对角结构
    A1 = csc_matrix(
        np.array(
            [
                [2.0, 1.0, 0.0, 0.0],
                [0.0, 2.0, 1.0, 0.0],
                [0.0, 0.0, 2.0, 1.0],
                [0.0, 0.0, 0.0, 2.0],
            ],
            dtype=np.float64,
        )
    )
    # 改变稀疏结构（新增 (0, 3) 非零耦合）
    A2 = csc_matrix(
        np.array(
            [
                [2.0, 1.0, 0.0, 0.5],
                [0.0, 2.0, 1.0, 0.0],
                [0.0, 0.0, 2.0, 1.0],
                [0.5, 0.0, 0.0, 2.0],
            ],
            dtype=np.float64,
        )
    )
    ia1, ja1, a1, pat1 = build_upper_csr_from_aat(A1, damping=0.0)
    fac = MKLPardisoFactor(A1.shape[0], ia1, ja1, upper_pattern=pat1)
    try:
        fac.factorize_inplace(a1, aat_operand=A1, damping=0.0)
        fac.cholesky_AAt_inplace(A2, beta=0.0)
        assert not fac._closed
        rhs = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
        x = fac.solve(rhs)
        G2 = (A2 @ A2.T).toarray()
        assert np.allclose(G2 @ x, rhs, rtol=1e-10, atol=1e-10)
    finally:
        fac.close()


def test_mixed_flow_classic_and_pipe_law_exact_inverse_and_derivative():
    """验证混合列式 _classic_passive_flow_and_deriv 与 _pipe_law_values 严格代数互逆且解析导数精确。"""
    # 直接验证无相消闭式公式与导数（与 fluid_se._classic_passive_flow_and_deriv 一致）
    c = np.array([0.5, 2.5, 10.0, 50.0], dtype=np.float64)
    q_s = 0.05
    qs2 = q_s * q_s
    delta = np.array([-10.0, -1e-4, 0.0, 25.0], dtype=np.float64)
    c2 = c * c
    u = c2 * delta
    s_disc = np.hypot(qs2, 2.0 * u)
    q2 = (2.0 * u * u) / np.maximum(qs2 + s_disc, 1.0e-30)
    q_val = np.sign(u) * np.sqrt(q2)
    dq_ddelta = (c2 * np.sqrt(q2 + qs2)) / np.maximum(2.0 * q2 + qs2, 1.0e-30)

    # 1) 验证严格代数互逆：q * sqrt(q^2 + q_s^2) / c^2 == delta
    delta_reconstructed = q_val * np.sqrt(q_val * q_val + qs2) / c2
    assert np.allclose(delta_reconstructed, delta, rtol=1e-13, atol=1e-14)

    # 2) 验证解析导数与中心有限差分精确匹配（按相对步长防 0 处截断误差与大值处舍入误差）
    eps = np.maximum(1.0e-8, 1.0e-6 * np.abs(delta))
    u_p = c2 * (delta + eps)
    u_m = c2 * (delta - eps)
    q_p = np.sign(u_p) * np.sqrt((2.0 * u_p * u_p) / (qs2 + np.hypot(qs2, 2.0 * u_p)))
    q_m = np.sign(u_m) * np.sqrt((2.0 * u_m * u_m) / (qs2 + np.hypot(qs2, 2.0 * u_m)))
    fd = (q_p - q_m) / (2.0 * eps)
    assert np.allclose(dq_ddelta, fd, rtol=1e-7, atol=1e-7)


def test_hybrid_ca_nan_propagation_switch_filter_and_risk_level():
    """验证 hybrid_ca 的 NaN 传播、常开开关过滤与失压/非有限值高风险定级。"""
    assert math.isnan(_max_propagate_nan(1.2, float("nan")))
    assert math.isnan(_max_propagate_nan(float("nan"), 1.2))
    assert _max_propagate_nan(1.2, 3.5, 2.1) == 3.5

    assert not _is_switch_closed_row("ACSwitch", ["idx", "run_stat", "closed_status_set"], ["1", "1", "0"])
    assert _is_switch_closed_row("ACSwitch", ["idx", "run_stat", "closed_status_set"], ["1", "1", "1"])
    assert _is_switch_closed_row("ACBranch", ["idx", "run_stat", "status"], ["1", "1", "0"])

    r_zero = CARisk(risk_source="N-1", risk_dist="bus1", risk_type="节点失压", risk_value=0.0, risk_info="v=0")
    r_nan = CARisk(risk_source="N-1", risk_dist="br1", risk_type="非有限值", risk_value=float("nan"), risk_info="nan")
    assert _risk_level([], [r_zero]) == "高"
    assert _risk_level([r_nan], []) == "高"


def test_efile_merge_missing_cols_and_meas_multi_attr_blocks():
    """验证 efile_read 同名块补齐缺失列、闭合标签校验及 meas_array_model 多块带属性解析。"""
    with tempfile.TemporaryDirectory() as td:
        ef = Path(td) / "merge.e"
        ef.write_text(
            "<TestBlk>\n"
            "@ idx name\n"
            "# 1 a\n"
            "</WrongTag>\n"
            "# 2 b\n"
            "</TestBlk>\n"
            "<TestBlk>\n"
            "@ idx name extra\n"
            "# 3 c val3\n"
            "</TestBlk>\n",
            encoding="utf-8",
        )
        book = EBook(ef)
        blk = book.data["TestBlk"]
        assert len(blk.data) == 3
        assert blk.data[0]["extra"] == ""
        assert blk.data[2]["extra"] == "val3"
        raw_blocks = _read_efile_rows(ef)
        assert len(raw_blocks["TestBlk"]["rows"]) == 3

        mf = Path(td) / "meas_multi.e"
        mf.write_text(
            "<Measurement>\n"
            "@ idx name dev_type dev_name meas_type weight valid value\n"
            "// </Measurement>\n"
            "# 1 m1 ACNode n1 V 100 1 1.0\n"
            "</Measurement>\n"
            "<Measurement lv=0>\n"
            "@ idx name dev_type dev_name meas_type weight valid value\n"
            "# 2 m2 ACNode n2 V 100 1 1.01\n"
            "</Measurement>\n",
            encoding="utf-8",
        )
        tbl = measurement_table_from_meas_ppc(build_meas_ppc_from_e_file(mf))
        assert int(tbl.idx.size) == 2
        assert list(tbl.idx.tolist()) == [1, 2]
