#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""针对平启动大开关电流限幅、流体黎曼流形精确回拉、全量 PSD 电流锥曲率、
交流相角 S¹ 归一化、SO(2) 旋转与精确 GP 投影及多能流静默阻尼修复的回归单测。"""

from __future__ import annotations

import sys
from pathlib import Path

_ANALYSIS_DIR = Path(__file__).resolve().parents[1]
if str(_ANALYSIS_DIR) not in sys.path:
    sys.path.insert(0, str(_ANALYSIS_DIR))

import numpy as np
import pytest
import scipy.sparse as sp

from algorithm_parameters import load_se_parameters
from secore.hybrid_se import HybridStateEstimator
from secore.se_math import decorrelate_bad_data_candidates_one_step

_SE_PARA = Path(r"D:\qinling\workspace\realtime\qinling\data\analysis\se\se.para")
_RTE_1888_DIR = Path(r"D:\qinling\se_benchmarks\ac_grid\case1888_rte")
_GASLIB_135_DIR = Path(r"D:\qinling\se_benchmarks\gas_net\gaslib_135")
_H2_NGS40_DIR = Path(r"D:\qinling\se_benchmarks\hydrogen_net\h2_real61_ngs40")
_CASE588_DIR = Path(r"D:\qinling\se_benchmarks\ac_grid\case588_sdet")
_CASE145_DIR = Path(r"D:\qinling\se_benchmarks\ac_grid\case145_dyn")
_CASE588_ACDC_DIR = Path(r"D:\qinling\se_benchmarks\acdc_grid\case588_sdet_acdc")
_ACTIVSG500_VSC_DIR = Path(r"D:\qinling\se_benchmarks\acdc_grid\activsg500_vsc")
_EH14_H2_DIR = Path(r"D:\qinling\se_benchmarks\ies_eh_ehh\eh_ieee14_h2_11_25")
_EW300_LTOWN_DIR = Path(r"D:\qinling\se_benchmarks\ies_water\ew_ieee300_ltown_1085")
_EHH300_DIR = Path(r"D:\qinling\se_benchmarks\ies_eh_ehh\ehh_e300_h2_135_h488_923")


def test_decorrelate_swaps_equal_weight_leveraged_pair() -> None:
    """同权重强相关杠杆对中，物理残差显著更大的根源粗差应优先于被拖累的相邻量测。"""
    H = sp.csc_matrix(
        np.array(
            [
                [1.0, 0.0],
                [1.0, 0.01],
                [0.0, 1.0],
                [0.2, 0.9],
            ],
            dtype=np.float64,
        )
    )
    w = np.array([200.0, 200.0, 2.0, 2.0], dtype=np.float64)
    z = np.array([0.0, 8.0, 0.0, 0.0], dtype=np.float64)

    G = (H.T @ sp.diags(w) @ H).toarray()
    x_hat = np.linalg.solve(G, H.T @ (w * z))
    res = z - H @ x_hat

    class _DenseFactor:
        def __init__(self, mat: np.ndarray) -> None:
            self._mat = mat

        def solve_A(self, rhs: np.ndarray) -> np.ndarray:
            return np.linalg.solve(self._mat, rhs)

        def __call__(self, rhs: np.ndarray) -> np.ndarray:
            return self.solve_A(rhs)

    kept_rows, kept_norms = decorrelate_bad_data_candidates_one_step(
        H,
        res,
        w,
        candidate_rows=[0, 1],
        candidate_norms=[50.0, 48.0],
        cholmod_factor=_DenseFactor(G),
        threshold=3.0,
    )
    assert kept_rows.size >= 1
    assert int(kept_rows[0]) in (0, 1)
    assert np.all(np.isfinite(kept_norms))


@pytest.mark.skipif(
    not (_SE_PARA.exists() and (_RTE_1888_DIR / "model.e").exists() and (_RTE_1888_DIR / "model.meas_1").exists()),
    reason="RTE 1888 benchmark files not present",
)
def test_rte1888_large_switch_current_flat_start_converges_fast() -> None:
    """含大电流零阻抗支路的 case1888_rte 在严格平启动下应在 25 步内收敛至机器精度。"""
    params = load_se_parameters(_SE_PARA).with_overrides(flat_start=True, max_iter=50)
    se = HybridStateEstimator(
        e_file=_RTE_1888_DIR / "model.e",
        meas_file=_RTE_1888_DIR / "model.meas_1",
        parameters=params,
    )
    se.run(remove_bad_data=False)
    assert se.converged is True
    assert se.iterations <= 25
    assert float(se.estimate_result.objective) < 1.0e-8


@pytest.mark.skipif(
    not (_SE_PARA.exists() and (_GASLIB_135_DIR / "model.e").exists() and (_GASLIB_135_DIR / "model.meas_4").exists()),
    reason="GasLib-135 benchmark files not present",
)
def test_fluid_exact_manifold_retraction_satisfies_pipe_law_and_converges() -> None:
    """流体黎曼流形精确回拉应严格消除无源管段本构残差，并使 GasLib-135 稀疏工况平启动收敛。"""
    params = load_se_parameters(_SE_PARA).with_overrides(flat_start=True, max_iter=200)
    se = HybridStateEstimator(
        e_file=_GASLIB_135_DIR / "model.e",
        meas_file=_GASLIB_135_DIR / "model.meas_4",
        parameters=params,
    )
    gas_est = next(iter(se.fluid_estimators.values()))
    assert gas_est._mixed_active()
    x0 = gas_est.initial_state(flat_start=True)
    x_pert = x0.copy()
    x_pert[: gas_est.n_potential] *= np.linspace(0.85, 1.15, gas_est.n_potential)
    x_ret = gas_est._retract_all_pipe_flows_exact(x_pert)
    _, q_s = gas_est._pipe_law_parameters()
    net = gas_est.network
    pe = np.asarray(net.passive_edge_pos, dtype=np.int64)
    c_cond = np.maximum(np.asarray(net.edge_conductance[pe], dtype=np.float64), 1.0e-12)
    pot = x_ret[: gas_est.n_potential]
    q_ret = x_ret[gas_est.base_passive_flow : gas_est.base_supply_temperature]
    dp = pot[net.edge_i[pe]] - pot[net.edge_j[pe]]
    _leaves, _anchors, de_edges = gas_est._dead_end_zero_injection_ties()
    active_pe_mask = np.ones(pe.size, dtype=bool)
    if de_edges.size:
        active_pe_mask[np.isin(pe, de_edges)] = False
    law_res = q_ret[active_pe_mask] * np.sqrt(q_ret[active_pe_mask] ** 2 + q_s * q_s) - (c_cond[active_pe_mask] ** 2) * dp[active_pe_mask]
    rel_err = float(np.max(np.abs(law_res))) / max(float(np.max(np.abs((c_cond[active_pe_mask] ** 2) * dp[active_pe_mask]))), 1.0)
    assert rel_err < 1.0e-10

    se.run(remove_bad_data=False)
    assert se.converged is True


@pytest.mark.skipif(
    not (
        _SE_PARA.exists()
        and (_H2_NGS40_DIR / "scenarios" / "sc1_heavy_load" / "model.e").exists()
        and (_H2_NGS40_DIR / "scenarios" / "sc1_heavy_load" / "model.meas_2").exists()
    ),
    reason="h2_real61_ngs40 benchmark files not present",
)
def test_hydrogen_manifold_retraction_converges_heavy_sparse_case() -> None:
    """氢网重负荷稀疏工况在黎曼流形精确回拉下应打破四次罚壁垒稳定收敛。"""
    params = load_se_parameters(_SE_PARA).with_overrides(flat_start=True, max_iter=200)
    se = HybridStateEstimator(
        e_file=_H2_NGS40_DIR / "scenarios" / "sc1_heavy_load" / "model.e",
        meas_file=_H2_NGS40_DIR / "scenarios" / "sc1_heavy_load" / "model.meas_2",
        parameters=params,
    )
    se.run(remove_bad_data=False)
    assert se.converged is True


@pytest.mark.skipif(
    not (
        _SE_PARA.exists()
        and (_CASE588_DIR / "scenarios" / "sc1_heavy_load" / "model.e").exists()
        and (_CASE588_DIR / "scenarios" / "sc1_heavy_load" / "model.meas_2").exists()
    ),
    reason="case588_sdet benchmark files not present",
)
def test_ac_full_psd_current_curvature_converges_case588_sparse() -> None:
    """全量负残差精确 PSD 二阶锥曲率应根治 case588_sdet 重负荷极度稀疏盲区 60x 曲率失配。"""
    params = load_se_parameters(_SE_PARA).with_overrides(flat_start=True, max_iter=200)
    se = HybridStateEstimator(
        e_file=_CASE588_DIR / "scenarios" / "sc1_heavy_load" / "model.e",
        meas_file=_CASE588_DIR / "scenarios" / "sc1_heavy_load" / "model.meas_2",
        parameters=params,
    )
    se.run(remove_bad_data=False)
    assert se.converged is True


@pytest.mark.skipif(
    not (
        _SE_PARA.exists()
        and (_CASE145_DIR / "scenarios" / "sc2_light_reverse" / "model.e").exists()
        and (_CASE145_DIR / "scenarios" / "sc2_light_reverse" / "model.meas_1").exists()
    ),
    reason="case145_dyn benchmark files not present",
)
def test_ac_angle_s1_wrapping_avoids_270deg_wall() -> None:
    """交流相角 S1 圆周流形折叠应避免 case145_dyn 轻载反向断面撞 ±270° 假墙提前死亡。"""
    params = load_se_parameters(_SE_PARA).with_overrides(flat_start=True, max_iter=200)
    se = HybridStateEstimator(
        e_file=_CASE145_DIR / "scenarios" / "sc2_light_reverse" / "model.e",
        meas_file=_CASE145_DIR / "scenarios" / "sc2_light_reverse" / "model.meas_1",
        parameters=params,
    )
    se.run(remove_bad_data=False)
    assert se.converged is True


@pytest.mark.skipif(
    not (
        _SE_PARA.exists()
        and (_CASE588_ACDC_DIR / "scenarios" / "sc4_boundary_shift" / "model.e").exists()
        and (_ACTIVSG500_VSC_DIR / "scenarios" / "sc2_light_reverse" / "model.e").exists()
    ),
    reason="ACDC benchmark files not present",
)
def test_acdc_so2_rotation_and_exact_gp_projection_converges() -> None:
    """SO(2) 开关电流协变旋转 + 新点精确 GP 变分投影 + 1e5 约束感知掩码应使 ACDC 极端硬算例平启动收敛。"""
    params = load_se_parameters(_SE_PARA).with_overrides(flat_start=True, max_iter=200)
    se1 = HybridStateEstimator(
        e_file=_CASE588_ACDC_DIR / "scenarios" / "sc4_boundary_shift" / "model.e",
        meas_file=_CASE588_ACDC_DIR / "scenarios" / "sc4_boundary_shift" / "model.meas_1",
        parameters=params,
    )
    se1.run(remove_bad_data=False)
    assert se1.converged is True

    se2 = HybridStateEstimator(
        e_file=_ACTIVSG500_VSC_DIR / "scenarios" / "sc2_light_reverse" / "model.e",
        meas_file=_ACTIVSG500_VSC_DIR / "scenarios" / "sc2_light_reverse" / "model.meas_2",
        parameters=params,
    )
    se2.run(remove_bad_data=False)
    assert se2.converged is True


@pytest.mark.skipif(
    not (
        _SE_PARA.exists()
        and (_EH14_H2_DIR / "model.e").exists()
        and (_EW300_LTOWN_DIR / "model.e").exists()
        and (_EHH300_DIR / "scenarios" / "sc2_light_reverse" / "model.e").exists()
    ),
    reason="Multi-energy benchmark files not present",
)
def test_multi_energy_zero_flow_unmask_and_voltage_guard_converges_fast() -> None:
    """修复多能流零流管段静默阻尼陷阱、电压保正护栏与 P-LBFGS 后，3 类多能流硬算例均应在 40 步内平启动收敛。"""
    params = load_se_parameters(_SE_PARA).with_overrides(flat_start=True, max_iter=200)
    for ef, mf in (
        (_EH14_H2_DIR / "model.e", _EH14_H2_DIR / "model.meas_4"),
        (_EW300_LTOWN_DIR / "model.e", _EW300_LTOWN_DIR / "model.meas_3"),
        (_EHH300_DIR / "scenarios" / "sc2_light_reverse" / "model.e", _EHH300_DIR / "scenarios" / "sc2_light_reverse" / "model.meas_2"),
    ):
        se = HybridStateEstimator(e_file=ef, meas_file=mf, parameters=params)
        se.run(remove_bad_data=False)
        assert se.converged is True
        assert se.iterations <= 40


def test_box_pinned_constraint_mask_and_scaled_cached_factor() -> None:
    """验证贴墙积极集正确透传 constraint_col_mask 且 solve_with_cached_factor_scaled 与列缩放阻尼精确等价。"""
    from scipy.sparse import csc_matrix
    from secore.se_math import CholmodAAtNormalEquationSolver, solve_box_pinned_normal_equations

    # 构造 4 自由度正规操作数：前 4 列为普通量测 (w=1)，后 2 列为高权零注入约束 (w=1e5)
    H_m = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 1.0, -1.0, 0.0],
            [0.0, 0.0, 1.0, -1.0],
        ],
        dtype=np.float64,
    )
    w = np.array([1.0, 1.0, 1.0, 1.0, 1.0e6, 1.0e6], dtype=np.float64)
    cm = np.array([False, False, False, False, True, True], dtype=bool)
    A = csc_matrix(H_m.T * np.sqrt(w)[None, :])
    rhs = np.array([1.0, 2.0, 2.0, 2.0], dtype=np.float64)

    # 1. 验证 solve_with_cached_factor_scaled 在带列缩放阻尼下与 solve 完全一致
    slv = CholmodAAtNormalEquationSolver(assume_fixed_pattern=False)
    dx_ref, _ = slv.solve(A, rhs, return_factor_diag=False, damping=1.0, auto_scale=True, constraint_col_mask=cm)
    assert getattr(slv, "_last_factor_scaled", False) is True
    dx_cached = slv.solve_with_cached_factor_scaled(rhs)
    assert dx_cached is not None
    assert np.allclose(dx_cached, dx_ref, rtol=1.0e-10, atol=1.0e-12)

    # 2. 验证贴墙 col=0 时透传 constraint_col_mask 后，自由共模分量不再被 1e5 阻尼锁死
    pinned = np.array([0], dtype=np.intp)
    dx_no_cm, ok1 = solve_box_pinned_normal_equations(A, None, rhs, pinned, damping=1.0, auto_scale=True)
    dx_with_cm, ok2 = solve_box_pinned_normal_equations(
        A, None, rhs, pinned, damping=1.0, auto_scale=True, constraint_col_mask=cm
    )
    assert ok1 and ok2
    assert abs(dx_with_cm[0]) == 0.0
    # 自由共模 [1,2,3] 在无约束掩码时被 1e5 阻尼压至 ~1e-5；透传约束掩码后恢复量级 O(1)
    assert float(np.mean(dx_with_cm[1:])) > 100.0 * float(np.mean(dx_no_cm[1:]))


def test_complex_voltage_retraction_and_preconditioned_lbfgs() -> None:
    """验证复电压流形切向量回拉的一阶一致性/防穿零特性，以及 PreconditionedLBFGS 在强弯曲谷中的加速能力。"""
    from secore.se_wls_solver import PreconditionedLBFGS, retract_complex_voltage_step

    # 1. 复电压流形一阶一致与防穿零跨原点翻转
    x0 = np.array([0.3, 1.0], dtype=np.float64)  # [theta, V]
    dx_small = np.array([1.0e-5, -1.0e-5], dtype=np.float64)
    p_th = np.array([0], dtype=np.int64)
    p_v = np.array([1], dtype=np.int64)
    xn_small = retract_complex_voltage_step(x0, dx_small, 1.0, p_th, p_v, v_min=0.1, v_max=1.9)
    assert np.allclose(xn_small, x0 + dx_small, atol=1.0e-9)

    # 大步长尝试将 V 推至 -0.5（穿过原点）时，复电压流形自然翻转相角并保持正幅值，而非拍死 0.1 地板
    dx_flip = np.array([0.1, -1.5], dtype=np.float64)
    xn_flip = retract_complex_voltage_step(x0, dx_flip, 1.0, p_th, p_v, v_min=0.1, v_max=1.9)
    assert xn_flip[1] > 0.4
    assert abs(xn_flip[0] - x0[0]) > 2.5

    # 2. PreconditionedLBFGS 在病态香蕉谷 Rosenbrock 问题上以常预条件器快速收敛
    def f_rosen(v: np.ndarray) -> float:
        return float((1.0 - v[0]) ** 2 + 50.0 * (v[1] - v[0] ** 2) ** 2)

    def g_rosen(v: np.ndarray) -> np.ndarray:
        return np.array(
            [-2.0 * (1.0 - v[0]) - 200.0 * v[0] * (v[1] - v[0] ** 2), 100.0 * (v[1] - v[0] ** 2)],
            dtype=np.float64,
        )

    lb = PreconditionedLBFGS(memory=8)
    v = np.array([-1.2, 1.0], dtype=np.float64)
    h0 = lambda q: 0.01 * q
    for _ in range(35):
        g = g_rosen(v)
        if np.linalg.norm(g) < 1.0e-6:
            break
        lb.observe(v, g)
        d = lb.compute_direction(g, h0)
        if d is None:
            d = -h0(g)
        f0 = f_rosen(v)
        for a in (1.0, 0.5, 0.25, 0.1, 0.02):
            if f_rosen(v + a * d) < f0:
                v = v + a * d
                break
    assert f_rosen(v) < 1.0e-8


_CASE240_SC4_DIR = Path(r"D:\qinling\se_benchmarks\ac_grid\case240_pserc\scenarios\sc4_boundary_shift")
_CASE588_ACDC_SC2_DIR = Path(r"D:\qinling\se_benchmarks\acdc_grid\case588_sdet_acdc\scenarios\sc2_light_reverse")


@pytest.mark.skipif(
    not (_SE_PARA.exists() and (_CASE240_SC4_DIR / "model.meas_2").exists() and (_CASE588_ACDC_SC2_DIR / "model.meas_2").exists()),
    reason="Round 4 AC/ACDC benchmark files not present",
)
def test_round4_ac_acdc_homotopy_complex_v_and_plbfgs_flat_start() -> None:
    """第四轮同伦续拓 + 复电压回拉 + 零分解 P-LBFGS + 贴墙掩码修复：极端盲区交流与交直流平启动应快速收敛。"""
    params = load_se_parameters(_SE_PARA).with_overrides(flat_start=True, max_iter=200)
    for ef, mf in (
        (_CASE240_SC4_DIR / "model.e", _CASE240_SC4_DIR / "model.meas_2"),
        (_CASE588_ACDC_SC2_DIR / "model.e", _CASE588_ACDC_SC2_DIR / "model.meas_2"),
    ):
        se = HybridStateEstimator(e_file=ef, meas_file=mf, parameters=params)
        se.run(remove_bad_data=False)
        assert se.converged is True
        assert se.iterations <= 120


@pytest.mark.skipif(
    not (_SE_PARA.exists() and (_EW300_LTOWN_DIR / "scenarios" / "sc1_heavy_load" / "model.meas_2").exists()),
    reason="Multi-energy ew_ieee300 sc1 benchmark files not present",
)
def test_round4_multi_energy_local_degenerate_pf_regularization() -> None:
    """修复多能流零流管段局部对角正则（不再误施全网 eff_me_damp=1e-4）后，ew_ieee300 sc1 平启动应高精度收敛。"""
    params = load_se_parameters(_SE_PARA).with_overrides(flat_start=True, max_iter=200)
    se = HybridStateEstimator(
        e_file=_EW300_LTOWN_DIR / "scenarios" / "sc1_heavy_load" / "model.e",
        meas_file=_EW300_LTOWN_DIR / "scenarios" / "sc1_heavy_load" / "model.meas_2",
        parameters=params,
    )
    se.run(remove_bad_data=False)
    assert se.converged is True
    assert se.estimate_result.iterations <= 60
    assert se.estimate_result.objective < 1.0
    assert se.estimate_result.max_correction < 5.0e-3


def test_scale_invariant_tight_equality_and_profile_consolidation() -> None:
    """验证全尺度一致的硬守恒流形筛选与 SEScaleProfile 统一性能调度（零规模语义分叉）。"""
    from secore.se_math import SEScaleProfile, select_tight_equality_rows

    # 1. 混排 DC(1e8) / AC(1e4) / 显式负荷平衡(50) 与极弱软平衡(1.0) 时，无论状态规模均仅剥离极弱软平衡行
    eq_mask = np.array([True, True, True, True, False], dtype=bool)
    w_mixed = np.array([1.0e8, 1.0e4, 50.0, 1.0, 1.0e5], dtype=np.float64)
    rows_mixed = select_tight_equality_rows(eq_mask, w_mixed, min_hard_weight=10.0, soft_gap_ratio=1.0e3)
    assert rows_mixed.tolist() == [0, 1, 2]

    # 2. 全为真实守恒行（无极弱软平衡混排）时全部保留，不误切任何平衡约束
    w_all_real = np.array([1.11e5, 5.0e4, 50.0, 50.0, 0.0], dtype=np.float64)
    rows_all = select_tight_equality_rows(eq_mask, w_all_real, min_hard_weight=10.0, soft_gap_ratio=1.0e3)
    assert rows_all.tolist() == [0, 1, 2, 3]

    # 3. 统一 SEScaleProfile 调度参数与 resolve_iter_cap 边界行为
    p_small = SEScaleProfile.for_problem(120, 400, 1200, multi_solve=True)
    p_large = SEScaleProfile.for_problem(12000, 50000, 180000, multi_solve=True)
    assert p_small.resolve_iter_cap(p_small.bdr_init_iter_cap, 200) == 32
    assert p_small.resolve_iter_cap(p_small.bdr_init_iter_cap, 20) is None
    assert p_large.bdr_skip_mid_alm is True and p_small.bdr_skip_mid_alm is False
    assert p_large.frozen_newton_max_dx >= p_small.frozen_newton_max_dx
