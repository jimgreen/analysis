"""状态估计三阶段架构解耦与公共引擎（se_bdr_engine / se_wls_solver / Mixin 拆分）回归单测。"""

from __future__ import annotations

import inspect
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csc_matrix

from secore import (
    ac_se,
    dc_se,
    fluid_se,
    hybrid_electric_se,
    hybrid_se,
    multi_energy_se,
    se_bdr_common,
    se_bdr_engine,
    se_wls_solver,
)
from secore.se_math import CholmodAAtNormalEquationSolver


def test_hybrid_se_facade_decomposition_and_reexports() -> None:
    """验证 hybrid_se 已瘦身为清晰门面并保持 100% 符号兼容。"""
    assert issubclass(hybrid_se.HybridStateEstimator, multi_energy_se.MultiEnergyEstimatorMixin)
    assert issubclass(hybrid_se.HybridStateEstimator, hybrid_electric_se.HybridElectricEstimatorMixin)
    assert hybrid_se.MultiEnergySEResult is multi_energy_se.MultiEnergySEResult
    assert hasattr(hybrid_se.HybridStateEstimator, "_estimate_multi_energy")
    assert hasattr(hybrid_se.HybridStateEstimator, "_estimate_multi_energy_with_bad_data_removal_impl")
    assert hasattr(hybrid_se.HybridStateEstimator, "estimate")
    assert hasattr(hybrid_se.HybridStateEstimator, "estimate_with_bad_data_removal")

    facade_lines = len(Path(hybrid_se.__file__).read_text(encoding="utf-8").splitlines())
    assert facade_lines < 2000, f"hybrid_se.py 门面行数意外膨胀至 {facade_lines}"

    # 静态防止 Mixin 模块内残留未加引号的运行时 HybridStateEstimator. 属性访问
    for mod in (multi_energy_se, hybrid_electric_se):
        for lineno, line in enumerate(Path(mod.__file__).read_text(encoding="utf-8").splitlines(), 1):
            code_part = line.split("#", 1)[0]
            if "HybridStateEstimator." in code_part and '"HybridStateEstimator.' not in code_part:
                raise AssertionError(f"{mod.__name__}:{lineno} 存在未加引号的运行时 HybridStateEstimator. 引用: {line.strip()}")


def test_bdr_common_backwards_compatibility_aliases() -> None:
    """验证 se_bdr_common 保持对 se_bdr_engine 核心函数的零破坏重导出。"""
    for sym in (
        "extract_bound_factor",
        "ensure_usable_aat_solver",
        "compute_fast_clean_normalized_lower_bound",
        "detect_converged_residual_anomaly",
        "compute_electric_fast_row_thresholds",
        "run_initial_robust_warmup_stage",
        "collect_kkt_boundary_certificate_candidates",
        "run_post_bdr_re_inclusion_stage",
        "run_scaled_fast_bdr_screen",
        "try_scaled_woodbury_tail_warm_start",
    ):
        assert getattr(se_bdr_common, sym) is getattr(se_bdr_engine, sym)


def test_bdr_engine_extract_bound_factor_and_lower_bound() -> None:
    """验证因子严格 id(H) 绑定校验与 fast_clean 标准化残差下界回填语义。"""
    H1 = csc_matrix(np.eye(3))
    H2 = csc_matrix(np.eye(3))
    fake_fac = object()

    assert se_bdr_engine.extract_bound_factor((id(H1), fake_fac), H1) is fake_fac
    assert se_bdr_engine.extract_bound_factor((id(H1), fake_fac), H2) is None
    assert se_bdr_engine.extract_bound_factor((id(H1),), H1) is None
    assert se_bdr_engine.extract_bound_factor(None, H1) is None

    res = np.array([0.02, -0.05, 0.01], dtype=np.float64)
    w = np.array([100.0, 400.0, 25.0], dtype=np.float64)
    mask = np.array([True, True, False], dtype=bool)
    prot = np.array([False, False, False], dtype=bool)
    lb = se_bdr_engine.compute_fast_clean_normalized_lower_bound(res, w, mask, prot)
    np.testing.assert_allclose(lb, np.array([0.2, 1.0, 0.0]), atol=1e-12)


def test_bdr_engine_post_re_inclusion_recovers_false_positive_only() -> None:
    """验证终解后验一致性重纳入仅恢复误删健康量测、拒绝恢复真实粗差。"""
    # 场景：共 3 条量测，0 号为正常量测但被前期误删（残差极小），1 号为真实粗差（残差很大），2 号保持激活
    base_weights = np.array([100.0, 100.0, 100.0], dtype=np.float64)
    masked_weights = np.array([0.0, 0.0, 100.0], dtype=np.float64)
    z_base = np.array([1.05, 9.0, 1.01], dtype=np.float64)
    masked_values = np.array([1.0, 1.0, 1.01], dtype=np.float64)
    active = np.array([False, False, True], dtype=bool)
    true_res = np.array([0.05, 8.0, 0.01], dtype=np.float64)  # sqrt(w)*|r| = [0.5, 80.0, 0.1]
    base_res = SimpleNamespace(
        converged=True,
        x=np.array([1.0], dtype=np.float64),
        residual=true_res.copy(),
        objective=0.5 * float(np.sum(base_weights[active] * true_res[active] ** 2)),
    )
    removed_items = [SimpleNamespace(row_pos=0), SimpleNamespace(row_pos=1)]

    def _run_try(_x0: np.ndarray, w_try: np.ndarray, _v_try: np.ndarray) -> object:
        r = true_res.copy()
        obj = 0.5 * float(np.sum(w_try * r * r))
        return SimpleNamespace(converged=True, x=np.array([1.0], dtype=np.float64), residual=r, objective=obj)

    ok, new_res, removed_list, w_out, _v_out = se_bdr_engine.run_post_bdr_re_inclusion_stage(
        base_res,
        removed_items,
        masked_weights=masked_weights,
        masked_values=masked_values,
        active_mask=active,
        effective_base_weights=base_weights,
        z_meas_base=z_base,
        base_threshold=4.0,
        eval_residual_fn=lambda _x: true_res.copy(),
        estimate_trial_fn=_run_try,
    )
    assert ok is True
    assert [it.row_pos for it in removed_list] == [1]
    assert bool(active[0]) is True
    assert bool(active[1]) is False
    assert bool(active[2]) is True
    assert np.isclose(w_out[0], 100.0)
    assert np.isclose(w_out[1], 0.0)
    assert new_res.converged is True


def test_wls_solver_constraint_mask_and_favorable_drop_clamp() -> None:
    """验证约束列掩码自动对齐与有利非线性超降幅封顶。"""
    mask = np.array([True, False, True], dtype=bool)
    assert se_wls_solver.align_constraint_col_mask(mask, 3) is mask
    padded = se_wls_solver.align_constraint_col_mask(mask, 5)
    assert padded is not None
    assert padded.tolist() == [True, False, True, False, False]
    assert se_wls_solver.align_constraint_col_mask(mask, 2) is None
    assert se_wls_solver.align_constraint_col_mask(None, 4) is None

    rhs = np.array([1.0, 2.0], dtype=np.float64)
    dx = np.array([0.5, 0.5], dtype=np.float64)
    diag = np.array([2.0, 4.0], dtype=np.float64)
    # step_scale=1.0, step_damping=0.5 => pred_raw = 1.0*1.5 + 0.5*(0.25*2 + 0.25*4) = 1.5 + 0.75 = 2.25
    clamped = se_wls_solver.clamp_favorable_lm_drop(
        10.0, rhs, dx, diag, step_scale=1.0, step_damping=0.5, half_obj=False
    )
    assert np.isclose(clamped, 2.25, atol=1e-12)
    clamped_half = se_wls_solver.clamp_favorable_lm_drop(
        10.0, rhs, dx, diag, step_scale=1.0, step_damping=0.5, half_obj=True
    )
    assert np.isclose(clamped_half, 1.125, atol=1e-12)
    # 实际降幅小于预测值时原样保留
    unclamped = se_wls_solver.clamp_favorable_lm_drop(
        0.8, rhs, dx, diag, step_scale=1.0, step_damping=0.5, half_obj=False
    )
    assert np.isclose(unclamped, 0.8, atol=1e-12)


def test_wls_solver_box_pinned_and_aat_with_lm_guard() -> None:
    """验证贴边积极集求解与约束感知 AAT 求解在过冲时自动触发分级 LM 护栏。"""
    # 构造 3x4 满行秩操作数 A，使 A A^T 为良态 SPD
    A = csc_matrix(
        np.array(
            [
                [2.0, 0.5, 0.0, 1.0],
                [0.5, 2.0, 0.5, 0.0],
                [0.0, 0.5, 2.0, 1.0],
            ],
            dtype=np.float64,
        )
    )
    rhs = np.array([1.0, -0.5, 2.0], dtype=np.float64)
    pinned = np.array([1], dtype=np.intp)
    cache: dict = {}

    # 强制无阻尼触发护栏，LM 阻尼 >= 0.1 后放行
    dx_pin, pin_ok, new_damp, used_lm = se_wls_solver.solve_box_pinned_with_lm_guard(
        A,
        None,
        rhs,
        pinned,
        step_damping=0.0,
        box_pin_cache=cache,
        needs_lm_guard_fn=lambda d, *, strict_step=True: strict_step,
        lm_guard_ladder=(1e-2, 1e-1),
    )
    assert pin_ok is True
    assert used_lm is True
    assert np.isclose(new_damp, 1e-2)
    assert dx_pin is not None and np.isclose(dx_pin[1], 0.0)

    aat = CholmodAAtNormalEquationSolver(assume_fixed_pattern=False)
    cm = np.array([False, True, False], dtype=bool)  # 短于列数 4，将由 align_constraint_col_mask 自动补齐
    dx_aat, _, damp_aat, ok_aat, _, used_aat_lm = se_wls_solver.solve_aat_with_lm_guard(
        aat,
        A,
        rhs,
        step_damping=0.0,
        n_state=3,
        needs_lm_guard_fn=lambda d, *, strict_step=True: strict_step,
        constraint_col_mask=cm,
        lm_guard_ladder=(1e-2, 1e-1),
    )
    assert ok_aat is True
    assert used_aat_lm is True
    assert np.isclose(damp_aat, 1e-2)
    assert dx_aat.shape == (3,) and np.all(np.isfinite(dx_aat))


def test_wls_solver_anderson_extrapolation_accept_and_reject() -> None:
    """验证 Anderson 满步外推在目标严格下降时接受、越界或无下降时拒收。"""

    class _DummyAA:
        def __init__(self, prop: np.ndarray) -> None:
            self.prop = prop
            self.accepted = 0
            self.rejected = 0

        def update_and_propose(self, *_args, **_kwargs):
            return self.prop.copy()

        def on_accepted(self, step_norm: float = 0.0) -> None:
            self.accepted += 1

        def on_rejected(self) -> None:
            self.rejected += 1

    x0 = np.array([0.0, 0.0])
    x1 = np.array([0.5, 0.5])

    # 1) 目标严格下降 -> 接受
    aa_ok = _DummyAA(np.array([0.8, 0.8]))
    res_ok = se_wls_solver.try_anderson_extrapolation_step(
        aa_ok,
        x0,
        x1,
        cur_objective=10.0,
        step_ratio=0.5,
        damping=0.0,
        eval_obj_fn=lambda _x: 2.0,
        out_of_bounds_fn=lambda _x: False,
    )
    assert res_ok is not None
    assert aa_ok.accepted == 1 and aa_ok.rejected == 0
    assert np.isclose(res_ok[1], 2.0)

    # 2) 越界 -> 拒收
    aa_oob = _DummyAA(np.array([99.0, 99.0]))
    res_oob = se_wls_solver.try_anderson_extrapolation_step(
        aa_oob,
        x0,
        x1,
        cur_objective=10.0,
        step_ratio=0.5,
        damping=0.0,
        eval_obj_fn=lambda _x: 1.0,
        out_of_bounds_fn=lambda x: bool(np.any(x > 10.0)),
    )
    assert res_oob is None
    assert aa_oob.accepted == 0 and aa_oob.rejected == 1

    # 3) 目标未下降 -> 拒收
    aa_up = _DummyAA(np.array([0.6, 0.6]))
    res_up = se_wls_solver.try_anderson_extrapolation_step(
        aa_up,
        x0,
        x1,
        cur_objective=10.0,
        step_ratio=0.5,
        damping=0.0,
        eval_obj_fn=lambda _x: 10.5,
        out_of_bounds_fn=lambda _x: False,
    )
    assert res_up is None
    assert aa_up.accepted == 0 and aa_up.rejected == 1


def test_all_five_engines_wired_to_shared_bdr_and_wls_skeletons() -> None:
    """静态架构契约：确保五条核心求解路径均已接入共享 BDR 与 WLS 骨架，避免回退至手工拷贝。"""
    ac_est = inspect.getsource(ac_se.ACStateEstimator.estimate)
    ac_bdr = inspect.getsource(ac_se.ACStateEstimator._estimate_with_bad_data_removal_impl)
    dc_est = inspect.getsource(dc_se.DCStateEstimator.estimate)
    dc_bdr = inspect.getsource(dc_se.DCStateEstimator._estimate_with_bad_data_removal_impl)
    he_est = inspect.getsource(hybrid_electric_se.HybridElectricEstimatorMixin.estimate)
    he_bdr = inspect.getsource(hybrid_electric_se.HybridElectricEstimatorMixin._estimate_hybrid_with_bad_data_removal_impl)
    me_est = inspect.getsource(multi_energy_se.MultiEnergyEstimatorMixin._estimate_multi_energy)
    me_bdr = inspect.getsource(multi_energy_se.MultiEnergyEstimatorMixin._estimate_multi_energy_with_bad_data_removal_impl)
    fl_est = inspect.getsource(fluid_se.FluidStateEstimator.estimate)
    fl_bdr = inspect.getsource(fluid_se.FluidStateEstimator._estimate_with_bad_data_removal_impl)

    for src in (ac_est, dc_est, he_est):
        assert "solve_box_pinned_with_lm_guard(" in src
        assert "solve_aat_with_lm_guard(" in src
        assert "try_anderson_extrapolation_step(" in src

    for src in (me_est, fl_est):
        assert "clamp_favorable_lm_drop(" in src
        assert "try_anderson_extrapolation_step(" in src

    for src in (ac_bdr, dc_bdr, he_bdr):
        assert "compute_electric_fast_row_thresholds(" in src
        assert "run_initial_robust_warmup_stage(" in src
        assert "collect_kkt_boundary_certificate_candidates(" in src
        assert "run_post_bdr_re_inclusion_stage(" in src

    for src in (me_bdr, fl_bdr):
        assert "run_scaled_fast_bdr_screen(" in src
