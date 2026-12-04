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
        assert "run_terminal_huber_fallback_stage(" in src
        assert "return early_done, removed" not in src

    for src in (me_bdr, fl_bdr):
        assert "run_scaled_fast_bdr_screen(" in src
        assert "run_transactional_post_bdr_re_inclusion(" in src


def test_first_batch_fixes_clamp_none_diag_envelopes_and_corners() -> None:
    """验证第一批修复：diag_reg=None 封顶、4处包络留一代理、hy-el动态LM阶梯与3处边界死角。"""
    rhs = np.array([1.0, 2.0], dtype=np.float64)
    dx = np.array([0.5, 0.5], dtype=np.float64)
    # diag_reg=None -> reg_quad = ||dx||^2 = 0.5, step_scale=1.0, step_damping=2.0
    # pred_raw = 1.5 + 2.0 * 0.5 = 2.5, half_obj=True => 1.25
    clamped = se_wls_solver.clamp_favorable_lm_drop(
        9.0, rhs, dx, None, step_scale=1.0, step_damping=2.0, half_obj=True
    )
    assert np.isclose(clamped, 1.25, atol=1e-12)

    for fn in (
        ac_se.ACStateEstimator.estimate,
        dc_se.DCStateEstimator.estimate,
        hybrid_electric_se.HybridElectricEstimatorMixin.estimate,
    ):
        src = inspect.getsource(fn)
        assert "clamp_favorable_lm_drop(" in src

    he_est = inspect.getsource(hybrid_electric_se.HybridElectricEstimatorMixin.estimate)
    assert "lm_guard_ladder=tr_ctrl.lm_guard_damping_ladder()" in he_est
    assert "used_lm_guard_step = True" in he_est

    # 4 处跨通道包络传留一代理
    assert "z_est=z_est_thr_ac" in inspect.getsource(ac_se.ACStateEstimator.identify_bad_data)
    assert "z_est=z_est_thr_dc" in inspect.getsource(dc_se.DCStateEstimator.identify_bad_data)
    assert "z_est=z_est_thr_id" in inspect.getsource(hybrid_electric_se.HybridElectricEstimatorMixin.identify_bad_data)
    assert "z_est=z_est_thr_fast" in inspect.getsource(
        hybrid_electric_se.HybridElectricEstimatorMixin._estimate_hybrid_with_bad_data_removal_impl
    )

    # 3 处边界保护死角 + hy-me 0ms 构造性可观测快检
    assert "np.hypot(current_abs, 1e-7)" in Path(ac_se.__file__).read_text(encoding="utf-8")
    fl_est = inspect.getsource(fluid_se.FluidStateEstimator.estimate)
    assert "self._last_aat_solver_entry = None" in fl_est
    assert "self._last_linear_factor_entry = None" in fl_est
    me_bdr = inspect.getsource(multi_energy_se.MultiEnergyEstimatorMixin._estimate_multi_energy_with_bad_data_removal_impl)
    assert "detect_converged_residual_anomaly(" in me_bdr
    me_obs = inspect.getsource(multi_energy_se.MultiEnergyEstimatorMixin._multi_energy_observability_analysis)
    assert "0 ms 构造性可观测快检证书" in me_obs


def test_transactional_re_inclusion_rollback_and_terminal_huber_fallback() -> None:
    """验证通用事务性重纳入的快照回滚与终轮未收敛 Huber 兜底逻辑。"""
    orig_w = np.array([100.0, 100.0], dtype=np.float64)
    orig_z = np.array([1.02, 5.0], dtype=np.float64)
    base_res = SimpleNamespace(converged=True, x=np.array([1.0]), objective=0.1)
    state_box = {"val": 1}

    # 1) 试算不收敛时应触发回滚
    ok_rb, out_rb, pos_rb, rows_rb = se_bdr_engine.run_transactional_post_bdr_re_inclusion(
        base_res,
        [0, 1],
        orig_weights=orig_w,
        orig_z=orig_z,
        base_threshold=4.0,
        eval_z_post_fn=lambda _x: np.array([1.0, 1.0]),
        run_trial_fn=lambda _rows: (state_box.__setitem__("val", 99) or SimpleNamespace(converged=False, x=np.array([1.0]), residual=np.zeros(2), objective=1.0)),
        extract_trial_residuals_fn=lambda tr, rr: tr.residual[rr],
        snapshot_fn=lambda: state_box["val"],
        rollback_fn=lambda snap: state_box.__setitem__("val", snap),
    )
    assert ok_rb is False
    assert out_rb is base_res
    assert pos_rb == [] and rows_rb == []
    assert state_box["val"] == 1

    # 2) 已收敛时 terminal huber fallback 应直接 O(1) 跳过
    ok_skip, res_skip = se_bdr_engine.run_terminal_huber_fallback_stage(
        base_res,
        seeds=[np.array([1.0])],
        evaluate_fn=lambda _x, _o: None,
        residual_fn=lambda _z, _o: None,
        jacobian_fn=lambda _x: None,
        estimate_final_fn=lambda _x, _w: None,
        eff_weights=orig_w,
        protected_mask=np.zeros(2, dtype=bool),
        reweight_real_mask=np.ones(2, dtype=bool),
        v_cols=np.array([0], dtype=np.intp),
        a_cols=None,
        v_min=0.5,
        v_max=1.5,
        max_iter=20,
    )
    assert ok_skip is False and res_skip is base_res


def test_second_batch_scaled_incremental_leverage_frozen_factor_and_native_kernels() -> None:
    """验证第二批升级：标幺增量杠杆传播、流体/多能主迭代冻结因子、以及 C++17 原生核扩展与安全回退。"""
    from scipy.sparse import csr_matrix, diags
    from secore import native_kernels

    # 1) 标幺状态缩放下 run_scaled_fast_bdr_screen 删行后增量杠杆传播端到端校验
    rng = np.random.default_rng(77)
    n, m = 600, 1200
    scales = np.linspace(1.0, 100.0, n, dtype=np.float64)
    H_pu = csr_matrix(rng.standard_normal((m, n)) * (rng.random((m, n)) < 0.01) + np.vstack([np.eye(n), np.eye(n)]))
    H_phys = (H_pu @ diags(1.0 / scales)).tocsr()
    w1 = np.ones(m, dtype=np.float64)
    s1 = CholmodAAtNormalEquationSolver(assume_fixed_pattern=False)
    s1.solve((H_pu.T @ diags(np.sqrt(w1))).tocsc(), np.ones(n), damping=0.0, auto_scale=False)
    fac1 = s1.last_linear_factor
    assert fac1 is not None

    from secore.se_math import exact_leverage_for_candidate_rows

    lev1 = exact_leverage_for_candidate_rows(H_pu, np.arange(m), fac1)
    assert lev1 is not None

    w2 = w1.copy()
    w2[5] = 0.0
    s2 = CholmodAAtNormalEquationSolver(assume_fixed_pattern=False)
    s2.solve((H_pu.T @ diags(np.sqrt(w2))).tocsc(), np.ones(n), damping=0.0, auto_scale=False)
    fac2 = s2.last_linear_factor
    assert fac2 is not None

    r2 = np.zeros(m, dtype=np.float64)
    r2[12] = 18.0
    act2 = np.ones(m, dtype=bool)
    act2[5] = False
    prop_holder: list = []
    hit_ok, fast_used, items, norm_out = se_bdr_engine.run_scaled_fast_bdr_screen(
        H=H_phys,
        residual=r2,
        weights=w2,
        is_protected=np.zeros(m, dtype=bool),
        factor=fac2,
        state_scales=scales,
        threshold=3.0,
        row_thresholds=np.full(m, 3.0, dtype=np.float64),
        max_candidates=20,
        active_mask=act2,
        prev_leverage=lev1,
        prev_H=H_phys,
        prev_weights=w1,
        prev_factor=fac1,
        prev_state_scales=scales,
        removed_local_rows=[5],
        state_delta_vec=np.zeros(n, dtype=np.float64),
        prop_lev_out=prop_holder,
        make_bad_item_fn=lambda rp, rn: SimpleNamespace(row_pos=rp, normalized_residual=rn),
    )
    assert hit_ok is True
    assert fast_used is True
    assert any(it.row_pos == 12 for it in items)
    assert norm_out is not None and norm_out[12] > 18.0

    # 2) 主迭代冻结因子静态契约（fluid_se 与 multi_energy_se）
    assert "solve_with_cached_factor(" in inspect.getsource(fluid_se.FluidStateEstimator.estimate)
    assert "solve_with_cached_factor(" in inspect.getsource(multi_energy_se.MultiEnergyEstimatorMixin._estimate_multi_energy)

    # 3) C++17 native_kernels 扩展接口存在且在未编译环境安全回退 + _native.cpp 已注册 3 项新核
    assert callable(native_kernels.eval_dc_branch_power_values_native)
    assert callable(native_kernels.eval_fluid_pipe_law_native)
    assert callable(native_kernels.eval_fluid_upwind_mix_native)
    cpp_src = (Path(native_kernels.__file__).parent / "_native.cpp").read_text(encoding="utf-8")
    for sym in ("eval_dc_branch_power_values", "eval_fluid_pipe_law", "eval_fluid_upwind_mix"):
        assert f'"{sym}"' in cpp_src
    assert "NATIVE_EVAL_DC_BRANCH_POWER_VALUES" in Path(dc_se.__file__).read_text(encoding="utf-8")
    assert "NATIVE_EVAL_FLUID_PIPE_LAW" in Path(fluid_se.__file__).read_text(encoding="utf-8")
    assert "NATIVE_EVAL_FLUID_UPWIND_MIX" in Path(fluid_se.__file__).read_text(encoding="utf-8")


def test_phase1_solve_factor_snapshot_and_p1_exception_rollback_and_prot_hub(monkeypatch) -> None:
    """验证 Phase 1 全部 P1 修复：SolveFactorSnapshot 拒收缩放因子、异常路径原子回滚、终轮 Huber 保护 w>1e5。"""
    H1 = csc_matrix(np.eye(3))
    H2 = csc_matrix(np.eye(3))
    fake_fac = object()

    snap_clean = se_wls_solver.SolveFactorSnapshot(h_id=id(H1), solver=object(), factor=fake_fac, is_unscaled_undamped=True)
    snap_scaled = se_wls_solver.SolveFactorSnapshot(h_id=id(H1), solver=object(), factor=fake_fac, is_unscaled_undamped=False)
    assert snap_clean.get_factor(H1, require_unscaled_undamped=True) is fake_fac
    assert snap_clean.get_factor(H2, require_unscaled_undamped=True) is None
    assert snap_scaled.get_factor(H1, require_unscaled_undamped=True) is None
    assert snap_scaled.get_factor(H1, require_unscaled_undamped=False) is fake_fac

    # P1-3: run_trial_fn 篡改状态后抛出异常时，finally 仍必须触发原子回滚
    orig_w = np.array([100.0, 100.0], dtype=np.float64)
    orig_z = np.array([1.01, 5.0], dtype=np.float64)
    base_res = SimpleNamespace(converged=True, x=np.array([1.0]), objective=0.1)
    mutated = {"w": 100.0}

    def _boom_trial(_rows):
        mutated["w"] = 9999.0
        raise RuntimeError("simulated trial solver crash")

    ok_ex, res_ex, pos_ex, rows_ex = se_bdr_engine.run_transactional_post_bdr_re_inclusion(
        base_res,
        [0, 1],
        orig_weights=orig_w,
        orig_z=orig_z,
        base_threshold=4.0,
        eval_z_post_fn=lambda _x: np.array([1.0, 1.0]),
        run_trial_fn=_boom_trial,
        extract_trial_residuals_fn=lambda tr, rr: tr.residual[rr],
        snapshot_fn=lambda: mutated["w"],
        rollback_fn=lambda snap: mutated.__setitem__("w", snap),
    )
    assert ok_ex is False
    assert res_ex is base_res
    assert pos_ex == [] and rows_ex == []
    assert mutated["w"] == 100.0

    # P1-4: run_terminal_huber_fallback_stage 自动保护 w > 1e5 的高权物理等式约束
    captured_prot: list = []

    def _fake_huber(_ev, _re, _ja, _seed, _w, prot_arg, **_kw):
        captured_prot.append(np.asarray(prot_arg, dtype=bool).copy())
        return None

    monkeypatch.setattr(se_bdr_engine, "run_huber_irls_warmup", _fake_huber)
    unconv_res = SimpleNamespace(converged=False, x=np.array([1.0]), objective=10.0)
    se_bdr_engine.run_terminal_huber_fallback_stage(
        unconv_res,
        seeds=[np.array([1.0])],
        evaluate_fn=lambda _x, _o: None,
        residual_fn=lambda _z, _o: None,
        jacobian_fn=lambda _x: None,
        estimate_final_fn=lambda _x, _w: None,
        eff_weights=np.array([100.0, 1.0e6, 250.0], dtype=np.float64),
        protected_mask=np.array([False, False, True], dtype=bool),
        reweight_real_mask=np.array([True, False, False], dtype=bool),
        v_cols=np.array([0], dtype=np.intp),
        a_cols=None,
        v_min=0.5,
        v_max=1.5,
        max_iter=20,
    )
    assert len(captured_prot) == 1
    assert captured_prot[0].tolist() == [False, True, True]


def test_phase1_inc_ctx_mismatch_fast_clean_and_all_p2_tails() -> None:
    """验证 P1-1/P1-2 门控、P2-1/P2-2/P2-3 及 3 处小尾巴全量收口。"""
    from scipy.sparse import csr_matrix, diags
    from secore import native_kernels
    from secore.se_math import exact_leverage_for_candidate_rows

    # P1-2 + P2-2: 错位 prev_weights（两轮前多删了一行）应被拦截并安全回落，且无坏数据 fast_clean 不置 fast_screen_used=True
    rng = np.random.default_rng(123)
    n, m = 600, 1200
    scales = np.ones(n, dtype=np.float64)
    H = csr_matrix(rng.standard_normal((m, n)) * (rng.random((m, n)) < 0.01) + np.vstack([np.eye(n), np.eye(n)]))
    w_prev_stale = np.ones(m, dtype=np.float64)
    w_cur = np.ones(m, dtype=np.float64)
    w_cur[[2, 5]] = 0.0  # 实际少了 2 行，但 removed_local_rows 只传 [5] -> 必须拦截增量路径！
    s_cur = CholmodAAtNormalEquationSolver(assume_fixed_pattern=False)
    s_cur.solve((H.T @ diags(np.sqrt(w_cur))).tocsc(), np.ones(n), damping=0.0, auto_scale=False)
    fac_cur = s_cur.last_linear_factor
    assert fac_cur is not None
    lev_dummy = np.full(m, 0.2, dtype=np.float64)
    r_clean = np.full(m, 0.01, dtype=np.float64)
    act_cur = w_cur > 0.0
    prop_out: list = []
    hit_ok, fast_used, items, norm_lb = se_bdr_engine.run_scaled_fast_bdr_screen(
        H=H,
        residual=r_clean,
        weights=w_cur,
        is_protected=np.zeros(m, dtype=bool),
        factor=fac_cur,
        state_scales=scales,
        threshold=3.0,
        row_thresholds=np.full(m, 3.0, dtype=np.float64),
        max_candidates=20,
        active_mask=act_cur,
        prev_leverage=lev_dummy,
        prev_H=H,
        prev_weights=w_prev_stale,
        prev_factor=fac_cur,
        prev_state_scales=scales,
        removed_local_rows=[5],
        state_delta_vec=np.zeros(n, dtype=np.float64),
        prop_lev_out=prop_out,
        make_bad_item_fn=lambda rp, rn: SimpleNamespace(row_pos=rp, normalized_residual=rn),
    )
    assert hit_ok is True
    assert items == []
    assert fast_used is False  # 未放宽行门限的严格 fast_clean 不触发额外全网选元求逆
    assert prop_out == []      # 错位上下文被拦截，未走错误增量传播
    assert norm_lb is not None and float(norm_lb[0]) > 0.0

    # P1-1: 流体/多能冻结因子严格门控与 H_eff 因果一致性
    fl_est = inspect.getsource(fluid_se.FluidStateEstimator.estimate)
    me_est = inspect.getsource(multi_energy_se.MultiEnergyEstimatorMixin._estimate_multi_energy)
    assert "_solve_state_f[\"clean_unscaled\"]" in fl_est
    assert "last_H_eff_frozen_f.T" in fl_est
    assert "self._last_linear_factor = None" in fl_est
    assert "SolveFactorSnapshot(" in fl_est
    assert "_me_solve_state[\"clean_unscaled\"]" in me_est
    assert "me_last_H_eff_frozen.T" in me_est
    assert "pin_out_f" in me_est
    assert "SolveFactorSnapshot(" in me_est

    # P2-1 & 3 小尾巴
    he_bdr = inspect.getsource(hybrid_electric_se.HybridElectricEstimatorMixin._estimate_hybrid_with_bad_data_removal_impl)
    assert "objective_scale=0.5" in he_bdr
    assert "objective_scale=1.0" not in he_bdr
    fl_id = inspect.getsource(fluid_se.FluidStateEstimator.identify_bad_data)
    assert "z_est=np.asarray(z_est_thr_f, dtype=np.float64)" in fl_id
    assert "_pipe_law_contiguous_cache" in inspect.getsource(fluid_se.FluidStateEstimator._pipe_law_values)

    # P2-3: C++17 新增 3 核越界校验与 OpenMP 并行
    cpp_src = (Path(native_kernels.__file__).parent / "_native.cpp").read_text(encoding="utf-8")
    assert "index out of bounds in eval_dc_branch_power_values" in cpp_src
    assert "index out of bounds in eval_fluid_pipe_law" in cpp_src
    assert "index out of bounds in eval_fluid_upwind_mix" in cpp_src
    assert "eps_q and m_reg must be positive finite values" in cpp_src
    assert cpp_src.count("#pragma omp parallel for schedule(static)") >= 3

    # 3 处残余死导入清零
    me_head = "\n".join(Path(multi_energy_se.__file__).read_text(encoding="utf-8").splitlines()[:25])
    assert "block_diag" not in me_head and "hstack" not in me_head
    hy_head = "\n".join(Path(hybrid_se.__file__).read_text(encoding="utf-8").splitlines()[:95])
    assert "from secore.se_result import SEResult" not in hy_head
