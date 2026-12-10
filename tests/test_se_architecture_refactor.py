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
        assert "run_fast_bdr_screen_stage(" in src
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
    assert "make_factor_snapshot(" in fl_est
    assert "_me_solve_state[\"clean_unscaled\"]" in me_est
    assert "me_last_H_eff_frozen.T" in me_est
    assert "pin_out_f" in me_est
    assert "make_factor_snapshot(" in me_est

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
    assert cpp_src.count("schedule(static)") >= 3

    # 3 处残余死导入清零
    me_head = "\n".join(Path(multi_energy_se.__file__).read_text(encoding="utf-8").splitlines()[:25])
    assert "block_diag" not in me_head and "hstack" not in me_head
    hy_head = "\n".join(Path(hybrid_se.__file__).read_text(encoding="utf-8").splitlines()[:95])
    assert "from secore.se_result import SEResult" not in hy_head


def test_phase2_unified_bdr_re_inclusion_and_unscaled_fast_screen() -> None:
    """验证 Phase 2 双轨统一：电侧重纳入收口至事务核心，run_fast_bdr_screen_stage 统一无标幺/标幺两路，fluid_se 接入首轮体检。"""
    # 1) run_post_bdr_re_inclusion_stage 统一委托至 run_transactional_post_bdr_re_inclusion，异常时保持原子不变
    src_reinc = inspect.getsource(se_bdr_engine.run_post_bdr_re_inclusion_stage)
    assert "run_transactional_post_bdr_re_inclusion(" in src_reinc

    orig_res = SimpleNamespace(converged=True, x=np.array([1.0, 2.0]), objective=1.0, residual=np.array([0.0, 0.0]))
    rem_items = [SimpleNamespace(row=1)]
    w_mask = np.array([100.0, 0.0])
    v_mask = np.array([1.0, 2.0])
    act_mask = np.array([True, False])
    w_base = np.array([100.0, 100.0])
    z_base = np.array([1.0, 2.0])

    ok_err, res_err, rem_err, wm_err, vm_err = se_bdr_engine.run_post_bdr_re_inclusion_stage(
        orig_res,
        rem_items,
        masked_weights=w_mask,
        masked_values=v_mask,
        active_mask=act_mask,
        effective_base_weights=w_base,
        z_meas_base=z_base,
        base_threshold=3.0,
        eval_residual_fn=lambda _x: np.array([0.0, 0.01]),
        estimate_trial_fn=lambda _x, _w, _v: (_ for _ in ()).throw(RuntimeError("trial exploded")),
    )
    assert ok_err is False
    assert res_err is orig_res
    assert len(rem_err) == 1
    assert bool(act_mask[1]) is False

    # 2) run_fast_bdr_screen_stage 支持 state_scales=None（电侧无标幺直通）与 state_scales=1.0 完全等价
    from scipy.sparse import csr_matrix, diags
    from secore.se_math import CholmodAAtNormalEquationSolver

    rng = np.random.default_rng(2026)
    n, m = 400, 800
    H = csr_matrix(rng.standard_normal((m, n)) * (rng.random((m, n)) < 0.015) + np.vstack([np.eye(n), np.eye(n)]))
    w = np.ones(m, dtype=np.float64)
    solver = CholmodAAtNormalEquationSolver(assume_fixed_pattern=False)
    solver.solve((H.T @ diags(np.sqrt(w))).tocsc(), np.ones(n), damping=0.0, auto_scale=False)
    fac = solver.last_linear_factor
    assert fac is not None
    r = np.zeros(m, dtype=np.float64)
    r[7] = 15.0
    hit_unscaled, used_u, items_u, norm_u = se_bdr_engine.run_fast_bdr_screen_stage(
        H=H,
        residual=r,
        weights=w,
        is_protected=np.zeros(m, dtype=bool),
        factor=fac,
        state_scales=None,
        threshold=3.0,
        row_thresholds=np.full(m, 3.0, dtype=np.float64),
        max_candidates=20,
        make_bad_item_fn=lambda rp, rn: (rp, rn),
    )
    hit_scaled, used_s, items_s, norm_s = se_bdr_engine.run_fast_bdr_screen_stage(
        H=H,
        residual=r,
        weights=w,
        is_protected=np.zeros(m, dtype=bool),
        factor=fac,
        state_scales=np.ones(n, dtype=np.float64),
        threshold=3.0,
        row_thresholds=np.full(m, 3.0, dtype=np.float64),
        max_candidates=20,
        make_bad_item_fn=lambda rp, rn: (rp, rn),
    )
    assert hit_unscaled is True and hit_scaled is True
    assert used_u is True and used_s is True
    assert [it[0] for it in items_u] == [it[0] for it in items_s]
    assert 7 in [it[0] for it in items_u]
    assert np.allclose(norm_u, norm_s, rtol=1e-12, atol=1e-12)

    # 3) fluid_se 首轮体检已接入 detect_converged_residual_anomaly，且五路均已接入 SolveFactorSnapshot
    assert "detect_converged_residual_anomaly(" in inspect.getsource(fluid_se.FluidStateEstimator._estimate_with_bad_data_removal_impl)
    assert "make_factor_snapshot(" in inspect.getsource(se_wls_solver.finalize_electric_estimate_result)
    assert "finalize_electric_estimate_result(" in inspect.getsource(ac_se.ACStateEstimator.estimate)
    assert "finalize_electric_estimate_result(" in inspect.getsource(dc_se.DCStateEstimator.estimate)
    assert "finalize_electric_estimate_result(" in inspect.getsource(hybrid_electric_se.HybridElectricEstimatorMixin.estimate)


def test_phase2_dc_constructive_observability_and_transparency(tmp_path) -> None:
    """验证 Phase 2：DC 0ms 构造性可观测快检（正/反例）与 ObservabilityResult 透明度字段及五路快照工厂。"""
    import algorithm_parameters as ap
    from model.meas_model import ObservabilityResult, enrich_observability_transparency

    # 1) make_factor_snapshot 强类型契约
    H_mat = csc_matrix(np.eye(2))
    assert se_wls_solver.make_factor_snapshot(None, object(), object()) is None
    assert se_wls_solver.make_factor_snapshot(H_mat, object(), None) is None
    snap = se_wls_solver.make_factor_snapshot(H_mat, object(), object(), is_unscaled_undamped=True)
    assert isinstance(snap, se_wls_solver.SolveFactorSnapshot) and snap.matches(H_mat)

    # 2) enrich_observability_transparency 真实可观 vs 伪量测拼补盲区核算
    obs = ObservabilityResult(True, 10, 10, 25, 0, np.array([]), [])
    enrich_observability_transparency(obs, pseudo_count=3, real_measurement_count=22)
    assert obs.pseudo_filled_state_count == 3
    assert obs.real_observable_state_count == 7
    assert abs(float(obs.redundancy_ratio) - 2.5) < 1e-12
    assert abs(float(obs.real_redundancy_ratio) - 2.2) < 1e-12

    # 3) 自包含 3 节点微型直流网验证 DCStateEstimator 0 ms 构造性可观测快检（含支路生成树 BFS）与透明字段填充
    e_dc = tmp_path / "mini_dc.e"
    m_dc = tmp_path / "mini_dc.meas"
    e_dc.write_text(
        "<Model>\n"
        "@ p_base u_unit p_unit i_unit\n"
        "# 100.0 kV MW kA\n"
        "</Model>\n"
        "<DCNode>\n"
        "@ idx name vbase voltage isl run_stat\n"
        "# 1 DC1 100.0 100.0 1 1\n"
        "# 2 DC2 100.0 99.5 1 1\n"
        "# 3 DC3 100.0 99.0 1 1\n"
        "</DCNode>\n"
        "<DCBranch>\n"
        "@ idx name i_node j_node r run_stat\n"
        "# 1 L12 1 2 0.02 1\n"
        "# 2 L23 2 3 0.02 1\n"
        "</DCBranch>\n"
        "<DCGenerator>\n"
        "@ idx name node control_type p_set v_set run_stat\n"
        "# 1 G1 1 V 0.0 100.0 1\n"
        "</DCGenerator>\n"
        "<DCLoad>\n"
        "@ idx name node pbase pv0 pv1 pv2 run_stat\n"
        "# 1 LD3 3 2.0 1.0 0.0 0.0 1\n"
        "</DCLoad>\n",
        encoding="utf-8",
    )
    m_dc.write_text(
        "<Measurement>\n"
        "@ idx name dev_type dev_name meas_type weight valid value status\n"
        "# 1 m1 DCNode DC1 V 100.0 1 100.0 0\n"
        "# 2 m2 DCNode DC2 V 100.0 1 99.5 0\n"
        "# 3 m3 DCGenerator G1 P_GEN 100.0 1 2.05 0\n"
        "# 4 m4 DCBranch L12 P_FROM 100.0 1 2.05 0\n"
        "# 5 m5 DCBranch L23 P_FROM 100.0 1 2.02 0\n"
        "</Measurement>\n",
        encoding="utf-8",
    )
    params_default = ap.StateEstimationParameters(
        tol=1e-6,
        max_iter=50,
        diff_step=1e-6,
        flat_start=True,
        bad_threshold=3.0,
        max_remove=None,
        targeted_pseudo_measurement_max=1000,
        targeted_pseudo_measurement_redundancy_ratio=1.2,
        targeted_pseudo_measurement_step=10,
        voltage_floor=0.1,
        min_current_voltage=0.1,
        power_flow_tol=1e-6,
        power_flow_max_iter=50,
        power_flow_min_voltage=0.1,
    )
    assert params_default.enable_cross_measurement_prefilter is False
    params = params_default.with_overrides(enable_cross_measurement_prefilter=True)
    est = dc_se.DCStateEstimator(e_dc, m_dc, parameters=params, flat_start=True)
    assert est._fast_constructive_observability_certificate() is True
    obs_dc = est.observability_analysis()
    assert obs_dc.observable is True
    assert obs_dc.real_observable_state_count is not None
    assert obs_dc.redundancy_ratio is not None and obs_dc.redundancy_ratio >= 1.0
    assert obs_dc.real_redundancy_ratio is not None

    # 剥离全部有效电压量测与支路量测时，0 ms 构造性证书必返回 False（零误判）
    tbl_empty = est.active_measurements.table
    saved_valid = tbl_empty.valid.copy()
    try:
        tbl_empty.valid[:] = False
        assert est._fast_constructive_observability_certificate() is False
    finally:
        tbl_empty.valid[:] = saved_valid


def test_phase2_cross_measurement_and_coupling_prefilter() -> None:
    """验证 Phase 2 跨测点轻量物理预过滤（电压多数派冲突、DC P-VI 矛盾、热网 Ts<Tr 倒挂、多能耦合冲突）。"""
    import algorithm_parameters as ap
    from model.meas_model import (
        MEAS_STATUS_INVALID,
        MEAS_STATUS_NORMAL,
        MeasurementTable,
    )
    from model.meas_type import (
        DEVICE_TYPE_ACNode,
        DEVICE_TYPE_DCBranch,
        MEAS_TYPE_I_FROM,
        MEAS_TYPE_P_FROM,
        MEAS_TYPE_T_RETURN,
        MEAS_TYPE_T_SUPPLY,
        MEAS_TYPE_V,
        MEAS_TYPE_V_FROM,
    )
    from secore.meas_prefilter import (
        REASON_COUPLING_CONFLICT,
        REASON_CROSS_SENSOR_CONFLICT,
        REASON_DC_PVI_INCONSISTENT,
        REASON_HEAT_TEMP_INVERSION,
        apply_electric_cross_measurement_prefilter,
        apply_fluid_cross_measurement_prefilter,
        prefilter_multi_energy_coupling_measurements,
    )

    params_default = ap.StateEstimationParameters(
        tol=1e-6,
        max_iter=50,
        diff_step=1e-6,
        flat_start=True,
        bad_threshold=3.0,
        max_remove=None,
        targeted_pseudo_measurement_max=1000,
        targeted_pseudo_measurement_redundancy_ratio=1.2,
        targeted_pseudo_measurement_step=10,
        voltage_floor=0.1,
        min_current_voltage=0.1,
        power_flow_tol=1e-6,
        power_flow_max_iter=50,
        power_flow_min_voltage=0.1,
    )
    assert params_default.enable_cross_measurement_prefilter is False
    params = params_default.with_overrides(enable_cross_measurement_prefilter=True)

    # 1) 同母线 3 台电压表多数派冲突（1.01, 1.00, 1.75）+ DC 端口 P-VI 极端矛盾（P=9.5, V=1.0, I=0.5）
    tbl = MeasurementTable(
        idx=np.arange(1, 7, dtype=np.int64),
        name=np.array([f"m{i}" for i in range(1, 7)], dtype=object),
        device_type=np.array(["ACNode", "ACNode", "ACNode", "DCBranch", "DCBranch", "DCBranch"], dtype=object),
        device_name=np.array(["B1", "B1", "B1", "L2", "L2", "L2"], dtype=object),
        meas_type=np.array(["V", "V", "V", "P_FROM", "V_FROM", "I_FROM"], dtype=object),
        device_type_code=np.array(
            [DEVICE_TYPE_ACNode, DEVICE_TYPE_ACNode, DEVICE_TYPE_ACNode, DEVICE_TYPE_DCBranch, DEVICE_TYPE_DCBranch, DEVICE_TYPE_DCBranch],
            dtype=np.int16,
        ),
        meas_type_code=np.array(
            [MEAS_TYPE_V, MEAS_TYPE_V, MEAS_TYPE_V, MEAS_TYPE_P_FROM, MEAS_TYPE_V_FROM, MEAS_TYPE_I_FROM],
            dtype=np.int16,
        ),
        device_pos=np.array([0, 0, 0, 2, 2, 2], dtype=np.int64),
        weight=np.full(6, 100.0, dtype=np.float64),
        valid=np.ones(6, dtype=bool),
        value=np.array([1.01, 1.00, 1.75, 9.5, 1.0, 0.5], dtype=np.float64),
        angle_mask=np.zeros(6, dtype=bool),
        status_code=np.full(6, MEAS_STATUS_NORMAL, dtype=np.int8),
    )
    processable = np.ones(6, dtype=bool)
    invalidated = np.zeros(6, dtype=bool)
    reasons = np.full(6, "", dtype=object)
    n_v, n_pvi = apply_electric_cross_measurement_prefilter(
        table=tbl,
        params=params,
        side="hybrid",
        processable=processable,
        invalidated=invalidated,
        reasons=reasons,
    )
    assert n_v == 1 and bool(tbl.valid[2]) is False and reasons[2] == REASON_CROSS_SENSOR_CONFLICT
    assert bool(tbl.valid[0]) is True and bool(tbl.valid[1]) is True
    assert n_pvi == 1 and bool(tbl.valid[3]) is False and reasons[3] == REASON_DC_PVI_INCONSISTENT
    assert bool(tbl.valid[4]) is True and bool(tbl.valid[5]) is True

    # 2) 热网同节点 Ts < Tr - 5°C 倒挂：节点 0/1 正常(90/60, 92/58)，节点 2 供水坏表(35/60) -> 仅剔除坏供水表
    f_vals = np.array([90.0, 60.0, 92.0, 58.0, 35.0, 60.0], dtype=np.float64)
    f_mt = np.array(
        [MEAS_TYPE_T_SUPPLY, MEAS_TYPE_T_RETURN, MEAS_TYPE_T_SUPPLY, MEAS_TYPE_T_RETURN, MEAS_TYPE_T_SUPPLY, MEAS_TYPE_T_RETURN],
        dtype=np.int16,
    )
    f_dt = np.full(6, 51, dtype=np.int16)
    f_dp = np.array([0, 0, 1, 1, 2, 2], dtype=np.int64)
    f_keep = np.ones(6, dtype=bool)
    f_rsn = np.full(6, "", dtype=object)
    n_inv = apply_fluid_cross_measurement_prefilter(
        vals=f_vals,
        mt_code=f_mt,
        dt_code=f_dt,
        device_pos=f_dp,
        keep=f_keep,
        reasons=f_rsn,
        params=params,
    )
    assert n_inv == 1
    assert bool(f_keep[4]) is False and f_rsn[4] == REASON_HEAT_TEMP_INVERSION
    assert bool(f_keep[5]) is True and bool(np.all(f_keep[:4])) is True

    # 3) 多能耦合双端极端倍率冲突：设定值 1.0，受控端实测 1.05，从属端实测 9.0 -> 精准剔除从属端
    plan = SimpleNamespace(
        controlled_measurement_rows=(0,),
        dependent_measurement_rows=(1,),
        electric_heat=False,
        gas_heat=False,
        t1_scale=1.0,
        t2_scale=1.0,
        controlled_setpoint=1.0,
    )
    z_me = np.array([1.05, 9.0], dtype=np.float64)
    w_me = np.array([50.0, 50.0], dtype=np.float64)
    v_me = np.array([True, True], dtype=bool)
    st_me = np.array([MEAS_STATUS_NORMAL, MEAS_STATUS_NORMAL], dtype=np.int8)
    n_cpl, dropped = prefilter_multi_energy_coupling_measurements([plan], z_me, w_me, v_me, st_me, params)
    assert n_cpl == 1 and dropped == [(1, REASON_COUPLING_CONFLICT)]
    assert bool(v_me[0]) is True and bool(v_me[1]) is False and w_me[1] == 0.0 and st_me[1] == MEAS_STATUS_INVALID

    # 关闭开关时必须完全不触发
    p_off = params.with_overrides(enable_cross_measurement_prefilter=False)
    v_me2 = np.array([True, True], dtype=bool)
    w_me2 = np.array([50.0, 50.0], dtype=np.float64)
    st_me2 = np.array([MEAS_STATUS_NORMAL, MEAS_STATUS_NORMAL], dtype=np.int8)
    n_cpl_off, _ = prefilter_multi_energy_coupling_measurements([plan], z_me, w_me2, v_me2, st_me2, p_off)
    assert n_cpl_off == 0 and bool(np.all(v_me2)) is True


def test_phase25_p0_fixes_me_half_obj_obs_dc_mask_and_reinc_isolation() -> None:
    """验证 Phase 2.5 P0 实锤修复：多能 half_obj=True 与 0ms 快检属性名、DC 约束掩码、重纳入去重与快照回滚、冻结步清零。"""
    # B-01: 多能信赖域与有利降幅钳制必须使用 half_obj=True（与继承的 0.5*sum(w*r^2) 对齐）
    me_est = inspect.getsource(multi_energy_se.MultiEnergyEstimatorMixin._estimate_multi_energy)
    assert "half_obj=True" in me_est
    assert "half_obj=False" not in me_est

    # B-02: 多能 0 ms 快检必须读 FluidStateEstimator.observability 而非不存在的 observability_result
    me_obs = inspect.getsource(multi_energy_se.MultiEnergyEstimatorMixin._multi_energy_observability_analysis)
    assert 'getattr(f_est_c, "observability", None)' in me_obs
    assert 'getattr(f_est_c, "observability_result"' not in me_obs
    assert "has_cpl_pf_drop" in me_obs

    # B-03: DC 约束感知阻尼掩码必须从 _common_measurement_plan_table 提取表，而非对 dict 调用 getattr(..., "table", None)
    dc_est = inspect.getsource(dc_se.DCStateEstimator.estimate)
    assert "self._common_measurement_plan_table(measurement_plan_tables).table" in dc_est
    assert 'getattr(measurement_plan_tables, "table", None)' not in dc_est

    # B-06: DC 0 ms 快检不接受雅可比全 0 的 P_IN/P_OUT/I_OUT，且快检命中清空 _observability_matrix_cache
    dc_cert = inspect.getsource(dc_se.DCStateEstimator._fast_constructive_observability_certificate)
    assert "MEAS_TYPE_P_IN" not in dc_cert and "MEAS_TYPE_P_OUT" not in dc_cert and "MEAS_TYPE_I_OUT" not in dc_cert
    dc_obs = inspect.getsource(dc_se.DCStateEstimator.observability_analysis)
    assert "self._observability_matrix_cache = None" in dc_obs

    # B-07: 流体 Predictor-Corrector 覆写因子后必须失效冻结上下文；多能关闭 tbal_causal_active 后必须清空旧因果冻结因子
    fl_est = inspect.getsource(fluid_se.FluidStateEstimator.estimate)
    assert "used_frozen_step_f = False" in fl_est
    assert "me_last_H_eff_frozen = None" in me_est

    # B-08: 重纳入重复 row_pos 去重、被拒时 100% 触发 rollback_fn，且 objective_scale 区分 0.5 vs 1.0 上界
    rolled_back = {"flag": False, "seen_rows": None}
    orig_res = SimpleNamespace(converged=True, x=np.array([1.0]), objective=1.0, residual=np.array([0.0, 0.0]))
    rem_dup = [SimpleNamespace(row_pos=1), SimpleNamespace(row_pos=1)]  # 故意重复同 row_pos
    w_mask = np.array([100.0, 0.0])
    v_mask = np.array([1.0, 2.0])
    act_mask = np.array([True, False])
    w_base = np.array([100.0, 100.0])
    z_base = np.array([1.0, 2.0])

    def _reject_trial(_x0: np.ndarray, w_t: np.ndarray, _v_t: np.ndarray):
        rolled_back["seen_rows"] = int(np.count_nonzero(w_t > 0.0))
        # 返回超标 objective 触发拒收
        return SimpleNamespace(converged=True, x=np.array([1.0]), objective=1e9, residual=np.array([0.0, 0.01]))

    ok_rej, _, _, _, _ = se_bdr_engine.run_post_bdr_re_inclusion_stage(
        orig_res,
        rem_dup,
        masked_weights=w_mask,
        masked_values=v_mask,
        active_mask=act_mask,
        effective_base_weights=w_base,
        z_meas_base=z_base,
        base_threshold=3.0,
        eval_residual_fn=lambda _x: np.array([0.0, 0.01]),
        estimate_trial_fn=_reject_trial,
        snapshot_fn=lambda: "snap_token",
        rollback_fn=lambda tok: rolled_back.__setitem__("flag", tok == "snap_token"),
        objective_scale=0.5,
    )
    assert ok_rej is False
    assert rolled_back["flag"] is True
    assert rolled_back["seen_rows"] == 2
    assert bool(act_mask[1]) is False

    # 电侧三路调用重纳入均已隔离 _shared_aat_solver=None 且接入 rollback_fn
    for bdr_fn in (
        ac_se.ACStateEstimator._estimate_with_bad_data_removal_impl,
        dc_se.DCStateEstimator._estimate_with_bad_data_removal_impl,
        hybrid_electric_se.HybridElectricEstimatorMixin._estimate_hybrid_with_bad_data_removal_impl,
    ):
        bdr_src = inspect.getsource(bdr_fn)
        assert "_shared_aat_solver=None" in bdr_src
        assert "rollback_fn=" in bdr_src


def test_phase25_prefilter_zero_stuck_coupling_scale_steam_name_and_native() -> None:
    """验证 Phase 2.5 P0/P1 修复：DC P-VI 归零不反杀健康表、直耦不按 1.0 误杀、蒸汽减压阀名、DC 复筛门限与 _native.cpp 细节。"""
    import algorithm_parameters as ap
    from model import fluid_model
    from model.meas_model import MEAS_STATUS_NORMAL, MeasurementTable
    from model.meas_type import (
        DEVICE_TYPE_DCBranch,
        MEAS_TYPE_I_FROM,
        MEAS_TYPE_P_FROM,
        MEAS_TYPE_V_FROM,
    )
    from secore import native_kernels
    from secore.meas_prefilter import (
        apply_electric_cross_measurement_prefilter,
        prefilter_multi_energy_coupling_measurements,
    )

    params = ap.StateEstimationParameters(
        tol=1e-6,
        max_iter=50,
        diff_step=1e-6,
        flat_start=True,
        bad_threshold=3.0,
        max_remove=None,
        targeted_pseudo_measurement_max=1000,
        targeted_pseudo_measurement_redundancy_ratio=1.2,
        targeted_pseudo_measurement_step=10,
        voltage_floor=0.1,
        min_current_voltage=0.1,
        power_flow_tol=1e-6,
        power_flow_max_iter=50,
        power_flow_min_voltage=0.1,
        enable_cross_measurement_prefilter=True,
    )

    # B-05: DC 端口 P 表卡死归零（P=0.0, V=1.0, I=1.2）时严禁反杀健康电流表 I
    tbl_zero = MeasurementTable(
        idx=np.array([1, 2, 3], dtype=np.int64),
        name=np.array(["p", "v", "i"], dtype=object),
        device_type=np.array(["DCBranch", "DCBranch", "DCBranch"], dtype=object),
        device_name=np.array(["L1", "L1", "L1"], dtype=object),
        meas_type=np.array(["P_FROM", "V_FROM", "I_FROM"], dtype=object),
        device_type_code=np.array([DEVICE_TYPE_DCBranch, DEVICE_TYPE_DCBranch, DEVICE_TYPE_DCBranch], dtype=np.int16),
        meas_type_code=np.array([MEAS_TYPE_P_FROM, MEAS_TYPE_V_FROM, MEAS_TYPE_I_FROM], dtype=np.int16),
        device_pos=np.array([0, 0, 0], dtype=np.int64),
        weight=np.full(3, 100.0, dtype=np.float64),
        valid=np.ones(3, dtype=bool),
        value=np.array([0.0, 1.0, 1.2], dtype=np.float64),
        angle_mask=np.zeros(3, dtype=bool),
        status_code=np.full(3, MEAS_STATUS_NORMAL, dtype=np.int8),
    )
    n_v, n_pvi = apply_electric_cross_measurement_prefilter(
        table=tbl_zero,
        params=params,
        side="dc",
        processable=np.ones(3, dtype=bool),
        invalidated=np.zeros(3, dtype=bool),
        reasons=np.full(3, "", dtype=object),
    )
    assert n_v == 0 and n_pvi == 0 and bool(np.all(tbl_zero.valid)) is True

    # B-04: 直耦 gas_electric (t1_scale=t2_scale=1.0) 不得拿电侧 0.5 pu 与气侧 50 kg/s 做比值误杀健康表
    direct_plan = SimpleNamespace(
        controlled_measurement_rows=(0,),
        dependent_measurement_rows=(1,),
        electric_heat=False,
        gas_heat=False,
        hydrogen_electric=False,
        gas_electric=True,
        steam_electric=False,
        t1_scale=1.0,
        t2_scale=1.0,
        controlled_setpoint=0.5,
    )
    v_direct = np.array([True, True], dtype=bool)
    n_dir, _ = prefilter_multi_energy_coupling_measurements(
        [direct_plan],
        np.array([0.5, 50.0], dtype=np.float64),
        np.array([50.0, 50.0], dtype=np.float64),
        v_direct,
        np.array([MEAS_STATUS_NORMAL, MEAS_STATUS_NORMAL], dtype=np.int8),
        params,
    )
    assert n_dir == 0 and bool(np.all(v_direct)) is True

    # 普通线性耦合必须考虑 efficiency=0.2：z1=1.0, z2=0.205 完全满足 |t2| == eta*|t1|，绝不误杀
    t1_tok = object()
    lin_plan = SimpleNamespace(
        controlled_measurement_rows=(0,),
        dependent_measurement_rows=(1,),
        electric_heat=False,
        gas_heat=False,
        hydrogen_electric=False,
        gas_electric=False,
        steam_electric=False,
        t1=t1_tok,
        controlled=t1_tok,
        t1_scale=1.0,
        t2_scale=1.0,
        coupling=SimpleNamespace(efficiency=0.2),
        controlled_setpoint=1.0,
    )
    v_lin = np.array([True, True], dtype=bool)
    n_lin, _ = prefilter_multi_energy_coupling_measurements(
        [lin_plan],
        np.array([1.0, 0.205], dtype=np.float64),
        np.array([50.0, 50.0], dtype=np.float64),
        v_lin,
        np.array([MEAS_STATUS_NORMAL, MEAS_STATUS_NORMAL], dtype=np.int8),
        params,
    )
    assert n_lin == 0 and bool(np.all(v_lin)) is True

    # P1-1: fluid_model 停运蒸汽减压阀类型名必须为 PressureReducer 而非 Regulator
    fm_src = Path(fluid_model.__file__).read_text(encoding="utf-8")
    assert 'f"{self.prefix}PressureReducer"' in fm_src
    assert 'f"{self.prefix}Regulator"' not in fm_src

    # P1-2 & P1-5 & P1-7: 统一 BDR 删行复筛 row_thresholds、三路 AAT 冻结门控、_native.cpp 细节
    from secore import se_bdr_engine as _bdr_eng_p25

    dc_bdr = inspect.getsource(dc_se.DCStateEstimator._estimate_with_bad_data_removal_impl)
    scr_src = inspect.getsource(_bdr_eng_p25.apply_electric_bdr_screen_outcome)
    assert "apply_electric_bdr_screen_outcome(" in dc_bdr
    assert scr_src.count("row_thresholds=fast_r_thr") >= 3
    for est_fn in (
        ac_se.ACStateEstimator.estimate,
        dc_se.DCStateEstimator.estimate,
        hybrid_electric_se.HybridElectricEstimatorMixin.estimate,
    ):
        src_e = inspect.getsource(est_fn)
        assert "and factor_is_current_weights\n                and step_damping == 0.0" in src_e
    cpp_src = (Path(native_kernels.__file__).parent / "_native.cpp").read_text(encoding="utf-8")
    assert "if (row <= prev_row)" in cpp_src
    assert "std::hypot(q, q_s)" in cpp_src
    assert "Int32View he_k, he_edge, self_col, other_col;" in cpp_src


def test_phase26_p0_causal_snapshot_huber_isolation_and_me_rows(monkeypatch) -> None:
    """验证 Phase 2.6 三处 P0 缺陷清零：因果截断快照封口、Huber 隔离与 H 同步、多能 BDR 耦合预过滤行剔除。"""
    from types import SimpleNamespace
    from scipy.sparse import csr_matrix
    from secore import fluid_se, multi_energy_se, se_bdr_engine

    # R2-P0-1 & P1-5: fluid_se 与 multi_energy_se 因果截断与 PC 割线封口
    f_est_src = inspect.getsource(fluid_se.FluidStateEstimator.estimate)
    assert '"causal_truncated": False' in f_est_src
    assert '_solve_state_f["causal_truncated"] = True' in f_est_src
    assert 'not _solve_state_f["causal_truncated"]' in f_est_src
    assert '_solve_state_f["clean_unscaled"] = False' in f_est_src

    me_est_src = inspect.getsource(multi_energy_se.MultiEnergyEstimatorMixin._estimate_multi_energy)
    assert '"causal_truncated": False' in me_est_src
    assert '_me_solve_state["causal_truncated"] = True' in me_est_src
    assert "_me_fac_exact_full_h" in me_est_src

    # R2-P0-3: 多能 BDR 主入口跳过耦合预过滤零权死行
    me_bdr_src = inspect.getsource(multi_energy_se.MultiEnergyEstimatorMixin._estimate_multi_energy_with_bad_data_removal_impl)
    assert "_multi_energy_coupling_prefilter_dropped" in me_bdr_src
    assert "np.flatnonzero(np.isfinite(orig_me_weights) & (orig_me_weights > 0.0))" in me_bdr_src

    # R2-P0-2: Huber 预热隔离外层 shared_aat_solver，且原地回填 x 时必重算 H
    class _ForbiddenSolver:
        def solve(self, *args, **kwargs):
            raise AssertionError("Huber IRLS 不得原地调用外层 shared_aat_solver")

    old_H = csr_matrix(np.eye(3))
    new_H_sentinel = csr_matrix(2.0 * np.eye(3))
    res_init = SimpleNamespace(
        converged=False,
        objective=1e6,
        max_correction=5.0,
        residual_inf=10.0,
        x=np.zeros(3, dtype=np.float64),
        z_est=np.zeros(3, dtype=np.float64),
        residual=np.array([10.0, 0.0, 0.0], dtype=np.float64),
        H=old_H,
        gain=None,
    )
    huber_calls = []

    def _fake_huber_runner(*args, **kwargs):
        huber_calls.append(kwargs)
        assert kwargs.get("shared_aat_solver") is None
        assert kwargs.get("shared_aat_plan") is None
        return (
            np.array([1.0, 1.0, 1.0], dtype=np.float64),
            np.array([25.0, 0.0, 0.0], dtype=np.float64),
            np.array([1.0, 1.0, 1.0], dtype=np.float64),
        )

    monkeypatch.setattr(se_bdr_engine, "run_huber_irls_warmup", _fake_huber_runner)

    def _eval_fn(xv, out):
        out[:] = xv

    def _res_fn(ze, out):
        out[:] = np.array([10.0, 1.0, 1.0], dtype=np.float64) - ze

    out_res, out_x0, _items = se_bdr_engine.run_initial_robust_warmup_stage(
        res_init,
        np.zeros(3, dtype=np.float64),
        evaluate_fn=_eval_fn,
        residual_fn=_res_fn,
        jacobian_fn=lambda xv: new_H_sentinel,
        estimate_warm_fn=lambda x_seed: SimpleNamespace(
            converged=False, objective=1e9, x=x_seed, z_est=x_seed, residual=np.zeros(3), H=old_H
        ),
        make_bad_item_fn=lambda rp, rv, rn, zv: (rp, rn),
        base_weights=np.ones(3, dtype=np.float64),
        base_is_pseudo=np.zeros(3, dtype=bool),
        base_z=np.array([10.0, 1.0, 1.0], dtype=np.float64),
        group_ids=None,
        v_cols=np.array([0, 1, 2], dtype=np.int32),
        a_cols=None,
        v_min=0.5,
        v_max=1.5,
        threshold=3.0,
        base_threshold=3.0,
        max_iter=20,
        n_state=3,
        max_remove=2,
        shared_aat_solver=_ForbiddenSolver(),
        shared_aat_plan=object(),
    )
    assert len(huber_calls) == 1
    assert out_res is res_init
    assert out_res.H is not old_H
    assert np.array_equal(out_res.H.toarray(), new_H_sentinel.toarray())
    assert out_res.H.data is not new_H_sentinel.data
    assert np.allclose(out_res.x, [1.0, 1.0, 1.0])
    assert np.allclose(out_x0, [1.0, 1.0, 1.0])

    term_src = inspect.getsource(se_bdr_engine.run_terminal_huber_fallback_stage)
    assert '"shared_aat_solver": None' in term_src
    assert '"shared_aat_plan": None' in term_src


def test_phase26_p1_electric_fluid_me_and_prefilter_fixes(tmp_path) -> None:
    """验证 Phase 2.6 电侧、流体、多能与预过滤 P1 修复（健康带守卫、DC 缓存与除零、DCAC 写回、回水与多能回滚）。"""
    import algorithm_parameters as ap
    from types import SimpleNamespace
    from model.hybrid_array_model import DCAC_COLS
    from model.meas_model import MEAS_STATUS_NORMAL, MeasurementTable
    from model.meas_type import DEVICE_TYPE_ACNode, MEAS_TYPE_V
    from secore import ac_se, dc_se, fluid_se, hybrid_electric_se, multi_energy_se
    from secore.meas_prefilter import apply_electric_cross_measurement_prefilter

    params = ap.StateEstimationParameters(
        tol=1e-6,
        max_iter=50,
        diff_step=1e-6,
        flat_start=True,
        bad_threshold=3.0,
        max_remove=None,
        targeted_pseudo_measurement_max=1000,
        targeted_pseudo_measurement_redundancy_ratio=1.2,
        targeted_pseudo_measurement_step=10,
        voltage_floor=0.1,
        min_current_voltage=0.1,
        power_flow_tol=1e-6,
        power_flow_max_iter=50,
        power_flow_min_voltage=0.1,
        enable_cross_measurement_prefilter=True,
    )

    # 1) meas_prefilter k>=3 标称健康带守卫：[0.0, 0.0, 1.0] 不得反杀健康表 1.0
    tbl_2bad = MeasurementTable(
        idx=np.array([1, 2, 3], dtype=np.int64),
        name=np.array(["m1", "m2", "m3"], dtype=object),
        device_type=np.array(["ACNode", "ACNode", "ACNode"], dtype=object),
        device_name=np.array(["B1", "B1", "B1"], dtype=object),
        meas_type=np.array(["V", "V", "V"], dtype=object),
        device_type_code=np.full(3, DEVICE_TYPE_ACNode, dtype=np.int16),
        meas_type_code=np.full(3, MEAS_TYPE_V, dtype=np.int16),
        device_pos=np.zeros(3, dtype=np.int64),
        weight=np.full(3, 100.0, dtype=np.float64),
        valid=np.ones(3, dtype=bool),
        value=np.array([0.0, 0.0, 1.0], dtype=np.float64),
        angle_mask=np.zeros(3, dtype=bool),
        status_code=np.full(3, MEAS_STATUS_NORMAL, dtype=np.int8),
    )
    n_v_2bad, _ = apply_electric_cross_measurement_prefilter(
        table=tbl_2bad,
        params=params,
        side="ac",
        processable=np.ones(3, dtype=bool),
        invalidated=np.zeros(3, dtype=bool),
        reasons=np.full(3, "", dtype=object),
    )
    assert n_v_2bad == 0 and bool(tbl_2bad.valid[2]) is True

    # 2) hybrid_electric_se.apply_state 写回 DCACConverter 状态至对象与 ppc["dcac"]
    conv = SimpleNamespace(idx=10, name="C1", dc_p=0.0, ac_p=0.0, ac_q=0.0, dc_i=0.0, ac_i=0.0)
    dcac_arr = np.zeros((1, len(DCAC_COLS)), dtype=np.float64)
    dcac_arr[0, DCAC_COLS["idx"]] = 10
    dummy_hyb = object.__new__(hybrid_electric_se.HybridElectricEstimatorMixin)
    dummy_hyb._prepared = True
    dummy_hyb._delegate = lambda: None
    dummy_hyb._ac_sub_estimator = None
    dummy_hyb._dc_sub_estimator = None
    dummy_hyb.ac_n_state = 1
    dummy_hyb.dc_n_state = 1
    dummy_hyb.dc_state_start = 1
    dummy_hyb.dcac_converters = [conv]
    dummy_hyb.dcac_p_dc_state_col = np.array([2], dtype=np.int32)
    dummy_hyb.dcac_p_ac_state_col = np.array([3], dtype=np.int32)
    dummy_hyb.dcac_q_ac_state_col = np.array([4], dtype=np.int32)
    dummy_hyb._dcac_ac_v_col_by_pos = np.array([0], dtype=np.int32)
    dummy_hyb._dcac_dc_v_col_by_pos = np.array([1], dtype=np.int32)
    dummy_hyb._dcac_ac_v_default_by_pos = np.array([1.0], dtype=np.float64)
    dummy_hyb._dcac_dc_v_default_by_pos = np.array([1.0], dtype=np.float64)
    dummy_hyb.min_current_voltage = 1e-4
    dummy_hyb.network = SimpleNamespace(ppc={"dcac": dcac_arr})
    dummy_hyb.apply_state(np.array([1.0, 2.0, 4.0, -3.0, 4.0], dtype=np.float64))
    assert abs(conv.dc_p - 4.0) < 1e-12
    assert abs(conv.ac_p - (-3.0)) < 1e-12
    assert abs(conv.ac_q - 4.0) < 1e-12
    assert abs(conv.dc_i - 2.0) < 1e-12
    assert abs(conv.ac_i - 5.0) < 1e-12
    assert abs(float(dcac_arr[0, DCAC_COLS["dc_i"]]) - 2.0) < 1e-12
    assert abs(float(dcac_arr[0, DCAC_COLS["ac_i"]]) - 5.0) < 1e-12

    # 3) dc_se install_measurement_runtime 清缓存 + 电流雅可比 min_current_voltage 防除零
    dc_inst_src = inspect.getsource(dc_se.DCStateEstimator.install_measurement_runtime)
    assert "self._initial_observability_cache = None" in dc_inst_src
    dc_jac_src = inspect.getsource(dc_se.DCStateEstimator._fill_jacobian_vectorized)
    assert dc_jac_src.count("self.min_current_voltage") >= 5

    # 4) 三路电侧投影后保留新刷新因子、同步快照与保留透明字段；流体显式回水与投影快照；多能边界救援回滚与 0.5 口径
    assert "cur_fac = _extract_ac_factor(cur_res)" in inspect.getsource(ac_se.ACStateEstimator._estimate_with_bad_data_removal_impl)
    assert "cur_fac = _extract_dc_factor(cur_res)" in inspect.getsource(dc_se.DCStateEstimator._estimate_with_bad_data_removal_impl)
    assert "cur_fac = _extract_hyb_factor(cur_res)" in inspect.getsource(hybrid_electric_se.HybridElectricEstimatorMixin._estimate_hybrid_with_bad_data_removal_impl)
    assert "ld_ret_exp" in inspect.getsource(fluid_se.FluidStateEstimator._ensure_thermal_mixing_balance_constraints)
    assert "self._last_factor_snapshot = make_factor_snapshot(" in inspect.getsource(fluid_se.FluidStateEstimator._apply_terminal_conservation_projection)
    me_bdr_src = inspect.getsource(multi_energy_se.MultiEnergyEstimatorMixin._estimate_multi_energy_with_bad_data_removal_impl)
    assert "saved_rescue_rows" in me_bdr_src
    assert "0.5 * float(np.dot(cur_w_c[ext_m_c]" in me_bdr_src
    assert "0.5 * float(np.dot(cur_w_loc[ext_m_re]" in me_bdr_src
    assert "safe_h_steam = max(" in inspect.getsource(multi_energy_se.MultiEnergyEstimatorMixin._evaluate_multi_energy)


def test_phase26_math_operators_and_native_cpp_hardening() -> None:
    """验证 Phase 2.6 数学算子（Woodbury、TR、SciPy 后端判定、ALM 裕度）与 _native.cpp 安全加固。"""
    from scipy.sparse import csc_matrix, csr_matrix, diags
    from secore import native_kernels, se_math, se_wls_solver

    # 1) Woodbury 批删拒绝重复行号
    n_wb = 400
    H = csr_matrix(np.vstack([np.eye(n_wb), np.eye(n_wb)]))
    w = np.ones(2 * n_wb, dtype=np.float64)
    solver = se_math.CholmodAAtNormalEquationSolver(assume_fixed_pattern=False)
    solver.solve((H.T @ diags(np.sqrt(w))).tocsc(), np.ones(n_wb), damping=0.0, auto_scale=False)
    fac = solver.last_linear_factor
    assert fac is not None
    assert se_math.solve_woodbury_after_row_removal(H, w, [1, 1], np.ones(n_wb), fac) is None
    dx_ok = se_math.solve_woodbury_after_row_removal(H, w, [0, 1], np.ones(n_wb), fac)
    assert dx_ok is not None and np.all(np.isfinite(dx_ok))
    assert np.allclose(dx_ok[:2], 1.0, atol=1e-10) and np.allclose(dx_ok[2:], 0.5, atol=1e-10)

    # 2) NielsenTrustRegionController 退火归零 bounce_floor 时同步清零 bounce_count/bounce_ref_obj
    tr = se_math.NielsenTrustRegionController()
    tr.bounce_floor = 1.0e-5
    tr.bounce_count = 3
    tr.bounce_ref_obj = 123.0
    tr._calm_streak = 5
    tr.update(
        1.0e-5,
        np.ones(2),
        np.full(2, 1.0e-3),
        1.0e-3,
        1.0,
        current_obj=1.0,
        half_obj=True,
        rel_step_norm=1.0e-3,
    )
    assert tr.bounce_floor == 0.0
    assert tr.bounce_count == 0
    assert tr.bounce_ref_obj == np.inf

    # 3) solve_aat_with_lm_guard 对纯 scipy/fallback（未触发 SPD 失败）后端成功无阻尼求解不误报 undamped_spd_failed
    class _ScipyStubSolver:
        _active_backend = "fallback"
        _last_spd_backend_failed = False
        last_linear_factor = object()

        def solve(self, op, rhs, **kwargs):
            return np.ones_like(rhs), None

    dx_s, _, damp_s, ok_s, spd_fail_s, _ = se_wls_solver.solve_aat_with_lm_guard(
        _ScipyStubSolver(),
        csc_matrix(np.eye(3)),
        np.ones(3),
        step_damping=0.0,
        n_state=3,
        needs_lm_guard_fn=lambda dx, strict_step=False: False,
    )
    assert ok_s is True and damp_s == 0.0 and spd_fail_s is False and np.allclose(dx_s, 1.0)

    # 4) ALM 投影对距离边界仍有合法裕度的变量不误锁 dx_i=0
    alm_src = inspect.getsource(se_math.run_equilibrated_alm_manifold_projection)
    assert "probe_cand = x_cur + probe_alpha * dx" in alm_src

    # 5) _native.cpp 安全加固源码核验
    cpp_src = (Path(native_kernels.__file__).parent / "_native.cpp").read_text(encoding="utf-8")
    assert "invalid float64 dtype in leverage_from_selected_inv" in cpp_src
    assert "zi.ptr[zs] != ca" in cpp_src
    assert "#pragma omp parallel for num_threads(n_threads) schedule(static)" in cpp_src
    assert "catch (const std::bad_alloc&)" in cpp_src


def test_phase27_p0_woodbury_tail_solver_state_and_prefilter() -> None:
    """验证 Phase 2.7 公共引擎修复：尾段标幺 Woodbury 复活、AAT 因子状态门控、批量杠杆去重、Anderson 断层保护与预过滤。"""
    import algorithm_parameters as ap
    from scipy.sparse import csr_matrix, diags
    from model.meas_type import MEAS_TYPE_T_RETURN, MEAS_TYPE_T_SUPPLY
    from secore import meas_prefilter, se_bdr_engine, se_math

    # 1) R3-P0-1: try_scaled_woodbury_tail_warm_start 真实调用成功返回更优热启点
    n_s = 400
    H = csr_matrix(np.vstack([np.eye(n_s), np.eye(n_s)]))
    w = np.ones(2 * n_s, dtype=np.float64)
    solver = se_math.CholmodAAtNormalEquationSolver(assume_fixed_pattern=False)
    solver.solve((H.T @ diags(np.sqrt(w))).tocsc(), np.ones(n_s), damping=0.0, auto_scale=False)
    fac = solver.last_linear_factor
    assert fac is not None
    # 真值 x=0，但第 0 行有粗差 z[0]=10；WLS 下 x_base[0]=5, r[0]=5, r[n_s]=-5
    x_base = np.zeros(n_s, dtype=np.float64)
    x_base[0] = 5.0
    z_vec = np.zeros(2 * n_s, dtype=np.float64)
    z_vec[0] = 10.0
    r_base = z_vec - (H @ x_base)
    w_trial = w.copy()
    w_trial[0] = 0.0
    cand_x = se_bdr_engine.try_scaled_woodbury_tail_warm_start(
        fac,
        H,
        r_base,
        w,
        [0],
        np.ones(n_s, dtype=np.float64),
        x_base,
        lambda xc: xc,
        lambda xc: float(np.dot(w_trial, (z_vec - (H @ xc)) ** 2)),
    )
    assert cand_x is not None
    assert abs(float(cand_x[0])) < 1e-10

    # 2) R3-P0-3: solve_with_cached_factor 与 last_cholmod_factor 严格检查 _last_factor_scaled 与 _active_backend
    solver._last_factor_scaled = True
    assert solver.last_cholmod_factor is None
    assert solver.solve_with_cached_factor(np.ones(n_s)) is None
    solver._last_factor_scaled = False
    solver._active_backend = None
    assert solver.last_cholmod_factor is None
    assert solver.solve_with_cached_factor(np.ones(n_s)) is None

    # 3) P1-13: update_leverage_after_batch_removal 拒绝重复行号
    assert se_math.update_leverage_after_batch_removal(np.full(2 * n_s, 0.5), H, w, [1, 1], fac) is None

    # 4) P1-16: AndersonAccelerator 在 record_history=False 截断步时不污染切空间历史
    aa = se_math.AndersonAccelerator(m=3, min_slow_streak=2)
    x0 = np.zeros(4, dtype=np.float64)
    aa.update_and_propose(x0, x0 + 0.1, damping=0.0, step_ratio=0.9, allow_propose=True)
    assert len(aa._dx_hist) == 0
    aa.update_and_propose(x0 + 0.1, x0 + 0.12, damping=0.0, step_ratio=0.9, allow_propose=False, record_history=False)
    assert len(aa._dx_hist) == 0
    assert aa._last_x is None

    # 5) P1-12: meas_prefilter 管道供回温名称补全 + 单节点热网倒挂不再无条件双杀
    for nm in ("TS_FROM", "TS_TO", "TR_FROM", "TR_TO"):
        assert nm in meas_prefilter._FLUID_TEMP_NAMES
    params = ap.StateEstimationParameters(
        tol=1e-6,
        max_iter=50,
        diff_step=1e-6,
        flat_start=True,
        bad_threshold=3.0,
        max_remove=None,
        targeted_pseudo_measurement_max=1000,
        targeted_pseudo_measurement_redundancy_ratio=1.2,
        targeted_pseudo_measurement_step=10,
        voltage_floor=0.1,
        min_current_voltage=0.1,
        power_flow_tol=1e-6,
        power_flow_max_iter=50,
        power_flow_min_voltage=0.1,
        enable_cross_measurement_prefilter=True,
    )
    vals_1n = np.array([50.0, 65.0], dtype=np.float64)
    keep_1n = np.ones(2, dtype=bool)
    rsn_1n = np.full(2, "", dtype=object)
    n_drop_1n = meas_prefilter.apply_fluid_cross_measurement_prefilter(
        vals=vals_1n,
        mt_code=np.array([MEAS_TYPE_T_SUPPLY, MEAS_TYPE_T_RETURN], dtype=np.int16),
        dt_code=np.array([51, 51], dtype=np.int16),
        device_pos=np.array([0, 0], dtype=np.int64),
        keep=keep_1n,
        reasons=rsn_1n,
        params=params,
    )
    assert n_drop_1n == 0 and bool(np.all(keep_1n)) is True


def test_phase27_p0_fluid_huber_me_steam_norm_cert_and_writeback() -> None:
    """验证 Phase 2.7 流体与多能修复：steam_electric 归一化、证书回滚、热力消元失效因子、流体 Huber 独立与事务快照。"""
    from secore import fluid_se, multi_energy_se

    # multi_energy_se P0/P1 核验
    me_layout_src = inspect.getsource(multi_energy_se.MultiEnergyEstimatorMixin._prepare_multi_energy_se_layout)
    assert "normalization = max(1.0, abs(endpoint_value), abs(dependent_setpoint))" in me_layout_src
    assert "steam_kw * float(coupling.steam_electric_coeff)" not in me_layout_src

    me_bdr_src = inspect.getsource(multi_energy_se.MultiEnergyEstimatorMixin._estimate_multi_energy_with_bad_data_removal_impl)
    assert "del removed_global_rows[n_removed_before_c:]" in me_bdr_src

    me_proj_src = inspect.getsource(multi_energy_se.MultiEnergyEstimatorMixin._apply_multi_energy_terminal_projection)
    assert "self._last_estimate_linear_factor = None" in me_proj_src
    assert "self._last_factor_snapshot = None" in me_proj_src
    assert "saved_fluid_iters" in me_proj_src

    me_obs_src = inspect.getsource(multi_energy_se.MultiEnergyEstimatorMixin._multi_energy_observability_analysis)
    assert "has_cleared_local_rows" in me_obs_src

    me_commit_src = inspect.getsource(multi_energy_se.MultiEnergyEstimatorMixin._commit_multi_energy_results)
    assert "self.apply_state(electric_estimate.x)" in me_commit_src

    # fluid_se P0/P1 核验
    fl_est_src = inspect.getsource(fluid_se.FluidStateEstimator.estimate)
    assert "huber_irls_warmup_cap = 14" in fl_est_src
    assert '"TS_BALANCE", "TR_BALANCE", "H_BALANCE"' in fl_est_src

    assert hasattr(fluid_se.FluidStateEstimator, "snapshot_runtime_state")
    assert hasattr(fluid_se.FluidStateEstimator, "restore_runtime_state")
    fl_wb_src = inspect.getsource(fluid_se.FluidStateEstimator._write_back_state)
    assert "net.node_pressure[:] = pressure" in fl_wb_src
    assert "edge.flow = float(edge_flows[e_pos])" in fl_wb_src

    fl_bounds_src = inspect.getsource(fluid_se.FluidStateEstimator.state_bounds)
    assert "sup_candidates = sup_map_b[~exp_ret_b]" in fl_bounds_src


def test_phase27_p0_electric_bdr_rollback_reanchor_dc_obs_and_native() -> None:
    """验证 Phase 2.7 电侧三路与 _native.cpp 修复：回滚清因子、重锚同步权重、边界自救同步值、DC dict 快检与原生核安全。"""
    from secore import ac_se, dc_se, hybrid_electric_se, hybrid_se, native_kernels, se_bdr_engine

    sec_src = inspect.getsource(se_bdr_engine.run_electric_secant_convexification)
    assert "float(objective_scale) * float(" in sec_src
    assert "objective_scale: float = 0.5" in sec_src
    proj_src = inspect.getsource(se_bdr_engine.run_electric_terminal_alm_projection)
    assert "estimator._last_leverage_cache = None" in proj_src

    for mod_fn in (
        ac_se.ACStateEstimator._estimate_with_bad_data_removal_impl,
        dc_se.DCStateEstimator._estimate_with_bad_data_removal_impl,
        hybrid_electric_se.HybridElectricEstimatorMixin._estimate_hybrid_with_bad_data_removal_impl,
    ):
        src = inspect.getsource(mod_fn)
        assert "anchor_u_cache.clear()" in src
        assert src.count("weight_boosted = True") >= 2
        assert "run_electric_secant_convexification(" in src

    ac_proj_src = inspect.getsource(ac_se.ACStateEstimator._apply_ac_terminal_projection)
    assert "cur_res.converged = True" not in ac_proj_src
    assert "run_electric_terminal_alm_projection(" in ac_proj_src

    dc_cert_src = inspect.getsource(dc_se.DCStateEstimator._fast_constructive_observability_certificate)
    assert "isinstance(src_meas, dict)" in dc_cert_src
    dc_obs_src = inspect.getsource(dc_se.DCStateEstimator.observability_analysis)
    assert "x is None\n            and H is None" in dc_obs_src

    hy_res_src = inspect.getsource(hybrid_electric_se.HybridElectricEstimatorMixin.build_se_result)
    assert hy_res_src.index('if mode in ("none", "array"):') < hy_res_src.index("self.multi_energy_estimate_result")
    assert "active_source_rows=active_src_rows" in hy_res_src

    hs_del_src = inspect.getsource(hybrid_se.HybridStateEstimator._prepare_uncoupled_direct_delegate)
    assert 'if not hasattr(self, "measurements")' in hs_del_src

    cpp_src = (Path(native_kernels.__file__).parent / "_native.cpp").read_text(encoding="utf-8")
    assert "if (u < 0 || m <= 0 || ldata[s0] == 0.0 || !std::isfinite(ldata[s0]))" in cpp_src
    assert "invalid float64 dtype in assemble_aat_upper_csr" in cpp_src
    assert "invalid float64 dtype in assemble_aat_upper_csr_cached" in cpp_src
    assert cpp_src.count("num_threads(n_threads) schedule(static)") >= 3


def test_phase30_unified_electric_bdr_components_and_secant_weights() -> None:
    """验证 Phase 3.0 公共 BDR 组件：WoodburyAnchorState、分桶割线衰减、软权因子清零与切片重绑。"""
    from types import SimpleNamespace
    from scipy.sparse import csr_matrix
    from model.meas_model import EstimateResult, MeasurementTable, MEAS_STATUS_NORMAL
    from secore.se_bdr_engine import (
        WoodburyAnchorState,
        build_bucketed_cauchy_secant_weights,
        finalize_masked_electric_result,
        run_electric_secant_convexification,
    )

    # 1. WoodburyAnchorState 生命周期与位移/秩门控
    anc = WoodburyAnchorState()
    fac = SimpleNamespace(is_woodbury_solver=False)
    H0 = csr_matrix(np.eye(4, dtype=np.float64))
    res0 = SimpleNamespace(H=H0, x=np.ones(4, dtype=np.float64))
    w0 = np.full(4, 100.0, dtype=np.float64)
    lev0 = np.full(4, 0.25, dtype=np.float64)
    anc.u_cache["stale"] = 1
    anc.reset(res0, fac, lev0, weights_arr=w0)
    assert anc.factor is fac and anc.u_cache == {} and anc.removed_rows == []

    fake_aat = SimpleNamespace(last_cholmod_factor=fac)
    rows_wb, _, _, defer_ok, used_anc = anc.prepare_args(
        [1],
        prev_x=np.ones(4, dtype=np.float64) + 1e-3,
        prev_H=H0,
        prev_weights=w0,
        cur_factor=fac,
        shared_aat_solver=fake_aat,
        wb_max_rank=8,
    )
    assert rows_wb == [1] and defer_ok is True and used_anc is True

    anc.begin_or_extend_deferred(
        used_anchor_wb=True,
        wb_cum_rows=[1, 2],
        cur_factor=fac,
        cur_leverage=lev0,
        prev_H=H0,
        prev_weights=w0,
        prev_x=res0.x,
        add_rows=[2],
    )
    assert anc.removed_rows == [1, 2]
    anc.clear()
    assert anc.factor is None and anc.removed_rows == [] and anc.u_cache == {}

    # 2. 五路统一分桶 Cauchy-Lorentz 衰减权重（仅衰减大残差离群行，保持健康行不变）
    w_work = np.array([100.0, 100.0, 100.0, 100.0, 100.0, 100.0], dtype=np.float64)
    r_vec = np.array([0.01, -0.02, 0.015, -0.01, 0.005, 5.0], dtype=np.float64)
    changed = build_bucketed_cauchy_secant_weights(
        w_work,
        r_vec,
        np.arange(6, dtype=np.int64),
        c_mult=3.0,
        bucket_width=2.0,
        min_bucket_size=4,
        min_atten=1.0e-4,
    )
    assert changed is True
    assert np.allclose(w_work[:5], 100.0)
    assert 0.01 <= w_work[5] < 10.0

    # 3. 电侧统一割线凸化：按 0.5*sum(w*r^2) 还原目标函数，并强清软权因子缓存
    est_stub = SimpleNamespace(
        _last_estimate_cholmod_factor=("old", object()),
        _last_estimate_linear_factor=("old", object()),
        _last_factor_snapshot=object(),
    )
    seed_res = EstimateResult(
        converged=False,
        iterations=10,
        objective=1250.0,
        max_correction=0.5,
        residual_inf=5.0,
        x=np.ones(2, dtype=np.float64),
        z_est=np.zeros(6, dtype=np.float64),
        residual=r_vec.copy(),
        H=csr_matrix(np.ones((6, 2), dtype=np.float64)),
        gain=None,
        measurements=(),
        observability=None,
    )
    real_w = np.full(6, 100.0, dtype=np.float64)
    conv_r = np.array([0.01, 0.01, 0.01, 0.01, 0.01, 1.0], dtype=np.float64)
    ok_sec, out_sec = run_electric_secant_convexification(
        est_stub,
        seed_res,
        masked_weights=real_w,
        real_mask=np.ones(6, dtype=bool),
        estimate_stage_fn=lambda cx, ws, _i: EstimateResult(
            converged=True,
            iterations=3,
            objective=999.0,
            max_correction=1e-9,
            residual_inf=1.0,
            x=cx.copy(),
            z_est=np.zeros(6, dtype=np.float64),
            residual=conv_r.copy(),
            H=seed_res.H,
            gain=None,
            measurements=(),
            observability=None,
        ),
        min_real_rows=6,
        min_bucket_size=4,
    )
    assert ok_sec is True
    assert np.isclose(out_sec.objective, 0.5 * float(np.dot(real_w, conv_r * conv_r)))
    assert getattr(out_sec, "_factor_deferred", False) is True
    assert est_stub._last_estimate_cholmod_factor is None
    assert est_stub._last_estimate_linear_factor is None
    assert est_stub._last_factor_snapshot is None

    # 4. finalize_masked_electric_result 同步 masked_weights/masked_values 与缓存键模式
    tbl_s = MeasurementTable(
        idx=np.array([1, 2], dtype=np.int64),
        name=np.array(["m1", "m2"], dtype=object),
        device_type=np.array(["ACBranch", "ACBranch"], dtype=object),
        device_name=np.array(["L1", "L2"], dtype=object),
        meas_type=np.array(["P_FROM", "P_FROM"], dtype=object),
        device_type_code=np.array([1, 1], dtype=np.int16),
        meas_type_code=np.array([1, 1], dtype=np.int16),
        device_pos=np.array([0, 1], dtype=np.int64),
        weight=np.array([1.0, 1.0], dtype=np.float64),
        valid=np.array([True, True], dtype=bool),
        value=np.array([0.0, 0.0], dtype=np.float64),
        angle_mask=np.array([False, False], dtype=bool),
        status_code=np.array([MEAS_STATUS_NORMAL, MEAS_STATUS_NORMAL], dtype=np.int8),
    )
    fin_est = SimpleNamespace(
        _last_estimate_cholmod_factor=None,
        _last_estimate_linear_factor=None,
        _last_factor_snapshot=None,
    )
    cur_r = EstimateResult(
        converged=True,
        iterations=2,
        objective=0.0,
        max_correction=1e-9,
        residual_inf=0.0,
        x=np.ones(2, dtype=np.float64),
        z_est=np.array([1.0, 2.0, 3.0], dtype=np.float64),
        residual=np.array([0.1, 0.2, 0.3], dtype=np.float64),
        H=csr_matrix(np.ones((3, 2), dtype=np.float64)),
        gain=None,
        measurements=(),
        observability=None,
    )
    fin_res, fin_norm = finalize_masked_electric_result(
        fin_est,
        cur_r,
        fac,
        np.array([0.5, 1.5, 2.5], dtype=np.float64),
        need_slice_finalize=True,
        active_mask=np.array([True, False, True], dtype=bool),
        n_base=3,
        masked_weights=np.array([10.0, 0.0, 30.0], dtype=np.float64),
        masked_values=np.array([1.1, 2.2, 3.3], dtype=np.float64),
        weight_boosted=True,
        slice_container_fn=lambda keep: (tbl_s, None, ()),
        run_terminal_alm=False,
        cholmod_key_by_H=True,
    )
    assert np.allclose(tbl_s.weight, [10.0, 30.0])
    assert np.allclose(tbl_s.value, [1.1, 3.3])
    assert np.allclose(fin_norm, [0.5, 2.5])
    assert fin_est._last_estimate_cholmod_factor == (id(fin_res.H), fac)


def test_phase30_dc_frozen_bdr_coarse_and_ac_apply_state_writeback(tmp_path: Path) -> None:
    """验证 Phase 3.0：DC 冻结复用与 BDR 粗停接通、流体快照事务收口、以及 AC apply_state 全元件写回。"""
    import algorithm_parameters as ap
    from lfcore.ac_lf import ACPowerFlowCalc
    from secore import ac_se, dc_se, fluid_se, multi_energy_se

    dc_est_src = inspect.getsource(dc_se.DCStateEstimator.estimate)
    assert "local_warm_frozen = (" in dc_est_src
    assert "if _allow_bdr_coarse_stop is None" in dc_est_src
    assert "coarse_stopped=dc_bdr_was_inexact" in dc_est_src
    assert "estimate_result._coarse_stopped = True" in inspect.getsource(se_wls_solver.finalize_electric_estimate_result)

    me_bdr_src = inspect.getsource(
        multi_energy_se.MultiEnergyEstimatorMixin._estimate_multi_energy_with_bad_data_removal_impl
    )
    assert ".snapshot_runtime_state()" in me_bdr_src
    assert ".restore_runtime_state(" in me_bdr_src

    fl_proj_src = inspect.getsource(fluid_se.FluidStateEstimator._apply_terminal_conservation_projection)
    assert "self.snapshot_runtime_state()" in fl_proj_src
    assert "self.restore_runtime_state(saved_rt_snap_t)" in fl_proj_src

    # AC apply_state 真实算例写回验证：清零 branch/transformer/zero_branch/break 后调用 apply_state，确认向量化写回生效
    e_path = tmp_path / "ac_apply_test.e"
    m_path = tmp_path / "ac_apply_test_meas.e"
    e_path.write_text(
        """<Model>
@ p_base u_unit p_unit i_unit
# 100.0 kV MW kA
</Model>

<ACNode>
@ idx name vbase voltage angle isl run_stat
# 1 n1 220.0 220.0 0.0 1 1
# 2 n2 220.0 220.0 0.0 1 1
# 3 n3 110.0 110.0 0.0 1 1
# 4 n4 110.0 110.0 0.0 1 1
</ACNode>

<ACBranch>
@ idx name i_node j_node r x b run_stat i_max
# 1 br1 1 2 0.01 0.08 0.02 1 5.0
</ACBranch>

<ACTransformer>
@ idx name i_node j_node r x tap shift run_stat i_max
# 1 tr1 2 3 0.005 0.06 1.02 0.0 1 5.0
</ACTransformer>

<ACBreak>
@ idx name i_node j_node status run_stat
# 1 bk1 3 4 1 1
</ACBreak>

<ACGenerator>
@ idx name node control_type p_set q_set v_set alpha p_min p_max q_min q_max run_stat
# 1 g1 1 SLACK 30.0 12.0 220.0 1.0 -50.0 200.0 -100.0 100.0 1
</ACGenerator>

<ACLoad>
@ idx name node pbase pv0 pv1 pv2 qbase qv0 qv1 qv2 run_stat
# 1 ld1 4 30.0 1.0 0.0 0.0 12.0 1.0 0.0 0.0 1
</ACLoad>
""",
        encoding="utf-8",
    )
    from model.ac_array_model import build_ac_ppc_from_e_file

    lf_params = ap.PowerFlowParameters(tol=1e-10, max_iter=50, min_voltage=0.1, divergence_threshold=1e6)
    ppc_lf = build_ac_ppc_from_e_file(str(e_path))
    lf = ACPowerFlowCalc(ppc_lf, parameters=lf_params, keep_node_objects=False, verbose=False)
    lf.prepare()
    assert lf.run(result_mode="array") == 0
    ppc_lf = lf.ppc
    bus_lf = ppc_lf["bus"]
    br_lf = ppc_lf["branch"]
    tr_lf = ppc_lf["transformer"]
    bk_lf = ppc_lf["break"]
    m_rows = [
        "@ idx name dev_type dev_name meas_type value weight valid",
        f"# 1 v1 ACNode n1 V {bus_lf[0, ac_se.BUS_COLS['voltage']] * 220.0:.8f} 100.0 1",
        f"# 2 v2 ACNode n2 V {bus_lf[1, ac_se.BUS_COLS['voltage']] * 220.0:.8f} 100.0 1",
        f"# 3 v3 ACNode n3 V {bus_lf[2, ac_se.BUS_COLS['voltage']] * 110.0:.8f} 100.0 1",
        f"# 4 v4 ACNode n4 V {bus_lf[3, ac_se.BUS_COLS['voltage']] * 110.0:.8f} 100.0 1",
        f"# 5 brp ACBranch br1 P_FROM {br_lf[0, ac_se.BRANCH_COLS['i_p']] * 100.0:.8f} 100.0 1",
        f"# 6 brq ACBranch br1 Q_FROM {br_lf[0, ac_se.BRANCH_COLS['i_q']] * 100.0:.8f} 100.0 1",
        f"# 7 trp ACTransformer tr1 P_FROM {tr_lf[0, ac_se.TRANSFORMER_COLS['i_p']] * 100.0:.8f} 100.0 1",
        f"# 8 trq ACTransformer tr1 Q_FROM {tr_lf[0, ac_se.TRANSFORMER_COLS['i_q']] * 100.0:.8f} 100.0 1",
        f"# 9 bkp ACBreak bk1 P {bk_lf[0, ac_se.BREAK_COLS['p']] * 100.0:.8f} 100.0 1",
        f"# 10 bkq ACBreak bk1 Q {bk_lf[0, ac_se.BREAK_COLS['q']] * 100.0:.8f} 100.0 1",
        f"# 11 ldp ACLoad ld1 P_LOAD 30.0 100.0 1",
        f"# 12 ldq ACLoad ld1 Q_LOAD 12.0 100.0 1",
    ]
    m_path.write_text("<Measurement>\n" + "\n".join(m_rows) + "\n</Measurement>\n", encoding="utf-8")

    se_params = ap.StateEstimationParameters(
        tol=1e-6,
        max_iter=50,
        diff_step=1e-6,
        flat_start=True,
        bad_threshold=3.0,
        max_remove=None,
        targeted_pseudo_measurement_max=1000,
        targeted_pseudo_measurement_redundancy_ratio=1.2,
        targeted_pseudo_measurement_step=10,
        voltage_floor=0.1,
        min_current_voltage=0.1,
        power_flow_tol=1e-6,
        power_flow_max_iter=50,
        power_flow_min_voltage=0.1,
    )
    ac_est = ac_se.ACStateEstimator(
        e_file=str(e_path),
        meas_file=str(m_path),
        parameters=se_params,
        flat_start=True,
    )
    res = ac_est.estimate(verbose=False)
    assert res.converged
    ppc = ac_est._ac_ppc_dict()
    br = ppc["branch"]
    tr = ppc["transformer"]
    bk = ppc["break"]
    br[:, ac_se.BRANCH_COLS["i_p"]] = 0.0
    br[:, ac_se.BRANCH_COLS["i_c"]] = 0.0
    tr[:, ac_se.TRANSFORMER_COLS["i_p"]] = 0.0
    bk[:, ac_se.BREAK_COLS["p"]] = 0.0
    bk[:, ac_se.BREAK_COLS["current"]] = 0.0
    ac_est.apply_state(res.x)
    assert float(np.max(np.abs(br[:, ac_se.BRANCH_COLS["i_p"]]))) > 0.05
    assert float(np.max(np.abs(br[:, ac_se.BRANCH_COLS["i_c"]]))) > 0.05
    assert float(np.max(np.abs(tr[:, ac_se.TRANSFORMER_COLS["i_p"]]))) > 0.05
    assert float(np.max(np.abs(bk[:, ac_se.BREAK_COLS["p"]]))) > 0.05
    assert float(np.max(np.abs(bk[:, ac_se.BREAK_COLS["current"]]))) > 0.05


def test_pdas_box_step_preserves_zero_injection_manifold_and_isotropic_damping() -> None:
    """验证 PDAS 批量活跃集 Schur 补消元零撕裂零注入守恒，以及原生 auto_scale=False 精确求解 (G + mu*I)。"""
    from scipy.sparse import diags
    from secore import se_math

    # 1) 4 节点高权零注入耦合系统：节点 1 为零注入中继点 (V1 - 0.5*V0 - 0.5*V2 = 0, w_zi = 1e10)
    # 节点 0 受强异常测点拉向 0.1 (远低于 v_min=0.5)，节点 2/3 锚定在 1.0 附近
    x0 = np.array([0.85, 0.925, 1.0, 1.0], dtype=np.float64)
    H = csc_matrix(
        np.array(
            [
                [-0.5, 1.0, -0.5, 0.0],  # 零注入守恒约束
                [1.0, 0.0, 0.0, 0.0],    # 节点 0 异常下压量测 z=0.1
                [0.0, 0.0, 1.0, 0.0],    # 节点 2 锚定 z=1.0
                [0.0, 0.0, 0.0, 1.0],    # 节点 3 锚定 z=1.0
                [0.0, 0.0, -1.0, 1.0],   # 支路 2-3
            ],
            dtype=np.float64,
        )
    )
    z = np.array([0.0, 0.10, 1.0, 1.0, 0.0], dtype=np.float64)
    w = np.array([1.0e10, 1.0e4, 1.0e4, 1.0e4, 1.0e3], dtype=np.float64)
    r = z - H.dot(x0)
    A = (H.T @ diags(np.sqrt(w))).tocsc()
    rhs = np.asarray(H.T @ (w * r), dtype=np.float64).ravel()

    aat_solver = se_math.CholmodAAtNormalEquationSolver(assume_fixed_pattern=False)
    box_cache: dict = {}
    v_cols = np.arange(4, dtype=np.intp)
    v_min, v_max = 0.5, 1.5

    # 对比无约束牛顿步 + 朴素 np.clip（会撕裂零注入守恒）
    dx_unc, _ = aat_solver.solve(A, rhs, damping=10.0, auto_scale=False)
    assert float(x0[0] + dx_unc[0]) < v_min
    x_clip = np.clip(x0 + dx_unc, v_min + 1e-6, v_max - 1e-6)
    zi_res_clip = abs(float(x_clip[1] - 0.5 * (x_clip[0] + x_clip[2])))
    assert zi_res_clip > 0.1  # 朴素 clip 严重撕裂零注入平衡

    # 批量 PDAS + 精确 Schur 补消元：吸收越界节点 0 并协调自由节点 1/2/3
    dx_pdas, final_pin, used_pin, ok_pdas = se_wls_solver.solve_pdas_box_step(
        A,
        None,
        rhs,
        x0,
        v_cols,
        v_min,
        v_max,
        np.empty(0, dtype=np.intp),
        damping=10.0,
        auto_scale=False,
        aat_solver=aat_solver,
        box_pin_cache=box_cache,
        max_passes=2,
    )
    assert ok_pdas is True
    assert used_pin is True
    assert 0 in final_pin.tolist()
    x_pdas = x0 + dx_pdas
    assert float(np.min(x_pdas)) >= v_min and float(np.max(x_pdas)) <= v_max
    zi_res_pdas = abs(float(x_pdas[1] - 0.5 * (x_pdas[0] + x_pdas[2])))
    assert zi_res_pdas < 1e-8  # 零注入守恒严格维持
    obj_clip = 0.5 * float(np.dot(w, (z - H.dot(x_clip)) ** 2))
    obj_pdas = 0.5 * float(np.dot(w, (z - H.dot(x_pdas)) ** 2))
    assert obj_pdas < 1e-4 * obj_clip  # 较朴素 clip 降低数个数量级

    # 2) 验证原生 auto_scale=False 在 1e10 刚度跨度矩阵上精确求解 (A A^T + mu I) dx = rhs
    A_ms = diags(np.array([1.0e5, 1.0e5, 1.0, 1.0], dtype=np.float64), format="csc")
    rhs_ms = np.array([1.0e10, -2.0e10, 5.0, -3.0], dtype=np.float64)
    mu_iso = 100.0
    s_iso = se_math.CholmodAAtNormalEquationSolver(assume_fixed_pattern=False)
    dx_iso, _ = s_iso.solve(A_ms, rhs_ms, damping=mu_iso, auto_scale=False)
    assert getattr(s_iso, "_last_factor_scaled", False) is False
    G_ms = (A_ms @ A_ms.T).toarray() + mu_iso * np.eye(4)
    rel_err = float(np.linalg.norm(G_ms @ dx_iso - rhs_ms) / np.linalg.norm(rhs_ms))
    assert rel_err < 1e-11
    # 强刚度自由度 (1e10) 几乎不受 mu=100 影响 (误差 ~1e-8)，而弱自由度 (1.0) 受 mu=100 精确约束
    assert abs(float(dx_iso[0]) - 1.0) < 1e-7
    assert abs(float(dx_iso[2]) - (5.0 / 101.0)) < 1e-11

    # 3) 验证极大阻尼 mu 下，若强行钉扎导致邻居跟不上、二次模型目标反升，PDAS 自动拒收并返回严格下降方向
    mu_huge = 1.0e11
    dx_guard, pin_guard, _, ok_guard = se_wls_solver.solve_pdas_box_step(
        A,
        None,
        rhs,
        x0,
        v_cols,
        v_min,
        v_max,
        np.empty(0, dtype=np.intp),
        damping=mu_huge,
        auto_scale=False,
        aat_solver=aat_solver,
        box_pin_cache={},
        max_passes=2,
    )
    assert ok_guard is True
    assert pin_guard.size == 0  # 极大阻尼下未强行钉墙
    g_dot_g = float(np.dot(rhs, dx_guard))
    at_dx_g = np.asarray(A.T.dot(dx_guard), dtype=np.float64).ravel()
    assert g_dot_g > 0.0 and (g_dot_g - 0.5 * float(np.dot(at_dx_g, at_dx_g))) > 0.0


def test_hybrid_terminal_alm_preserves_ac_1e4_and_dc_1e5_zero_injections(monkeypatch) -> None:
    """回归单测：混联网 n_state >= 10000 时，_apply_hybrid_terminal_projection 不得误切 w=1e4 的 AC 零注入硬约束。"""
    from secore import hybrid_electric_se as hes
    from model.meas_type import DEVICE_TYPE_ACPowerBalance, DEVICE_TYPE_DCPowerBalance, DEVICE_TYPE_DCACConverter, MEAS_TYPE_P_LOSS_BALANCE

    captured_eq: list = []

    def _fake_terminal_alm(_est, cur_res, *, eq_rows, **kwargs):
        captured_eq.append(np.asarray(eq_rows, dtype=np.int64).copy())
        return cur_res

    monkeypatch.setattr(hes, "run_electric_terminal_alm_projection", _fake_terminal_alm)

    dummy = object.__new__(hes.HybridElectricEstimatorMixin)
    dummy.n_state = 12000
    dummy.voltage_floor = 0.1
    dummy.voltage_max = 1.9
    dummy.angle_min_rad = -3.14
    dummy.angle_max_rad = 3.14
    dummy.voltage_cols = np.empty(0, dtype=np.int32)
    dummy.ac_theta_state_col = np.empty(0, dtype=np.int32)
    dummy._weighted_objective = staticmethod(lambda w, r: 0.5 * float(np.dot(w, r * r)))

    tbl = SimpleNamespace(
        idx=np.arange(4, dtype=np.int64),
        device_type_code=np.array(
            [DEVICE_TYPE_ACPowerBalance, DEVICE_TYPE_DCPowerBalance, DEVICE_TYPE_DCACConverter, DEVICE_TYPE_ACPowerBalance],
            dtype=np.int16,
        ),
        meas_type_code=np.array([0, 0, MEAS_TYPE_P_LOSS_BALANCE, 0], dtype=np.int16),
        valid=np.array([True, True, True, True], dtype=bool),
        value=np.zeros(4, dtype=np.float64),
    )
    meas = SimpleNamespace(table=tbl)
    w_vec = np.array([1.0e4, 1.0e5, 1.0e4, 1.0], dtype=np.float64)
    cur_res = SimpleNamespace(x=np.ones(12000, dtype=np.float64), converged=True)

    dummy._apply_hybrid_terminal_projection(cur_res, meas, w_vec)
    assert len(captured_eq) == 1
    # 行 0 (AC w=1e4)、行 1 (DC w=1e5)、行 2 (VSC w=1e4) 全量保留，仅行 3 (极弱软平衡 w=1.0) 被剔除
    assert captured_eq[0].tolist() == [0, 1, 2]


def test_multi_energy_steam_electric_jacobian_includes_enthalpy_without_control_col() -> None:
    """回归单测：steam_electric 耦合在 control_col < 0 分支也必须装配 steam_enthalpy_col 解析偏导数。"""
    from scipy.sparse import csr_matrix
    from secore import multi_energy_se as mes
    from model.multi_energy_model import steam_electric_dependent_value

    dummy = object.__new__(mes.MultiEnergyEstimatorMixin)
    dummy._multi_energy_se_layout_ready = True
    dummy._fluid_only = False
    dummy.active_measurements = None
    dummy.electric_state_slice = slice(0, 1)
    dummy.fluid_state_slices = {"steam": slice(1, 3)}
    dummy.multi_energy_state_count = 3
    dummy.multi_energy_control_measurement_slice = slice(2, 2)
    dummy.multi_energy_measurement_count = 3

    H_el = csr_matrix(np.array([[1.0]], dtype=np.float64))
    H_st = csr_matrix(np.array([[1.0, 0.0]], dtype=np.float64))
    dummy.jacobian_sparse = lambda xs, am: H_el
    dummy.fluid_estimators = {"steam": SimpleNamespace(jacobian_sparse=lambda xs: H_st)}

    coupling = SimpleNamespace(
        table_name="DcE2Steam",
        idx=1,
        name="dce2s_test",
        control_type="P",
        e2s_coeff=0.82,
        s2e_coeff=None,
        is_steam_electric_control=True,
        steam_electric_coeff=0.82,
        steam_electric_direction="E2S",
    )
    dep_ep = SimpleNamespace(provider="steam", row=0)
    plan = mes._MultiEnergySECouplingPlan(
        coupling=coupling,
        t1=dep_ep,
        t2=dep_ep,
        t1_scale=1.0,
        t2_scale=1.0,
        normalization=1.0,
        measurement_row=2,
        control_col=-1,
        steam_electric=True,
        dependent=dep_ep,
        controlled_setpoint=0.002,
        power_scale=100000.0,
        steam_enthalpy_col=2,
        condensate_enthalpy=419.0,
    )
    dummy.multi_energy_se_coupling_plans = [plan]
    dummy._multi_energy_endpoint_runtime = lambda x, with_jacobian=True: (
        {"steam": np.array([float(x[1])], dtype=np.float64)},
        {"steam": H_st},
    )

    x = np.array([1.0, 0.25, 3100.0], dtype=np.float64)
    H = dummy._multi_energy_jacobian_sparse(x).tocsr()
    # 校验对 steam_enthalpy_col (col=2) 的解析导数与有限差分一致
    eps = 1.0e-5
    f0 = x[1] - steam_electric_dependent_value(coupling, 0.002, 100000.0, x[2], 419.0)
    f1 = x[1] - steam_electric_dependent_value(coupling, 0.002, 100000.0, x[2] + eps, 419.0)
    fd_dh = (f1 - f0) / eps
    ana_dh = float(H[2, 2])
    assert ana_dh != 0.0
    assert abs(ana_dh - fd_dh) <= 1.0e-9


def test_multi_energy_terminal_alm_includes_coupling_energy_balance_and_valid_snapshot(monkeypatch) -> None:
    """回归单测：_apply_multi_energy_terminal_projection 必须纳入 ENERGY_BALANCE 并合法构造 SolveFactorSnapshot。"""
    from scipy.sparse import csr_matrix
    from secore import multi_energy_se as mes
    from secore.se_wls_solver import SolveFactorSnapshot

    captured_eq: list = []

    def _fake_alm(x0, ze0, r0, w, eq_rows, **kwargs):
        captured_eq.append(np.asarray(eq_rows, dtype=np.int64).copy())
        return x0.copy(), ze0.copy(), np.zeros_like(r0), True, 0.0

    monkeypatch.setattr(mes, "run_equilibrated_alm_manifold_projection", _fake_alm)

    dummy = object.__new__(mes.MultiEnergyEstimatorMixin)
    dummy.multi_energy_state_count = 2
    dummy.multi_energy_measurement_count = 2
    dummy.multi_energy_coupling_measurement_slice = slice(1, 2)
    dummy.electric_state_slice = slice(0, 1)
    dummy.electric_measurement_slice = slice(0, 1)
    dummy.fluid_estimators = {}
    dummy.fluid_state_slices = {}
    dummy.fluid_measurement_slices = {}
    dummy.voltage_floor = 0.1
    dummy.voltage_max = 1.9
    dummy.angle_min_rad = -3.14
    dummy.angle_max_rad = 3.14
    dummy.tol = 1.0e-6
    dummy._multi_energy_voltage_cols = np.empty(0, dtype=np.int64)
    dummy._multi_energy_angle_cols = np.empty(0, dtype=np.int64)
    from model.meas_model import Measurement
    dummy._multi_energy_weight = np.array([100.0, 1.0e6], dtype=np.float64)
    dummy._multi_energy_measurement_table = mes._measurement_table_from_measurements([
        Measurement(1, "m_1", "ACNode", "bus_1", "V", 100.0, True, 1.0, status=0),
        Measurement(2, "coupling_DcE2Steam_1", "DcE2Steam", "dce2s_1", "ENERGY_BALANCE", 1.0e6, True, 0.0, status=2),
    ])
    dummy._evaluate_multi_energy = lambda xv: np.array([xv[0], xv[1] - 0.5], dtype=np.float64)
    dummy._multi_energy_measurement_residual = lambda ze, measurement_rows, out: np.subtract(
        np.array([1.0, 0.0])[measurement_rows], ze, out=out
    )
    dummy._multi_energy_jacobian_sparse = lambda xv: csr_matrix(np.eye(2, dtype=np.float64))
    dummy._apply_multi_energy_state_bounds = lambda xv, restore_pipe_law=False: xv.copy()
    dummy._weighted_objective = staticmethod(lambda w, r: 0.5 * float(np.dot(w, r * r)))

    class _DummySolver:
        last_cholmod_factor = object()

        def refresh_unregularized_factor(self, _a):
            return True

    dummy._last_estimate_aat_runtime = (_DummySolver(), None)

    cur_res = SimpleNamespace(
        x=np.array([1.0, 0.52], dtype=np.float64),
        z_est=np.array([1.0, 0.02], dtype=np.float64),
        residual=np.array([0.0, -0.02], dtype=np.float64),
        converged=True,
        max_correction=0.0,
        objective=200.0,
        residual_inf=0.02,
        H=None,
        gain=None,
    )
    out = dummy._apply_multi_energy_terminal_projection(cur_res, np.array([0, 1], dtype=np.int64))
    assert len(captured_eq) == 1
    assert captured_eq[0].tolist() == [1]
    assert isinstance(dummy._last_factor_snapshot, SolveFactorSnapshot)
    assert dummy._last_factor_snapshot.factor is dummy._last_estimate_aat_runtime[0].last_cholmod_factor
    assert out.converged is True


def test_multi_energy_coupling_alm_scale_tightens_steam_flow_pu_row() -> None:
    """回归单测：DcE2Steam(FLOW) 受控端为电功率 pu 时，_coupling_row_alm_scales 必须按 p_scale 缩紧 ALM 尺度。"""
    from secore import multi_energy_se as mes

    dummy = object.__new__(mes.MultiEnergyEstimatorMixin)
    coupling = SimpleNamespace(
        control_type="FLOW",
        steam_electric_coeff=0.82,
        steam_electric_direction="E2S",
    )
    dep_ep = SimpleNamespace(provider="electric", row=0)
    plan = mes._MultiEnergySECouplingPlan(
        coupling=coupling,
        t1=dep_ep,
        t2=dep_ep,
        t1_scale=1.0,
        t2_scale=1.0,
        normalization=1.0,
        measurement_row=10,
        control_col=1,
        steam_electric=True,
        power_scale=100000.0,
        steam_enthalpy_col=2,
        condensate_enthalpy=419.0,
    )
    dummy.multi_energy_se_coupling_plans = [plan]
    x = np.array([1.0, 2.4e-4, 3100.0], dtype=np.float64)
    sc = dummy._coupling_row_alm_scales(x, np.array([10], dtype=np.int64))
    # ref_kw = 24.0 kW, gain_kw = 82000.0 kW/pu -> sc ≈ 2.93e-4 << 1.0
    assert 1.0e-5 <= float(sc[0]) < 1.0e-3


def test_ac_coarse_stop_respects_allow_bdr_coarse_stop_flag() -> None:
    """回归单测：ACStateEstimator.estimate 严禁仅凭 _skip_terminal_alm 触发粗算早停，必须统一门控于 ac_bdr_coarse_allowed。"""
    ac_est_src = inspect.getsource(ac_se.ACStateEstimator.estimate)
    # 确认原先误写 `if (\n                _skip_terminal_alm\n                and not used_woodbury_step` 已被根除
    assert "_skip_terminal_alm\n                and not used_woodbury_step" not in ac_est_src
    assert "ac_bdr_coarse_allowed\n                and not used_woodbury_step" in ac_est_src
    assert "ac_bdr_coarse_allowed\n                and coarse_lb_sq is not None" in ac_est_src


def test_electric_refresh_factor_preserves_secant_and_converged_solution() -> None:
    """回归单测：割线凸化/Huber 稳健收敛解打标 _robust_reweighted_converged，三路 _refresh_exact_factor_for_current 严禁覆盖已收敛解。"""
    # 1) run_electric_secant_convexification 收敛后必须同时置 _factor_deferred 与 _robust_reweighted_converged
    dummy_est = SimpleNamespace(
        _last_estimate_cholmod_factor="old_c",
        _last_estimate_linear_factor="old_l",
        _last_factor_snapshot="old_s",
    )
    init_res = SimpleNamespace(
        converged=False,
        x=np.zeros(4, dtype=np.float64),
        residual=np.array([20.0, 0.1, 0.1, 0.1, 0.1, 0.1], dtype=np.float64),
        objective=200.0,
    )
    w_base = np.ones(6, dtype=np.float64)
    real_mask = np.ones(6, dtype=bool)
    ok_sec, sec_out = se_bdr_engine.run_electric_secant_convexification(
        dummy_est,
        init_res,
        masked_weights=w_base,
        real_mask=real_mask,
        estimate_stage_fn=lambda cx, w_s, stg: SimpleNamespace(
            converged=True,
            x=cx.copy(),
            residual=np.array([1.0, 0.1, 0.1, 0.1, 0.1, 0.1], dtype=np.float64),
            objective=0.0,
        ),
        min_real_rows=4,
        min_bucket_size=4,
    )
    assert ok_sec is True
    assert bool(getattr(sec_out, "_factor_deferred", False)) is True
    assert bool(getattr(sec_out, "_robust_reweighted_converged", False)) is True
    assert dummy_est._last_estimate_cholmod_factor is None
    assert dummy_est._last_estimate_linear_factor is None
    assert dummy_est._last_factor_snapshot is None

    # 2) run_terminal_huber_fallback_stage 源码打标 _robust_reweighted_converged
    hb_src = inspect.getsource(se_bdr_engine.run_terminal_huber_fallback_stage)
    assert "hb_fin._robust_reweighted_converged = True" in hb_src

    # 3) 电侧三路 _refresh_exact_factor_for_current 统一委托 se_bdr_engine.refresh_electric_bdr_exact_factor，
    #    并由单一真相源提供稳健解保护与单调收敛保护
    ref_src = inspect.getsource(se_bdr_engine.refresh_electric_bdr_exact_factor)
    assert '_robust_reweighted_converged", False' in ref_src
    assert "if refined.converged or not result.converged:" in ref_src
    for bdr_fn in (
        ac_se.ACStateEstimator._estimate_with_bad_data_removal_impl,
        dc_se.DCStateEstimator._estimate_with_bad_data_removal_impl,
        hybrid_electric_se.HybridElectricEstimatorMixin._estimate_hybrid_with_bad_data_removal_impl,
    ):
        bdr_src = inspect.getsource(bdr_fn)
        assert "refresh_electric_bdr_exact_factor(" in bdr_src


def test_phase_a_p0_bugfixes_and_contract_regressions() -> None:
    """回归单测：覆盖 Phase A 清零的核心 P0 缺陷（快照字段、稠密下三角、拼接表、预过滤等长表、换热器限值、PARDISO 维度及电/流/多能源码契约）。"""
    from scipy.sparse import csr_matrix
    from model.meas_model import MEAS_STATUS_INVALID, MEAS_STATUS_NORMAL, MEAS_STATUS_PSEUDO, MeasurementTable
    from model.meas_type import (
        DEVICE_TYPE_CODES,
        MEAS_TYPE_PRESSURE_FROM,
        MEAS_TYPE_TR_FROM,
        MEAS_TYPE_TS_FROM,
    )
    from secore import meas_prefilter, mkl_pardiso, se_array_plan, se_math, se_result

    # 1) finalize_masked_electric_result 命中非空 SolveFactorSnapshot 不抛 AttributeError('aat_solver')
    H_orig = csr_matrix(np.eye(3, dtype=np.float64))
    dummy_solver = object()
    dummy_fac = object()
    dummy_est = SimpleNamespace(
        _last_estimate_cholmod_factor=None,
        _last_estimate_linear_factor=None,
        _last_factor_snapshot=se_wls_solver.make_factor_snapshot(H_orig, dummy_solver, dummy_fac, is_unscaled_undamped=True),
    )
    cur_res = SimpleNamespace(
        converged=True,
        iterations=3,
        objective=1.0,
        max_correction=1e-7,
        residual_inf=1e-4,
        x=np.ones(3, dtype=np.float64),
        z_est=np.ones(3, dtype=np.float64),
        residual=np.zeros(3, dtype=np.float64),
        H=H_orig,
        gain=None,
        measurements=(),
        observability=SimpleNamespace(
            observable=True,
            rank=3,
            state_count=3,
            measurement_count=3,
            deficiency=0,
            singular_values=np.array([], dtype=np.float64),
            weak_states=[],
            weak_state_indices=(),
        ),
        measurement_plan_tables=None,
        measurement_table=None,
    )
    tbl_s = SimpleNamespace(
        idx=np.array([1, 2], dtype=np.int64),
        weight=np.array([10.0, 10.0], dtype=np.float64),
        value=np.array([1.0, 1.0], dtype=np.float64),
        valid=np.array([True, True], dtype=bool),
        status_code=np.full(2, MEAS_STATUS_NORMAL, dtype=np.int8),
    )
    fin_res, _ = se_bdr_engine.finalize_masked_electric_result(
        dummy_est,
        cur_res,
        dummy_fac,
        None,
        need_slice_finalize=True,
        active_mask=np.array([True, True, False], dtype=bool),
        n_base=3,
        masked_weights=np.array([10.0, 10.0, 0.0], dtype=np.float64),
        masked_values=None,
        weight_boosted=False,
        slice_container_fn=lambda keep: (tbl_s, None, ()),
        run_terminal_alm=False,
        terminal_alm_fn=lambda r: r,
        sync_plan_tables_fn=None,
    )
    assert fin_res is not None
    assert isinstance(dummy_est._last_factor_snapshot, se_wls_solver.SolveFactorSnapshot)
    assert dummy_est._last_factor_snapshot.solver is dummy_solver

    # 2) 稠密严格下三角正规矩阵在奇异回退与 PDAS _normal_gain_matvec 中均正确补全上三角
    g_sing_lower = np.array([[1.0, 0.0], [1.0, 1.0]], dtype=np.float64)
    dx_sing, _ = se_math._solve_dense_normal_equations(g_sing_lower, np.array([2.0, 2.0], dtype=np.float64), False)
    assert np.allclose(dx_sing, np.array([1.0, 1.0]), atol=1e-10)
    g_spd_lower = np.array([[2.0, 0.0], [1.0, 3.0]], dtype=np.float64)
    mv_out = se_wls_solver._normal_gain_matvec(None, g_spd_lower, np.array([1.0, 1.0], dtype=np.float64))
    assert np.allclose(mv_out, np.array([3.0, 4.0]), atol=1e-12)

    # 3) concat_measurement_tables 单侧缺 device_pos 时置 None 而非尾部填 -1
    def _mini_tbl(ids, dpos):
        n = len(ids)
        return MeasurementTable(
            idx=np.array(ids, dtype=np.int64),
            name=np.array([f"m{i}" for i in ids], dtype=object),
            device_type=np.array(["ACNode"] * n, dtype=object),
            device_name=np.array([f"B{i}" for i in ids], dtype=object),
            meas_type=np.array(["V"] * n, dtype=object),
            weight=np.ones(n, dtype=np.float64),
            valid=np.ones(n, dtype=bool),
            value=np.ones(n, dtype=np.float64),
            device_type_code=np.full(n, int(DEVICE_TYPE_CODES["ACNode"]), dtype=np.int16),
            angle_mask=np.zeros(n, dtype=bool),
            status_code=np.full(n, MEAS_STATUS_NORMAL, dtype=np.int8),
            device_pos=dpos,
        )

    cat_tbl = se_array_plan.concat_measurement_tables(_mini_tbl([1, 2], np.array([0, 1], dtype=np.int64)), _mini_tbl([3], None))
    assert cat_tbl.device_pos is None

    # 4) _compute_prefiltered_rows_from_table 等长表（预过滤 1 行 + 追加 1 行伪量测）不得误判全活跃
    t_all = _mini_tbl([1, 2], None)
    t_all.valid[1] = False
    t_all.status_code[1] = MEAS_STATUS_INVALID
    t_act = _mini_tbl([1, 99], None)
    t_act.status_code[1] = MEAS_STATUS_PSEUDO
    pf_rows = se_result._compute_prefiltered_rows_from_table(t_all, t_act, None, None)
    assert pf_rows.tolist() == [1]

    # 5) HeatExchanger 设备限值查找表包含 TS_FROM/TR_FROM/PRESSURE_FROM
    exch_lim_net = SimpleNamespace(
        prefix="Heat",
        device_limits={
            "exchanger": {
                "temperature_min": np.array([20.0]),
                "temperature_max": np.array([150.0]),
                "pressure_min": np.array([0.1]),
                "pressure_max": np.array([2.5]),
            }
        },
    )
    exch_dt = int(DEVICE_TYPE_CODES["HeatExchanger"])
    lkp = meas_prefilter.build_fluid_device_limits_lookup(
        exch_lim_net,
        node_dt=-1,
        pipe_dt=-1,
        valve_dt=-1,
        ctrl_dt=-1,
        src_dt=-1,
        sto_dt=-1,
        load_dt=-1,
        exch_dt=exch_dt,
    )
    assert (exch_dt, int(MEAS_TYPE_TS_FROM)) in lkp
    assert (exch_dt, int(MEAS_TYPE_TR_FROM)) in lkp
    assert (exch_dt, int(MEAS_TYPE_PRESSURE_FROM)) in lkp

    # 6) MKLPardisoFactor.solve_L_unpermuted 行数校验防越界
    fake_pf = object.__new__(mkl_pardiso.MKLPardisoFactor)
    fake_pf._factorized = True
    fake_pf._n = 4
    try:
        fake_pf.solve_L_unpermuted(np.ones(3, dtype=np.float64))
        assert False, "应抛出 ValueError"
    except ValueError:
        pass

    # 7) 电/流体/多能核心源码 P0 契约验证
    hy_src = inspect.getsource(hybrid_electric_se.HybridElectricEstimatorMixin._estimate_hybrid_with_bad_data_removal_impl)
    assert "else base_z_hyb_w" in hy_src and "else base_z\n" not in hy_src
    hy_id_src = inspect.getsource(hybrid_electric_se.HybridElectricEstimatorMixin.identify_bad_data)
    assert "float(base_threshold)" in hy_id_src
    fl_src = Path(fluid_se.__file__).read_text(encoding="utf-8")
    assert "_state_box_bounds(" not in fl_src
    assert "net.source_node," not in fl_src
    assert "preserve_existing=False" in fl_src
    me_src = Path(multi_energy_se.__file__).read_text(encoding="utf-8")
    assert "_multi_energy_coupling_plans" not in me_src
    assert "preserve_existing=False" in me_src
    assert "is_kw_residual" in me_src and "plan.steam_electric" in me_src
    for fn_est in (
        ac_se.ACStateEstimator.estimate,
        dc_se.DCStateEstimator.estimate,
        hybrid_electric_se.HybridElectricEstimatorMixin.estimate,
    ):
        assert "aat_factor_touched = True" in inspect.getsource(fn_est)


def test_phase_b_hotspots_and_consolidation_regressions() -> None:
    """回归单测：覆盖 Phase B 性能热点优化、流体/多能镜像整合、4 路流体 CLI 与电侧公共基类。"""
    from scipy.sparse import csc_matrix, csr_matrix
    from secore import (
        gas_se,
        heat_se,
        hydro_se,
        mkl_pardiso,
        se_electric_base,
        se_math,
        steam_se,
    )

    # 1) mkl_pardiso.build_upper_csr_from_aat 零拷贝 array_equal 快速路径（含重复拓扑与子集缓存）
    A_full = csc_matrix(np.array([[2.0, 1.0, 0.0], [0.0, 1.5, 1.0], [1.0, 0.0, 2.0]], dtype=np.float64))
    ia1, ja1, a1, pat = mkl_pardiso.build_upper_csr_from_aat(A_full, damping=0.0, cached_pattern=None)
    ia2, ja2, a2, pat2 = mkl_pardiso.build_upper_csr_from_aat(A_full, damping=0.0, cached_pattern=pat)
    assert np.array_equal(ia1, ia2) and np.array_equal(ja1, ja2) and np.allclose(a1, a2)
    assert pat2 is pat
    assert ".tobytes()" not in inspect.getsource(mkl_pardiso.build_upper_csr_from_aat)

    # 2) exact_prediction_covariance_for_rows 分块预分配缓冲区与直接矩阵逆一致
    H_dense = np.array([[1.0, 0.5, 0.0], [0.0, 1.0, 0.5], [0.5, 0.0, 1.0], [1.0, -0.5, 0.5]], dtype=np.float64)
    G_mat = H_dense.T @ H_dense
    L_chol = np.linalg.cholesky(G_mat)

    class _MockLFac:
        is_woodbury_solver = False
        is_mkl_pardiso_factor = True

        def solve_L_unpermuted(self, rhs):
            return np.linalg.solve(L_chol, rhs)

    H_sp = csr_matrix(H_dense)
    rows = np.arange(4, dtype=np.intp)
    C_exact = se_math.exact_prediction_covariance_for_rows(H_sp, rows, cholmod_factor=_MockLFac())
    C_ref = H_dense @ np.linalg.inv(G_mat) @ H_dense.T
    assert C_exact is not None and np.allclose(C_exact, C_ref, atol=1e-11)
    assert "np.hstack(y_chunks)" not in inspect.getsource(se_math.exact_prediction_covariance_for_rows)

    # 3) 电侧公共基类继承链与方法复用
    assert issubclass(ac_se.ACStateEstimator, se_electric_base.BaseElectricStateEstimator)
    assert issubclass(dc_se.DCStateEstimator, se_electric_base.BaseElectricStateEstimator)
    assert issubclass(hybrid_electric_se.HybridElectricEstimatorMixin, se_electric_base.BaseElectricStateEstimator)
    assert ac_se.ACStateEstimator.run is se_electric_base.BaseElectricStateEstimator.run
    assert dc_se.DCStateEstimator.run is se_electric_base.BaseElectricStateEstimator.run
    assert ac_se.ACStateEstimator.write_back is se_electric_base.BaseElectricStateEstimator.write_back
    assert dc_se.DCStateEstimator.write_back is se_electric_base.BaseElectricStateEstimator.write_back
    assert hybrid_electric_se.HybridElectricEstimatorMixin.write_back is se_electric_base.BaseElectricStateEstimator.write_back

    # 4) 流体公共 ALM / 虚拟约束表拼接 & 4 路 CLI 统一委派
    assert hasattr(fluid_se.FluidStateEstimator, "_run_fluid_alm_projection")
    assert hasattr(fluid_se.FluidStateEstimator, "_append_virtual_constraint_measurements")
    assert hasattr(fluid_se, "run_fluid_cli")
    for mod in (gas_se, heat_se, hydro_se, steam_se):
        assert "run_fluid_cli(" in inspect.getsource(mod.main)

    # 5) 多能公共 ALM 回调 & 电热/气热合并
    assert hasattr(multi_energy_se.MultiEnergyEstimatorMixin, "_build_multi_energy_alm_callbacks")
    assert "if plan.electric_heat or plan.gas_heat:" in inspect.getsource(
        multi_energy_se.MultiEnergyEstimatorMixin._evaluate_multi_energy
    )
    assert "_ac_final_restart_moved" in inspect.getsource(ac_se.ACStateEstimator._estimate_with_bad_data_removal_impl)
    assert "_hyb_final_restart_moved" in inspect.getsource(
        hybrid_electric_se.HybridElectricEstimatorMixin._estimate_hybrid_with_bad_data_removal_impl
    )


def test_phase_c_core_engine_unification_regressions() -> None:
    """回归单测：覆盖 Phase C 电侧基类方法上提、BDR 坏数据引擎统一、WLS 终态快照核与 se_math 自克隆合并。"""
    from scipy.sparse import csr_matrix
    from secore import se_electric_base, se_math

    # 1) BaseElectricStateEstimator 上提的 4 项公共方法由 AC / DC 共享
    for method_name in (
        "estimate_with_bad_data_removal",
        "_cache_observability_matrix",
        "_add_weak_direction_observability_pseudo_measurements",
        "_select_weak_direction_pseudo_candidates",
    ):
        assert getattr(ac_se.ACStateEstimator, method_name) is getattr(
            se_electric_base.BaseElectricStateEstimator, method_name
        )
        assert getattr(dc_se.DCStateEstimator, method_name) is getattr(
            se_electric_base.BaseElectricStateEstimator, method_name
        )
    assert ac_se.ACStateEstimator._bdr_enable_scale_memory is True
    assert dc_se.DCStateEstimator._bdr_enable_scale_memory is False

    # 2) BDR 引擎统一：identify_bad_data、因子提取、快速门限过滤与三档上限解析
    assert "run_electric_identify_bad_data(" in inspect.getsource(ac_se.ACStateEstimator.identify_bad_data)
    assert "run_electric_identify_bad_data(" in inspect.getsource(dc_se.DCStateEstimator.identify_bad_data)
    caps = se_bdr_engine.resolve_electric_bdr_caps(
        100,
        max_remove=None,
        max_remove_per_round=None,
        param_max_remove=None,
        param_max_remove_per_round=None,
    )
    assert len(caps) == 6 and all(isinstance(v, int) and v >= 1 for v in caps)

    # 3) WLS 终态封装核由 AC / DC / Hybrid 三路共享
    for fn_est in (
        ac_se.ACStateEstimator.estimate,
        dc_se.DCStateEstimator.estimate,
        hybrid_electric_se.HybridElectricEstimatorMixin.estimate,
    ):
        src_e = inspect.getsource(fn_est)
        assert "finalize_electric_estimate_result(" in src_e
        assert "build_fast_full_rank_observability(" in src_e

    # 4) se_math 三个正规方程 Plan 共用稀疏模式匹配与 CSC 槽位构建
    H_p = csr_matrix(np.array([[1.0, 2.0, 0.0], [0.0, 3.0, 4.0], [5.0, 0.0, 6.0]], dtype=np.float64))
    p_full = se_math.NormalEquationAssemblyPlan.from_jacobian(H_p)
    p_low = se_math.LowerNormalEquationCscPlan.from_jacobian(H_p)
    p_aat = se_math.CholmodAAtNormalEquationPlan.from_jacobian(H_p)
    assert p_full.matches(H_p) and p_low.matches(H_p) and p_aat.matches(H_p)
    assert not p_full.matches(H_p.T)
    assert "_matches_sparse_jacobian_pattern(" in inspect.getsource(se_math.NormalEquationAssemblyPlan.matches)
    assert "_matches_sparse_jacobian_pattern(" in inspect.getsource(se_math.LowerNormalEquationCscPlan.matches)
    assert "_matches_sparse_jacobian_pattern(" in inspect.getsource(se_math.CholmodAAtNormalEquationPlan.matches)


def test_phase_r5a_p0_bugfix_regressions() -> None:
    """回归单测：覆盖 Phase R5-A 全部核心 P0 修复（CSR 浅克隆、切片行号逆映射、终轮 Huber 因子失效、缩行权检、PARDISO 零漂移阻尼与原生锁）。"""
    import types
    from scipy.sparse import csr_matrix
    from model.meas_model import BadDataItem, EstimateResult, Measurement
    from secore import mkl_pardiso, native_kernels, se_math, se_wls_solver

    # 1) B1: clone_csr_data_shallow 仅拷贝 data、共享 indices/indptr；finalize_electric_estimate_result 保护 EstimateResult.H 不被覆写
    H_orig = csr_matrix(np.array([[1.0, 2.0], [0.0, 3.0]], dtype=np.float64))
    H_clone = se_math.clone_csr_data_shallow(H_orig)
    assert H_clone is not H_orig
    assert np.shares_memory(H_clone.indices, H_orig.indices)
    assert np.shares_memory(H_clone.indptr, H_orig.indptr)
    assert not np.shares_memory(H_clone.data, H_orig.data)
    H_orig.data[:] = -999.0
    assert np.allclose(H_clone.data, np.array([1.0, 2.0, 3.0]))

    # 2) B2: remap_bad_items_for_sliced_result 精确逆映射未切片行号并剔除已删行
    m0 = Measurement(1, "m0", "ACNode", "n0", "V", 100.0, True, 1.0)
    m2 = Measurement(3, "m2", "ACNode", "n2", "V", 100.0, True, 1.0)
    m4 = Measurement(5, "m4", "ACNode", "n4", "V", 100.0, True, 1.0)
    items = [
        BadDataItem(m0, 0.1, 4.0, 0.9, 1.0, row_pos=0),
        BadDataItem(m2, 0.2, 5.0, 0.8, 1.0, row_pos=2),
        BadDataItem(m4, 0.3, 6.0, 0.7, 1.0, row_pos=4),
    ]
    active_mask = np.array([True, False, False, True, True], dtype=bool)  # keep=[0, 3, 4] -> sliced=[0, 1, 2]
    remapped = se_bdr_engine.remap_bad_items_for_sliced_result(items, active_mask, 5)
    assert [it.row_pos for it in remapped] == [0, 2]
    assert [it.measurement.name for it in remapped] == ["m0", "m4"]

    # 3) B3: Hybrid 纯功率无压锚孤岛补盲不再访问不存在的 .nodes 且不用 return 提前绕过
    src_hyb_iso = inspect.getsource(
        hybrid_electric_se.HybridElectricEstimatorMixin._add_targeted_observability_pseudo_measurements
    )
    assert ".nodes[" not in src_hyb_iso
    assert "measurement_device_names((DEVICE_TYPE_ACNode,))" in src_hyb_iso

    # 4) B4: run_terminal_huber_fallback_stage 降权收敛后失效软权因子并置 _factor_deferred=True
    dummy_est = types.SimpleNamespace(
        _last_estimate_cholmod_factor=("old_h", "old_fac"),
        _last_estimate_linear_factor=("old_r", "old_lin"),
        _last_estimate_aat_runtime=("old_s", "old_p"),
        _last_factor_snapshot="old_snap",
    )
    base_res = EstimateResult(
        converged=False,
        iterations=10,
        objective=100.0,
        max_correction=0.5,
        residual_inf=10.0,
        x=np.array([1.0, 1.0]),
        z_est=np.array([1.0, 1.0, 1.0]),
        residual=np.array([0.0, 0.0, 20.0]),
        H=H_clone,
        gain=H_clone,
        measurements=[],
        observability=None,
    )
    w_base = np.array([100.0, 100.0, 100.0], dtype=np.float64)
    H_3x2 = csr_matrix(np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=np.float64))

    def _fake_final(x_hb, w_hb):
        r_out = EstimateResult(
            converged=True,
            iterations=2,
            objective=1.0,
            max_correction=1e-8,
            residual_inf=0.1,
            x=x_hb.copy(),
            z_est=np.array([1.0, 1.0, 2.0]),
            residual=np.array([0.0, 0.0, 18.0]),
            H=H_3x2,
            gain=H_3x2,
            measurements=[],
            observability=None,
        )
        dummy_est._last_estimate_cholmod_factor = ("soft_h", "soft_fac")
        return r_out

    def _eval_3(x, out_z):
        out_z[0] = x[0]
        out_z[1] = x[1]
        out_z[2] = x[0] + x[1]
        return out_z

    ok_hb, hb_res = se_bdr_engine.run_terminal_huber_fallback_stage(
        base_res,
        seeds=[np.array([1.0, 1.0])],
        evaluate_fn=_eval_3,
        residual_fn=lambda ze, out_r: np.subtract(np.array([1.0, 1.0, 22.0]), ze, out=out_r),
        jacobian_fn=lambda x: H_3x2,
        estimate_final_fn=_fake_final,
        eff_weights=w_base,
        protected_mask=np.array([False, False, False]),
        reweight_real_mask=np.array([True, True, True]),
        v_cols=np.array([0, 1], dtype=np.intp),
        a_cols=None,
        v_min=0.5,
        v_max=1.5,
        max_iter=20,
        huber_k=2.0,
        objective_scale=0.5,
        estimator=dummy_est,
    )
    assert ok_hb is True
    assert bool(getattr(hb_res, "_factor_deferred", False)) is True
    assert hb_res.gain is None
    assert dummy_est._last_estimate_cholmod_factor is None
    assert dummy_est._last_factor_snapshot is None

    # 5) B6: MKLPardisoFactor._base_diag 零漂移校验（即便经大阻尼来回切换）
    if mkl_pardiso.is_mkl_pardiso_available():
        A_small = csr_matrix(np.array([[1e-10, 0.0], [0.0, 1.0]], dtype=np.float64)).tocsc()
        ia, ja, a_vals, pat = mkl_pardiso.build_upper_csr_from_aat(A_small, damping=0.0)
        fac = mkl_pardiso.MKLPardisoFactor(2, ia, ja, upper_pattern=pat)
        try:
            fac.factorize_inplace(a_vals, aat_operand=A_small, damping=0.0)
            fac.update_damping_and_factorize(10.0)
            fac.update_damping_and_factorize(0.0)
            d_unreg = fac.unregularized_diagonal()
            assert d_unreg is not None
            assert abs(float(d_unreg[0]) - 1e-20) <= 1e-34
        finally:
            fac.close()

    # 6) B7: run_fast_bdr_screen_stage 缩行模式校验非删行权重漂移（改权时必须拒绝错配增量传播）
    assert "np.allclose(pw_arr[keep_prev_m], cw_arr" in inspect.getsource(se_bdr_engine.run_fast_bdr_screen_stage)

    # 7) B8/B9/B10: 悬空属性清除、流体写回门控、原生初始化锁与统计接口
    assert "self.multi_energy_measurements" not in inspect.getsource(
        multi_energy_se.MultiEnergyEstimatorMixin._estimate_multi_energy_with_bad_data_removal
    )
    assert "_suppress_write_back_depth" in inspect.getsource(fluid_se.FluidStateEstimator.estimate)
    assert hasattr(native_kernels, "_NATIVE_INIT_LOCK")
    assert isinstance(native_kernels.get_native_fallback_stats(), dict)


def test_phase_r5b_perf_and_p1_hardening_regressions() -> None:
    """回归单测：覆盖 Phase R5-B 向量化 ALM、SolveFactorSnapshot 弱引用、非升序 positions、array-only 防护与 MKL 护栏。"""
    import gc
    from scipy.sparse import csr_matrix
    from model.meas_model import Measurement, MeasurementTable
    from secore import mkl_pardiso, se_array_plan, se_math, se_result, se_wls_solver

    # 1) SolveFactorSnapshot 使用 weakref 防止 GC 后裸 id() ABA 错配
    H_tmp = csr_matrix(np.eye(3, dtype=np.float64))
    snap = se_wls_solver.make_factor_snapshot(H_tmp, "solver", "factor", is_unscaled_undamped=True)
    assert snap is not None and snap.matches(H_tmp)
    assert snap.h_ref is not None
    del H_tmp
    gc.collect()
    H_new = csr_matrix(np.eye(3, dtype=np.float64))
    assert not snap.matches(H_new)

    # 2) compute_equilibrated_alm_weights 零拷贝全向量化结果严格等价且有限
    H_alm = csr_matrix(
        np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 2.0, 0.0],
                [1.0, -1.0, 1.0],
                [0.0, 0.0, 0.5],
            ],
            dtype=np.float64,
        )
    )
    w_base = np.array([100.0, 100.0, 1e6, 50.0], dtype=np.float64)
    w_eq = se_math.compute_equilibrated_alm_weights(
        H_alm, w_base, np.array([2], dtype=np.intp), state_scales=np.array([1.0, 2.0, 0.5])
    )
    assert w_eq.shape == w_base.shape and np.all(np.isfinite(w_eq))
    assert w_eq[2] >= w_base[2]
    assert np.allclose(w_eq[[0, 1, 3]], w_base[[0, 1, 3]])

    # 3) mkl_pardiso 不放行 32 位 x86，且具备探测锁与非均匀对角阻尼方法
    assert not mkl_pardiso._is_x86_64_arch("i686")
    assert not mkl_pardiso._is_x86_64_arch("x86")
    assert mkl_pardiso._is_x86_64_arch("amd64")
    assert hasattr(mkl_pardiso, "_MKL_PROBE_LOCK")
    assert hasattr(mkl_pardiso.MKLPardisoFactor, "update_diagonal_damping_and_factorize")

    # 4) se_result._extract_table_columns_chunk 对非升序 positions 安全不越界
    from model.meas_model import measurement_table_from_measurements

    tbl = measurement_table_from_measurements(
        [
            Measurement(1, "m1", "ACNode", "n1", "V", 10.0, True, 1.0),
            Measurement(2, "m2", "ACNode", "n2", "V", 10.0, True, 1.01),
            Measurement(3, "m3", "ACNode", "n3", "V", 10.0, True, 1.02),
        ]
    )
    cols = se_result._extract_table_columns_chunk(
        tbl,
        np.array([2, 0], dtype=np.intp),
        estimated=np.array([1.0, 1.01, 1.02]),
        residual=np.array([0.0, 0.0, 0.0]),
        normalized=np.array([0.0, 0.0, 0.0]),
    )
    assert cols[0] == [3, 1]

    # 5) se_array_plan.partition_measurements_by_code 在 array-only（空 device_type）未知 code 时不越界
    tbl_ao = MeasurementTable(
        idx=np.array([1], dtype=np.int64),
        name=np.array([], dtype=object),
        device_type=np.array([], dtype=object),
        device_name=np.array([], dtype=object),
        meas_type=np.array([], dtype=object),
        weight=np.array([1.0], dtype=np.float64),
        valid=np.array([True], dtype=bool),
        value=np.array([1.0], dtype=np.float64),
        angle_mask=np.array([False], dtype=bool),
        device_type_code=np.array([999], dtype=np.int16),
        meas_type_code=np.array([1], dtype=np.int16),
        device_pos=np.array([0], dtype=np.int64),
        status_code=np.array([0], dtype=np.int8),
    )
    from model.meas_model import TableBackedMeasurementList

    parts = se_array_plan.partition_measurements_by_code(
        TableBackedMeasurementList(tbl_ao),
        {1: "ac"},
        side_by_device_type={"ACNode": "ac"},
        sides=("ac",),
    )
    assert parts.rows["ac"].size == 0

    # 6) 关键性能修复锚点存在性验证
    assert "_cached_pipe_flow_base" in inspect.getsource(fluid_se.FluidStateEstimator._pipe_flow_base)
    assert "pending_batch" in inspect.getsource(ac_se.ACStateEstimator._append_targeted_observability_pseudo)
    assert "sig_m = np.abs(df_dq) > 1.0e-14" not in inspect.getsource(
        fluid_se.FluidStateEstimator._jac_thermal_balance_plan
    )


def test_phase_r5c_deadcode_cleanup_and_base_consolidation_regressions() -> None:
    """回归单测：覆盖 Phase R5-C 死代码清零、重复导入清理与三路电侧基类上提验证。"""
    from secore import hybrid_se, se_electric_base, se_math

    # 1) _PackedMeasurementKeyCache 由 se_electric_base 单一承载，AC / DC 不再重复定义或残留未用导入
    assert hasattr(se_electric_base, "_PackedMeasurementKeyCache")
    assert "_PackedMeasurementKeyCache" not in ac_se.__dict__
    assert "_PackedMeasurementKeyCache" not in dc_se.__dict__

    # 2) 矩阵落盘、耗时统计与 materialize_measurements 全部由基类统一承载
    for m_name in (
        "_record_profile_time",
        "_write_sparse_triplet_file",
        "_sparse_triplets_from_matrix",
        "_sparse_matrix_stores_lower_triangle",
        "_dump_iteration_matrices",
        "materialize_measurements",
    ):
        assert getattr(ac_se.ACStateEstimator, m_name) is getattr(
            se_electric_base.BaseElectricStateEstimator, m_name
        )
        assert getattr(dc_se.DCStateEstimator, m_name) is getattr(
            se_electric_base.BaseElectricStateEstimator, m_name
        )
    assert (
        hybrid_electric_se.HybridElectricEstimatorMixin.materialize_measurements
        is se_electric_base.BaseElectricStateEstimator.materialize_measurements
    )

    # 3) 已清理的死方法/死常量不再存在
    assert not hasattr(se_math.CholmodAAtNormalEquationSolver, "solve_from_plan")
    assert not hasattr(multi_energy_se.MultiEnergyEstimatorMixin, "_run_fluid_estimators")
    assert not hasattr(hybrid_electric_se.HybridElectricEstimatorMixin, "_append_targeted_observability_pseudo")
    assert not hasattr(hybrid_electric_se.HybridElectricEstimatorMixin, "_targeted_side_specs_for_state")
    assert not hasattr(dc_se.DCStateEstimator, "_merge_active_plan_dict")
    assert not hasattr(hybrid_se.HybridStateEstimator, "_AC_MEASUREMENT_DEVICE_TYPES")


def test_r6a_aat_content_key_and_lower_triangular_superlu_observability(monkeypatch):
    """R6-A P0-1/P0-2: 验证 _aat_content_key 可用，且无 CHOLMOD 回退 SuperLU 遇严格下三角奇异阵不误判满秩。"""
    from scipy.sparse import csc_matrix, csr_matrix, tril
    from secore import se_math

    A = csc_matrix(np.eye(3))
    assert se_math.CholmodAAtNormalEquationSolver._aat_content_key(A) is None
    A._aat_assembly_version = 7
    assert se_math.CholmodAAtNormalEquationSolver._aat_content_key(A) == (id(A), 7)

    # 构造秩=1、状态数=2 的严格下三角奇异正规矩阵，模拟无 CHOLMOD 回退 SuperLU
    H = csr_matrix(np.array([[2.0, 2.0], [2.0, 2.0]], dtype=np.float64))
    G_lower = tril((H.T @ H).tocsc(), format="csc")
    monkeypatch.setattr(se_math, "CHOLMOD_CHOLESKY", None)
    rank, deficiency, _svals, _weak = se_math.observability_rank_details(
        H,
        2,
        normal_matrix=G_lower,
    )
    assert rank == 1
    assert deficiency == 1


def test_r6a_fluid_prefilter_rejects_unsupported_device_meas_combo(tmp_path):
    """R6-A P0-8: 流体预过滤必须拦截非法 (介质, 设备类型, 量测类型) 组合，避免 evaluate() 产出 NaN。"""
    from secore.fluid_se import FluidStateEstimator
    from tests.test_se_consistency import SE_PARAMS

    e_file = tmp_path / "gas_combo.e"
    m_file = tmp_path / "gas_combo.meas"
    e_file.write_text(
        "\n".join(
            [
                "<GasMedium>",
                "@ density temperature flow_factor",
                "# 0.72 293.15 1.0",
                "</GasMedium>",
                "<GasNode>",
                "@ idx name pressure run_stat",
                "# 1 gn1 4.0 1",
                "# 2 gn2 3.8 1",
                "</GasNode>",
                "<GasSource>",
                "@ idx name node control_type pressure_set flow_set run_stat",
                "# 1 gs1 1 PRESSURE 4.0 0.0 1",
                "</GasSource>",
                "<GasLoad>",
                "@ idx name node flow_set run_stat",
                "# 1 gl2 2 1.0 1",
                "</GasLoad>",
                "<GasPipe>",
                "@ idx name i_node j_node conductance run_stat",
                "# 1 gp12 1 2 5.0 1",
                "</GasPipe>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    m_file.write_text(
        "\n".join(
            [
                "<Measurement>",
                "@ idx name dev_type dev_name meas_type weight valid value status",
                "# 1 m1 GasNode gn1 PRESSURE 100.0 1 4.0 0",
                "# 2 m2 GasNode gn2 PRESSURE 100.0 1 3.8 0",
                "# 3 m3 GasPipe gp12 FLOW_FROM 25.0 1 1.0 0",
                "# 4 m_bad_node GasNode gn1 TEMPERATURE 25.0 1 20.0 0",
                "# 5 m_bad_pipe GasPipe gp12 T_FROM 25.0 1 20.0 0",
                "# 6 m_bad_src GasSource gs1 HEAT 25.0 1 10.0 0",
                "</Measurement>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    from model.gas_model import load_gas_network_from_e_file

    net = load_gas_network_from_e_file(e_file)
    est = FluidStateEstimator(net, measurement_file=m_file, parameters=SE_PARAMS, flat_start=True)
    est.prepare()
    active_mt = {(str(m.device_type), str(m.meas_type)) for m in est.active_measurements}
    assert ("GasNode", "TEMPERATURE") not in active_mt
    assert ("GasPipe", "T_FROM") not in active_mt
    assert ("GasSource", "HEAT") not in active_mt
    x0 = est.initial_state()
    z_eval = est.evaluate(x0)
    assert np.all(np.isfinite(z_eval))


def test_r6a_hybrid_identify_bad_data_does_not_misclassify_electric_result():
    """R6-A P0-6: 含流体子网时，纯电侧 EstimateResult(measurement_plan_tables=None) 不可误判为多能耦合结果。"""
    from model.meas_model import EstimateResult, ObservabilityResult
    from secore.hybrid_electric_se import HybridElectricEstimatorMixin
    from tests.test_se_consistency import SE_PARAMS

    called = {"delegate": 0}

    class _DummyDelegate:
        def identify_bad_data(self, res, thr):
            called["delegate"] += 1
            return [], np.zeros_like(res.residual)

    class _DummyHybrid(HybridElectricEstimatorMixin):
        pass

    obj = _DummyHybrid()
    obj.profile_enabled = False
    obj.fluid_estimators = {"heat": object()}
    obj.multi_energy_state_count = 10
    obj.n_state = 4
    obj.multi_energy_estimate_result = None
    obj.params = SE_PARAMS
    obj._delegate = lambda: _DummyDelegate()

    elec_res = EstimateResult(
        converged=True,
        iterations=1,
        objective=0.0,
        max_correction=0.0,
        residual_inf=0.0,
        x=np.zeros(4, dtype=np.float64),
        z_est=np.zeros(4, dtype=np.float64),
        residual=np.zeros(4, dtype=np.float64),
        H=None,
        gain=None,
        measurements=[],
        observability=ObservabilityResult(True, 4, 4, 0, np.ones(4), [], [], []),
        measurement_plan_tables=None,
    )
    bad_items, norm = obj.identify_bad_data(elec_res, 3.0)
    assert called["delegate"] == 1
    assert bad_items == []
    assert norm.size == 4


def test_r6b_se_math_zero_filter_lower_inv_and_2d_rhs():
    """R6-B P1-4/P1-5/P1-6: 孤岛检测滤显式 0.0、下三角 gain 回退对称求逆、No-CHOLMOD 支持 2D 多右端。"""
    from scipy.sparse import csc_matrix, csr_matrix
    from secore import se_math

    # 1) 固定稀疏模式下显式 0.0 不应把两个电压/相角孤岛误合并
    H_v = csr_matrix(
        (
            np.array([1.0, 1.0, 0.0, 1.0, 1.0], dtype=np.float64),
            np.array([0, 1, 2, 2, 3], dtype=np.int32),
            np.array([0, 3, 5], dtype=np.int32),
        ),
        shape=(2, 4),
    )
    islands_v = se_math.unanchored_voltage_island_state_indices(H_v, [0, 1, 2, 3], [0])
    assert islands_v == [2]

    H_a = csr_matrix(
        (
            np.array([1.0, -1.0, 0.0, 1.0, -1.0], dtype=np.float64),
            np.array([0, 1, 2, 2, 3], dtype=np.int32),
            np.array([0, 3, 5], dtype=np.int32),
        ),
        shape=(2, 4),
    )
    islands_a = se_math.unanchored_angle_state_indices(H_a, [0, 1, 2, 3], tol=1e-12)
    assert len(islands_a) == 2

    # 2) 下三角非正定对称阵回退 np.linalg.inv 前必须补全上三角
    G_sym = np.array([[1.0, 2.0], [2.0, 1.0]], dtype=np.float64)
    G_low = np.tril(G_sym)
    G_inv = se_math.inverse_gain_for_bad_data(G_low, dense_state_limit=100)
    assert np.allclose(G_inv @ G_sym, np.eye(2), atol=1e-10)

    # 3) _solve_normal_equations_no_cholmod 2D 多右端均衡微岭广播
    n_big = 210
    G_sp = csc_matrix(np.eye(n_big, dtype=np.float64))
    G_sp[0, 0] = 0.0  # 迫使直接 SuperLU 奇异进入均衡微岭分支
    rhs_2d = np.ones((n_big, 2), dtype=np.float64)
    sol_2d, _ = se_math._solve_normal_equations_no_cholmod(G_sp, rhs_2d, return_factor_diag=False)
    assert sol_2d.shape == (n_big, 2)
    assert np.all(np.isfinite(sol_2d))


def test_r6b_wls_empty_dx_guard_and_seresult_summary_no_double_deduct():
    """R6-B P1-8/P1-11: 空解不误判 solved_ok 且保留 LM 解；SEResult summary 不双重扣除已删坏数据且防旧 row_pos 错位。"""
    from model.meas_model import (
        MEAS_STATUS_NORMAL,
        BadDataItem,
        EstimateResult,
        Measurement,
        MeasurementTable,
        MeasurementTableView,
        ObservabilityResult,
    )
    from scipy.sparse import csc_matrix
    from secore.se_result import build_seresult_full_from_table, build_seresult_summary_from_table
    from secore.se_wls_solver import solve_aat_with_lm_guard

    class _FakeSolver:
        _active_backend = "fallback"
        _last_spd_backend_failed = True
        last_linear_factor = None

        def solve(self, A, rhs, **kw):
            if float(kw.get("damping", 0.0)) == 0.0:
                return np.empty(0, dtype=np.float64), None
            return np.full(int(A.shape[0]), 0.25, dtype=np.float64), None

    A = csc_matrix(np.eye(3, dtype=np.float64))
    dx, _, damp, ok, undamp_fail, used_guard = solve_aat_with_lm_guard(
        _FakeSolver(),
        A,
        np.ones(3, dtype=np.float64),
        step_damping=0.0,
        n_state=3,
        auto_scale=False,
        needs_lm_guard_fn=lambda v, strict_step=True: False,
        lm_guard_ladder=(1e-3,),
    )
    assert ok is True
    assert used_guard is True
    assert undamp_fail is True
    assert damp == 1e-3
    assert dx.size == 3 and np.allclose(dx, 0.25)

    # SEResult: 切片表仅剩 idx=[10, 20]，但传入已删坏数据 idx=99 (旧 row_pos=0)
    tbl = MeasurementTable(
        idx=np.array([10, 20], dtype=np.int64),
        name=np.array(["m10", "m20"], dtype=object),
        device_type=np.array(["ACNode", "ACNode"], dtype=object),
        device_name=np.array(["n1", "n2"], dtype=object),
        meas_type=np.array(["V", "V"], dtype=object),
        weight=np.array([100.0, 100.0], dtype=np.float64),
        valid=np.array([True, True], dtype=bool),
        value=np.array([1.0, 1.0], dtype=np.float64),
        device_type_code=np.array([1, 1], dtype=np.int16),
        angle_mask=np.array([False, False], dtype=bool),
        status_code=np.array([MEAS_STATUS_NORMAL, MEAS_STATUS_NORMAL], dtype=np.int16),
    )
    res = EstimateResult(
        converged=True,
        iterations=2,
        objective=0.0,
        max_correction=0.0,
        residual_inf=0.0,
        x=np.ones(2, dtype=np.float64),
        z_est=np.ones(2, dtype=np.float64),
        residual=np.zeros(2, dtype=np.float64),
        H=None,
        gain=None,
        measurements=[],
        observability=ObservabilityResult(True, 2, 2, 2, 0, np.ones(2), []),
        measurement_table=tbl,
    )
    stale_bad = [
        BadDataItem(
            measurement=Measurement(99, "m99", "ACNode", "n9", "V", 100.0, False, 9.9),
            residual=8.9,
            normalized_residual=50.0,
            estimated_value=1.0,
            measured_value=9.9,
            row_pos=0,
        )
    ]
    sr_sum = build_seresult_summary_from_table(res, bad_items=stale_bad)
    sr_full = build_seresult_full_from_table(res, bad_items=stale_bad, normalized_residual=np.zeros(2))
    assert sr_sum.statistics.normal_measurement_count == 2
    assert sr_full.statistics.normal_measurement_count == 2
    assert len(sr_full.normal_measurements) == 2
    assert sr_full.bad_data.rows[0].idx == 99


def test_r6b_prefilter_none_mt_code_and_nonneg_bounds_and_base_sig():
    """R6-B P1-10/P1-19: prefilter 支持 meas_type_code=None、非负下限不放开负区、基类签名兼容 is_multi_energy。"""
    from model.meas_model import MEAS_STATUS_NORMAL, MeasurementTable
    from secore.meas_prefilter import check_device_bounds_violation, prefilter_electric_measurements
    from secore.se_electric_base import BaseElectricStateEstimator
    from tests.test_se_consistency import SE_PARAMS

    # 非负下限 [0, 10] 不放开负区间，且拦截 NaN
    viol = check_device_bounds_violation(
        np.array([-2.0, 0.5, np.nan, 25.0], dtype=np.float64),
        lower=np.zeros(4, dtype=np.float64),
        upper=np.full(4, 10.0, dtype=np.float64),
        factor=2.0,
    )
    assert viol.tolist() == [True, False, True, True]

    # meas_type_code=None 不抛 TypeError
    tbl = MeasurementTable(
        idx=np.array([1], dtype=np.int64),
        name=np.array(["m1"], dtype=object),
        device_type=np.array(["ACNode"], dtype=object),
        device_name=np.array(["n1"], dtype=object),
        meas_type=np.array(["V"], dtype=object),
        weight=np.array([100.0], dtype=np.float64),
        valid=np.array([True], dtype=bool),
        value=np.array([1.0], dtype=np.float64),
        device_type_code=np.array([1], dtype=np.int16),
        angle_mask=np.array([False], dtype=bool),
        status_code=np.array([MEAS_STATUS_NORMAL], dtype=np.int16),
        meas_type_code=None,
    )
    inv, _rsn = prefilter_electric_measurements(tbl, params=SE_PARAMS)
    assert inv.size == 1

    # 基类 _bad_data_protected_mask 接受 is_multi_energy 关键字参数
    base_obj = BaseElectricStateEstimator()
    prot = base_obj._bad_data_protected_mask(tbl, is_multi_energy=True)
    assert prot.size == 1


def test_r6c_electric_base_uplift_and_dead_code_cleanup():
    """R6-C: 验证 32 个电侧完全等价方法已统一上提至 BaseElectricStateEstimator，死代码已清除。"""
    from secore import se_electric_base

    for m_name in (
        "_state_meta_arrays_ref",
        "_build_state_meta",
        "state_meta",
        "state_labels",
        "_warn_missing_required_active_measurements",
        "_active_measurement_table_ref",
        "_active_measurement_count",
        "_measurement_count",
        "_active_measurement_plan_table",
        "_active_measurement_plan_tables_ref",
        "_measurement_plan_tables_are_active",
        "_common_measurement_plan_table",
        "_measurement_plan_tables_for",
        "_slice_measurement_plan_tables",
        "_observability_cache_allowed",
        "_aat_normal_solver_enabled",
        "_observability_matrix_cache_for",
        "_restore_active_lower_normal_plan_from_observability_cache",
        "_uniform_weight",
        "_measurement_residual",
        "_weighted_objective",
        "jacobian",
        "_measurement_key_array_from_cache",
        "_set_active_key_caches",
        "_set_active_key_caches_from_array",
        "_append_active_measurement_key_array_cache",
        "_active_measurement_key",
        "_active_measurement_key_array",
        "_active_measurement_key_array_for_type",
        "_active_key_array_from_arrays",
        "_active_measurement_key_array_ref",
        "_active_measurement_key_sorted_array_ref",
        "_active_measurement_key_set_ref",
        "_active_measurement_key_membership",
        "_next_measurement_idx",
    ):
        base_raw = se_electric_base.BaseElectricStateEstimator.__dict__[m_name]
        assert m_name not in ac_se.ACStateEstimator.__dict__, f"AC 重复定义了 {m_name}"
        assert m_name not in dc_se.DCStateEstimator.__dict__, f"DC 重复定义了 {m_name}"
        assert base_raw is not None

    for m_hyb in (
        "_record_profile_time",
        "_uniform_weight",
        "_observability_matrix_cache_for",
        "_weighted_objective",
        "_measurement_residual",
        "jacobian",
    ):
        assert getattr(hybrid_electric_se.HybridElectricEstimatorMixin, m_hyb) is getattr(
            se_electric_base.BaseElectricStateEstimator, m_hyb
        )

    assert not hasattr(se_bdr_engine, "select_post_bdr_re_inclusion_candidates")
    assert not hasattr(se_bdr_engine, "validate_post_bdr_re_inclusion")
    assert not hasattr(hybrid_electric_se, "_array_device")
    assert hasattr(fluid_se.FluidStateEstimator, "passive_flow_damping_floor")


def test_phase_r7_p0_p1_and_consolidation_regressions() -> None:
    """回归单测：覆盖 Phase R7-A/B/C 全部核心 P0/P1 修复与公共 BDR 引擎整合。"""
    import types
    from scipy.sparse import csr_matrix, tril
    from model.meas_model import EstimateResult, MEAS_STATUS_NORMAL, MeasurementTable
    from model.meas_type import DEVICE_TYPE_ACNode, MEAS_TYPE_V
    from secore import (
        ac_se,
        dc_se,
        fluid_se,
        hybrid_electric_se,
        meas_prefilter,
        multi_energy_se,
        se_bdr_engine,
        se_electric_base,
        se_math,
    )

    # 1) P0-E1: install_measurement_runtime 不得将 _real_voltage_seed_cache 置 None
    src_inst = inspect.getsource(hybrid_electric_se.HybridElectricEstimatorMixin.install_measurement_runtime)
    assert "_invalidate_real_voltage_seed_cache()" in src_inst
    assert "_real_voltage_seed_cache = None" not in src_inst

    # 2) P0-E2: Hybrid 换流器伪量测按 _dc_node_pos_for_idx/_ac_node_pos_for_idx 索引先验并读 _node_voltage_by_pos
    src_hp = inspect.getsource(hybrid_electric_se.HybridElectricEstimatorMixin._add_hybrid_pseudo_measurements)
    assert "_dc_node_pos_for_idx(" in src_hp
    assert "_ac_node_pos_for_idx(" in src_hp
    assert "_node_voltage_by_pos" in src_hp
    assert 'self._dc_sub_estimator, "file_voltage"' not in src_hp

    # 3) P0-E4: 统一有效电压盒下界 _effective_voltage_min 取 max(voltage_floor, voltage_min)
    dummy_base = types.SimpleNamespace(voltage_floor=0.1, voltage_min=0.55)
    assert se_electric_base.BaseElectricStateEstimator._effective_voltage_min(dummy_base) == 0.55
    dummy_base2 = types.SimpleNamespace(voltage_floor=0.3, voltage_min=0.1)
    assert se_electric_base.BaseElectricStateEstimator._effective_voltage_min(dummy_base2) == 0.3

    # 4) P0-E6: 超高权量测 (w=1e14, |r|=1e-6 -> |r|*sqrt(w)=10 > 3) 不得被旧 |r|/sqrt(1e-12)=1.0 快退漏报
    H_hi = csr_matrix(np.array([[1.0], [1.0], [1.0]], dtype=np.float64))
    tbl_hi = MeasurementTable(
        idx=np.array([1, 2, 3], dtype=np.int64),
        name=np.array(["m1", "m2", "m3"], dtype=object),
        device_type=np.array(["ACNode", "ACNode", "ACNode"], dtype=object),
        device_name=np.array(["B1", "B1", "B1"], dtype=object),
        meas_type=np.array(["V", "V", "V"], dtype=object),
        device_type_code=np.full(3, DEVICE_TYPE_ACNode, dtype=np.int16),
        meas_type_code=np.full(3, MEAS_TYPE_V, dtype=np.int16),
        device_pos=np.zeros(3, dtype=np.int64),
        weight=np.array([1.0e14, 1.0e14, 1.0e14], dtype=np.float64),
        valid=np.ones(3, dtype=bool),
        value=np.array([1.0 + 1e-6, 1.0, 1.0], dtype=np.float64),
        angle_mask=np.zeros(3, dtype=bool),
        status_code=np.full(3, MEAS_STATUS_NORMAL, dtype=np.int8),
    )
    res_hi = EstimateResult(
        converged=True,
        iterations=1,
        objective=0.5e2,
        max_correction=0.0,
        residual_inf=1.0e-6,
        x=np.array([1.0], dtype=np.float64),
        z_est=np.array([1.0, 1.0, 1.0], dtype=np.float64),
        residual=np.array([1.0e-6, 0.0, 0.0], dtype=np.float64),
        H=H_hi,
        gain=None,
        measurements=[],
        observability=None,
        measurement_plan_tables={"common": types.SimpleNamespace(table=tbl_hi)},
    )
    dummy_est_hi = types.SimpleNamespace(
        profile_enabled=False,
        params=types.SimpleNamespace(bad_threshold=3.0),
        n_state=1,
        _common_measurement_plan_table=lambda pts: pts["common"],
        _bad_data_protected_mask=lambda t: np.zeros(len(t.idx), dtype=bool),
        _record_profile_time=lambda *a, **k: None,
        _adaptive_bad_threshold_for_result=lambda *a, **k: (3.0, None),
        measurement_device_names=lambda *a, **k: {},
    )
    bad_hi, norm_hi = se_bdr_engine.run_electric_identify_bad_data(
        dummy_est_hi,
        res_hi,
        threshold=3.0,
        apply_envelope_fn=lambda *a, **k: None,
    )
    assert len(bad_hi) >= 1 and float(norm_hi[0]) > 3.0

    # 5) P0-F1: multi_energy_se 使用 gas_electric_direction / hydrogen_electric_direction 而非不存在的 coupling.direction
    src_me_dir = inspect.getsource(multi_energy_se.MultiEnergyEstimatorMixin._build_multi_energy_coupling_results)
    assert 'getattr(coupling, "direction"' not in src_me_dir
    assert "gas_electric_direction" in src_me_dir
    assert "hydrogen_electric_direction" in src_me_dir

    # 5b) P0-F2/F3/F4: fluid_se 压力源组灵敏度对齐 allocate_limited_residual、HeatExchanger 零流短路、势能触底导数置零
    src_fl_eval = inspect.getsource(fluid_se.FluidStateEstimator._heat_exchanger_state)
    assert "primary_mass <= 1e-9 or secondary_mass <= 1e-9" in src_fl_eval
    src_fl_jac = inspect.getsource(fluid_se.FluidStateEstimator.jacobian_sparse)
    assert "potential > 1e-12" in src_fl_jac

    # 6) P0-M1: run_initial_robust_warmup_stage 原地改写时清空 result.gain 并回调 invalidate_factor_fn
    src_warm = inspect.getsource(se_bdr_engine.run_initial_robust_warmup_stage)
    assert "result.gain = None" in src_warm
    assert "invalidate_factor_fn()" in src_warm

    # 7) P0-M2: build_normal_equations(..., normal_assembly_plan=plan, triangular="lower") 必须返回严格下三角
    H_t = csr_matrix(np.array([[1.0, 2.0, 0.0], [0.0, 3.0, 4.0], [5.0, 0.0, 6.0]], dtype=np.float64))
    plan_t = se_math.NormalEquationAssemblyPlan.from_jacobian(H_t)
    g_low, _ = se_math.build_normal_equations(
        H_t,
        np.ones(3, dtype=np.float64),
        np.array([1.0, 2.0, 3.0], dtype=np.float64),
        dense_gain_limit=0,
        normal_assembly_plan=plan_t,
        triangular="lower",
    )
    assert np.allclose((g_low - tril(g_low)).toarray(), 0.0)

    # 8) P1-M6: NielsenTrustRegionController 非下降步 (rho=nan, actual_drop<=0) 必须触发退避升阻尼
    ctrl = se_math.NielsenTrustRegionController()
    ctrl.bounce_floor = 0.0
    new_lam, rho_out = ctrl.update(
        damping=1.0,
        rhs=np.array([1.0, 0.0]),
        dx=np.array([-1.0, 0.0]),  # pred_drop <= 0 -> rho = nan
        actual_drop=0.0,
        step_scale=0.6,
        min_damping=0.0,
        max_damping=100.0,
    )
    assert new_lam >= 1.5 and rho_out <= 0.0

    # 9) P1-M4 & P1-M10: Schweppe-GM 对 NaN 残差归零降权；check_device_bounds_violation 检查 NaN 与 lo==0 负值
    w_gm, changed_gm = se_math.compute_schweppe_gm_weights(
        H_hi,
        np.array([np.nan, 0.0, 0.0], dtype=np.float64),
        np.array([100.0, 100.0, 100.0], dtype=np.float64),
        np.ones(3, dtype=bool),
        huber_k=3.0,
    )
    assert changed_gm and w_gm[0] == 0.0 and w_gm[1] == 100.0
    viol = meas_prefilter.check_device_bounds_violation(
        np.array([np.nan, -10.0, 5.0], dtype=np.float64),
        lower=np.array([np.nan, 0.0, 0.0], dtype=np.float64),
        upper=np.array([10.0, np.nan, np.nan], dtype=np.float64),
        factor=3.0,
    )
    assert viol.tolist() == [True, True, False]

    # 10) R7-C: 电气三路公共 BDR 因子刷新 / 奇异性判定 / 运行时快照统一委托至 se_bdr_engine
    for cls_m in (
        ac_se.ACStateEstimator._estimate_with_bad_data_removal_impl,
        dc_se.DCStateEstimator._estimate_with_bad_data_removal_impl,
        hybrid_electric_se.HybridElectricEstimatorMixin._estimate_hybrid_with_bad_data_removal_impl,
    ):
        src_bdr = inspect.getsource(cls_m)
        assert "refresh_electric_bdr_exact_factor(" in src_bdr
        assert "check_electric_removal_singularity(" in src_bdr
        assert "snapshot_electric_bdr_runtime(" in src_bdr
        assert "restore_electric_bdr_runtime(" in src_bdr


def test_phase_r8_p0_p1_fixes_and_consolidation_regressions():
    """R8-A/B/C 综合回归单测：阻尼因子隔离、超高权方差地板、空候选防崩、顺流淹没守恒、原生回退、热网温标、结果一致性与电侧基类收口。"""
    import inspect
    from types import SimpleNamespace
    from scipy.sparse import csc_matrix, csr_matrix
    from model.meas_model import (
        MEAS_STATUS_INVALID,
        MEAS_STATUS_NORMAL,
        BadDataItem,
        EstimateResult,
        MeasurementTable,
        MeasurementTableView,
        ObservabilityResult,
    )
    from secore import (
        ac_se,
        dc_se,
        fluid_se,
        meas_prefilter,
        native_kernels,
        se_array_plan,
        se_bdr_engine,
        se_electric_base,
        se_math,
        se_result,
    )

    # 1) R8-A P0-M1: CholmodAAtNormalEquationSolver 阻尼态因子不得伪装为无阻尼精确因子
    aat = se_math.CholmodAAtNormalEquationSolver(assume_fixed_pattern=False)
    A_sp = csc_matrix(np.eye(4, dtype=np.float64) * 2.0)
    sol_d, _ = aat.solve(A_sp, np.ones(4, dtype=np.float64), damping=0.5, auto_scale=False)
    assert np.all(np.isfinite(sol_d))
    assert aat._last_factor_damped is True
    assert aat.last_cholmod_factor is None
    assert aat.last_linear_factor is None
    assert aat.solve_with_cached_factor(np.ones(4, dtype=np.float64)) is None
    sol_u, _ = aat.solve(A_sp, np.ones(4, dtype=np.float64), damping=0.0, auto_scale=False)
    assert np.allclose(sol_u, 0.25, atol=1e-10)
    assert aat._last_factor_damped is False

    # 2) R8-A P0-M2: native_kernels assemble_aat_upper_csr_cached 返回 False (pattern_miss) 必须返回 None，严禁跌落旧核
    old_called = {"flag": False}
    fake_mod = SimpleNamespace(
        assemble_aat_upper_csr_cached=lambda *args: False,
        assemble_aat_upper_csr=lambda *args: (old_called.__setitem__("flag", True) or True),
    )
    orig_mod = native_kernels._NATIVE_MOD
    orig_avail = native_kernels.is_native_kernels_available
    try:
        native_kernels._NATIVE_MOD = fake_mod
        native_kernels.is_native_kernels_available = lambda: True
        ia = np.array([0, 1, 2, 3, 4], dtype=np.int32)
        ja = np.array([0, 1, 2, 3], dtype=np.int32)
        tmap = (
            np.array([0, 1, 2, 3, 4], dtype=np.int64),
            np.array([0, 1, 2, 3], dtype=np.int32),
            np.array([0, 1, 2, 3], dtype=np.int64),
            True,
        )
        out_native = native_kernels.assemble_aat_upper_csr_native(A_sp, ia, ja, transpose_map=tmap)
        assert out_native is None
        assert old_called["flag"] is False
    finally:
        native_kernels._NATIVE_MOD = orig_mod
        native_kernels.is_native_kernels_available = orig_avail

    # 3) R8-B P1: 超高权重 (w=1e14) 下 _strict_upper_bound_bad_data_cert 使用无量纲地板，不漏报强粗差
    w_hi = np.array([1.0e14, 1.0, 1.0], dtype=np.float64)
    r_hi = np.array([1.0e-5, 0.0, 0.0], dtype=np.float64)  # sqrt(w)*|r| = 100 sigma!
    H_hi = csr_matrix(np.eye(3, dtype=np.float64))
    status_ub, _rows_ub, _scores_ub = se_math._strict_upper_bound_bad_data_cert(
        r_hi,
        H_hi,
        w_hi,
        None,
        None,
        3.0,
    )
    assert status_ub != "fast_clean"

    # 4) R8-B P1: observability_rank_details 全负对角阵不传播 NaN，正确判缺秩
    G_neg = csc_matrix(-np.eye(3, dtype=np.float64))
    rk_neg, def_neg, _, _ = se_math.observability_rank_details(H_hi, 3, normal_matrix=G_neg)
    assert np.isfinite(rk_neg) and def_neg >= 0

    # 5) R8-B P1: _filter_advective_downstream_swamping 不得将下游独立 500x 巨型粗差误豁免
    fake_net = SimpleNamespace(
        steam=True,
        thermal=False,
        nodes=[object(), object(), object()],
        edge_i=np.array([0, 1], dtype=np.int64),
        edge_j=np.array([1, 2], dtype=np.int64),
        source_node_pos=np.array([0], dtype=np.int64),
    )
    fake_fse = object.__new__(fluid_se.FluidStateEstimator)
    fake_fse.network = fake_net
    fake_fse.state_count = 6
    fake_fse.base_enthalpy = 3
    fake_fse.base_supply_temperature = 3
    fake_fse._flow_state_arrays = lambda xv, need_derivative=False: (
        np.ones(3, dtype=np.float64),
        np.array([10.0, 10.0], dtype=np.float64),
        None,
    )
    # 节点 1（上游）残差 +1.0 (ratio=10)，节点 2（下游）独立巨型粗差 +500.0 (ratio=9)
    H_adv = csr_matrix(
        (
            np.array([1.0, 1.0], dtype=np.float64),
            np.array([4, 5], dtype=np.int32),
            np.array([0, 1, 2], dtype=np.int32),
        ),
        shape=(2, 6),
    )
    kept_adv = fake_fse._filter_advective_downstream_swamping(
        cand_rows=[0, 1],
        cand_ratios=[10.0, 9.0],
        H_csr=H_adv,
        x_sub=np.ones(6, dtype=np.float64),
        residual=np.array([1.0, 500.0], dtype=np.float64),
    )
    assert kept_adv == [0, 1]

    # 6) R8-B P1: append_active_measurement_view 过滤 +inf 权重
    base_tbl = MeasurementTable(
        idx=np.array([1], dtype=np.int64),
        name=np.array(["m1"], dtype=object),
        device_type=np.array(["ACNode"], dtype=object),
        device_name=np.array(["B1"], dtype=object),
        meas_type=np.array(["V"], dtype=object),
        weight=np.array([100.0], dtype=np.float64),
        valid=np.array([True], dtype=bool),
        value=np.array([1.0], dtype=np.float64),
        device_type_code=np.array([1], dtype=np.int16),
        angle_mask=np.array([False], dtype=bool),
        status_code=np.array([MEAS_STATUS_NORMAL], dtype=np.int8),
    )
    view0 = se_array_plan.build_active_measurement_view(MeasurementTableView(base_tbl, normalized=True))
    add_tbl = MeasurementTable(
        idx=np.array([2, 3], dtype=np.int64),
        name=np.array(["m2", "m3"], dtype=object),
        device_type=np.array(["ACNode", "ACNode"], dtype=object),
        device_name=np.array(["B2", "B3"], dtype=object),
        meas_type=np.array(["V", "V"], dtype=object),
        weight=np.array([np.inf, 50.0], dtype=np.float64),
        valid=np.array([True, True], dtype=bool),
        value=np.array([1.0, 1.0], dtype=np.float64),
        device_type_code=np.array([1, 1], dtype=np.int16),
        angle_mask=np.array([False, False], dtype=bool),
        status_code=np.array([MEAS_STATUS_NORMAL, MEAS_STATUS_NORMAL], dtype=np.int8),
    )
    view1 = se_array_plan.append_active_measurement_view(view0, MeasurementTableView(add_tbl, normalized=True))
    assert np.all(np.isfinite(view1.weight)) and view1.table.idx.tolist() == [1, 3]

    # 7) R8-B P1: se_result 缺失 device_type_code 防越界、非 NORMAL 状态不误标 zero weight、bad_data_count 与表长对齐
    t_empty_dt = MeasurementTable(
        idx=np.array([1, 2], dtype=np.int64),
        name=np.array(["m1", "m2"], dtype=object),
        device_type=np.array([], dtype=object),
        device_name=np.array(["n1", "n2"], dtype=object),
        meas_type=np.array(["V", "V"], dtype=object),
        weight=np.array([10.0, 10.0], dtype=np.float64),
        valid=np.array([True, True], dtype=bool),
        value=np.array([1.0, 1.0], dtype=np.float64),
        device_type_code=np.array([], dtype=np.int16),
        angle_mask=np.array([False, False], dtype=bool),
        status_code=np.array([MEAS_STATUS_NORMAL, MEAS_STATUS_INVALID], dtype=np.int8),
    )
    row_safe = se_result.SEResult.MeasurementRow.from_table_row(t_empty_dt, 0)
    assert row_safe.device_type == ""
    pf_rs = se_result._resolve_table_prefilter_reasons(t_empty_dt, np.array([1], dtype=np.intp))
    assert pf_rs == ["invalid"]
    rows_short_r = se_result._measurement_rows_from_table(
        t_empty_dt, np.array([0, 1], dtype=np.intp), reasons=["only_one"]
    )
    assert len(rows_short_r) == 2 and rows_short_r[0].reason == "only_one" and rows_short_r[1].reason == ""
    res_bad = EstimateResult(
        converged=True,
        iterations=1,
        objective=0.0,
        max_correction=0.0,
        residual_inf=0.0,
        x=np.ones(2, dtype=np.float64),
        z_est=np.ones(2, dtype=np.float64),
        residual=np.zeros(2, dtype=np.float64),
        H=None,
        gain=None,
        measurements=[],
        observability=ObservabilityResult(True, 2, 2, 2, 0, np.ones(2), []),
        measurement_table=base_tbl,
    )
    oob_bad = BadDataItem(measurement=None, residual=1.0, normalized_residual=5.0, estimated_value=0.0, measured_value=1.0, row_pos=999)
    sr_bad = se_result.build_seresult_full_from_table(res_bad, bad_items=[oob_bad], normalized_residual=np.zeros(1))
    assert sr_bad.statistics.bad_data_count == len(sr_bad.bad_data) == 0

    # 8) R8-C: AC/DC 收口继承 BaseElectricStateEstimator._real_voltage_observed_solver_pos_mask 与 _rank_restoring_candidate_measurements
    assert ac_se.ACStateEstimator._real_voltage_observed_solver_pos_mask is se_electric_base.BaseElectricStateEstimator._real_voltage_observed_solver_pos_mask
    assert dc_se.DCStateEstimator._real_voltage_observed_solver_pos_mask is se_electric_base.BaseElectricStateEstimator._real_voltage_observed_solver_pos_mask
    assert ac_se.ACStateEstimator._rank_restoring_candidate_measurements is se_electric_base.BaseElectricStateEstimator._rank_restoring_candidate_measurements
    assert dc_se.DCStateEstimator._rank_restoring_candidate_measurements is se_electric_base.BaseElectricStateEstimator._rank_restoring_candidate_measurements
    # 确认终末下三角补齐与掩码防错位修复存在于 AC/DC estimate 源码中
    for est_fn in (ac_se.ACStateEstimator.estimate, dc_se.DCStateEstimator.estimate):
        src_est = inspect.getsource(est_fn)
        assert "assume_fixed_weights=active_measurement_run and not weight_masked" in src_est
        assert "if final_diagnostics and lower_normal_plan is not None and gain is not None:" in src_est


def test_round5_aba_identity_key_pardiso_diag_damping_and_plbfgs_inplace(monkeypatch) -> None:
    """验证第五轮优化：
    1) ObjIdentityKey 与 _last_bad_data_cache 弱引用在对象销毁后拒绝 ABA 同地址复用幽灵命中；
    2) build_upper_csr_from_aat 原位对角阻尼与显式 SP_EYE 逐位等价且跨阻尼复用 last_sub；
    3) PreconditionedLBFGS.compute_direction 单缓冲原地递推结果精确且不污染输入梯度；
    4) AC / DC 统一继承 BaseElectricStateEstimator 的公共运行时安装、种子行提取与坏数据辨识。
    """
    import gc
    from scipy.sparse import csc_matrix, csr_matrix, eye
    from secore import ac_se, dc_se, mkl_pardiso, se_bdr_engine, se_electric_base, se_math, se_wls_solver

    # 1) ObjIdentityKey 防 ABA 地址复用
    mat_tmp = csr_matrix(np.eye(3))
    old_addr = id(mat_tmp)
    key_tmp = se_math.obj_id_key(mat_tmp)
    assert key_tmp == old_addr
    assert old_addr == key_tmp
    assert se_bdr_engine.extract_bound_factor((key_tmp, "fac_ok"), mat_tmp) == "fac_ok"
    del mat_tmp
    gc.collect()
    assert not (key_tmp == old_addr)
    assert not (old_addr == key_tmp)

    # 2) build_upper_csr_from_aat 纯 Python 路径原位对角加阻尼等价性
    monkeypatch.setattr(mkl_pardiso, "IS_NATIVE_KERNELS_AVAILABLE", lambda: False)
    rng = np.random.default_rng(20261209)
    A_full = csc_matrix(rng.standard_normal((12, 20)) * (rng.random((12, 20)) > 0.65))
    ia0, ja0, a0, pat = mkl_pardiso.build_upper_csr_from_aat(A_full, damping=0.0, cached_pattern=None)
    assert pat["has_full_diag"] is True
    # 构造删列+局部零行子集并对比 beta > 0 数值
    A_sub = A_full[:, :14].copy()
    A_sub.data[A_sub.indices == 3] = 0.0
    A_sub.eliminate_zeros()
    beta = 0.375
    ia1, ja1, a1, pat1 = mkl_pardiso.build_upper_csr_from_aat(A_sub, damping=beta, cached_pattern=pat)
    assert pat1 is pat and "last_sub" in pat1
    G_ref = (A_sub.tocsr() @ A_sub.T + eye(12, format="csr") * beta).tocsr()
    U_out = csr_matrix((a1, ja1, ia1), shape=(12, 12)).toarray()
    assert np.allclose(U_out, np.triu(G_ref.toarray()), rtol=0.0, atol=1e-14)
    # 再次以不同 beta 调用应直接命中 last_sub 并精确更新对角阻尼
    ia2, ja2, a2, _ = mkl_pardiso.build_upper_csr_from_aat(A_sub, damping=1.25, cached_pattern=pat)
    G_ref2 = (A_sub.tocsr() @ A_sub.T + eye(12, format="csr") * 1.25).tocsr()
    assert np.allclose(csr_matrix((a2, ja2, ia2), shape=(12, 12)).toarray(), np.triu(G_ref2.toarray()), rtol=0.0, atol=1e-14)

    # 3) PreconditionedLBFGS.compute_direction 原地递推精度与输入不可变性
    lbfgs = se_wls_solver.PreconditionedLBFGS(memory=6)
    n_dim = 40
    mask = np.ones(n_dim, dtype=bool)
    mask[[2, 11, 27]] = False
    x_prev = np.zeros(n_dim)
    g_prev = rng.standard_normal(n_dim)
    lbfgs.observe(x_prev, g_prev, active_mask=mask)
    for k in range(1, 5):
        s_step = 0.1 * rng.standard_normal(n_dim)
        x_cur = x_prev + s_step
        g_cur = g_prev + 2.5 * s_step
        lbfgs.observe(x_cur, g_cur, active_mask=mask)
        x_prev, g_prev = x_cur, g_cur
    grad_in = rng.standard_normal(n_dim)
    grad_orig = grad_in.copy()
    dx_dir = lbfgs.compute_direction(grad_in, lambda q_vec: 0.5 * q_vec, active_mask=mask)
    # 与经典非原地参考递推逐位比对
    q_ref = np.where(mask, grad_orig, 0.0)
    m_hist = len(lbfgs._s)
    a_ref = [0.0] * m_hist
    for idx_i in range(m_hist - 1, -1, -1):
        a_ref[idx_i] = lbfgs._rho[idx_i] * float(np.dot(lbfgs._s[idx_i], q_ref))
        q_ref = q_ref - a_ref[idx_i] * lbfgs._y[idx_i]
    r_ref = np.where(mask, 0.5 * q_ref, 0.0)
    for idx_i in range(m_hist):
        b_i = lbfgs._rho[idx_i] * float(np.dot(lbfgs._y[idx_i], r_ref))
        r_ref = r_ref + lbfgs._s[idx_i] * (a_ref[idx_i] - b_i)
    dx_ref = -r_ref
    assert np.array_equal(grad_in, grad_orig)
    assert dx_dir is not None and dx_dir.shape == (n_dim,)
    assert np.allclose(dx_dir, dx_ref, rtol=0.0, atol=1e-14)
    assert np.all(dx_dir[~mask] == 0.0)
    assert float(np.dot(-grad_in, dx_dir)) > 0.0

    # 4) AC/DC 基类方法收口一致性
    for attr_name in ("install_measurement_runtime", "identify_bad_data", "_power_flow_seed_rows_from_arrays"):
        assert getattr(ac_se.ACStateEstimator, attr_name) is getattr(se_electric_base.BaseElectricStateEstimator, attr_name)
        assert getattr(dc_se.DCStateEstimator, attr_name) is getattr(se_electric_base.BaseElectricStateEstimator, attr_name)




















