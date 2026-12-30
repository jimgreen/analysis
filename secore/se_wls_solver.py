"""统一非线性加权最小二乘（WLS）求解骨架核心组件。

将跨 ac_se / dc_se / hybrid_electric_se / multi_energy_se / fluid_se 共享的
贴边积极集约化求解、约束感知 AAT 正规方程求解与分级 LM 护栏、标幺有利降幅信赖域
钳制与 Anderson 二阶外推验收收敛至单一真相源，实现“一处升级、全系生效”。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Sequence, Tuple
import weakref

import numpy as np

from model.meas_model import (
    EstimateResult,
    ObservabilityResult,
    enrich_observability_transparency,
)
from secore.se_math import (
    CholmodAAtNormalEquationSolver,
    NormalEquationSolver,
    detect_active_box_pinned_cols,
    full_normal_equation_from_lower,
    is_sparse_matrix,
    make_obj_cache_entry,
    mask_inactive_csr_rows,
    match_obj_cache_entry,
    projected_box_kkt_residual,
    scale_csr_transpose_to_csc_safe,
    solve_box_pinned_normal_equations,
    sparse_col_sq_sum,
    sparse_row_sq_sum,
)


@dataclass(frozen=True)
class SolveFactorSnapshot:
    """单次线性分解的强类型因子快照，用于杜绝隐式缩放/阻尼/原位复分解因子污染冻结步与 BDR 缓存。"""

    h_id: int
    solver: Any = None
    factor: Any = None
    is_unscaled_undamped: bool = False
    h_ref: Any = None
    factor_version: Optional[int] = None

    def matches(self, H: Any, *, require_unscaled_undamped: bool = True) -> bool:
        if H is None or self.factor is None:
            return False
        if self.h_ref is not None:
            if self.h_ref() is not H:
                return False
        elif int(self.h_id) != id(H):
            return False
        if require_unscaled_undamped and not self.is_unscaled_undamped:
            return False
        if bool(getattr(self.factor, "_closed", False)) or not bool(getattr(self.factor, "_factorized", True)):
            return False
        if self.factor_version is not None and getattr(self.factor, "_numeric_version", None) != self.factor_version:
            return False
        return True

    def get_factor(self, H: Any, *, require_unscaled_undamped: bool = True) -> Any:
        if not self.matches(H, require_unscaled_undamped=require_unscaled_undamped):
            return None
        return self.factor


def make_factor_snapshot(
    H: Any,
    solver: Any,
    factor: Any,
    *,
    is_unscaled_undamped: bool = True,
) -> Optional[SolveFactorSnapshot]:
    """构建强类型分解因子快照；若矩阵或因子为空则返回 ``None``。"""
    if H is None or factor is None:
        return None
    try:
        h_ref = weakref.ref(H)
    except TypeError:
        h_ref = None
    fac_ver = getattr(factor, "_numeric_version", None)
    return SolveFactorSnapshot(
        h_id=id(H),
        solver=solver,
        factor=factor,
        is_unscaled_undamped=bool(is_unscaled_undamped),
        h_ref=h_ref,
        factor_version=int(fac_ver) if fac_ver is not None else None,
    )


def align_constraint_col_mask(
    constraint_col_mask: Optional[np.ndarray],
    n_cols: int,
) -> Optional[np.ndarray]:
    """将约束感知 Marquardt 阻尼列掩码对齐至增广正规操作数 A 的实际列数（追加曲率列补 False）。"""
    if constraint_col_mask is None:
        return None
    n_c = int(n_cols)
    cur_n = int(constraint_col_mask.size)
    if cur_n == n_c:
        return constraint_col_mask
    if n_c > cur_n:
        return np.concatenate((constraint_col_mask, np.zeros(n_c - cur_n, dtype=bool)))
    return None


def solve_box_pinned_with_lm_guard(
    solve_operand: Any,
    solve_gain: Any,
    rhs: np.ndarray,
    pinned_cols: np.ndarray,
    *,
    step_damping: float,
    box_pin_cache: Dict[str, Any],
    needs_lm_guard_fn: Callable[[np.ndarray, bool], bool],
    constraint_col_mask: Optional[np.ndarray] = None,
    lm_guard_ladder: Sequence[float] = (1e-2, 1e-1, 1.0, 10.0),
    fallback_ladder: Sequence[float] = (1e-2, 1e-1, 1.0, 10.0),
    auto_scale: bool = True,
    accept_undamped_fn: Optional[Callable[[np.ndarray], bool]] = None,
    extra_v_csc: Any = None,
) -> Tuple[Optional[np.ndarray], bool, float, bool]:
    """统一贴边积极集子空间约化求解 + 约束感知阻尼透传 + 无阻尼过冲分级 LM 护栏 + 失败自动 LM 兜底。

    返回 ``(dx_pin, pin_ok, new_step_damping, used_lm_guard)``。
    """
    used_lm_guard = False
    cur_damp = float(step_damping)
    eff_cm = (
        align_constraint_col_mask(constraint_col_mask, int(solve_operand.shape[1]))
        if (auto_scale and solve_operand is not None and hasattr(solve_operand, "shape"))
        else None
    )
    dx_pin, pin_ok = solve_box_pinned_normal_equations(
        solve_operand,
        solve_gain,
        rhs,
        pinned_cols,
        damping=cur_damp,
        solver_cache=box_pin_cache,
        auto_scale=auto_scale,
        constraint_col_mask=eff_cm,
        extra_v_csc=extra_v_csc,
    )
    last_call_matched = bool(pin_ok)
    if pin_ok and cur_damp == 0.0 and needs_lm_guard_fn(dx_pin, strict_step=True):
        undamped_override_ok = accept_undamped_fn is not None and bool(accept_undamped_fn(dx_pin))
        if not undamped_override_ok:
            for beta_try in lm_guard_ladder:
                dx_lm, lm_ok = solve_box_pinned_normal_equations(
                    solve_operand,
                    solve_gain,
                    rhs,
                    pinned_cols,
                    damping=float(beta_try),
                    solver_cache=box_pin_cache,
                    auto_scale=auto_scale,
                    constraint_col_mask=eff_cm,
                    extra_v_csc=extra_v_csc,
                )
                if lm_ok:
                    dx_pin = dx_lm
                    cur_damp = float(beta_try)
                    used_lm_guard = True
                    last_call_matched = True
                    if not needs_lm_guard_fn(dx_pin, strict_step=False):
                        break
                else:
                    last_call_matched = False
    if not pin_ok:
        for beta_try in fallback_ladder:
            dx_lm, lm_ok = solve_box_pinned_normal_equations(
                solve_operand,
                solve_gain,
                rhs,
                pinned_cols,
                damping=float(beta_try),
                solver_cache=box_pin_cache,
                auto_scale=auto_scale,
                constraint_col_mask=eff_cm,
                extra_v_csc=extra_v_csc,
            )
            if lm_ok:
                dx_pin = dx_lm
                pin_ok = True
                cur_damp = float(beta_try)
                last_call_matched = True
                break
            last_call_matched = False
    if (not last_call_matched) and isinstance(box_pin_cache, dict):
        cached_s = box_pin_cache.get("solver")
        if cached_s is not None and hasattr(cached_s, "invalidate_cached_factor"):
            try:
                cached_s.invalidate_cached_factor()
            except Exception:
                pass
    return (dx_pin if pin_ok else None), bool(pin_ok), float(cur_damp), bool(used_lm_guard)


def solve_aat_with_lm_guard(
    aat_solver: CholmodAAtNormalEquationSolver,
    solve_operand: Any,
    rhs: np.ndarray,
    *,
    step_damping: float,
    n_state: int,
    needs_lm_guard_fn: Callable[[np.ndarray, bool], bool],
    constraint_col_mask: Optional[np.ndarray] = None,
    lm_guard_ladder: Sequence[float] = (1e-2, 1e-1, 1.0, 10.0),
    check_solved_before_guard: bool = False,
    auto_scale: bool = True,
    accept_undamped_fn: Optional[Callable[[np.ndarray], bool]] = None,
    extra_v_csc: Any = None,
) -> Tuple[np.ndarray, Any, float, bool, bool, bool]:
    """统一约束感知 AAT 正规方程求解 + 无阻尼 SPD 状态检测 + 分级 LM 过冲护栏。

    返回 ``(dx, normal_factor_diag, new_step_damping, solved_ok, undamped_spd_failed, used_lm_guard)``。
    """
    cur_damp = float(step_damping)
    use_fast_lm_handoff = cur_damp == 0.0 and int(n_state) >= 500
    eff_cm = align_constraint_col_mask(constraint_col_mask, int(solve_operand.shape[1])) if auto_scale else None
    dx, normal_factor_diag = aat_solver.solve(
        solve_operand,
        rhs,
        return_factor_diag=False,
        damping=cur_damp,
        allow_slow_fallback=not use_fast_lm_handoff,
        auto_scale=auto_scale,
        constraint_col_mask=eff_cm,
        extra_v_csc=extra_v_csc,
    )
    solved_ok = bool(int(dx.size) == int(n_state) and (n_state == 0 or np.all(np.isfinite(dx))))
    undamped_spd_failed = False
    used_lm_guard = False
    if cur_damp == 0.0:
        _backend = getattr(aat_solver, "_active_backend", None)
        _spd_failed_flag = bool(getattr(aat_solver, "_last_spd_backend_failed", False))
        undamped_ok = solved_ok and (
            _backend in ("pardiso", "cholmod", "scipy")
            or (_backend == "fallback" and not _spd_failed_flag)
            or (_backend is None and getattr(aat_solver, "last_linear_factor", None) is not None)
        )
        undamped_spd_failed = not undamped_ok
    can_try_guard = (not check_solved_before_guard) or solved_ok or use_fast_lm_handoff
    if can_try_guard and cur_damp == 0.0 and ((not solved_ok) or needs_lm_guard_fn(dx, strict_step=True)):
        # 若无阻尼正规方程本身正定有限、且保形缩放试算已确认该无阻尼方向可大幅降低目标函数，
        # 则直接放行无阻尼方向，避免少数盲区节点幅值略超阈值即被拉入重阻尼锁死全网状态
        undamped_override_ok = (
            solved_ok
            and (not undamped_spd_failed)
            and accept_undamped_fn is not None
            and bool(accept_undamped_fn(dx))
        )
        if not undamped_override_ok:
            last_call_matched = True
            for beta_try in lm_guard_ladder:
                dx_lm, _ = aat_solver.solve(
                    solve_operand,
                    rhs,
                    return_factor_diag=False,
                    damping=float(beta_try),
                    allow_slow_fallback=(int(n_state) < 500 or float(beta_try) >= 10.0),
                    auto_scale=auto_scale,
                    constraint_col_mask=eff_cm,
                    extra_v_csc=extra_v_csc,
                )
                if int(dx_lm.size) == int(n_state) and np.all(np.isfinite(dx_lm)):
                    dx = dx_lm
                    cur_damp = float(beta_try)
                    solved_ok = True
                    used_lm_guard = True
                    last_call_matched = True
                    if not needs_lm_guard_fn(dx, strict_step=False):
                        break
                else:
                    last_call_matched = False
            if not last_call_matched:
                # 后续更高阻尼档失败时已覆盖共享求解器的最近因子缓存，必须经安全接口失效防对只读 @property 赋值抛 AttributeError
                inv_fn = getattr(aat_solver, "invalidate_cached_factor", None)
                if callable(inv_fn):
                    inv_fn()
                else:
                    for _priv_attr in ("_active_backend", "_last_col_scale", "_last_superlu_factor", "_last_scaled_fallback_factor"):
                        if hasattr(aat_solver, _priv_attr):
                            setattr(aat_solver, _priv_attr, None)
                    for _bool_attr in ("_last_factor_scaled", "_last_factor_damped"):
                        if hasattr(aat_solver, _bool_attr):
                            setattr(aat_solver, _bool_attr, False)
    return dx, normal_factor_diag, float(cur_damp), solved_ok, undamped_spd_failed, used_lm_guard


def _normal_gain_matvec(solve_operand: Any, solve_gain: Any, vec: np.ndarray) -> Optional[np.ndarray]:
    """高效计算正规方程矩阵乘积 ``G @ vec``（优先稀疏 ``A @ (A^T @ vec)``，仅 2 次 O(nnz) SpMV）。"""
    v = np.asarray(vec, dtype=np.float64).ravel()
    if solve_operand is not None and is_sparse_matrix(solve_operand):
        return np.asarray(solve_operand.dot(solve_operand.T.dot(v)), dtype=np.float64).ravel()
    if solve_gain is not None:
        if is_sparse_matrix(solve_gain):
            csc = solve_gain if getattr(solve_gain, "format", None) == "csc" else solve_gain.tocsc()
            nnz_c = int(csc.indptr[-1]) if csc.indptr.size else 0
            counts = np.diff(csc.indptr).astype(np.int64, copy=False)
            cols = np.repeat(np.arange(int(csc.shape[1]), dtype=np.int64), counts)
            idx_c = csc.indices[:nnz_c]
            g_sym = full_normal_equation_from_lower(csc) if (cols.size > 0 and idx_c.size == cols.size and bool(np.all(idx_c >= cols))) else csc
            return np.asarray(g_sym.dot(v), dtype=np.float64).ravel()
        g_dense = np.asarray(solve_gain, dtype=np.float64)
        if (
            g_dense.ndim == 2
            and g_dense.shape[0] == g_dense.shape[1]
            and g_dense.shape[0] > 1
            and not np.any(np.triu(g_dense, 1))
            and bool(np.any(np.tril(g_dense, -1)))
        ):
            g_dense = full_normal_equation_from_lower(g_dense)
        return np.asarray(g_dense @ v, dtype=np.float64).ravel()
    return None


def solve_pdas_box_step(
    solve_operand: Any,
    solve_gain: Any,
    rhs: np.ndarray,
    x: np.ndarray,
    v_cols: np.ndarray,
    v_min: float,
    v_max: float,
    initial_pinned_cols: np.ndarray,
    *,
    damping: float = 0.0,
    auto_scale: bool = False,
    aat_solver: Optional[CholmodAAtNormalEquationSolver] = None,
    normal_solver: Any = None,
    box_pin_cache: Optional[Dict[str, Any]] = None,
    constraint_col_mask: Optional[np.ndarray] = None,
    max_passes: int = 2,
    bound_eps: float = 1e-6,
    max_pin_fraction: float = 0.25,
) -> Tuple[Optional[np.ndarray], np.ndarray, bool, bool]:
    """批量原-对偶活跃集半光滑牛顿步（PDAS, Hintermüller–Ito–Kunisch 2002）+ 精确 Schur 补流形协调。

    在当前活跃集 ``initial_pinned_cols`` 下求解原生正则化正规方程 ``(G + mu I) dx = rhs``；
    若自由节点中有一批新节点越界，将新越界节点的边界位移 ``dx_b = clip(x + dx) - x`` 固定，
    利用 ``O(nnz)`` 精确 Schur 补右端项消元 ``rhs_mod = rhs - G @ dx_b`` 一次性求解其余自由节点的
    协调步 ``dx_F``，合成 ``dx = dx_F + dx_b``，从而在不撕裂高权零注入守恒流形的前提下批量吸收边界约束。

    返回 ``(dx, final_pinned_cols, used_box_pin, ok)``。
    """
    rhs_arr = np.asarray(rhs, dtype=np.float64).ravel()
    x_arr = np.asarray(x, dtype=np.float64).ravel()
    n_state = int(rhs_arr.size)
    if n_state == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.intp), False, True

    mu = float(damping)
    v_idx = np.asarray(v_cols, dtype=np.intp).ravel()
    cur_pin = (
        np.unique(np.asarray(initial_pinned_cols, dtype=np.intp).ravel())
        if initial_pinned_cols is not None and len(initial_pinned_cols) > 0
        else np.empty(0, dtype=np.intp)
    )
    used_pin = cur_pin.size > 0
    eff_cm = (
        align_constraint_col_mask(constraint_col_mask, int(solve_operand.shape[1]))
        if (auto_scale and solve_operand is not None and hasattr(solve_operand, "shape"))
        else None
    )

    # Step 1：在初始活跃集上求主解（原生 auto_scale=False 零填充支持 (G + mu I)）
    if cur_pin.size > 0:
        dx, ok = solve_box_pinned_normal_equations(
            solve_operand,
            solve_gain,
            rhs_arr,
            cur_pin,
            damping=mu,
            solver_cache=box_pin_cache,
            auto_scale=auto_scale,
            constraint_col_mask=eff_cm,
        )
        if not ok or dx is None or dx.size != n_state or not np.all(np.isfinite(dx)):
            return None, cur_pin, True, False
    elif solve_operand is not None and aat_solver is not None:
        dx, _ = aat_solver.solve(
            solve_operand,
            rhs_arr,
            return_factor_diag=False,
            damping=mu,
            allow_slow_fallback=(n_state < 500 or mu >= 10.0),
            auto_scale=auto_scale,
            constraint_col_mask=eff_cm,
        )
        if dx is None or dx.size != n_state or not np.all(np.isfinite(dx)):
            return None, cur_pin, False, False
    elif solve_gain is not None and normal_solver is not None:
        dx, _ = normal_solver.solve(
            solve_gain,
            rhs_arr,
            return_factor_diag=False,
            damping=mu,
            auto_scale=auto_scale,
        )
        if dx is None or dx.size != n_state or not np.all(np.isfinite(dx)):
            return None, cur_pin, False, False
    else:
        return None, cur_pin, False, False

    if v_idx.size == 0 or max_passes <= 0:
        return dx, cur_pin, used_pin, True

    # Step 2：批量吸收新越界节点 + 精确 Schur 补消元协调自由节点守恒流形
    half_span = max(0.0, 0.5 * (float(v_max) - float(v_min)))
    eff_eps = min(float(bound_eps), 0.25 * half_span) if half_span > 0.0 else 0.0
    lo_target = float(v_min) + eff_eps
    hi_target = float(v_max) - eff_eps
    dx_b = np.zeros(n_state, dtype=np.float64)
    pin_mask = np.zeros(n_state, dtype=bool)
    if cur_pin.size > 0:
        pin_mask[cur_pin] = True
    pin_limit = max(8, int(float(max_pin_fraction) * float(v_idx.size))) if v_idx.size >= 16 else int(v_idx.size)

    for _ in range(int(max_passes)):
        cand_v = x_arr[v_idx] + dx[v_idx]
        free_v = ~pin_mask[v_idx]
        new_lo = v_idx[free_v & (cand_v < float(v_min))]
        new_hi = v_idx[free_v & (cand_v > float(v_max))]
        if new_lo.size == 0 and new_hi.size == 0:
            return dx, cur_pin, used_pin, True

        all_pin = np.unique(
            np.concatenate([cur_pin, new_lo.astype(np.intp, copy=False), new_hi.astype(np.intp, copy=False)])
        )
        # 若大面积越界（超过安全上限），说明当前阻尼不足以约束过冲而非真实局域活跃集，交由外层放大阻尼
        if all_pin.size > pin_limit or all_pin.size >= n_state:
            return dx, cur_pin, used_pin, True

        dx_b_next = dx_b.copy()
        if new_lo.size > 0:
            dx_b_next[new_lo] = lo_target - x_arr[new_lo]
        if new_hi.size > 0:
            dx_b_next[new_hi] = hi_target - x_arr[new_hi]

        g_dx_b = _normal_gain_matvec(solve_operand, solve_gain, dx_b_next)
        if g_dx_b is None:
            return dx, cur_pin, used_pin, True
        # 由于 dx_b_next 仅在 all_pin 上非零，对所有自由变量 i ∈ F 均有 (mu * I @ dx_b_next)_i == 0，
        # 故 rhs_mod = rhs - G @ dx_b_next 在自由子空间 F 上严格满足精确 Schur 补右端项消元。
        rhs_mod = rhs_arr - g_dx_b
        dx_free, ok_p = solve_box_pinned_normal_equations(
            solve_operand,
            solve_gain,
            rhs_mod,
            all_pin,
            damping=mu,
            solver_cache=box_pin_cache,
            auto_scale=auto_scale,
            constraint_col_mask=eff_cm,
        )
        if not ok_p or dx_free is None or dx_free.size != n_state or not np.all(np.isfinite(dx_free)):
            return dx, cur_pin, used_pin, True

        dx_cand = dx_free + dx_b_next
        # 精确高斯-牛顿二次模型严格下降校验：当大阻尼 mu 压扁自由邻居导致固定边界位移 dx_b_next 撕裂守恒、
        # 使二次模型预测降幅 q(dx) = g^T dx - 0.5 * dx^T G dx <= 0 时，拒收该撕裂步并退回上一步严格下降方向。
        g_dot_cand = float(np.dot(rhs_arr, dx_cand))
        quad_ok = g_dot_cand > 0.0
        if quad_ok:
            if solve_operand is not None and is_sparse_matrix(solve_operand):
                at_dx = np.asarray(solve_operand.T.dot(dx_cand), dtype=np.float64).ravel()
                dx_g_dx = float(np.dot(at_dx, at_dx))
            else:
                g_dx_cand = _normal_gain_matvec(solve_operand, solve_gain, dx_cand)
                dx_g_dx = float(np.dot(dx_cand, g_dx_cand)) if g_dx_cand is not None else 0.0
            pred_q = g_dot_cand - 0.5 * dx_g_dx
            quad_ok = bool(np.isfinite(pred_q) and pred_q > 0.0)
        if not quad_ok:
            return dx, cur_pin, used_pin, True

        dx = dx_cand
        dx_b = dx_b_next
        cur_pin = all_pin
        pin_mask[all_pin] = True
        used_pin = True

    return dx, cur_pin, used_pin, True


def clamp_favorable_lm_drop(
    actual_drop: float,
    rhs: Optional[np.ndarray],
    dx: Optional[np.ndarray],
    diag_reg: Optional[np.ndarray],
    *,
    step_scale: float,
    step_damping: float,
    half_obj: bool = False,
) -> float:
    """将有利非线性/二阶校正产生的超预期实际降幅封顶至二次模型预测值，
    防止 Nielsen 信赖域对称映射 ``2 - rho < 0.45`` 将有利超降误判为模型失配并锁高阻尼。

    当 ``diag_reg`` 为 ``None`` 时按单位对角正则项 ``||dx||_2^2`` 计算，与
    ``NielsenTrustRegionController.update`` 保持完全一致。
    """
    drop_val = float(actual_drop)
    if (
        rhs is None
        or dx is None
        or float(step_scale) <= 0.0
        or int(rhs.size) == 0
        or int(rhs.size) != int(dx.size)
    ):
        return drop_val
    if diag_reg is not None:
        d_arr = np.asarray(diag_reg, dtype=np.float64)
        if int(d_arr.size) != int(dx.size):
            return drop_val
        # 与 nielsen_lm_damping_update 严格同口径：严禁对高压流体低对角元施加 1e-12 硬下界，且屏蔽 NaN
        d_safe = np.where(np.isfinite(d_arr) & (d_arr > 0.0), d_arr, 0.0)
        reg_quad = float(np.dot(dx * dx, d_safe))
    else:
        reg_quad = float(np.dot(dx, dx))
    a = float(step_scale)
    pred_raw = a * (2.0 - a) * float(np.dot(rhs, dx)) + (a * a) * float(step_damping) * reg_quad
    pred = (0.5 * pred_raw) if half_obj else pred_raw
    if np.isfinite(pred) and pred > 0.0 and drop_val > pred:
        return float(pred)
    return drop_val


def try_anderson_extrapolation_step(
    aa_accel: Any,
    x_prev: np.ndarray,
    x_cur: np.ndarray,
    *,
    cur_objective: float,
    step_ratio: float,
    damping: float,
    eval_obj_fn: Callable[[np.ndarray], float],
    allow_propose: bool = True,
    dyn_scale: Optional[np.ndarray] = None,
    project_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    out_of_bounds_fn: Optional[Callable[[np.ndarray], bool]] = None,
) -> Optional[Tuple[np.ndarray, float]]:
    """统一的 Anderson 满步二阶外推提案、边界安全校验与目标严格下降验收器。

    若外推步被接受，自动调用 ``aa_accel.on_accepted(...)`` 并返回 ``(x_accepted, new_objective)``；
    否则调用 ``aa_accel.on_rejected()`` 并返回 ``None``。
    """
    x_prop = aa_accel.update_and_propose(
        x_prev,
        x_cur,
        step_ratio=float(step_ratio),
        damping=float(damping),
        allow_propose=bool(allow_propose),
    )
    if x_prop is None or not np.all(np.isfinite(x_prop)):
        return None
    base_obj = float(cur_objective)
    drop_tol = max(1e-12, 1e-10 * (abs(base_obj) + 1.0))
    disp_aa = x_prop - x_cur
    # 阻尼 Anderson 折半试探（Walker & Ni 2011）：满步外推在弯曲谷过冲时追加 0.5 / 0.25 阻尼外推，
    # 严格受投影、边界与目标单调下降检验保护，避免一步过冲即清空全部 Krylov 切空间窗口
    for beta_aa in (1.0, 0.5, 0.25, 0.125):
        prop_try = x_prop if beta_aa == 1.0 else (x_cur + beta_aa * disp_aa)
        cand = project_fn(prop_try) if project_fn is not None else prop_try
        if cand is None or not np.all(np.isfinite(cand)):
            continue
        if out_of_bounds_fn is not None and out_of_bounds_fn(cand):
            continue
        aa_obj = float(eval_obj_fn(cand))
        if np.isfinite(aa_obj) and aa_obj < base_obj - drop_tol:
            if x_cur.size:
                if dyn_scale is not None:
                    safe_dyn = np.maximum(np.asarray(dyn_scale, dtype=np.float64), 1.0e-12)
                    jump = float(np.max(np.abs(cand - x_cur) / safe_dyn))
                else:
                    jump = float(np.max(np.abs(cand - x_cur)))
            else:
                jump = 0.0
            aa_accel.on_accepted(step_norm=jump)
            return cand, aa_obj
    aa_accel.on_rejected()
    return None


def resolve_estimator_pseudo_quota_max(estimator: Any) -> Optional[int]:
    """统一读取任意估计器的伪量测配额上限（优先调用实例方法或实例覆写属性，其次 params 配置）。"""
    fn = getattr(estimator, "_effective_pseudo_quota_max", None)
    if callable(fn):
        return fn()
    params = getattr(estimator, "params", None)
    p_val = getattr(params, "targeted_pseudo_measurement_max", None) if params is not None else None
    inst_val = getattr(estimator, "targeted_pseudo_measurement_max", None)
    raw = inst_val if inst_val is not None else p_val
    if raw is None:
        return None
    val = int(raw)
    return val if val > 0 else None


def build_fast_full_rank_observability(
    estimator: Any,
    *,
    effective_n_meas: int,
    measurement_table: Any,
    use_targeted_pseudo_count: bool,
) -> ObservabilityResult:
    """基于满秩数值分解因子构造 0 ms 透明可观测性结果。"""
    _q_max_fast = resolve_estimator_pseudo_quota_max(estimator)
    return enrich_observability_transparency(
        ObservabilityResult(
            observable=True,
            rank=estimator.n_state,
            state_count=estimator.n_state,
            measurement_count=int(effective_n_meas),
            deficiency=0,
            singular_values=np.array([], dtype=np.float64),
            weak_states=[],
        ),
        measurement_table=measurement_table,
        pseudo_count=(
            int(getattr(estimator, "targeted_observability_pseudo_count", 0))
            if use_targeted_pseudo_count
            else None
        ),
        pseudo_quota_max=_q_max_fast,
    )


def finalize_electric_estimate_result(
    estimator: Any,
    *,
    converged: bool,
    iteration: int,
    objective: float,
    max_correction: float,
    residual_inf: float,
    x: np.ndarray,
    z_est: np.ndarray,
    residual: np.ndarray,
    H: Any,
    gain: Any,
    measurements: Any,
    observability: ObservabilityResult,
    measurement_plan_tables: Any = None,
    measurement_table: Any = None,
    coarse_stopped: bool = False,
    last_undamped_spd_failed: bool = False,
    factor_deferred: bool = False,
    step_damping: float = 0.0,
    force_lm_damping: float = 0.0,
    curvature_damping_active: bool = False,
    projection_check=None,
    alm_was_skipped: bool = False,
    alm_did_update_x: bool = False,
    iter_capped: bool = False,
    bdr_inexact_stopped: bool = False,
    curv_stall_exited: bool = False,
    inplace_factor_modified: bool = False,
    final_diagnostics: bool = True,
    final_quantities_current: bool = False,
    factor_is_current_weights: bool = False,
    last_factor_x_disp: float = 0.0,
    wb_solver: Any = None,
    aat_solver: Any = None,
    aat_plan: Any = None,
    normal_solver: Any = None,
    cached_cholmod_factor_override: Any = None,
    cholmod_cache_key_by_h: bool = False,
    require_current_weights_for_snap: bool = False,
) -> EstimateResult:
    """电侧三路（AC / DC / Hybrid）统一的 EstimateResult 构建、诊断标志、因子缓存与快照写入核。"""
    # 结果独占数值和 CSR 索引。调用方做 eliminate_zeros 等原地操作也不能破坏组装器。
    H_orig = H
    H_out = H_orig.copy() if H_orig is not None else None
    estimate_result = EstimateResult(
        converged=bool(converged),
        iterations=int(iteration),
        objective=float(objective),
        max_correction=float(max_correction),
        residual_inf=float(residual_inf),
        x=x,
        z_est=z_est.copy(),
        residual=residual.copy(),
        H=H_out,
        gain=gain,
        measurements=measurements,
        observability=observability,
        measurement_plan_tables=measurement_plan_tables,
        measurement_table=measurement_table,
    )
    if coarse_stopped:
        estimate_result._coarse_stopped = True
    if last_undamped_spd_failed:
        estimate_result._undamped_spd_failed = True
    if factor_deferred:
        estimate_result._factor_deferred = True
    eff_end_damp = max(float(step_damping), float(force_lm_damping) if curvature_damping_active else 0.0)
    if eff_end_damp > 0.0:
        estimate_result._final_lm_damping = eff_end_damp
    if projection_check is not None:
        projection_check.apply(estimate_result)
    if alm_was_skipped:
        estimate_result._alm_skipped = True
    if iter_capped:
        estimate_result._iter_capped = True
    if bdr_inexact_stopped:
        estimate_result._bdr_inexact_stopped = True
    if curv_stall_exited:
        estimate_result._curv_stall_exited = True
    estimate_result._inplace_factor_modified = bool(inplace_factor_modified)

    if cholmod_cache_key_by_h:
        cached_factor = cached_cholmod_factor_override
        lin_fac_cur = None
        cf_entry = getattr(estimator, "_last_estimate_cholmod_factor", None)
        cf_matched = bool(H_orig is not None and match_obj_cache_entry(cf_entry, H_orig))
        if cf_matched:
            # 将缓存键重绑定到独立浅克隆对象 H_out（附弱引用守卫），确保外部以 result.H 命中本轮因子且跨轮零撞键
            estimator._last_estimate_cholmod_factor = make_obj_cache_entry(H_out, cf_entry[1])
            if cached_factor is None:
                cached_factor = cf_entry[1]
        elif cached_cholmod_factor_override is not None and H_out is not None:
            estimator._last_estimate_cholmod_factor = make_obj_cache_entry(H_out, cached_cholmod_factor_override)
        else:
            estimator._last_estimate_cholmod_factor = None
        if (
            H_orig is not None
            and not factor_deferred
            and not alm_did_update_x
            and factor_is_current_weights
            and float(step_damping) == 0.0
            and not curvature_damping_active
            and final_quantities_current and not coarse_stopped
            and last_factor_x_disp <= 1.0e-12
        ):
            if cf_matched:
                lin_fac_cur = cf_entry[1]
            elif aat_solver is not None and aat_solver.last_linear_factor is not None:
                lin_fac_cur = aat_solver.last_linear_factor
            elif normal_solver is not None and normal_solver.last_linear_factor is not None:
                lin_fac_cur = normal_solver.last_linear_factor
        estimator._last_estimate_linear_factor = (
            make_obj_cache_entry(estimate_result, lin_fac_cur) if lin_fac_cur is not None else None
        )
        estimator._last_estimate_aat_runtime = (aat_solver, aat_plan) if (aat_solver is not None and aat_plan is not None) else None
        snap_fac = cached_factor if cached_factor is not None else lin_fac_cur
        # 回退至存在非零位移的历史线性因子、经缩放/阻尼因子或低秩 Woodbury 代理时，严禁误标 is_unscaled_undamped=True
        factor_at_final_x = (
            cached_factor is not None
            and float(last_factor_x_disp) <= 1.0e-12
            and not getattr(cached_factor, "is_woodbury_solver", False)
            and not getattr(cached_factor, "is_scaled", False)
        )
        snap_clean = bool(
            snap_fac is not None
            and factor_at_final_x
            and not factor_deferred
            and not coarse_stopped
            and not alm_did_update_x
            and (factor_is_current_weights if require_current_weights_for_snap else True)
            and float(step_damping) == 0.0
            and not curvature_damping_active
            and final_quantities_current
        )
    else:
        if cached_cholmod_factor_override is not None:
            cached_factor = cached_cholmod_factor_override
        elif factor_deferred and wb_solver is not None:
            cached_factor = wb_solver
        elif (
            final_diagnostics
            and final_quantities_current
            and factor_is_current_weights
            and float(last_factor_x_disp) <= 1.0e-12
            and float(step_damping) == 0.0
            and not curvature_damping_active
            and aat_solver is not None
            and gain is None
        ):
            cached_factor = aat_solver.last_cholmod_factor
        else:
            cached_factor = None
        lin_fac_cur = cached_factor
        if (
            lin_fac_cur is None
            and not factor_deferred
            and not alm_did_update_x
            and factor_is_current_weights
            and float(step_damping) == 0.0
            and not curvature_damping_active
            and final_quantities_current and not coarse_stopped
            and last_factor_x_disp <= 1.0e-12
        ):
            if aat_solver is not None and aat_solver.last_linear_factor is not None:
                cand_lf = aat_solver.last_linear_factor
                if not getattr(cand_lf, "is_woodbury_solver", False):
                    lin_fac_cur = cand_lf
            elif normal_solver is not None and normal_solver.last_linear_factor is not None:
                cand_lf = normal_solver.last_linear_factor
                if not getattr(cand_lf, "is_woodbury_solver", False):
                    lin_fac_cur = cand_lf
        estimator._last_estimate_cholmod_factor = (
            make_obj_cache_entry(estimate_result, cached_factor) if cached_factor is not None else None
        )
        estimator._last_estimate_linear_factor = (
            make_obj_cache_entry(estimate_result, lin_fac_cur) if lin_fac_cur is not None else None
        )
        estimator._last_estimate_aat_runtime = (aat_solver, aat_plan) if (aat_solver is not None and aat_plan is not None) else None
        snap_fac = cached_factor if cached_factor is not None else lin_fac_cur
        snap_clean = bool(
            cached_factor is not None
            and not getattr(cached_factor, "is_woodbury_solver", False)
            and not getattr(cached_factor, "is_scaled", False)
            and factor_is_current_weights
            and float(last_factor_x_disp) <= 1.0e-12
            and not factor_deferred
            and not coarse_stopped
            and not alm_did_update_x
            and float(step_damping) == 0.0
            and not curvature_damping_active
            and final_quantities_current
        )

    estimator._last_factor_snapshot = make_factor_snapshot(
        H_out,
        aat_solver,
        snap_fac,
        is_unscaled_undamped=snap_clean,
    )
    bdr_acc = getattr(estimator, "_bdr_iter_accum", None)
    if isinstance(bdr_acc, list) and len(bdr_acc) == 2:
        bdr_acc[0] += int(iteration)
        bdr_acc[1] += 1
    return estimate_result


def retract_complex_voltage_step(
    x_old: np.ndarray,
    dx_vec: np.ndarray,
    alpha: float,
    pair_th: np.ndarray,
    pair_v: np.ndarray,
    *,
    other_v: Optional[np.ndarray] = None,
    v_min: float = 0.1,
    v_max: float = 1.9,
    a_min: Optional[float] = None,
    a_max: Optional[float] = None,
) -> np.ndarray:
    """在交流复电压流形 C^n 上执行一阶精确切向量推进并映射回极坐标 (V, θ)。

    极坐标切向量 (ΔV, Δθ) 对应的复电压微分满足
        d(V e^{jθ}) = (ΔV + j V Δθ) e^{jθ}，
    更新后取 V_new = |e_new + j f_new|、θ_new = atan2(f_new, e_new)。
    当 α -> 0 时与极坐标步长具有完全相同的一阶泰勒展开（保持严格下降性）；
    当大步长逼近 V -> 0 奇异点或大相角翻转时，可平滑绕过原点自然翻转象限，
    彻底避免极坐标暴力裁剪至电压下界导致的死锁。
    """
    xn = x_old + float(alpha) * dx_vec
    if pair_th.size > 0 and pair_v.size == pair_th.size:
        v0 = x_old[pair_v]
        th0 = x_old[pair_th]
        dv = float(alpha) * dx_vec[pair_v]
        dth = float(alpha) * dx_vec[pair_th]
        c0 = np.cos(th0)
        s0 = np.sin(th0)
        en = v0 * c0 + (dv * c0 - (v0 * dth) * s0)
        fn = v0 * s0 + (dv * s0 + (v0 * dth) * c0)
        v_span_r = max(0.0, float(v_max) - float(v_min))
        v_eps_r = min(1.0e-4, 0.25 * v_span_r)
        v_lo_safe = float(v_min) + v_eps_r
        v_hi_safe = float(v_max) - v_eps_r
        xn[pair_v] = np.clip(np.hypot(en, fn), v_lo_safe, v_hi_safe)
        th_new = np.arctan2(fn, en)
        if a_min is not None and a_max is not None:
            a_eps_r = min(1.0e-6, 0.25 * max(0.0, float(a_max) - float(a_min)))
            th_new = np.clip(th_new, float(a_min) + a_eps_r, float(a_max) - a_eps_r)
        xn[pair_th] = th_new
    if other_v is not None and other_v.size > 0:
        prev_ov = x_old[other_v]
        v_eps_ov = min(1.0e-4, 0.25 * max(0.0, float(v_max) - float(v_min)))
        ov_lo = np.maximum(float(v_min) + v_eps_ov, 0.5 * prev_ov)
        ov_hi = np.maximum(ov_lo, np.minimum(float(v_max) - v_eps_ov, 1.5 * prev_ov))
        xn[other_v] = np.clip(xn[other_v], ov_lo, ov_hi)
    return xn


class PreconditionedLBFGS:
    """零额外分解双循环预条件 L-BFGS（P-LBFGS）拟二阶方向构造器。

    直接复用当前迭代已分解好的高斯-牛顿 / LM 正规方程因子作为初始逆 Hessian 预条件器
    ``H_0 = (J^T W J + β D)^{-1}``，通过最近 ``m`` 步真实梯度差 ``y_k = ∇J(x_k) - ∇J(x_{k-1})``
    在线学习高斯-牛顿所忽略的精确二阶残差曲率项 ``S(x) = Σ w_k r_k ∇²h_k(x)``，
    在强弯曲、不定/负曲率大残差谷中实现超线性收敛加速。
    """

    def __init__(self, memory: int = 8) -> None:
        self.memory = max(2, int(memory))
        self._s: list[np.ndarray] = []
        self._y: list[np.ndarray] = []
        self._rho: list[float] = []
        self._prev_x: Optional[np.ndarray] = None
        self._prev_g: Optional[np.ndarray] = None

    def reset(self) -> None:
        """清空全部割线历史与基准状态（用于权重切换、重启或大跳跃后）。"""
        self._s.clear()
        self._y.clear()
        self._rho.clear()
        self._prev_x = None
        self._prev_g = None

    def shrink_oldest(self) -> None:
        """温和淘汰最旧一半历史（避免单步回溯粗暴丢弃近期有效曲率记忆）。"""
        if len(self._s) <= 2:
            self._s.clear()
            self._y.clear()
            self._rho.clear()
            return
        drop = len(self._s) // 2
        del self._s[:drop]
        del self._y[:drop]
        del self._rho[:drop]

    @property
    def pair_count(self) -> int:
        return len(self._s)

    def observe(
        self,
        x_cur: np.ndarray,
        grad_cur: np.ndarray,
        *,
        active_mask: Optional[np.ndarray] = None,
    ) -> None:
        """在光滑定权迭代点记录新状态与真实目标梯度 ``grad_cur = -H^T W r``。"""
        if x_cur is None or grad_cur is None or x_cur.size != grad_cur.size or x_cur.size == 0:
            self.reset()
            return
        if not (np.all(np.isfinite(x_cur)) and np.all(np.isfinite(grad_cur))):
            self.reset()
            return
        if (self._prev_x is not None and self._prev_x.size != x_cur.size) or (
            self._s and self._s[-1].size != x_cur.size
        ):
            self.reset()
        if self._prev_x is not None and self._prev_g is not None and self._prev_x.size == x_cur.size:
            sk = x_cur - self._prev_x
            yk = grad_cur - self._prev_g
            if active_mask is not None and active_mask.size == sk.size and not bool(active_mask.all()):
                inv_m = ~active_mask
                sk[inv_m] = 0.0
                yk[inv_m] = 0.0
            sy = float(np.dot(sk, yk))
            sn = float(np.linalg.norm(sk))
            yn = float(np.linalg.norm(yk))
            if np.isfinite(sy) and sn > 1.0e-12 and sy > 1.0e-11 * sn * yn:
                inv_sy = 1.0 / sy
                if np.isfinite(inv_sy):
                    self._s.append(sk)
                    self._y.append(yk)
                    self._rho.append(inv_sy)
                    if len(self._s) > self.memory:
                        self._s.pop(0)
                        self._y.pop(0)
                        self._rho.pop(0)
            elif sy <= 0.0:
                # 仅在明显遇到负曲率反转时淘汰旧记忆，保留最新点作为下一对起点
                self.shrink_oldest()
        self._prev_x = x_cur.copy()
        self._prev_g = grad_cur.copy()

    def compute_direction(
        self,
        grad_cur: np.ndarray,
        h0_solve_fn: Callable[[np.ndarray], Optional[np.ndarray]],
        *,
        active_mask: Optional[np.ndarray] = None,
    ) -> Optional[np.ndarray]:
        """执行经典双循环递归计算预条件 L-BFGS 下降方向 ``dx = -H_k grad_cur``（原地递推，单次仅 1 次向量拷贝）。"""
        m = len(self._s)
        if m < 2 or grad_cur is None or grad_cur.size == 0:
            return None
        q = np.array(grad_cur, dtype=np.float64, copy=True)
        has_pin = active_mask is not None and active_mask.size == q.size and not bool(active_mask.all())
        inv_mask = (~active_mask) if has_pin else None
        if inv_mask is not None:
            q[inv_mask] = 0.0
        buf = np.empty_like(q)
        alphas = [0.0] * m
        for i in range(m - 1, -1, -1):
            ai = self._rho[i] * float(np.dot(self._s[i], q))
            alphas[i] = ai
            if ai != 0.0:
                np.multiply(self._y[i], ai, out=buf)
                q -= buf
        r_vec = h0_solve_fn(q)
        if r_vec is None:
            return None
        r_arr = np.asarray(r_vec, dtype=np.float64).ravel()
        if r_arr.size != grad_cur.size or not np.all(np.isfinite(r_arr)):
            return None
        if not r_arr.flags.writeable or np.shares_memory(r_arr, grad_cur):
            r_arr = r_arr.copy()
        if inv_mask is not None:
            r_arr[inv_mask] = 0.0
        for i in range(m):
            bi = self._rho[i] * float(np.dot(self._y[i], r_arr))
            diff_i = alphas[i] - bi
            if diff_i != 0.0:
                np.multiply(self._s[i], diff_i, out=buf)
                r_arr += buf
        if inv_mask is not None:
            r_arr[inv_mask] = 0.0
        if not np.all(np.isfinite(r_arr)):
            return None
        # 严格验证下降性：(-grad)^T (-r_arr) = grad^T r_arr > 0（掩蔽分量上避开 Inf * 0 = NaN 穿透 <= 0.0）
        if inv_mask is not None:
            dot_val = float(np.dot(grad_cur[active_mask], r_arr[active_mask])) if np.any(active_mask) else 0.0
        else:
            dot_val = float(np.dot(grad_cur, r_arr))
        if not (np.isfinite(dot_val) and dot_val > 0.0):
            return None
        r_arr *= -1.0
        return r_arr


def verify_tangent_kkt_converged(
    x: np.ndarray,
    rhs: np.ndarray,
    H: Any,
    weight: np.ndarray,
    v_cols: np.ndarray,
    v_min: float,
    v_max: float,
    *,
    core_cols: Optional[np.ndarray] = None,
    tol: float = 1.0e-6,
    norm_op: Any = None,
    gain: Any = None,
    box_pin_cache: Optional[Dict[str, Any]] = None,
    step_tol_mul: float = 500.0,
    aux_tol_mul: float = 5000.0,
    pin_margin: float = 1.0e-4,
    obj_cur: Optional[float] = None,
) -> Tuple[bool, float]:
    """在自由变量切空间上执行无阻尼（奇异时极微岭复核）精确牛顿步核验，杜绝 Jacobi 对角缩放假收敛。

    对齐 ``dc_se._verify_dc_tangent_kkt_converged``：扣除有效贴墙盒约束变量后，在切空间内求解
    ``G_FF dx_F = g_F``，核验核心变量绝对步长与辅助变量相对步长均落入容差内。
    """
    n_st = int(x.size)
    if n_st == 0 or int(rhs.size) != n_st or not np.all(np.isfinite(rhs)):
        return False, float("inf")
    dx_tol = max(5.0e-4, float(step_tol_mul) * float(tol))
    aux_tol = max(5.0e-3, float(aux_tol_mul) * float(tol))
    local_norm_op = norm_op
    if local_norm_op is None and gain is None:
        if H is None or not is_sparse_matrix(H) or int(H.shape[1]) != n_st:
            return False, float("inf")
        w_raw = np.asarray(weight, dtype=np.float64).ravel()
        w_pos = np.where(np.isfinite(w_raw) & (w_raw > 0.0), w_raw, 0.0)
        if w_pos.size != int(H.shape[0]):
            return False, float("inf")
        H_csr = H if getattr(H, "format", None) == "csr" else H.tocsr()
        sw = np.sqrt(w_pos)
        local_norm_op = scale_csr_transpose_to_csc_safe(H_csr, sw)

    pin_c = detect_active_box_pinned_cols(
        x,
        rhs,
        np.asarray(v_cols, dtype=np.intp),
        float(v_min),
        float(v_max),
        margin=float(pin_margin),
    )
    dx_u: Optional[np.ndarray] = None
    tmp_slv: Optional[CholmodAAtNormalEquationSolver] = None
    tmp_pin_cache: Dict[str, Any] = box_pin_cache if isinstance(box_pin_cache, dict) else {}
    owns_pin_cache = not isinstance(box_pin_cache, dict)
    try:
        for damp_try in (0.0, 1.0e-10):
            try:
                if pin_c.size > 0:
                    dx_p, ok_p = solve_box_pinned_normal_equations(
                        local_norm_op,
                        gain,
                        rhs,
                        pin_c,
                        damping=float(damp_try),
                        solver_cache=tmp_pin_cache,
                    )
                    if ok_p and dx_p is not None and dx_p.size == n_st and np.all(np.isfinite(dx_p)):
                        dx_u = dx_p
                        break
                elif local_norm_op is not None:
                    if tmp_slv is None:
                        tmp_slv = CholmodAAtNormalEquationSolver(
                            assume_fixed_pattern=False,
                            ordering_method="auto",
                            two_level_factorization=True,
                        )
                    dx_a, _ = tmp_slv.solve(
                        local_norm_op,
                        rhs,
                        return_factor_diag=False,
                        damping=float(damp_try),
                        allow_slow_fallback=(n_st <= 2048),
                        auto_scale=(damp_try > 0.0),
                    )
                    if dx_a is not None and dx_a.size == n_st and np.all(np.isfinite(dx_a)):
                        dx_u = dx_a
                        break
                elif gain is not None:
                    dx_g, _ = NormalEquationSolver().solve(
                        gain,
                        rhs,
                        return_factor_diag=False,
                        damping=float(damp_try),
                        auto_scale=(damp_try > 0.0),
                    )
                    if dx_g is not None and dx_g.size == n_st and np.all(np.isfinite(dx_g)):
                        dx_u = dx_g
                        break
            except Exception:
                continue
    finally:
        if tmp_slv is not None:
            if hasattr(tmp_slv, "_reset_pardiso"):
                try:
                    tmp_slv._reset_pardiso()
                except Exception:
                    pass
            if hasattr(tmp_slv, "_cholmod_factor"):
                tmp_slv._cholmod_factor = None
        if owns_pin_cache and tmp_pin_cache.get("solver") is not None:
            _ps = tmp_pin_cache.get("solver")
            if hasattr(_ps, "_reset_pardiso"):
                try:
                    _ps._reset_pardiso()
                except Exception:
                    pass
            tmp_pin_cache.clear()

    if dx_u is None or not np.all(np.isfinite(dx_u)):
        return False, float("inf")
    if core_cols is not None and np.asarray(core_cols).size > 0:
        c_idx = np.asarray(core_cols, dtype=np.intp).ravel()
        c_idx = c_idx[(c_idx >= 0) & (c_idx < n_st)]
    else:
        c_idx = np.arange(n_st, dtype=np.intp)
    core_dx_u = float(np.max(np.abs(dx_u[c_idx]))) if c_idx.size else 0.0
    aux_dx_u = 0.0
    aux_ok_u = True
    if c_idx.size < n_st:
        aux_mask = np.ones(n_st, dtype=bool)
        aux_mask[c_idx] = False
        if np.any(aux_mask):
            aux_scale = np.maximum(np.abs(x[aux_mask]), 1.0)
            aux_dx_u = float(np.max(np.abs(dx_u[aux_mask]) / aux_scale))
            aux_ok_u = bool(aux_dx_u <= aux_tol)
    if core_dx_u <= dx_tol and aux_ok_u:
        return True, core_dx_u
    # 二阶牛顿减量（Newton Decrement）尺度不变驻点证书：
    # 在极稀疏弱盲区或强偏置非零残差工况下，近零空间方向可将极微梯度放大为无物理代价的 dx_u 横跳；
    # 对 ΔJ_pred 施加绝对+相对双封顶及步长护栏，杜绝大目标/极小目标下大步长伪驻点被误放。
    if obj_cur is not None and np.isfinite(float(obj_cur)) and float(obj_cur) > 0.0:
        obj_f = float(obj_cur)
        if pin_c.size > 0:
            free_m = np.ones(n_st, dtype=bool)
            free_m[pin_c] = False
            pred_drop = 0.5 * float(np.dot(rhs[free_m], dx_u[free_m])) if np.any(free_m) else 0.0
        else:
            pred_drop = 0.5 * float(np.dot(rhs, dx_u))
        drop_tol = min(max(5.0e-4, 1.0e-5 * obj_f), 2.0e-2, 0.05 * obj_f)
        step_guard_ok = bool(
            core_dx_u <= max(50.0 * dx_tol, 5.0e-2)
            and (aux_ok_u or aux_dx_u <= max(20.0 * aux_tol, 0.5))
        )
        quasi_island_ok = False
        if (
            (not step_guard_ok)
            and core_dx_u <= 5.0
            and (aux_ok_u or aux_dx_u <= max(20.0 * aux_tol, 0.5))
            and local_norm_op is not None
            and np.isfinite(pred_drop)
            and (-1.0e-9 <= pred_drop <= min(1.0e-4, 0.01 * obj_f))
        ):
            diag_op_v = sparse_row_sq_sum(local_norm_op)
            if diag_op_v.size == n_st:
                g_proj_v, _ = projected_box_kkt_residual(
                    x, rhs, diag_op_v, np.asarray(v_cols, dtype=np.intp), float(v_min), float(v_max), core_cols=c_idx
                )
                quasi_island_ok = bool(np.isfinite(g_proj_v) and g_proj_v <= max(2.0e-4, 200.0 * float(tol)))
        if (step_guard_ok or quasi_island_ok) and np.isfinite(pred_drop) and (-1.0e-9 <= pred_drop <= drop_tol):
            return True, min(core_dx_u, float(np.sqrt(max(pred_drop, 0.0))))
    return False, core_dx_u


def run_tangent_box_newton_polish(
    x_start: np.ndarray,
    res_start: np.ndarray,
    obj_start: float,
    weight: np.ndarray,
    *,
    eval_zr_fn: Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray, float]],
    jac_fn: Callable[[np.ndarray], Any],
    v_cols: np.ndarray,
    v_min: float,
    v_max: float,
    core_cols: Optional[np.ndarray] = None,
    oob_fn: Optional[Callable[[np.ndarray], bool]] = None,
    wrap_angles_fn: Optional[Callable[[np.ndarray], None]] = None,
    retract_fn: Optional[Callable[[np.ndarray, np.ndarray], None]] = None,
    tol: float = 1.0e-8,
    max_steps: int = 24,
    step_tol_mul: float = 5000.0,
    aux_tol_mul: float = 20000.0,
    pin_margin: float = 1.0e-4,
    box_pin_cache: Optional[Dict[str, Any]] = None,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, float, int, float, bool]]:
    """自由切空间激活集无阻尼牛顿 + 盒投影 + SO(2) 李群回拉 + 单调回溯线搜索精修。

    用于穿透高权零注入弯曲流形与 Maratos 效应导致的阻尼蠕动谷底：
    每步在未贴墙自由变量子空间精确求解无阻尼（奇异时极微岭 1e-10）正规方程，
    配合可选的开关电流 SO(2) 李群回拉与回溯线搜索，以二次收敛速度直达真 KKT 驻点。
    返回 ``(x, z_est, res, obj, steps, core_dx, converged)``；若一步未进则返回 ``None``。
    """
    x_cur = np.asarray(x_start, dtype=np.float64).copy()
    r_cur = np.asarray(res_start, dtype=np.float64).copy()
    obj_cur = float(obj_start)
    n_st = int(x_cur.size)
    w_raw = np.asarray(weight, dtype=np.float64).ravel()
    w_pos = np.where(np.isfinite(w_raw) & (w_raw > 0.0), w_raw, 0.0)
    if n_st == 0 or w_pos.size != r_cur.size:
        return None
    w_active = w_pos > 0.0
    if not (
        np.isfinite(obj_cur)
        and np.all(np.isfinite(x_cur))
        and (not np.any(w_active) or np.all(np.isfinite(r_cur[w_active])))
    ):
        return None
    sw = np.sqrt(w_pos)
    vc = np.asarray(v_cols, dtype=np.intp).ravel()
    vc = vc[(vc >= 0) & (vc < n_st)]
    if core_cols is not None and np.asarray(core_cols).size > 0:
        c_idx = np.asarray(core_cols, dtype=np.intp).ravel()
        c_idx = c_idx[(c_idx >= 0) & (c_idx < n_st)]
    else:
        c_idx = np.arange(n_st, dtype=np.intp)
    aux_mask = np.ones(n_st, dtype=bool)
    aux_mask[c_idx] = False
    has_aux = bool(np.any(aux_mask))
    dx_tol = max(5.0e-4, float(step_tol_mul) * float(tol))
    aux_tol = max(5.0e-3, float(aux_tol_mul) * float(tol))

    z_cur: Optional[np.ndarray] = None
    pin_cache: Dict[str, Any] = box_pin_cache if isinstance(box_pin_cache, dict) else {}
    owns_cache = not isinstance(box_pin_cache, dict)
    free_solver: Optional[CholmodAAtNormalEquationSolver] = None
    steps_done = 0
    last_core_dx = float("inf")
    hit_conv = False
    ridge_lam = 0.0
    base_max_steps = max(1, int(max_steps))
    ext_max_steps = max(base_max_steps, min(140, base_max_steps * 5))
    best_obj_tpol = obj_cur
    last_check_obj_tpol = obj_cur
    last_check_dx_tpol = float("inf")
    try:
        for _step in range(ext_max_steps):
            if _step >= base_max_steps:
                # 超出基础步数后仅在目标函数持续实质性下降或步长仍在收拢（含谷底平坦收尾）时续推，零增加停滞耗时
                if (_step - base_max_steps) % 8 == 0:
                    rel_prog = (last_check_obj_tpol - obj_cur) / max(abs(last_check_obj_tpol), 1.0)
                    dx_shrinking = last_core_dx < 0.85 * last_check_dx_tpol
                    last_check_obj_tpol = obj_cur
                    last_check_dx_tpol = last_core_dx
                    if (
                        _step > base_max_steps
                        and rel_prog < 2.0e-6
                        and (not dx_shrinking)
                        and last_core_dx > 10.0 * dx_tol
                    ):
                        break
                    if _step == base_max_steps and (best_obj_tpol - obj_cur) / max(abs(best_obj_tpol), 1.0) < 1.0e-4:
                        break
            H_raw = jac_fn(x_cur)
            if H_raw is None or not is_sparse_matrix(H_raw) or int(H_raw.shape[1]) != n_st or int(H_raw.shape[0]) != r_cur.size:
                break
            H_csr = H_raw if getattr(H_raw, "format", None) == "csr" else H_raw.tocsr()
            H_safe = mask_inactive_csr_rows(H_csr, w_active)
            r_safe = np.where(w_active, r_cur, 0.0)
            rhs = np.asarray(H_safe.T @ (w_pos * r_safe), dtype=np.float64).ravel()
            if rhs.size != n_st or not np.all(np.isfinite(rhs)):
                break
            pin_c = detect_active_box_pinned_cols(
                x_cur, rhs, vc, float(v_min), float(v_max), margin=float(pin_margin)
            )
            op = scale_csr_transpose_to_csc_safe(H_safe, sw)

            def _solve_tangent_step(damp_val: float, use_scale: bool) -> Optional[np.ndarray]:
                nonlocal free_solver
                try:
                    if pin_c.size > 0:
                        dx_p, ok_p = solve_box_pinned_normal_equations(
                            op, None, rhs, pin_c, damping=float(damp_val), solver_cache=pin_cache
                        )
                        if ok_p and dx_p is not None and dx_p.size == n_st and np.all(np.isfinite(dx_p)):
                            return dx_p
                        return None
                    if free_solver is None:
                        free_solver = CholmodAAtNormalEquationSolver(
                            assume_fixed_pattern=False,
                            ordering_method="auto",
                            two_level_factorization=True,
                        )
                    dx_a, _ = free_solver.solve(
                        op,
                        rhs,
                        return_factor_diag=False,
                        damping=float(damp_val),
                        allow_slow_fallback=(n_st <= 2048),
                        auto_scale=bool(use_scale),
                    )
                    if dx_a is not None and dx_a.size == n_st and np.all(np.isfinite(dx_a)):
                        return dx_a
                except Exception:
                    return None
                return None

            dx_u: Optional[np.ndarray] = None
            used_ridge = False
            if ridge_lam > 0.0:
                dx_u = _solve_tangent_step(ridge_lam, True)
                if dx_u is not None:
                    used_ridge = True
            if dx_u is None:
                for damp_try in (0.0, 1.0e-10):
                    dx_u = _solve_tangent_step(damp_try, damp_try > 0.0)
                    if dx_u is not None:
                        break
            if dx_u is None or not np.all(np.isfinite(dx_u)):
                break
            core_dx = float(np.max(np.abs(dx_u[c_idx]))) if c_idx.size else 0.0
            last_core_dx = core_dx
            aux_dx = 0.0
            aux_ok = True
            if has_aux:
                aux_scale = np.maximum(np.abs(x_cur[aux_mask]), 1.0)
                aux_dx = float(np.max(np.abs(dx_u[aux_mask]) / aux_scale))
                aux_ok = bool(aux_dx <= aux_tol)
            if pin_c.size > 0:
                free_m = np.ones(n_st, dtype=bool)
                free_m[pin_c] = False
                pred_drop = 0.5 * float(np.dot(rhs[free_m], dx_u[free_m])) if np.any(free_m) else 0.0
            else:
                pred_drop = 0.5 * float(np.dot(rhs, dx_u))
            drop_tol_p = min(max(5.0e-4, 1.0e-5 * obj_cur), 2.0e-2, 0.05 * obj_cur) if obj_cur > 0.0 else 0.0
            # 一阶投影梯度 + 步长护栏（兼容极弱伪量测准孤岛刚体相角近零空间模）：
            # 杜绝未收敛大目标/小目标凭借宽松 pred_drop 误判收敛，同时不因准孤岛刚体鬼步阻断真驻点认证
            step_guard_p = bool(
                core_dx <= max(50.0 * dx_tol, 5.0e-2)
                and (aux_ok or aux_dx <= max(20.0 * aux_tol, 0.5))
            )
            quasi_island_p = False
            grad_guard_p = False
            if obj_cur > 0.0 and np.isfinite(pred_drop) and (-1.0e-9 <= pred_drop <= drop_tol_p):
                need_grad_chk = step_guard_p or (
                    core_dx <= 5.0
                    and (aux_ok or aux_dx <= max(20.0 * aux_tol, 0.5))
                    and pred_drop <= min(1.0e-4, 0.01 * obj_cur)
                )
                if need_grad_chk:
                    diag_op = sparse_row_sq_sum(op)
                    if diag_op.size == n_st:
                        g_proj_c, _ = projected_box_kkt_residual(
                            x_cur, rhs, diag_op, vc, float(v_min), float(v_max), core_cols=c_idx
                        )
                        if step_guard_p:
                            grad_guard_p = bool(np.isfinite(g_proj_c) and g_proj_c <= max(1.0e-3, 1000.0 * float(tol)))
                        else:
                            quasi_island_p = bool(np.isfinite(g_proj_c) and g_proj_c <= max(2.0e-4, 200.0 * float(tol)))
            drop_ok = bool(
                ((step_guard_p and grad_guard_p) or quasi_island_p)
                and (not used_ridge or ridge_lam <= 1.0)
                and obj_cur > 0.0
                and np.isfinite(pred_drop)
                and (-1.0e-9 <= pred_drop <= drop_tol_p)
            )
            if (
                not drop_ok
                and used_ridge
                and obj_cur > 0.0
                and (steps_done >= 8 or _step >= base_max_steps)
                and core_dx <= max(20.0 * dx_tol, 5.0e-2)
                and (aux_ok or aux_dx <= max(20.0 * aux_tol, 0.5))
            ):
                # 大残差非线性信赖域岭收敛复核：以真实未阻尼投影 KKT 梯度严格校验是否已抵达真驻点
                diag_op_r = sparse_row_sq_sum(op)
                if diag_op_r.size == n_st:
                    g_va_r, g_all_r = projected_box_kkt_residual(
                        x_cur, rhs, diag_op_r, vc, float(v_min), float(v_max), core_cols=c_idx
                    )
                    if (
                        np.isfinite(g_va_r)
                        and np.isfinite(g_all_r)
                        and g_va_r <= max(1.0e-4, 100.0 * float(tol))
                        and g_all_r <= max(5.0e-3, 5000.0 * float(tol))
                    ):
                        drop_ok = True
            if ((not used_ridge) and core_dx <= dx_tol and aux_ok) or drop_ok:
                hit_conv = True
                if drop_ok and not ((not used_ridge) and core_dx <= dx_tol and aux_ok):
                    last_core_dx = min(core_dx, float(np.sqrt(max(pred_drop, 0.0))))
                break

            def _try_line_search_tpol(dx_cand: np.ndarray, max_bt: int = 18):
                alpha_l = 1.0
                for _bt_l in range(max_bt):
                    x_try = x_cur + alpha_l * dx_cand
                    if vc.size:
                        x_try[vc] = np.clip(x_try[vc], float(v_min), float(v_max))
                    if retract_fn is not None:
                        retract_fn(x_cur, x_try)
                    if wrap_angles_fn is not None:
                        wrap_angles_fn(x_try)
                    if oob_fn is not None and oob_fn(x_try):
                        alpha_l *= 0.5
                        continue
                    z_try, r_try, o_try = eval_zr_fn(x_try)
                    if np.isfinite(o_try) and o_try < obj_cur - 1.0e-12 * max(obj_cur, 1.0):
                        return x_try, z_try, r_try, float(o_try), float(alpha_l)
                    alpha_l *= 0.5
                return None

            ls_best = _try_line_search_tpol(dx_u, max_bt=12 if used_ridge else 18)
            chosen_ridge = ridge_lam if used_ridge else 0.0
            chosen_pred = pred_drop
            # Marquardt-Nielsen 自适应信赖域岭：无论 core_dx 大小，只要无阻尼/小岭步回溯失败或步长受挫
            # (alpha <= 0.125，典型如 5σ 大残差二阶曲率过冲或准孤岛近零空间鬼步)，均按阶梯抬升标幺岭阻尼（上限 10.0）择优。
            if (ls_best is None or ls_best[4] <= 0.125) and chosen_ridge < 10.0:
                ridge_cands = (
                    (
                        min(10.0, max(ridge_lam * 4.0, 1.0e-4)),
                        min(10.0, max(ridge_lam * 16.0, 1.0e-2)),
                        min(10.0, max(ridge_lam * 64.0, 1.0e-1)),
                    )
                    if used_ridge
                    else (1.0e-4, 1.0e-2, 1.0e-1, 1.0)
                )
                for ridge_try in ridge_cands:
                    if used_ridge and ridge_try <= ridge_lam * 1.01:
                        continue
                    dx_r = _solve_tangent_step(ridge_try, True)
                    if dx_r is None:
                        continue
                    ls_r = _try_line_search_tpol(dx_r, max_bt=8)
                    if ls_r is not None and (ls_best is None or ls_r[3] < ls_best[3]):
                        ls_best = ls_r
                        chosen_ridge = float(ridge_try)
                        if pin_c.size > 0:
                            free_m_r = np.ones(n_st, dtype=bool)
                            free_m_r[pin_c] = False
                            chosen_pred = 0.5 * float(np.dot(rhs[free_m_r], dx_r[free_m_r])) if np.any(free_m_r) else 0.0
                        else:
                            chosen_pred = 0.5 * float(np.dot(rhs, dx_r))
                        if ls_r[4] >= 0.5:
                            break
            if ls_best is not None:
                prev_obj_tpol = obj_cur
                x_cur, z_cur, r_cur, obj_cur, alpha_acc = ls_best
                steps_done += 1
                if chosen_ridge > 0.0:
                    rho_tpol = (prev_obj_tpol - obj_cur) / max(chosen_pred * alpha_acc, 1.0e-12)
                    if alpha_acc >= 0.99 and rho_tpol >= 0.75:
                        ridge_lam = chosen_ridge * 0.4
                        if ridge_lam < 1.0e-8:
                            ridge_lam = 0.0
                    elif alpha_acc >= 0.5 and rho_tpol >= 0.25:
                        ridge_lam = chosen_ridge * 0.75
                    else:
                        ridge_lam = min(10.0, max(chosen_ridge * 2.5, 1.0e-4))
                else:
                    ridge_lam = 0.0
            else:
                break
    finally:
        if free_solver is not None:
            if hasattr(free_solver, "_reset_pardiso"):
                try:
                    free_solver._reset_pardiso()
                except Exception:
                    pass
            if hasattr(free_solver, "_cholmod_factor"):
                free_solver._cholmod_factor = None
        if owns_cache and pin_cache.get("solver") is not None:
            _ps = pin_cache.get("solver")
            if hasattr(_ps, "_reset_pardiso"):
                try:
                    _ps._reset_pardiso()
                except Exception:
                    pass
            pin_cache.clear()

    if steps_done == 0 and not hit_conv:
        return None
    if z_cur is None:
        z_cur, r_cur, obj_cur = eval_zr_fn(x_cur)
    return x_cur, z_cur, r_cur, float(obj_cur), int(steps_done), float(last_core_dx), bool(hit_conv)


def run_frozen_h0_plbfgs_polish(
    x_start: np.ndarray,
    obj_start: float,
    weight: np.ndarray,
    *,
    eval_zr_fn: Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray, float]],
    jac_fn: Callable[[np.ndarray], Any],
    v_cols: np.ndarray,
    a_cols: np.ndarray,
    v_min: float,
    v_max: float,
    oob_fn: Callable[[np.ndarray], bool],
    wrap_angles_fn: Optional[Callable[[np.ndarray], bool]] = None,
    retract_fn: Optional[Callable[[np.ndarray, np.ndarray], None]] = None,
    constraint_col_mask: Optional[np.ndarray] = None,
    gp_fn: Optional[Callable[[np.ndarray, float], Any]] = None,
    grad_fn: Optional[Callable[[np.ndarray, np.ndarray, bool], Optional[Tuple[np.ndarray, Optional[np.ndarray]]]]] = None,
    beta: float = 1.0e-2,
    max_steps: int = 40,
    max_extend_steps: int = 120,
    max_reanchors: int = 3,
    memory: int = 12,
    kkt_tol: float = 5.0e-6,
    va_end: Optional[int] = None,
    core_cols: Optional[np.ndarray] = None,
    endgame_mode: bool = False,
    tol: float = 1.0e-6,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float]]:
    """冻结稳定预条件器 H_0 = (G(x_0) + β D)^{-1} 的零新增分解 P-LBFGS 尾部抛光。

    在强弯曲/负二阶曲率大残差谷中，外层信赖域反复调节阻尼会不断改写 H_0 尺度并重置 AA，
    引发周期 5~7 步阻尼乒乓。本函数单轮仅做 1 次 CHOLMOD/PARDISO 稳定阻尼分解，在后续
    max_steps（及持续下降冲刺时的 max_extend_steps）步中保持恒定预条件度量执行经典双循环
    L-BFGS + 回溯线搜索，最后可选叠精确 Golub-Pereyra 线性子块投影；若单轮带来显著目标
    下降（>= 0.1%）且尚未抵达驻点，则自动在最新状态重锚 H_0 续抛（最多 ``max_reanchors`` 次），
    以极低代价滑过长弯曲谷底并将投影 KKT 梯度压至驻点精度。
    当 ``endgame_mode=True`` 时启用全对角均质阻尼（免疫零注入切平面锁死）并按核心/全量投影 KKT
    驻点条件提前结束，用于主循环未收敛终局的负曲率谷底收尾。
    返回 ``(x_best, z_best, r_best, obj_best, kkt_inf, core_step)``；无改善返回 ``None``。
    """
    va_kkt_lim = max(1.0e-4, 100.0 * float(tol))
    all_kkt_lim = max(5.0e-3, 5000.0 * float(tol))
    core_cols_arr = (
        np.asarray(core_cols, dtype=np.intp).ravel()
        if core_cols is not None and np.asarray(core_cols).size > 0
        else None
    )

    def _compute_va_all_kkt(rhs_v: np.ndarray, dg_v: np.ndarray, free_m: np.ndarray) -> Tuple[float, float]:
        sc_g = np.abs(rhs_v) / np.maximum(dg_v, 1.0)
        sc_g = np.where(free_m, sc_g, 0.0)
        k_all = float(np.max(sc_g)) if sc_g.size else 0.0
        if core_cols_arr is not None:
            valid_cc = core_cols_arr[(core_cols_arr >= 0) & (core_cols_arr < int(sc_g.size))]
            k_va = float(np.max(sc_g[valid_cc])) if valid_cc.size else k_all
        elif va_end is not None and 0 < int(va_end) < int(sc_g.size):
            k_va = float(np.max(sc_g[: int(va_end)]))
        else:
            k_va = k_all
        return k_va, k_all

    def _active_box_free_mask(xv: np.ndarray, rhsv: np.ndarray, n_st: int) -> np.ndarray:
        free_m = np.ones(n_st, dtype=bool)
        if v_cols.size > 0:
            vp = xv[v_cols]
            rp = rhsv[v_cols]
            pin_v = v_cols[
                ((vp <= float(v_min) + 5.0e-4) & (rp < 0.0))
                | ((vp >= float(v_max) - 5.0e-4) & (rp > 0.0))
            ]
            if pin_v.size > 0:
                free_m[pin_v] = False
        return free_m

    def _weighted_jac_diag(H_csr: Any, w_pos: np.ndarray, n_st: int) -> np.ndarray:
        if H_csr.nnz == 0:
            return np.zeros(n_st, dtype=np.float64)
        dg = sparse_col_sq_sum(H_csr, w_pos)
        if dg.size == n_st:
            return dg
        out_dg = np.zeros(n_st, dtype=np.float64)
        k_cpy = min(int(dg.size), int(n_st))
        if k_cpy > 0:
            out_dg[:k_cpy] = dg[:k_cpy]
        return out_dg

    def _single_h0_polish(
        x_in: np.ndarray,
        obj_in: float,
        slv: CholmodAAtNormalEquationSolver,
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float, bool]]:
        from scipy.sparse import csc_matrix as _csc, hstack as _hstack

        n_st = int(x_in.size)
        if n_st == 0 or not np.isfinite(obj_in):
            return None
        w_raw = np.asarray(weight, dtype=np.float64).ravel()
        w_pos = np.where(np.isfinite(w_raw) & (w_raw > 0.0), w_raw, 0.0)
        w_active = w_pos > 0.0
        w_all_active = bool(np.all(w_active))
        sw = np.sqrt(w_pos)
        x_c = x_in.copy()
        z_c, r_c, o_c = eval_zr_fn(x_c)
        if not np.isfinite(o_c):
            return None
        H0 = jac_fn(x_c)
        if not is_sparse_matrix(H0) or int(H0.shape[1]) != n_st or int(H0.shape[0]) != w_pos.size:
            return None
        H0_csr = H0 if getattr(H0, "format", None) == "csr" else H0.tocsr()
        H0_safe = H0_csr if w_all_active else mask_inactive_csr_rows(H0_csr, w_active)
        safe_r0 = r_c if w_all_active else np.where(w_active, r_c, 0.0)
        rhs0 = np.asarray(H0_safe.T @ (w_pos * safe_r0), dtype=np.float64).ravel()
        dg0 = _weighted_jac_diag(H0_safe, w_pos, n_st)
        free = _active_box_free_mask(x_c, rhs0, n_st)
        free_all = bool(np.all(free))
        A0 = scale_csr_transpose_to_csc_safe(H0_safe, sw)
        cm0 = None if endgame_mode else constraint_col_mask
        if not free_all:
            a0_d = A0.data.copy()
            a0_d[~free[A0.indices]] = 0.0
            A0_z = _csc((a0_d, A0.indices, A0.indptr), shape=A0.shape, copy=False)
            pin_idx = np.flatnonzero(~free)
            E_p = _csc(
                (np.ones(pin_idx.size, dtype=np.float64), pin_idx.astype(np.int32), np.arange(pin_idx.size + 1, dtype=np.int32)),
                shape=(n_st, int(pin_idx.size)),
            )
            A0 = _hstack([A0_z, E_p], format="csc")
            if cm0 is not None:
                cm0 = np.concatenate((np.asarray(cm0, dtype=bool).ravel(), np.zeros(int(pin_idx.size), dtype=bool)))
        try:
            dx0, _ = slv.solve(
                A0,
                rhs0 if free_all else np.where(free, rhs0, 0.0),
                return_factor_diag=False,
                damping=float(beta),
                auto_scale=True,
                constraint_col_mask=cm0,
            )
            if dx0.size != n_st or not np.all(np.isfinite(dx0)):
                return None
        except Exception:
            return None

        def _h0_apply(vec: np.ndarray) -> Optional[np.ndarray]:
            vec_in = vec if free_all else np.where(free, vec, 0.0)
            out = slv.solve_with_cached_factor_scaled(vec_in)
            if out is None or out.size != n_st or not np.all(np.isfinite(out)):
                return None
            return out if free_all else np.where(free, out, 0.0)

        lb = PreconditionedLBFGS(memory=memory)
        improved = False
        endgame_hit = False
        last_kkt = np.inf
        last_va_kkt = np.inf
        last_core_dx = np.inf
        kkt0 = np.inf
        base_steps = max(1, int(max_steps))
        hard_steps = max(base_steps, int(max_extend_steps))
        obj_hist: List[float] = [float(o_c)]
        kkt_hist: List[float] = []
        dg_cur: np.ndarray = dg0
        dg_fresh: bool = True
        cached_grad: Optional[Tuple[np.ndarray, np.ndarray, bool]] = (rhs0, dg0, True)

        def _eval_grad_step(xv: np.ndarray, rv: np.ndarray, need_diag: bool) -> Optional[Tuple[np.ndarray, np.ndarray, bool]]:
            if grad_fn is not None:
                res_g = grad_fn(xv, rv, need_diag)
                if res_g is None:
                    return None
                rhs_g, dg_g = res_g
                if rhs_g is None or int(rhs_g.size) != n_st:
                    return None
                if need_diag and dg_g is not None and int(dg_g.size) == n_st:
                    return rhs_g, dg_g, True
                return rhs_g, dg_cur, False
            Hk = jac_fn(xv)
            if not is_sparse_matrix(Hk) or int(Hk.shape[1]) != n_st:
                return None
            Hk_csr = Hk if getattr(Hk, "format", None) == "csr" else Hk.tocsr()
            Hk_safe = Hk_csr if w_all_active else mask_inactive_csr_rows(Hk_csr, w_active)
            safe_rk = rv if w_all_active else np.where(w_active, rv, 0.0)
            rhsk_l = np.asarray(Hk_safe.T @ (w_pos * safe_rk), dtype=np.float64).ravel()
            if need_diag:
                return rhsk_l, _weighted_jac_diag(Hk_safe, w_pos, n_st), True
            return rhsk_l, dg_cur, False

        def _try_polish_step(d_vec: np.ndarray, al_p: float) -> Tuple[bool, float]:
            nonlocal x_c, z_c, r_c, o_c, improved, cached_grad
            xn = x_c + al_p * d_vec
            if retract_fn is not None:
                retract_fn(x_c, xn)
            wrapped_ang = False
            if wrap_angles_fn is not None:
                wrapped_ang = bool(wrap_angles_fn(xn))
            if v_cols.size > 0:
                _v_eps_p = min(1.0e-6, 0.25 * max(0.0, float(v_max) - float(v_min)))
                xn[v_cols] = np.clip(xn[v_cols], float(v_min) + _v_eps_p, float(v_max) - _v_eps_p)
            if oob_fn(xn):
                return False, float("nan")
            zn, rn, on = eval_zr_fn(xn)
            if np.isfinite(on) and on < o_c - max(1.0e-13, 1.0e-11 * (abs(o_c) + 1.0)):
                x_c, z_c, r_c, o_c = xn, zn, rn, on
                improved = True
                cached_grad = None
                if wrapped_ang:
                    lb.reset()
                return True, float(on)
            return False, float(on)

        for _step in range(hard_steps):
            if _step >= base_steps:
                win_ref = obj_hist[-11] if len(obj_hist) >= 11 else obj_hist[0]
                recent_ref = obj_hist[-6] if len(obj_hist) >= 6 else obj_hist[0]
                near_valley = bool(
                    np.isfinite(last_kkt)
                    and last_kkt <= 5.0e-2
                    and np.isfinite(last_core_dx)
                    and last_core_dx <= 0.35
                )
                still_dropping = near_valley and ((win_ref - o_c) > max(1.0e-6, 1.0e-4 * (abs(o_c) + 1.0)))
                kkt_sprinting = (
                    near_valley
                    and np.isfinite(kkt0)
                    and kkt0 > 0.0
                    and last_kkt <= 0.5 * kkt0
                    and (recent_ref - o_c) > max(1.0e-10, 1.0e-7 * (abs(o_c) + 1.0))
                )
                if not (still_dropping or kkt_sprinting):
                    break
            if cached_grad is None:
                need_dg_step = (_step == 0) or ((_step % 8) == 0)
                ev_g = _eval_grad_step(x_c, r_c, need_dg_step)
                if ev_g is None:
                    break
                rhsk, dgk, dg_fresh = ev_g
                if dg_fresh:
                    dg_cur = dgk
                cached_grad = (rhsk, dgk, dg_fresh)
            else:
                rhsk, dgk, dg_fresh = cached_grad
            gk = -rhsk
            # 动态刷新活跃盒约束掩码（与 H_0 初始自由集交集保证冻结预条件器子空间相容，新贴边时清空旧割线）
            free_step = free & _active_box_free_mask(x_c, rhsk, n_st)
            if not np.array_equal(free_step, free):
                free = free_step
                free_all = bool(np.all(free))
                lb.reset()
            last_va_kkt, last_kkt = _compute_va_all_kkt(rhsk, dgk, free)
            kkt_hist.append(float(last_kkt))
            if _step == 0:
                kkt0 = last_kkt
            # 停滞早停门控：连续 6 步目标几乎无下降（<1e-5）且 KKT 未实质衰减时立刻退出，避免白跑 40~100 次雅可比与回代
            if _step >= 10 and len(obj_hist) >= 7 and len(kkt_hist) >= 7:
                o_prev6 = obj_hist[-7]
                k_prev6 = kkt_hist[-7]
                if (
                    np.isfinite(o_prev6)
                    and np.isfinite(o_c)
                    and (o_prev6 - o_c) <= max(1.0e-12, 1.0e-5 * (abs(o_c) + 1.0))
                    and np.isfinite(k_prev6)
                    and last_kkt >= 0.85 * k_prev6
                ):
                    break
            lb.observe(x_c, gk, active_mask=(None if free_all else free))
            d_dir = lb.compute_direction(gk, _h0_apply, active_mask=(None if free_all else free))
            used_lbfgs_dir = d_dir is not None
            if d_dir is None:
                d_dir = _h0_apply(rhsk)
            if d_dir is None or not np.all(np.isfinite(d_dir)):
                break
            mv = float(np.max(np.abs(d_dir[v_cols]))) if v_cols.size else 0.0
            ma = float(np.max(np.abs(d_dir[a_cols]))) if a_cols.size else 0.0
            last_core_dx = max(mv, ma)
            if endgame_mode or (last_kkt <= float(kkt_tol) and last_core_dx <= 5.0e-4):
                # 仅在进入早停/终局复核门控时精确刷新对角线，保障与每步现算对角线 100% 等价的 KKT 验收精度
                if (not dg_fresh) and (
                    (last_kkt <= 2.0 * max(float(kkt_tol), all_kkt_lim))
                    or (last_va_kkt <= 2.0 * va_kkt_lim)
                ):
                    ev_exact = _eval_grad_step(x_c, r_c, True)
                    if ev_exact is not None:
                        rhsk, dgk, dg_fresh = ev_exact
                        dg_cur = dgk
                        cached_grad = (rhsk, dgk, True)
                        last_va_kkt, last_kkt = _compute_va_all_kkt(rhsk, dgk, free)
                        kkt_hist[-1] = float(last_kkt)
                # 贴墙变量在投影步后可能需释放，早停前必须按完整活跃盒集复验 KKT；
                # 若 full_free 相比当前收缩集 free 新增了待出墙释放变量，严禁误标 endgame_hit=True 中断外层重锚定
                full_free = _active_box_free_mask(x_c, rhsk, n_st)
                full_va_kkt, full_kkt = _compute_va_all_kkt(rhsk, dgk, full_free)
                has_new_release = bool(np.any(full_free & (~free)))
                if (
                    endgame_mode
                    and (not has_new_release)
                    and full_va_kkt <= va_kkt_lim
                    and full_kkt <= all_kkt_lim
                    and last_core_dx <= 5.0e-3
                ):
                    endgame_hit = True
                    break
                if (not has_new_release) and full_kkt <= float(kkt_tol) and last_core_dx <= 5.0e-4:
                    break
            sc = 1.0
            if mv > 0.35:
                sc = min(sc, 0.35 / mv)
            if ma > 0.75:
                sc = min(sc, 0.75 / ma)
            acc_p = False
            using_lbfgs_dir = used_lbfgs_dir and lb.pair_count >= 2
            ls_slope_p = -float(np.dot(rhsk, d_dir))
            if using_lbfgs_dir:
                for al_p in (sc, 0.5 * sc, 0.25 * sc, 0.1 * sc):
                    acc_p, _ = _try_polish_step(d_dir, al_p)
                    if acc_p:
                        break
            else:
                al_p = float(sc)
                for _ls_p in range(8):
                    acc_p, on = _try_polish_step(d_dir, al_p)
                    if acc_p:
                        break
                    if np.isnan(on):
                        al_p *= 0.5
                    elif np.isfinite(on) and ls_slope_p < 0.0:
                        denom_p = 2.0 * (on - o_c - ls_slope_p * al_p)
                        if np.isfinite(denom_p) and denom_p > 1.0e-30:
                            al_q = (-ls_slope_p * al_p * al_p) / denom_p
                            min_frac_p = 0.1 if _ls_p < 2 else 1.0e-5
                            al_p = float(np.clip(al_q, min_frac_p * al_p, 0.5 * al_p))
                        else:
                            al_p *= 0.25
                    else:
                        al_p *= 0.25
                    if al_p < 1.0e-10:
                        break
            if not acc_p:
                # 仅当失败方向确实来自 L-BFGS 时才清空割线历史并回退重试 H_0 方向，并弹出未配对的 kkt_hist 保持步号同步
                if used_lbfgs_dir and lb.pair_count > 0:
                    if kkt_hist:
                        kkt_hist.pop()
                    lb.reset()
                    continue
                break
            obj_hist.append(float(o_c))

        if gp_fn is not None and np.isfinite(o_c) and not endgame_hit:
            try:
                gp_out = gp_fn(x_c, o_c)
                if gp_out is not None and np.isfinite(gp_out[3]) and gp_out[3] < o_c:
                    dx_gp = gp_out[0] - x_c
                    mv_gp = float(np.max(np.abs(dx_gp[v_cols]))) if v_cols.size else 0.0
                    ma_gp = float(np.max(np.abs(dx_gp[a_cols]))) if a_cols.size else 0.0
                    if max(mv_gp, ma_gp) > 0.0:
                        gp_dx = max(mv_gp, ma_gp)
                        last_core_dx = gp_dx if not np.isfinite(last_core_dx) else max(last_core_dx, gp_dx)
                    x_c, z_c, r_c, o_c = gp_out
                    improved = True
                    cached_grad = None
            except Exception:
                pass
        if not improved and not endgame_hit and o_c >= obj_in:
            return None
        if cached_grad is None or (not cached_grad[2]):
            ev_fin = _eval_grad_step(x_c, r_c, True)
            if ev_fin is not None:
                cached_grad = ev_fin
        if cached_grad is not None:
            rhsf, dgf, _ = cached_grad
            free_f = _active_box_free_mask(x_c, rhsf, n_st)
            last_va_kkt, last_kkt = _compute_va_all_kkt(rhsf, dgf, free_f)
            endgame_hit = bool(
                endgame_mode and last_va_kkt <= va_kkt_lim and last_kkt <= all_kkt_lim and last_core_dx <= 5.0e-3
            )
        return x_c, z_c, r_c, o_c, last_kkt, last_core_dx, endgame_hit

    cur_x = x_start
    cur_o = float(obj_start)
    best_res: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float]] = None
    n_rounds = 1 + max(0, int(max_reanchors))
    # 跨重锚共享同一求解器实例与符号重排模式，消除每轮重锚重复执行 PARDISO phase=11
    shared_pol_slv = CholmodAAtNormalEquationSolver(
        assume_fixed_pattern=False,
        ordering_method="auto",
        two_level_factorization=True,
    )
    try:
        for _rr in range(n_rounds):
            res_r = _single_h0_polish(cur_x, cur_o, shared_pol_slv)
            if res_r is None:
                break
            drop_r = cur_o - float(res_r[3])
            best_res = (res_r[0], res_r[1], res_r[2], res_r[3], res_r[4], res_r[5])
            cur_x = res_r[0]
            cur_o = float(res_r[3])
            if res_r[6]:
                break
            if float(res_r[4]) <= max(5.0e-5, float(kkt_tol)) and float(res_r[5]) <= 5.0e-3:
                break
            if endgame_mode:
                if drop_r < max(1.0e-3, 1.0e-3 * abs(cur_o)):
                    break
            else:
                # 仅当已进入近谷底高曲率区间且本轮产生实质目标下降时重锚 H_0 续抛，防止远端大步长区白耗重分解
                if float(res_r[4]) > 1.0e-2 or float(res_r[5]) > 1.0e-1:
                    break
                if drop_r < max(1.0e-4, 1.0e-3 * abs(cur_o)):
                    break
    finally:
        if hasattr(shared_pol_slv, "_reset_pardiso"):
            try:
                shared_pol_slv._reset_pardiso()
            except Exception:
                pass
        if hasattr(shared_pol_slv, "_cholmod_factor"):
            shared_pol_slv._cholmod_factor = None
    return best_res
