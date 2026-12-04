"""统一非线性加权最小二乘（WLS）求解骨架核心组件。

将跨 ac_se / dc_se / hybrid_electric_se / multi_energy_se / fluid_se 共享的
贴边积极集约化求解、约束感知 AAT 正规方程求解与分级 LM 护栏、标幺有利降幅信赖域
钳制与 Anderson 二阶外推验收收敛至单一真相源，实现“一处升级、全系生效”。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import numpy as np

from secore.se_math import (
    CholmodAAtNormalEquationSolver,
    full_normal_equation_from_lower,
    is_sparse_matrix,
    solve_box_pinned_normal_equations,
)


@dataclass(frozen=True)
class SolveFactorSnapshot:
    """单次线性分解的强类型因子快照，用于杜绝隐式缩放/阻尼因子污染冻结步与 BDR 缓存。"""

    h_id: int
    solver: Any = None
    factor: Any = None
    is_unscaled_undamped: bool = False

    def matches(self, H: Any, *, require_unscaled_undamped: bool = True) -> bool:
        if H is None or int(self.h_id) != id(H):
            return False
        if require_unscaled_undamped and not self.is_unscaled_undamped:
            return False
        return True

    def get_factor(self, H: Any, *, require_unscaled_undamped: bool = True) -> Any:
        if not self.matches(H, require_unscaled_undamped=require_unscaled_undamped):
            return None
        return self.factor

    def get_solver(self, H: Any, *, require_unscaled_undamped: bool = True) -> Any:
        if not self.matches(H, require_unscaled_undamped=require_unscaled_undamped):
            return None
        return self.solver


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
    return SolveFactorSnapshot(
        h_id=id(H),
        solver=solver,
        factor=factor,
        is_unscaled_undamped=bool(is_unscaled_undamped),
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
    lm_guard_ladder: Sequence[float] = (1e-2, 1e-1, 1.0, 10.0),
    fallback_ladder: Sequence[float] = (1e-2, 1e-1, 1.0, 10.0),
    auto_scale: bool = True,
) -> Tuple[Optional[np.ndarray], bool, float, bool]:
    """统一贴边积极集子空间约化求解 + 无阻尼过冲分级 LM 护栏 + 失败自动 LM 兜底。

    返回 ``(dx_pin, pin_ok, new_step_damping, used_lm_guard)``。
    """
    used_lm_guard = False
    cur_damp = float(step_damping)
    dx_pin, pin_ok = solve_box_pinned_normal_equations(
        solve_operand,
        solve_gain,
        rhs,
        pinned_cols,
        damping=cur_damp,
        solver_cache=box_pin_cache,
        auto_scale=auto_scale,
    )
    if pin_ok and cur_damp == 0.0 and needs_lm_guard_fn(dx_pin, strict_step=True):
        for beta_try in lm_guard_ladder:
            dx_lm, lm_ok = solve_box_pinned_normal_equations(
                solve_operand,
                solve_gain,
                rhs,
                pinned_cols,
                damping=float(beta_try),
                solver_cache=box_pin_cache,
                auto_scale=auto_scale,
            )
            if lm_ok:
                dx_pin = dx_lm
                cur_damp = float(beta_try)
                used_lm_guard = True
                if not needs_lm_guard_fn(dx_pin, strict_step=False):
                    break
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
            )
            if lm_ok:
                dx_pin = dx_lm
                pin_ok = True
                cur_damp = float(beta_try)
                break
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
    )
    solved_ok = bool(dx.size == 0 or np.all(np.isfinite(dx)))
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
    if can_try_guard and cur_damp == 0.0 and needs_lm_guard_fn(dx, strict_step=True):
        for beta_try in lm_guard_ladder:
            dx_lm, _ = aat_solver.solve(
                solve_operand,
                rhs,
                return_factor_diag=False,
                damping=float(beta_try),
                allow_slow_fallback=(int(n_state) < 500 or float(beta_try) >= 10.0),
                auto_scale=auto_scale,
                constraint_col_mask=eff_cm,
            )
            if dx_lm.size == dx.size and np.all(np.isfinite(dx_lm)):
                dx = dx_lm
                cur_damp = float(beta_try)
                solved_ok = True
                used_lm_guard = True
                if not needs_lm_guard_fn(dx, strict_step=False):
                    break
    return dx, normal_factor_diag, float(cur_damp), solved_ok, undamped_spd_failed, used_lm_guard


def _normal_gain_matvec(solve_operand: Any, solve_gain: Any, vec: np.ndarray) -> Optional[np.ndarray]:
    """高效计算正规方程矩阵乘积 ``G @ vec``（优先稀疏 ``A @ (A^T @ vec)``，仅 2 次 O(nnz) SpMV）。"""
    v = np.asarray(vec, dtype=np.float64).ravel()
    if solve_operand is not None and is_sparse_matrix(solve_operand):
        return np.asarray(solve_operand.dot(solve_operand.T.dot(v)), dtype=np.float64).ravel()
    if solve_gain is not None:
        if is_sparse_matrix(solve_gain):
            csc = solve_gain if getattr(solve_gain, "format", None) == "csc" else solve_gain.tocsc()
            counts = np.diff(csc.indptr).astype(np.int64, copy=False)
            cols = np.repeat(np.arange(int(csc.shape[1]), dtype=np.int64), counts)
            g_sym = full_normal_equation_from_lower(csc) if (cols.size > 0 and bool(np.all(csc.indices >= cols))) else csc
            return np.asarray(g_sym.dot(v), dtype=np.float64).ravel()
        return np.asarray(solve_gain @ v, dtype=np.float64).ravel()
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
        )
        if not ok or dx is None or dx.size != n_state or not np.all(np.isfinite(dx)):
            return None, cur_pin, True, False
    elif solve_operand is not None and aat_solver is not None:
        eff_cm = align_constraint_col_mask(constraint_col_mask, int(solve_operand.shape[1])) if auto_scale else None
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
    lo_target = float(v_min) + float(bound_eps)
    hi_target = float(v_max) - float(bound_eps)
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
        reg_quad = float(np.dot(dx * dx, np.maximum(d_arr, 1e-12)))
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
    cand = project_fn(x_prop) if project_fn is not None else x_prop
    if cand is None or not np.all(np.isfinite(cand)):
        aa_accel.on_rejected()
        return None
    if out_of_bounds_fn is not None and out_of_bounds_fn(cand):
        aa_accel.on_rejected()
        return None
    aa_obj = float(eval_obj_fn(cand))
    if np.isfinite(aa_obj) and aa_obj < float(cur_objective) - max(1e-12, 1e-10 * (abs(float(cur_objective)) + 1.0)):
        if x_cur.size:
            jump = float(np.max(np.abs(cand - x_cur) / dyn_scale)) if dyn_scale is not None else float(np.max(np.abs(cand - x_cur)))
        else:
            jump = 0.0
        aa_accel.on_accepted(step_norm=jump)
        return cand, aa_obj
    aa_accel.on_rejected()
    return None
