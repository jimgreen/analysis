"""状态估计 BDR 与求解器共享策略底座（迈向统一 BDR 编排引擎的公共复用层）。

将跨 ac_se / dc_se / hy-el / hy-me / fluid_se 重复出现的策略判定、缓存键强绑定、
收敛异常预热触发、fast_clean 严格下界残差回填、终解后验一致性重纳入检验与
受控尾段标幺 Woodbury 热启动抽取至单一真相源，实现“一处修复、全系生效”。
"""

from __future__ import annotations

import math
from typing import Any, Callable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.sparse import issparse

from secore.se_math import (
    CholmodAAtNormalEquationSolver,
    solve_woodbury_after_row_removal,
)


def ensure_usable_aat_solver(
    solver: Optional[CholmodAAtNormalEquationSolver],
    *,
    assume_fixed_pattern: bool = True,
) -> Optional[CholmodAAtNormalEquationSolver]:
    """若共享 AAT 求解器实例已无任何可用快速后端（PARDISO 与 CHOLMOD 均不可用），则重建新实例；
    若在纯 MKL PARDISO 环境下仅 CHOLMOD 被禁用而 PARDISO 仍健康，直接复用原实例避免句柄反复销毁重建。
    """
    if solver is None:
        return None
    if hasattr(solver, "has_usable_backend"):
        if not solver.has_usable_backend():
            return CholmodAAtNormalEquationSolver(assume_fixed_pattern=assume_fixed_pattern)
        return solver
    if getattr(solver, "_cholmod_disabled", False):
        return CholmodAAtNormalEquationSolver(assume_fixed_pattern=assume_fixed_pattern)
    return solver


def extract_bound_factor(entry: Any, H: Any) -> Any:
    """从 (id(H), factor) 强绑定缓存项中安全提取因子；仅当 H 非空且 id(H) 严格匹配时返回有效因子。"""
    if H is None or not isinstance(entry, tuple) or len(entry) != 2:
        return None
    if entry[0] == id(H):
        return entry[1]
    return None


def compute_fast_clean_normalized_lower_bound(
    residual: Optional[np.ndarray],
    weights: np.ndarray,
    active_mask: Optional[np.ndarray],
    is_protected: np.ndarray,
) -> np.ndarray:
    """在 fast_clean 提前退出时为活跃非保护量测回填严格免费下界 |r_i| * sqrt(w_i)（<= 精确 r_N），
    避免下游报表将实际存在观测噪声的残差误展示为全 0.0。
    """
    n_rows = int(np.asarray(weights).size)
    out = np.zeros(n_rows, dtype=np.float64)
    if residual is None or int(np.asarray(residual).size) != n_rows or n_rows == 0:
        return out
    r_arr = np.asarray(residual, dtype=np.float64)
    w_arr = np.asarray(weights, dtype=np.float64)
    prot = np.asarray(is_protected, dtype=bool)
    mask = (~prot) & (w_arr > 0.0) & np.isfinite(r_arr) & np.isfinite(w_arr)
    if active_mask is not None and int(np.asarray(active_mask).size) == n_rows:
        mask &= np.asarray(active_mask, dtype=bool)
    if np.any(mask):
        out[mask] = np.abs(r_arr[mask]) * np.sqrt(w_arr[mask])
    return out


def detect_converged_residual_anomaly(
    residual: Optional[np.ndarray],
    weights: np.ndarray,
    is_pseudo: np.ndarray,
    threshold: float,
    *,
    v_values: Optional[np.ndarray] = None,
    v_min: float = 0.0,
    v_max: float = float("inf"),
    min_real_count: int = 12,
) -> bool:
    """检测“表观已收敛但真实量测加权残差整体畸高（中位数/P85 异常或贴墙伴随 P85 畸高）”的强多坏数据掩蔽态，
    用于主动触发 Schweppe-GM 杠杆感知鲁棒预热。
    """
    if residual is None:
        return False
    r_arr = np.asarray(residual, dtype=np.float64)
    w_arr = np.asarray(weights, dtype=np.float64)
    p_arr = np.asarray(is_pseudo, dtype=bool)
    if r_arr.size == 0 or r_arr.size != w_arr.size or r_arr.size != p_arr.size:
        return False
    real_mask = (~p_arr) & (w_arr > 1.0e-3) & (w_arr <= 1.0e5)
    if int(np.count_nonzero(real_mask)) < int(min_real_count):
        return False
    u_real = np.sqrt(w_arr[real_mask]) * np.abs(r_arr[real_mask])
    fin_u = u_real[np.isfinite(u_real)]
    if fin_u.size < int(min_real_count):
        return False
    p85_u = float(np.percentile(fin_u, 85.0))
    med_u = float(np.median(fin_u))
    v_pin_anom = False
    if v_values is not None:
        v_arr = np.asarray(v_values, dtype=np.float64)
        v_fin = v_arr[np.isfinite(v_arr)]
        if v_fin.size > 0:
            v_pin_anom = bool(
                float(v_fin.min()) <= float(v_min) + 0.04
                or float(v_fin.max()) >= float(v_max) - 0.04
            )
    tau = float(threshold)
    return bool(
        (p85_u > max(6.0, 2.0 * tau) and med_u > max(2.2, 0.75 * tau))
        or (v_pin_anom and p85_u > max(4.0, 1.3 * tau))
    )


def select_post_bdr_re_inclusion_candidates(
    removed_items: Sequence[Any],
    residual_post: np.ndarray,
    base_weights: np.ndarray,
    active_mask: np.ndarray,
    tau: float,
    *,
    ratio: float = 0.55,
) -> Tuple[List[int], List[int]]:
    """终解后验一致性重纳入候筛选取：
    在终解处以 sqrt(w_i) * |r_i| <= ratio * tau 回检被删量测，返回 (removed列表索引, 量测行索引)。
    """
    n_base = int(np.asarray(base_weights).size)
    r_arr = np.asarray(residual_post, dtype=np.float64)
    w_arr = np.asarray(base_weights, dtype=np.float64)
    act = np.asarray(active_mask, dtype=bool)
    pos_list: List[int] = []
    row_list: List[int] = []
    gate = float(ratio) * float(tau)
    for pos_i, item in enumerate(removed_items):
        r_idx = getattr(item, "row_pos", None)
        if r_idx is None:
            continue
        r_int = int(r_idx)
        if 0 <= r_int < n_base and r_int < r_arr.size and not act[r_int]:
            w_orig = float(w_arr[r_int])
            if np.isfinite(w_orig) and w_orig > 0.0:
                rp = float(r_arr[r_int])
                if np.isfinite(rp) and math.sqrt(w_orig) * abs(rp) <= gate:
                    pos_list.append(pos_i)
                    row_list.append(r_int)
    return pos_list, row_list


def validate_post_bdr_re_inclusion(
    cand_rows: Sequence[int],
    trial_res: Any,
    orig_res: Any,
    base_weights: np.ndarray,
    tau: float,
    *,
    max_u_ratio: float = 0.85,
) -> bool:
    """校验事务性重纳入热启重算结果是否严格满足收敛、恢复行一致性（<= 0.85*tau）与目标函数有界准则。"""
    n_base = int(np.asarray(base_weights).size)
    if (
        not cand_rows
        or trial_res is None
        or not bool(getattr(trial_res, "converged", False))
        or trial_res.x is None
        or not np.all(np.isfinite(trial_res.x))
        or trial_res.residual is None
        or int(trial_res.residual.size) != n_base
    ):
        return False
    rows_idx = np.asarray(cand_rows, dtype=np.intp)
    u_ra = np.sqrt(np.maximum(np.asarray(base_weights, dtype=np.float64)[rows_idx], 0.0)) * np.abs(
        np.asarray(trial_res.residual, dtype=np.float64)[rows_idx]
    )
    orig_obj = float(getattr(orig_res, "objective", float("inf")))
    trial_obj = float(getattr(trial_res, "objective", float("inf")))
    obj_cap = max(
        orig_obj * 1.5 + 1.0e-2,
        orig_obj + 0.8 * float(len(cand_rows)) * (float(tau) * float(tau)),
    )
    return bool(
        np.all(np.isfinite(u_ra))
        and float(np.max(u_ra)) <= float(max_u_ratio) * float(tau)
        and np.isfinite(trial_obj)
        and trial_obj <= obj_cap
    )


def try_scaled_woodbury_tail_warm_start(
    factor: Any,
    H: Any,
    residual: np.ndarray,
    cur_weights: np.ndarray,
    removed_local_rows: Sequence[int],
    state_scales: np.ndarray,
    base_x: np.ndarray,
    apply_bounds_fn: Callable[[np.ndarray], Optional[np.ndarray]],
    eval_trial_obj_fn: Callable[[np.ndarray], float],
) -> Optional[np.ndarray]:
    """统一的受控尾段小批量标幺 Woodbury 一步热启动：
    基于已校验与 H 强绑定的分解因子计算删行后一步精确校正，仅在物理可行且加权目标严格下降时返回候选初值。
    """
    if factor is None or H is None or not issparse(H) or not removed_local_rows:
        return None
    try:
        sc = np.asarray(state_scales, dtype=np.float64)
        if sc.size != int(H.shape[1]) or sc.size != int(base_x.size):
            return None
        H_pu = H.tocsr(copy=True)
        if H_pu.nnz > 0:
            H_pu.data *= sc[H_pu.indices]
        w_cur = np.asarray(cur_weights, dtype=np.float64)
        w_trial = w_cur.copy()
        w_trial[list(removed_local_rows)] = 0.0
        r_arr = np.asarray(residual, dtype=np.float64)
        rhs_pu = np.asarray(H_pu.T @ (w_trial * r_arr), dtype=np.float64).ravel()
        dx_pu, _ = solve_woodbury_after_row_removal(
            factor,
            H_pu,
            w_cur,
            list(removed_local_rows),
            rhs_pu,
        )
        if dx_pu is None or int(dx_pu.size) != int(base_x.size) or not np.all(np.isfinite(dx_pu)):
            return None
        cand_x = apply_bounds_fn(np.asarray(base_x, dtype=np.float64) + dx_pu * sc)
        if cand_x is None or not np.all(np.isfinite(cand_x)):
            return None
        obj_pre = float(np.dot(w_trial, r_arr * r_arr))
        obj_post = float(eval_trial_obj_fn(cand_x))
        if np.isfinite(obj_post) and np.isfinite(obj_pre) and obj_post < obj_pre:
            return cand_x
    except Exception:
        return None
    return None
