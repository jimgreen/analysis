"""统一坏数据辨识与剔除（BDR）编排引擎。

将跨 ac_se / dc_se / hybrid_electric_se / multi_energy_se / fluid_se 的核心 BDR 编排阶段
（快速行门限与留一代理、初算收敛异常检测与 Schweppe-GM/Huber 鲁棒预热、KKT 边界物理
可行性证书候选收集、大网标幺快速精准筛查、尾段标幺 Woodbury 热启动、终解后验一致性
事务性重纳入）收敛至单一真相源，实现“一处升级、全系生效”。
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.sparse import issparse

from model.meas_model import Measurement, measurement_from_table_row
from secore.se_math import (
    CholmodAAtNormalEquationSolver,
    bound_infeasibility_certificate_rows,
    compute_adaptive_bad_threshold,
    compute_normalized_residuals_for_bad_data,
    deleted_prediction_magnitude_proxy,
    estimate_fast_jacobi_leverage,
    run_huber_irls_warmup,
    screen_huber_warmup_outliers,
    screen_initial_bad_data_fast,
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


def compute_electric_fast_row_thresholds(
    res_obj: Any,
    w_cur: np.ndarray,
    act_cur: np.ndarray,
    *,
    n_base: int,
    base_threshold: float,
    base_is_pseudo: Optional[np.ndarray],
    group_ids: Optional[np.ndarray],
    z_values: Optional[np.ndarray],
    bucket_scale_memory: Any,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    """统一电侧（ac_se / dc_se / hy-el）快筛行自适应门限与留一代理计算引擎。

    返回 ``(r_thr, fast_norm, fast_lev, fast_crit, z_vals_fast, z_est_thr_fast)``。
    """
    if res_obj.residual is None or int(res_obj.residual.size) != int(n_base) or float(base_threshold) <= 0.0:
        return None, None, None, None, None, None
    fast_lev = estimate_fast_jacobi_leverage(res_obj.H, w_cur, active_mask=act_cur)
    if fast_lev is not None and int(fast_lev.size) == int(n_base):
        fast_norm, fast_crit = compute_normalized_residuals_for_bad_data(
            np.asarray(res_obj.residual, dtype=np.float64),
            w_cur,
            fast_lev,
            is_pseudo=base_is_pseudo,
            converged=bool(res_obj.converged),
        )
    else:
        fast_norm = np.abs(np.asarray(res_obj.residual, dtype=np.float64)) * np.sqrt(np.maximum(w_cur, 0.0))
        fast_crit = None
    not_crit = (~fast_crit) if fast_crit is not None else True
    if base_is_pseudo is not None:
        n_eff = int(np.count_nonzero((~base_is_pseudo) & act_cur & (w_cur > 0.0) & not_crit))
    else:
        n_eff = int(np.count_nonzero(act_cur & (w_cur > 0.0) & not_crit))
    if z_values is not None and int(z_values.size) == int(n_base):
        z_vals_fast = z_values
    elif res_obj.z_est is not None and int(res_obj.z_est.size) == int(n_base):
        z_vals_fast = res_obj.z_est + res_obj.residual
    else:
        z_vals_fast = None
    jac_norms_fast: Optional[np.ndarray] = None
    if res_obj.H is not None and issparse(res_obj.H) and int(res_obj.H.shape[0]) == int(n_base):
        H_fast_csr = res_obj.H if getattr(res_obj.H, "format", None) == "csr" else res_obj.H.tocsr()
        if H_fast_csr.nnz > 0:
            jac_norms_fast = np.sqrt(np.asarray(H_fast_csr.power(2).sum(axis=1)).ravel())
    z_est_thr_fast = (
        deleted_prediction_magnitude_proxy(z_vals_fast, res_obj.z_est, res_obj.residual, w_cur, fast_lev)
        if (z_vals_fast is not None and res_obj.z_est is not None and res_obj.residual is not None)
        else res_obj.z_est
    )
    _, r_thr = compute_adaptive_bad_threshold(
        float(base_threshold),
        n_eff if n_eff > 0 else max(1, int(np.count_nonzero(act_cur & (w_cur > 0.0)))),
        normalized=fast_norm,
        weights=w_cur,
        residual=res_obj.residual,
        active_mask=act_cur,
        protected_mask=base_is_pseudo,
        critical_mask=fast_crit,
        group_ids=group_ids,
        z_values=z_vals_fast,
        z_est=z_est_thr_fast,
        leverage=fast_lev,
        jacobian_row_norms=jac_norms_fast,
        bucket_scale_memory=bucket_scale_memory,
        update_scale_memory=bool(res_obj.converged or getattr(res_obj, "_coarse_stopped", False)),
        converged=bool(res_obj.converged),
        min_bucket_size=12 if group_ids is not None else 30,
    )
    return r_thr, fast_norm, fast_lev, fast_crit, z_vals_fast, z_est_thr_fast


def run_initial_robust_warmup_stage(
    result: Any,
    x0: np.ndarray,
    *,
    evaluate_fn: Callable[[np.ndarray, np.ndarray], None],
    residual_fn: Callable[[np.ndarray, np.ndarray], None],
    jacobian_fn: Callable[[np.ndarray], Any],
    estimate_warm_fn: Callable[[np.ndarray], Any],
    make_bad_item_fn: Callable[[int, float, float, float], Any],
    base_weights: np.ndarray,
    base_is_pseudo: np.ndarray,
    base_z: np.ndarray,
    group_ids: Optional[np.ndarray],
    v_cols: np.ndarray,
    a_cols: Optional[np.ndarray],
    v_min: float,
    v_max: float,
    a_min_rad: Optional[float] = None,
    a_max_rad: Optional[float] = None,
    threshold: float,
    base_threshold: float,
    max_iter: int,
    n_state: int,
    max_remove: int,
    severe_init_state: bool = False,
    allow_coarse_skip: bool = True,
    allow_partial_oob_usable: bool = False,
    shared_aat_solver: Any = None,
    shared_aat_plan: Any = None,
) -> Tuple[Any, np.ndarray, Optional[List[Any]]]:
    """统一初算未收敛 / 收敛残差异常 Schweppe-GM/Huber IRLS 鲁棒预热编排引擎（ac_se / dc_se / hy-el 共享）。

    返回 ``(new_result, new_x0, huber_warmup_items)``。
    """
    n_base = int(base_weights.size)
    huber_warmup_items: Optional[List[Any]] = None
    if max_remove <= 0 or int(max_iter) < 5 or n_base <= 0:
        return result, x0, None

    v_chk_anom = (
        result.x[v_cols]
        if (result.x is not None and v_cols.size > 0 and int(result.x.size) > int(np.max(v_cols)))
        else None
    )
    conv_anomaly = bool(
        result.converged
        and detect_converged_residual_anomaly(
            result.residual,
            base_weights,
            base_is_pseudo,
            float(threshold),
            v_values=v_chk_anom,
            v_min=float(v_min),
            v_max=float(v_max),
        )
    )
    coarse_ok = (not bool(getattr(result, "_coarse_stopped", False))) or bool(severe_init_state) or (not allow_coarse_skip)
    if not (((not result.converged) and coarse_ok) or conv_anomaly):
        return result, x0, None

    prot_hub = base_is_pseudo | (base_weights > 1.0e5)
    warmup_kwargs: Dict[str, Any] = {
        "v_cols": v_cols,
        "a_cols": a_cols,
        "v_min": float(v_min),
        "v_max": float(v_max),
        "max_iter": min(15, int(max_iter)),
        "huber_k": 3.0,
        "shared_aat_solver": shared_aat_solver,
        "shared_aat_plan": shared_aat_plan,
    }
    if a_min_rad is not None and a_max_rad is not None:
        warmup_kwargs["a_min_rad"] = float(a_min_rad)
        warmup_kwargs["a_max_rad"] = float(a_max_rad)

    warmup = run_huber_irls_warmup(
        evaluate_fn,
        residual_fn,
        jacobian_fn,
        x0,
        base_weights,
        prot_hub,
        **warmup_kwargs,
    )
    if warmup is None:
        return result, x0, None

    x_hub, r_hub, z_hub = warmup
    if not np.all(np.isfinite(x_hub)):
        return result, x0, None

    v_hub_min = float(np.min(x_hub[v_cols])) if v_cols.size else 1.0
    v_hub_max = float(np.max(x_hub[v_cols])) if v_cols.size else 1.0
    hub_healthy = (
        v_hub_min >= float(v_min) + 0.10
        and v_hub_max <= float(v_max) - 0.10
    )
    cand_h, scores_h = screen_huber_warmup_outliers(
        r_hub,
        base_weights,
        prot_hub,
        float(base_threshold),
        group_ids=group_ids,
        z_values=base_z,
        z_est=z_hub,
        hub_healthy=hub_healthy,
        extreme_multiplier=2.5,
        min_score=max(float(threshold) * 2.5, 8.0),
    )
    x_hub_safe = x_hub.copy()
    n_v_oob_hub = 0
    if v_cols.size:
        v_hub_arr = x_hub[v_cols]
        n_v_oob_hub = int(
            np.count_nonzero((v_hub_arr < float(v_min) + 0.10) | (v_hub_arr > float(v_max) - 0.10))
        )
        x_hub_safe[v_cols] = np.clip(v_hub_arr, float(v_min) + 0.05, float(v_max) - 0.05)

    hub_usable = hub_healthy or (
        allow_partial_oob_usable and v_cols.size > 0 and n_v_oob_hub * 6 < int(v_cols.size)
    )
    x_hub_seed = x_hub if hub_healthy else x_hub_safe
    if hub_usable:
        warm_res = estimate_warm_fn(x_hub_seed)
        if not conv_anomaly:
            if warm_res.converged or (
                np.isfinite(warm_res.objective)
                and (not np.isfinite(result.objective) or warm_res.objective < result.objective)
            ):
                result = warm_res
                if warm_res.converged:
                    x0 = warm_res.x.copy()
            else:
                x0 = x_hub_seed.copy()
        elif warm_res.converged and np.isfinite(warm_res.objective) and warm_res.objective < 0.85 * float(result.objective):
            result = warm_res
            x0 = warm_res.x.copy()

    still_needs_items = ((not result.converged) and coarse_ok) or conv_anomaly
    if (hub_usable or int(n_state) >= 2000) and still_needs_items and cand_h.size:
        huber_warmup_items = [
            make_bad_item_fn(int(rp), float(r_hub[int(rp)]), float(sc_val), float(z_hub[int(rp)]))
            for rp, sc_val in zip(cand_h.tolist(), scores_h.tolist())
        ]
        if hub_usable:
            if result.H is None:
                result.H = jacobian_fn(x_hub_seed)
            result.x = x_hub_seed.copy()
            result.z_est = z_hub.copy()
            result.residual = r_hub.copy()
    return result, x0, huber_warmup_items


def collect_kkt_boundary_certificate_candidates(
    H_csc: Any,
    residual: Optional[np.ndarray],
    masked_weights: np.ndarray,
    state_slice: np.ndarray,
    lo_bound: np.ndarray,
    hi_bound: np.ndarray,
    *,
    protected_mask: np.ndarray,
    mt_arr: np.ndarray,
    voltage_pseudo_codes: Any,
    base_table: Any,
    protected_keys: Set[Tuple[int, str]],
    score_floor: float,
    col_offset: int = 0,
    tol_rel: float = 0.02,
) -> List[Tuple[float, int, Measurement]]:
    """统一 KKT 边界物理可行性证书候选收集器（ac_se / dc_se / hy-el 共享）。

    返回按 ``1e6 + cert_strength`` 赋予最高优先级的 ``[(priority_score, row_pos, Measurement), ...]``。
    """
    if residual is None:
        return []
    cert_rows, cert_str = bound_infeasibility_certificate_rows(
        H_csc,
        residual,
        masked_weights,
        state_slice,
        lo_bound,
        hi_bound,
        protected_mask=protected_mask,
        col_offset=int(col_offset),
        tol_rel=float(tol_rel),
    )
    out: List[Tuple[float, int, Measurement]] = []
    gate = max(float(score_floor), 3.0)
    for r_i in cert_rows:
        if int(mt_arr[r_i]) in voltage_pseudo_codes:
            continue
        sc_cert = float(cert_str[r_i])
        if sc_cert > gate:
            meas_cand = measurement_from_table_row(base_table, r_i)
            if (int(meas_cand.idx), str(meas_cand.name)) not in protected_keys:
                out.append((1.0e6 + sc_cert, int(r_i), meas_cand))
    return out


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


def run_post_bdr_re_inclusion_stage(
    result: Any,
    removed: List[Any],
    *,
    masked_weights: np.ndarray,
    masked_values: np.ndarray,
    active_mask: np.ndarray,
    effective_base_weights: np.ndarray,
    z_meas_base: np.ndarray,
    base_threshold: float,
    eval_residual_fn: Callable[[np.ndarray], np.ndarray],
    estimate_trial_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], Any],
    ratio: float = 0.55,
    max_u_ratio: float = 0.85,
) -> Tuple[bool, Any, List[Any], np.ndarray, np.ndarray]:
    """统一终解后验一致性事务性重纳入引擎（ac_se / dc_se / hy-el 共享）。

    返回 ``(re_included, result, removed, masked_weights, masked_values)``；
    若成功重纳入，会原地将恢复行的 ``active_mask`` 置 True 并返回更新后的状态。
    """
    if (
        not bool(getattr(result, "converged", False))
        or not removed
        or result.x is None
        or not np.all(np.isfinite(result.x))
    ):
        return False, result, removed, masked_weights, masked_values
    tau = max(float(base_threshold), 3.0)
    try:
        r_post = eval_residual_fn(result.x)
        ra_pos, ra_rows = select_post_bdr_re_inclusion_candidates(
            removed, r_post, effective_base_weights, active_mask, tau, ratio=ratio
        )
        if not ra_rows:
            return False, result, removed, masked_weights, masked_values
        w_ra = masked_weights.copy()
        v_ra = masked_values.copy()
        w_ra[ra_rows] = effective_base_weights[ra_rows]
        v_ra[ra_rows] = z_meas_base[ra_rows]
        trial_res = estimate_trial_fn(result.x.copy(), w_ra, v_ra)
        if validate_post_bdr_re_inclusion(
            ra_rows, trial_res, result, effective_base_weights, tau, max_u_ratio=max_u_ratio
        ):
            active_mask[ra_rows] = True
            drop_set = set(ra_pos)
            new_removed = [it for pos_i, it in enumerate(removed) if pos_i not in drop_set]
            return True, trial_res, new_removed, w_ra, v_ra
    except Exception:
        pass
    return False, result, removed, masked_weights, masked_values


def run_scaled_fast_bdr_screen(
    *,
    H: Any,
    residual: Optional[np.ndarray],
    weights: np.ndarray,
    is_protected: np.ndarray,
    factor: Any,
    state_scales: Optional[np.ndarray],
    threshold: float,
    row_thresholds: Optional[np.ndarray],
    max_candidates: int,
    make_bad_item_fn: Callable[[int, float], Any],
    active_mask: Optional[np.ndarray] = None,
) -> Tuple[bool, bool, List[Any], Optional[np.ndarray]]:
    """统一大网标幺快速精准初筛/复筛引擎（fluid_se 与 multi_energy_se 共享）。

    返回 ``(fast_hit_ok, fast_screen_used, bad_items, normalized)``：
    - 若 ``fast_clean`` 且沿用的上一轮行门限曾自适应放宽，则 ``fast_screen_used=True`` 强制终轮复核；
    - ``fast_clean`` 时 ``normalized`` 回填免费严格下界 ``|r|*sqrt(w)`` 而非全 0.0。
    """
    n_rows = int(np.asarray(weights).size)
    if (
        H is None
        or residual is None
        or factor is None
        or row_thresholds is None
        or state_scales is None
        or int(H.shape[0]) != n_rows
        or int(np.asarray(state_scales).size) != int(H.shape[1])
    ):
        return False, False, [], None
    try:
        sc = np.asarray(state_scales, dtype=np.float64)
        H_pu = H.tocsr(copy=True)
        if H_pu.nnz > 0:
            H_pu.data *= sc[H_pu.indices]
        fs_status, fs_rows, fs_norms = screen_initial_bad_data_fast(
            residual,
            H_pu,
            weights,
            is_protected,
            factor,
            float(threshold),
            max_candidates=int(max_candidates),
            active_mask=active_mask,
            row_thresholds=row_thresholds,
        )
        if fs_status == "fast_clean":
            norm_lb = compute_fast_clean_normalized_lower_bound(residual, weights, active_mask, is_protected)
            chk_mask = (~np.asarray(is_protected, dtype=bool))
            if active_mask is not None and int(np.asarray(active_mask).size) == n_rows:
                chk_mask &= np.asarray(active_mask, dtype=bool)
            thr_relaxed = bool(
                np.any(np.asarray(row_thresholds, dtype=np.float64)[chk_mask] > float(threshold) * (1.0 + 1e-6))
            )
            return True, thr_relaxed, [], norm_lb
        if fs_status == "candidates" and fs_rows is not None and fs_rows.size > 0:
            norm_out = np.zeros(n_rows, dtype=np.float64)
            norm_out[fs_rows] = fs_norms
            items = [make_bad_item_fn(int(rp), float(rn)) for rp, rn in zip(fs_rows.tolist(), fs_norms.tolist())]
            return True, True, items, norm_out
    except Exception:
        return False, False, [], None
    return False, False, [], None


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
