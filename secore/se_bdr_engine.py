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
    robust_half_normal_scale,
    run_huber_irls_warmup,
    screen_bad_data_after_removal,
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
        # 隔离内部 Huber IRLS 降权+阻尼求解器句柄，杜绝被拒预热原地覆写外层 shared_aat_solver 精确因子
        "shared_aat_solver": None,
        "shared_aat_plan": None,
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
            # 原地切换至 Huber 稳健状态点时必须同步刷新 (H, z_est, residual, objective)，
            # 尤其是当 x_hub_seed 为经部分越界 clip 后的 x_hub_safe 时，严禁混入未 clip 点的 z_hub/r_hub
            z_seed = z_hub.copy()
            r_seed = r_hub.copy()
            if not hub_healthy:
                try:
                    z_tmp = np.empty(n_base, dtype=np.float64)
                    r_tmp = np.empty(n_base, dtype=np.float64)
                    evaluate_fn(x_hub_seed, z_tmp)
                    residual_fn(z_tmp, r_tmp)
                    if np.all(np.isfinite(z_tmp)) and np.all(np.isfinite(r_tmp)):
                        z_seed = z_tmp
                        r_seed = r_tmp
                except Exception:
                    pass
            result.H = jacobian_fn(x_hub_seed)
            result.x = x_hub_seed.copy()
            result.z_est = z_seed
            result.residual = r_seed
            if hasattr(result, "objective"):
                result.objective = 0.5 * float(np.dot(base_weights, r_seed * r_seed))
            if hasattr(result, "residual_inf"):
                act_m_h = base_weights > 0.0
                result.residual_inf = float(np.linalg.norm(r_seed[act_m_h], np.inf)) if np.any(act_m_h) else 0.0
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
    snapshot_fn: Optional[Callable[[], Any]] = None,
    rollback_fn: Optional[Callable[[Any], None]] = None,
    objective_scale: float = 0.5,
    ratio: float = 0.55,
    max_u_ratio: float = 0.85,
) -> Tuple[bool, Any, List[Any], np.ndarray, np.ndarray]:
    """统一终解后验一致性事务性重纳入引擎（ac_se / dc_se / hy-el 共享）。

    内部统一委托至强异常安全事务核心 ``run_transactional_post_bdr_re_inclusion``，
    直通 ``eval_residual_fn`` 避免 ``z - (z - r)`` 精度损失，并透传快照/回滚防止被拒 trial 污染共享状态。
    """
    if (
        not bool(getattr(result, "converged", False))
        or not removed
        or result.x is None
        or not np.all(np.isfinite(result.x))
    ):
        return False, result, removed, masked_weights, masked_values
    n_base = int(np.asarray(effective_base_weights).size)
    z_base_arr = np.asarray(z_meas_base, dtype=np.float64)
    w_base_arr = np.asarray(effective_base_weights, dtype=np.float64)
    act_arr = np.asarray(active_mask, dtype=bool)
    removed_rows_by_pos: List[int] = []
    excluded_rows: Set[int] = set()
    for it in removed:
        r_idx = getattr(it, "row_pos", getattr(it, "row", None))
        if r_idx is None:
            removed_rows_by_pos.append(-1)
            continue
        r_int = int(r_idx)
        removed_rows_by_pos.append(r_int)
        if r_int < 0 or r_int >= n_base or bool(act_arr[r_int]):
            excluded_rows.add(r_int)

    trial_buffers: Dict[str, np.ndarray] = {}

    def _run_trial(ra_rows: List[int]) -> Any:
        w_ra = masked_weights.copy()
        v_ra = masked_values.copy()
        w_ra[ra_rows] = w_base_arr[ra_rows]
        v_ra[ra_rows] = z_base_arr[ra_rows]
        trial_buffers["w_ra"] = w_ra
        trial_buffers["v_ra"] = v_ra
        return estimate_trial_fn(result.x.copy(), w_ra, v_ra)

    def _extract_res(trial_res: Any, ra_rows: List[int]) -> Optional[np.ndarray]:
        tr_r = getattr(trial_res, "residual", None)
        if tr_r is None or int(np.asarray(tr_r).size) != n_base:
            return None
        return np.asarray(tr_r, dtype=np.float64)[np.asarray(ra_rows, dtype=np.intp)]

    ok, trial_res, ra_pos, ra_rows = run_transactional_post_bdr_re_inclusion(
        result,
        removed_rows_by_pos,
        orig_weights=w_base_arr,
        orig_z=z_base_arr,
        base_threshold=base_threshold,
        eval_z_post_fn=None,
        eval_residual_fn=eval_residual_fn,
        run_trial_fn=_run_trial,
        extract_trial_residuals_fn=_extract_res,
        excluded_rows=excluded_rows,
        snapshot_fn=snapshot_fn,
        rollback_fn=rollback_fn,
        objective_scale=objective_scale,
        ratio=ratio,
        max_u_ratio=max_u_ratio,
    )
    if ok and ra_rows:
        active_mask[ra_rows] = True
        drop_set = set(ra_pos)
        new_removed = [it for pos_i, it in enumerate(removed) if pos_i not in drop_set]
        return True, trial_res, new_removed, trial_buffers["w_ra"], trial_buffers["v_ra"]
    return False, result, removed, masked_weights, masked_values


def run_fast_bdr_screen_stage(
    *,
    H: Any,
    residual: Optional[np.ndarray],
    weights: np.ndarray,
    is_protected: np.ndarray,
    factor: Any,
    threshold: float,
    row_thresholds: Optional[np.ndarray],
    max_candidates: int,
    make_bad_item_fn: Callable[[int, float], Any],
    state_scales: Optional[np.ndarray] = None,
    active_mask: Optional[np.ndarray] = None,
    prev_leverage: Optional[np.ndarray] = None,
    prev_H: Any = None,
    prev_weights: Optional[np.ndarray] = None,
    prev_factor: Any = None,
    prev_state_scales: Optional[np.ndarray] = None,
    removed_local_rows: Optional[Sequence[int]] = None,
    state_delta_vec: Optional[np.ndarray] = None,
    allow_fast_final_verify: bool = False,
    prop_lev_out: Optional[List[Any]] = None,
) -> Tuple[bool, bool, List[Any], Optional[np.ndarray]]:
    """统一五路大网快速精准初筛与删行后增量杠杆传播复筛引擎（无标幺电侧与标幺流体/多能合一）。

    当 ``state_scales is None`` 时视作单位缩放 ``D_s = I``（零拷贝直通电侧无标幺空间）；
    当提供可逆对角缩放 ``state_scales`` 时在标幺状态空间 ``H_pu = H * D_s`` 内执行
    ``screen_bad_data_after_removal`` 增量杠杆传播与 ``screen_initial_bad_data_fast`` 初筛
    （利用杠杆 ``L_ii = h_i^T (H^T W H)^-1 h_i`` 在任意可逆状态缩放下严格不变的数学性质）。

    返回 ``(fast_hit_ok, fast_screen_used, bad_items, normalized)``：
    - 若 ``fast_clean`` / ``verified_clean`` 且沿用的上一轮行门限曾自适应放宽，则 ``fast_screen_used=True`` 强制终轮复核；
    - ``fast_clean`` 时 ``normalized`` 回填免费严格下界 ``|r|*sqrt(w)`` 而非全 0.0；
    - 若提供 ``prop_lev_out`` 列表且增量传播得到更新后杠杆，将追加至 ``prop_lev_out`` 供级联复用。
    """
    n_rows = int(np.asarray(weights).size)
    if (
        H is None
        or residual is None
        or factor is None
        or row_thresholds is None
        or int(H.shape[0]) != n_rows
    ):
        return False, False, [], None
    sc: Optional[np.ndarray] = None
    if state_scales is not None:
        sc = np.asarray(state_scales, dtype=np.float64)
        if int(sc.size) != int(H.shape[1]):
            return False, False, [], None
    try:
        if sc is not None:
            H_pu = H.tocsr(copy=True)
            if H_pu.nnz > 0:
                H_pu.data *= sc[H_pu.indices]
        else:
            H_pu = H

        # 优先路径：删行后增量杠杆传播（支持无标幺与标幺统一）
        inc_rows_ok = False
        if (
            prev_leverage is not None
            and prev_H is not None
            and prev_weights is not None
            and prev_factor is not None
            and removed_local_rows is not None
            and 1 <= len(removed_local_rows) <= 64
            and int(np.asarray(prev_leverage).size) == int(prev_H.shape[0])
            and int(np.asarray(prev_weights).size) == int(prev_H.shape[0])
            and int(prev_H.shape[1]) == int(H.shape[1])
        ):
            rem_unique = sorted({int(r) for r in removed_local_rows})
            n_prev_rows = int(prev_H.shape[0])
            if rem_unique and 0 <= rem_unique[0] and rem_unique[-1] < n_prev_rows and len(rem_unique) == len(removed_local_rows):
                if n_prev_rows == n_rows:
                    # 定长掩码模式（fluid_se / 电侧掩码）：被删行上一轮权重必 > 0 且本轮权重必 == 0，
                    # 同时严格校验非删行权重未发生重锚改权、IRLS 变权或重激活漂移
                    pw_arr = np.asarray(prev_weights, dtype=np.float64)
                    cw_arr = np.asarray(weights, dtype=np.float64)
                    dropped_mask = (pw_arr > 0.0) & (cw_arr <= 0.0)
                    if int(np.count_nonzero(dropped_mask)) == len(rem_unique) and bool(np.all(dropped_mask[rem_unique])):
                        keep_same_m = ~dropped_mask
                        if np.allclose(pw_arr[keep_same_m], cw_arr[keep_same_m], rtol=1e-9, atol=1e-12):
                            inc_rows_ok = True
                elif n_prev_rows - n_rows == len(rem_unique):
                    # 缩行模式（multi_energy_se）：行数差严格等于本轮删去行数
                    inc_rows_ok = True
        if inc_rows_ok:
            if sc is not None:
                sc_prev = (
                    np.asarray(prev_state_scales, dtype=np.float64)
                    if (prev_state_scales is not None and int(np.asarray(prev_state_scales).size) == int(prev_H.shape[1]))
                    else sc
                )
                prev_H_pu = prev_H.tocsr(copy=True)
                if prev_H_pu.nnz > 0:
                    prev_H_pu.data *= sc_prev[prev_H_pu.indices]
            else:
                prev_H_pu = prev_H
            dx_pu_vec = None
            dx_pu_inf = float("inf")
            if state_delta_vec is not None and int(np.asarray(state_delta_vec).size) == int(H.shape[1]):
                dx_raw = np.asarray(state_delta_vec, dtype=np.float64)
                dx_pu_vec = (dx_raw / np.maximum(sc, 1.0e-12)) if sc is not None else dx_raw
                dx_pu_inf = float(np.max(np.abs(dx_pu_vec))) if dx_pu_vec.size else 0.0
            keep_shape_flag = int(prev_H.shape[0]) == n_rows
            rem_arg = int(removed_local_rows[0]) if len(removed_local_rows) == 1 else [int(r) for r in removed_local_rows]
            st_inc, prop_lev, inc_rows, inc_norms = screen_bad_data_after_removal(
                np.asarray(prev_leverage, dtype=np.float64),
                prev_H_pu,
                np.asarray(prev_weights, dtype=np.float64),
                rem_arg,
                prev_factor,
                residual,
                H_pu,
                weights,
                is_protected,
                factor,
                float(threshold),
                state_delta_inf=dx_pu_inf,
                state_delta_vec=dx_pu_vec,
                active_mask=active_mask,
                row_thresholds=row_thresholds,
                keep_shape=keep_shape_flag,
                allow_fast_final_verify=bool(allow_fast_final_verify),
            )
            if prop_lev is not None and prop_lev_out is not None:
                prop_lev_out.append(prop_lev)
            if st_inc in ("fast_clean", "verified_clean"):
                norm_out_c = (
                    inc_norms
                    if (inc_norms is not None and int(np.asarray(inc_norms).size) == n_rows)
                    else compute_fast_clean_normalized_lower_bound(residual, weights, active_mask, is_protected)
                )
                chk_mask = ~np.asarray(is_protected, dtype=bool)
                if active_mask is not None and int(np.asarray(active_mask).size) == n_rows:
                    chk_mask &= np.asarray(active_mask, dtype=bool)
                thr_relaxed = bool(
                    np.any(np.asarray(row_thresholds, dtype=np.float64)[chk_mask] > float(threshold) * (1.0 + 1e-6))
                )
                # fast_clean / verified_clean 均为数学认证干净：仅当沿用的行门限曾自适应放宽时才强制终轮复核
                return True, thr_relaxed, [], norm_out_c
            if st_inc == "candidates" and inc_rows is not None and inc_rows.size > 0:
                norm_out = np.zeros(n_rows, dtype=np.float64)
                norm_out[inc_rows] = inc_norms
                items = [make_bad_item_fn(int(rp), float(rn)) for rp, rn in zip(inc_rows.tolist(), inc_norms.tolist())]
                return True, True, items, norm_out

        # 回退路径：大网免费下界 + 精确多右端回代初筛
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
    prev_leverage: Optional[np.ndarray] = None,
    prev_H: Any = None,
    prev_weights: Optional[np.ndarray] = None,
    prev_factor: Any = None,
    prev_state_scales: Optional[np.ndarray] = None,
    removed_local_rows: Optional[Sequence[int]] = None,
    state_delta_vec: Optional[np.ndarray] = None,
    allow_fast_final_verify: bool = False,
    prop_lev_out: Optional[List[Any]] = None,
) -> Tuple[bool, bool, List[Any], Optional[np.ndarray]]:
    """标幺大网快筛与增量杠杆传播兼容入口，要求提供 ``state_scales`` 并委托至统一引擎 ``run_fast_bdr_screen_stage``。"""
    if state_scales is None:
        return False, False, [], None
    return run_fast_bdr_screen_stage(
        H=H,
        residual=residual,
        weights=weights,
        is_protected=is_protected,
        factor=factor,
        threshold=threshold,
        row_thresholds=row_thresholds,
        max_candidates=max_candidates,
        make_bad_item_fn=make_bad_item_fn,
        state_scales=state_scales,
        active_mask=active_mask,
        prev_leverage=prev_leverage,
        prev_H=prev_H,
        prev_weights=prev_weights,
        prev_factor=prev_factor,
        prev_state_scales=prev_state_scales,
        removed_local_rows=removed_local_rows,
        state_delta_vec=state_delta_vec,
        allow_fast_final_verify=allow_fast_final_verify,
        prop_lev_out=prop_lev_out,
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
        dx_pu = solve_woodbury_after_row_removal(
            H_pu,
            w_cur,
            list(removed_local_rows),
            rhs_pu,
            factor,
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


def run_transactional_post_bdr_re_inclusion(
    result: Any,
    removed_rows_by_pos: Sequence[int],
    *,
    orig_weights: np.ndarray,
    orig_z: np.ndarray,
    base_threshold: float,
    eval_z_post_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    eval_residual_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    run_trial_fn: Callable[[List[int]], Any],
    extract_trial_residuals_fn: Callable[[Any, List[int]], Optional[np.ndarray]],
    excluded_rows: Optional[Set[int]] = None,
    snapshot_fn: Optional[Callable[[], Any]] = None,
    rollback_fn: Optional[Callable[[Any], None]] = None,
    objective_scale: float = 0.5,
    ratio: float = 0.55,
    max_u_ratio: float = 0.85,
) -> Tuple[bool, Any, List[int], List[int]]:
    """通用事务性终解后验一致性重纳入编排（五路统一核心）。

    在终解 ``result.x`` 处以 ``sqrt(w_orig) * |r_post| <= ratio * tau`` 回检被删量测（按行号严格去重）；
    若存在候选则先拍快照、热启重算并按 ``objective_scale``（0.5=电侧/多能，1.0=流体）对齐的目标上界与
    ``<= max_u_ratio * tau`` 准则验收，通过返回 ``(True, trial_res, accepted_pos_list, accepted_row_list)``，
    否则在 ``finally`` 中 100% 原子回滚快照。
    """
    if (
        not bool(getattr(result, "converged", False))
        or not removed_rows_by_pos
        or result.x is None
        or not np.all(np.isfinite(result.x))
        or (eval_residual_fn is None and eval_z_post_fn is None)
    ):
        return False, result, [], []
    tau = max(float(base_threshold), 3.0)
    w_arr = np.asarray(orig_weights, dtype=np.float64)
    z_arr = np.asarray(orig_z, dtype=np.float64)
    excl = excluded_rows if excluded_rows is not None else set()
    try:
        if eval_residual_fn is not None:
            r_post_vec = np.asarray(eval_residual_fn(result.x), dtype=np.float64)
            z_post = None
        else:
            r_post_vec = None
            z_post = np.asarray(eval_z_post_fn(result.x), dtype=np.float64)
        n_vec = int(r_post_vec.size if r_post_vec is not None else z_post.size)
        ra_pos: List[int] = []
        ra_rows: List[int] = []
        seen_ra_rows: Set[int] = set()
        gate = float(ratio) * tau
        for pos_i, row_i in enumerate(removed_rows_by_pos):
            r_int = int(row_i)
            if r_int < 0 or r_int >= n_vec or r_int >= w_arr.size or r_int in excl:
                continue
            w_orig = float(w_arr[r_int])
            if not np.isfinite(w_orig) or w_orig <= 0.0:
                continue
            rp = float(r_post_vec[r_int]) if r_post_vec is not None else (float(z_arr[r_int]) - float(z_post[r_int]))
            if np.isfinite(rp) and math.sqrt(w_orig) * abs(rp) <= gate:
                ra_pos.append(pos_i)
                if r_int not in seen_ra_rows:
                    seen_ra_rows.add(r_int)
                    ra_rows.append(r_int)
        if not ra_rows:
            return False, result, [], []
        snap = snapshot_fn() if snapshot_fn is not None else None
        accepted = False
        try:
            trial_res = run_trial_fn(ra_rows)
            if (
                trial_res is not None
                and bool(getattr(trial_res, "converged", False))
                and trial_res.x is not None
                and np.all(np.isfinite(trial_res.x))
            ):
                trial_r_sub = extract_trial_residuals_fn(trial_res, ra_rows)
                if trial_r_sub is not None and int(trial_r_sub.size) == len(ra_rows):
                    u_new = np.sqrt(np.maximum(w_arr[ra_rows], 0.0)) * np.abs(np.asarray(trial_r_sub, dtype=np.float64))
                    orig_obj = float(getattr(result, "objective", float("inf")))
                    trial_obj = float(getattr(trial_res, "objective", float("inf")))
                    # 按 objective_scale 对齐目标增幅上界：0.5 口径为 0.8*tau^2/行，1.0 口径（fluid_se）对称放宽为 1.6*tau^2/行
                    obj_cap = max(
                        orig_obj * 1.5 + 1.0e-2,
                        orig_obj + (1.6 * max(float(objective_scale), 0.25)) * float(len(ra_rows)) * (tau * tau),
                    )
                    if (
                        np.all(np.isfinite(u_new))
                        and float(np.max(u_new)) <= float(max_u_ratio) * tau
                        and np.isfinite(trial_obj)
                        and trial_obj <= obj_cap
                    ):
                        accepted = True
            if accepted:
                return True, trial_res, ra_pos, ra_rows
        finally:
            if not accepted and rollback_fn is not None:
                rollback_fn(snap)
    except Exception:
        pass
    return False, result, [], []


def run_terminal_huber_fallback_stage(
    result: Any,
    *,
    seeds: Sequence[Optional[np.ndarray]],
    evaluate_fn: Callable[[np.ndarray, np.ndarray], None],
    residual_fn: Callable[[np.ndarray, np.ndarray], None],
    jacobian_fn: Callable[[np.ndarray], Any],
    estimate_final_fn: Callable[[np.ndarray, np.ndarray], Any],
    eff_weights: np.ndarray,
    protected_mask: np.ndarray,
    reweight_real_mask: np.ndarray,
    v_cols: np.ndarray,
    a_cols: Optional[np.ndarray],
    v_min: float,
    v_max: float,
    a_min_rad: Optional[float] = None,
    a_max_rad: Optional[float] = None,
    max_iter: int,
    huber_k: float = 4.5,
    objective_scale: float = 1.0,
    shared_aat_solver: Any = None,
    shared_aat_plan: Any = None,
) -> Tuple[bool, Any]:
    """电侧三路统一终轮未收敛 Huber IRLS (k=4.5) 温/平双启稳健兜底。

    仅在 ``not result.converged`` 时触发：逐个尝试种子初值执行杠杆感知 Huber IRLS，
    基于 IRLS 残差对强冲突实测降权后执行精解收口，一旦收敛即回填原权重口径的目标函数并返回。
    """
    if bool(getattr(result, "converged", False)) or int(max_iter) < 5 or int(eff_weights.size) <= 0:
        return False, result
    w_base = np.asarray(eff_weights, dtype=np.float64)
    # 与初算鲁棒预热一致：同步保护高权物理等式约束（零注入/换流器损耗平衡等 w > 1e5），避免 IRLS 内循环将其降权放飞
    prot = np.asarray(protected_mask, dtype=bool) | (w_base > 1.0e5)
    real_m = np.asarray(reweight_real_mask, dtype=bool)
    warmup_kwargs: Dict[str, Any] = {
        "v_cols": v_cols,
        "a_cols": a_cols,
        "v_min": float(v_min),
        "v_max": float(v_max),
        "max_iter": min(25, int(max_iter)),
        "huber_k": float(huber_k),
        # 隔离终轮 Huber IRLS 求解器句柄，防未收敛种子污染外层共享 CHOLMOD/PARDISO 句柄
        "shared_aat_solver": None,
        "shared_aat_plan": None,
    }
    if a_min_rad is not None and a_max_rad is not None:
        warmup_kwargs["a_min_rad"] = float(a_min_rad)
        warmup_kwargs["a_max_rad"] = float(a_max_rad)

    for seed in seeds:
        if seed is None:
            continue
        try:
            warm_hb = run_huber_irls_warmup(
                evaluate_fn,
                residual_fn,
                jacobian_fn,
                seed,
                w_base,
                prot,
                **warmup_kwargs,
            )
        except Exception:
            warm_hb = None
        if warm_hb is None:
            continue
        x_hb, r_hb, _ = warm_hb
        if (
            not np.all(np.isfinite(x_hb))
            or int(r_hb.size) != int(w_base.size)
            or not np.all(np.isfinite(r_hb))
        ):
            continue
        w_hb_eff = w_base.copy()
        if np.any(real_m):
            u_hb = np.sqrt(np.maximum(w_hb_eff[real_m], 0.0)) * np.abs(r_hb[real_m])
            fin_u = u_hb[np.isfinite(u_hb)]
            bg_hb = max(1.0, float(robust_half_normal_scale(fin_u))) if fin_u.size else 1.0
            c_hb = float(huber_k) * bg_hb
            over_hb = u_hb > c_hb
            if np.any(over_hb):
                idx_hb = np.flatnonzero(real_m)[over_hb]
                w_hb_eff[idx_hb] *= np.maximum(c_hb / np.maximum(u_hb[over_hb], 1.0e-12), 1.0e-4)
        try:
            hb_fin = estimate_final_fn(x_hb, w_hb_eff)
        except Exception:
            hb_fin = None
        if hb_fin is not None and bool(getattr(hb_fin, "converged", False)):
            if getattr(hb_fin, "residual", None) is not None and int(hb_fin.residual.size) == int(w_base.size):
                hb_fin.objective = float(objective_scale) * float(np.dot(w_base, hb_fin.residual * hb_fin.residual))
            return True, hb_fin
    return False, result
