"""统一坏数据辨识与剔除（BDR）编排引擎。

将跨 ac_se / dc_se / hybrid_electric_se / multi_energy_se / fluid_se 的核心 BDR 编排阶段
（快速行门限与留一代理、初算收敛异常检测与 Schweppe-GM/Huber 鲁棒预热、KKT 边界物理
可行性证书候选收集、大网标幺快速精准筛查、尾段标幺 Woodbury 热启动、终解后验一致性
事务性重纳入）收敛至单一真相源，实现“一处升级、全系生效”。
"""

from __future__ import annotations

import copy
import math
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.sparse import issparse

from algorithm_parameters import (
    resolve_adaptive_bad_data_caps,
    resolve_bad_data_limits,
    resolve_severe_bad_data_burst_caps,
)
from model.meas_type import (
    MEAS_TYPE_ENTHALPY,
    MEAS_TYPE_FLOW,
    MEAS_TYPE_FLOW_FROM,
    MEAS_TYPE_FLOW_TO,
    MEAS_TYPE_H_FROM,
    MEAS_TYPE_H_TO,
    MEAS_TYPE_HEAT,
    MEAS_TYPE_PRESSURE,
    MEAS_TYPE_PRESSURE_FROM,
    MEAS_TYPE_PRESSURE_TO,
    MEAS_TYPE_T_FROM,
    MEAS_TYPE_T_RETURN,
    MEAS_TYPE_T_SUPPLY,
    MEAS_TYPE_T_TO,
    MEAS_TYPE_TEMPERATURE,
    MEAS_TYPE_TR_FROM,
    MEAS_TYPE_TR_TO,
    MEAS_TYPE_TS_FROM,
    MEAS_TYPE_TS_TO,
)
from model.meas_model import (
    VOLTAGE_PSEUDO_MEAS_TYPE_CODES,
    BadDataItem,
    EstimateResult,
    Measurement,
    ObservabilityResult,
    enrich_observability_transparency,
    measurement_from_table_row,
    populate_bad_data_device_names,
)
from secore.se_math import (
    CholmodAAtNormalEquationSolver,
    bdr_defer_unconv_enabled,
    bound_infeasibility_certificate_rows,
    build_electric_measurement_group_ids,
    build_normal_equations,
    check_active_structural_full_rank,
    observability_rank_details,
    clone_csr_data_shallow,
    compute_adaptive_bad_threshold,
    compute_electric_lookahead_conjunctive_residuals,
    compute_normalized_residuals_for_bad_data,
    deleted_prediction_magnitude_proxy,
    estimate_fast_jacobi_leverage,
    filter_robust_state_gross_candidates,
    is_sparse_matrix,
    measurement_leverage_for_bad_data,
    obj_id_key,
    robust_half_normal_scale,
    ElectricProjectionCheck,
    run_equilibrated_alm_manifold_projection,
    run_huber_irls_warmup,
    scale_csr_transpose_to_csc_safe,
    screen_bad_data_after_removal,
    screen_huber_warmup_outliers,
    screen_initial_bad_data_fast,
    solve_woodbury_after_row_removal,
    sparse_row_sq_sum,
    unmask_pseudo_paired_gross_errors,
    warn_suppressed_exception,
)
from secore.se_wls_solver import make_factor_snapshot, resolve_estimator_pseudo_quota_max


def build_fluid_physical_group_ids(meas_type_codes) -> np.ndarray:
    """将流体量测类型编码归并为 6 大物理量纲组（供异构高权 GNC 显影按同物理量纲公平等权化）。

    分组定义：
    - 1: 压力势（PRESSURE / PRESSURE_FROM / PRESSURE_TO）
    - 2: 质量/体积流量（FLOW / FLOW_FROM / FLOW_TO）
    - 3: 供温/通用温度（T_SUPPLY / TS_FROM / TS_TO / TEMPERATURE / T_FROM / T_TO）
    - 4: 回温（T_RETURN / TR_FROM / TR_TO）
    - 5: 热功率（HEAT）
    - 6: 比焓（ENTHALPY / H_FROM / H_TO）
    其他特殊编码保留 ``100 + code`` 以免与 6 大物理量纲组混桶。
    """
    mt = np.asarray(meas_type_codes, dtype=np.int64).ravel()
    out = mt + 100
    if mt.size == 0:
        return out
    out[np.isin(mt, (MEAS_TYPE_PRESSURE, MEAS_TYPE_PRESSURE_FROM, MEAS_TYPE_PRESSURE_TO))] = 1
    out[np.isin(mt, (MEAS_TYPE_FLOW, MEAS_TYPE_FLOW_FROM, MEAS_TYPE_FLOW_TO))] = 2
    out[
        np.isin(
            mt,
            (
                MEAS_TYPE_T_SUPPLY,
                MEAS_TYPE_TS_FROM,
                MEAS_TYPE_TS_TO,
                MEAS_TYPE_TEMPERATURE,
                MEAS_TYPE_T_FROM,
                MEAS_TYPE_T_TO,
            ),
        )
    ] = 3
    out[np.isin(mt, (MEAS_TYPE_T_RETURN, MEAS_TYPE_TR_FROM, MEAS_TYPE_TR_TO))] = 4
    out[mt == MEAS_TYPE_HEAT] = 5
    out[np.isin(mt, (MEAS_TYPE_ENTHALPY, MEAS_TYPE_H_FROM, MEAS_TYPE_H_TO))] = 6
    return out


def ensure_usable_aat_solver(
    solver: Optional[CholmodAAtNormalEquationSolver],
    *,
    assume_fixed_pattern: bool = True,
    estimator: Any = None,
    plan: Any = None,
) -> Optional[CholmodAAtNormalEquationSolver]:
    """若共享 AAT 求解器实例已无任何可用快速后端（PARDISO 与 CHOLMOD 均不可用），则重建新实例；
    若在纯 MKL PARDISO 环境下仅 CHOLMOD 被禁用而 PARDISO 仍健康，直接复用原实例避免句柄反复销毁重建。
    重建后若提供 ``estimator``，同步刷新 ``estimator._last_estimate_aat_runtime``，防止外层缓存残留失效句柄。
    """
    if solver is None:
        return None
    need_rebuild = False
    if hasattr(solver, "has_usable_backend"):
        need_rebuild = not solver.has_usable_backend()
    elif getattr(solver, "_cholmod_disabled", False):
        need_rebuild = True
    if not need_rebuild:
        return solver
    new_solver = CholmodAAtNormalEquationSolver(
        assume_fixed_pattern=assume_fixed_pattern,
        two_level_factorization=bool(getattr(solver, "two_level_factorization", False)),
    )
    if estimator is not None:
        cur_rt = getattr(estimator, "_last_estimate_aat_runtime", None)
        plan_use = plan
        if plan_use is None and isinstance(cur_rt, tuple) and len(cur_rt) == 2:
            plan_use = cur_rt[1]
        estimator._last_estimate_aat_runtime = (new_solver, plan_use)
    return new_solver


def _reset_robust_handoff_flags(target_result: Any) -> None:
    """完整复位稳健预热交接后的 7 项状态与早停/阻尼诊断标志，杜绝伪收敛或跳过后续精确 BDR。"""
    target_result.converged = False
    if hasattr(target_result, "max_correction"):
        target_result.max_correction = float("inf")
    for _flag_name, _flag_val in (
        ("_coarse_stopped", False),
        ("_iter_capped", False),
        ("_factor_deferred", False),
        ("_undamped_spd_failed", False),
        ("_final_lm_damping", 0.0),
        ("_robust_reweighted_converged", False),
        ("_curv_stall_exited", False),
    ):
        if hasattr(target_result, _flag_name) or _flag_name in ("_coarse_stopped", "_iter_capped"):
            setattr(target_result, _flag_name, _flag_val)


def _safe_weighted_sq_sum(weights: np.ndarray, residual: np.ndarray) -> float:
    """严格屏蔽非正/非有限权重行后计算 sum(w_i * r_i^2)，杜绝零权行 0.0 * inf = NaN 污染目标函数。"""
    w_arr = np.asarray(weights, dtype=np.float64)
    r_arr = np.asarray(residual, dtype=np.float64)
    pos = np.isfinite(w_arr) & (w_arr > 0.0)
    if not np.any(pos):
        return 0.0
    r_p = r_arr[pos]
    if not np.all(np.isfinite(r_p)):
        return float("inf")
    return float(np.dot(w_arr[pos], r_p * r_p))


def _clone_result_for_robust_handoff(
    result: Any,
    *,
    H: Any,
    x: np.ndarray,
    z_est: np.ndarray,
    residual: np.ndarray,
    base_weights: np.ndarray,
) -> Any:
    """浅拷贝构造稳健预热交接后的新 EstimateResult，并完整复位收敛与迭代/阻尼诊断标志。"""
    cloned = copy.copy(result)
    cloned.H = H
    cloned.x = x
    cloned.z_est = z_est
    cloned.residual = residual
    if hasattr(cloned, "gain"):
        cloned.gain = None
    if hasattr(cloned, "objective"):
        cloned.objective = 0.5 * _safe_weighted_sq_sum(base_weights, residual)
    if hasattr(cloned, "residual_inf"):
        act_m = np.isfinite(base_weights) & (base_weights > 0.0)
        cloned.residual_inf = float(np.linalg.norm(residual[act_m], np.inf)) if np.any(act_m) else 0.0
    _reset_robust_handoff_flags(cloned)
    return cloned


def prioritize_unconverged_candidates(
    cands: List[BadDataItem],
    result: Any,
    masked_weights: np.ndarray,
    n_base: int,
    threshold: float,
) -> List[BadDataItem]:
    """未收敛态下抑制近临界健康测点因 1-h_ii -> 0 放大的假阳性，优先按加权残差 sqrt(w)*|r| 剔除显性坏数据。

    已收敛或候选不足 2 条时原样返回；否则优先保留加权残差超过阈值的显性候选并按其降序排列。
    """
    if result.converged or len(cands) <= 1:
        return cands
    residual = result.residual
    scored = []
    for item in cands:
        rp = int(getattr(item, "row_pos", -1))
        w_i = float(masked_weights[rp]) if 0 <= rp < n_base else float(getattr(item.measurement, "weight", 0.0))
        r_i = float(residual[rp]) if (residual is not None and 0 <= rp < residual.size) else float(item.residual)
        if np.isfinite(w_i) and w_i > 0.0 and np.isfinite(r_i):
            sc_i = abs(r_i) * math.sqrt(w_i)
        elif np.isfinite(w_i) and w_i > 0.0 and math.isinf(r_i):
            sc_i = float("inf")
        else:
            # 清洗 NaN / 非正权重为明确有限下界 -1.0，杜绝 NaN 破坏 Timsort 严格弱序
            sc_i = -1.0
        scored.append((sc_i, item))
    strong = [pair for pair in scored if pair[0] > float(threshold)]
    chosen = strong if strong else scored
    chosen.sort(key=lambda pair: pair[0], reverse=True)
    return [pair[1] for pair in chosen]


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


def detect_hetero_weight_dominance_anomaly(
    residual: Optional[np.ndarray],
    weights: np.ndarray,
    is_pseudo: np.ndarray,
    group_ids: Optional[np.ndarray],
    threshold: float,
) -> bool:
    """检测“同物理量纲组内存在显著异构超高权重跨度（>=16x）且伴随强多点残差冲突”的杠杆霸权掩蔽风险态。

    典型场景：普通支路/负荷功率权重 w=1.5~4，而 5%~15% 支路/负荷权重高达 w=150~200；
    当高权测点遭反号/归零大粗差污染时，其以 100:1 暴力绑架邻域相角并压小自身残差，
    导致周围数十条健康普通权测点爆出 10~80σ 假残差被连坐误杀。
    对权重同构/窄跨度或低冲突工况严格返回 False（零触发、零开销）。
    """
    if residual is None:
        return False
    r_arr = np.asarray(residual, dtype=np.float64).ravel()
    w_arr = np.asarray(weights, dtype=np.float64).ravel()
    p_arr = np.asarray(is_pseudo, dtype=bool).ravel()
    n_m = int(w_arr.size)
    if n_m < 24 or r_arr.size != n_m or p_arr.size != n_m:
        return False
    real_m = (~p_arr) & (w_arr > 0.5) & (w_arr <= 1.0e5) & np.isfinite(r_arr) & np.isfinite(w_arr)
    if int(np.count_nonzero(real_m)) < 24:
        return False
    u_arr = np.zeros(n_m, dtype=np.float64)
    u_arr[real_m] = np.sqrt(w_arr[real_m]) * np.abs(r_arr[real_m])
    # 必须基于真实物理量纲分组检测同组异构权重跨度，严禁在 group_ids 缺失时退化为全网混桶
    # 把高权电压幅值与中低权功率/电流误判为“16x 同组异构霸权”。
    if group_ids is None:
        return False
    g_arr = np.asarray(group_ids, dtype=np.int64).ravel()
    if g_arr.size != n_m:
        return False
    tau = float(threshold)
    conflict_gate = max(4.5, 1.1 * tau)
    peak_gate = max(10.0, 2.5 * tau)
    for g_val in np.unique(g_arr[real_m]).tolist():
        mg = real_m & (g_arr == int(g_val))
        n_g = int(np.count_nonzero(mg))
        if n_g < 24:
            continue
        wg = w_arr[mg]
        med_wg = float(np.median(wg))
        if med_wg <= 0.0:
            continue
        n_hi_w = int(np.count_nonzero(wg >= 16.0 * med_wg))
        if n_hi_w < 4 or n_hi_w * 50 < n_g:
            continue
        ug = u_arr[mg]
        # 必须呈现显著的宏观冲突能量密度（mean(u^2) > 0.05）与多点冲突（>=6 条且峰值 > 2.5*tau），
        # 严格排除整体极健康（如 10 万测点仅极少数孤立坏点、mean(u^2) ~ 0.015）的超大型电网，同时保留对千节点局部霸权拉偏的灵敏捕获。
        mean_u2_g = float(np.mean(np.minimum(ug * ug, 1.0e8)))
        if (
            mean_u2_g > 0.05
            and int(np.count_nonzero(ug > conflict_gate)) >= 6
            and float(np.max(ug)) > peak_gate
        ):
            return True
    return False


def _build_group_equalized_weights(
    base_weights: np.ndarray,
    prot_mask: np.ndarray,
    group_ids: Optional[np.ndarray],
    cap_mult: float = 4.0,
) -> np.ndarray:
    """按物理量纲组中位权重封顶非保护实测权重，消除 50~100x 异构高权单点霸权；受保护等式与伪量测原权不变。"""
    w_eq = np.asarray(base_weights, dtype=np.float64).copy()
    n_m = int(w_eq.size)
    real_m = (~prot_mask) & (w_eq > 0.5) & (w_eq <= 1.0e5)
    if not np.any(real_m):
        return w_eq
    g_arr = (
        np.asarray(group_ids, dtype=np.int64).ravel()
        if (group_ids is not None and int(np.asarray(group_ids).size) == n_m)
        else np.zeros(n_m, dtype=np.int64)
    )
    for g_val in np.unique(g_arr[real_m]).tolist():
        mg = real_m & (g_arr == int(g_val))
        if int(np.count_nonzero(mg)) >= 8:
            med_wg = float(np.median(w_eq[mg]))
            if med_wg > 0.0:
                w_eq[mg] = np.minimum(w_eq[mg], float(cap_mult) * med_wg)
    return w_eq


def detect_general_hetero_weight_dominance_anomaly(
    residual: Optional[np.ndarray],
    weights: np.ndarray,
    protected_mask: np.ndarray,
    group_ids: Optional[np.ndarray],
    threshold: float,
    *,
    converged: bool = True,
    objective: Optional[float] = None,
    dof: int = 1,
    objective_scale: float = 0.5,
) -> Tuple[bool, np.ndarray]:
    """通用异构高权杠杆霸权风险检测（适用于流体单域与多能全耦合系统，覆盖大中小型网络）。

    当同物理量纲组内存在 >=10x 权重跨度（例如压力 w=100~1000 vs 10、流量 w=500 vs 5、
    温度/比焓 w=800 vs 8、交流功率 w=150~200 vs 1.5~4），且初解出现未收敛、高目标值
    或普通权测点成片/强残差冲突时，返回 ``(True, hi_weight_mask)``。
    对权重同构或整体洁净（已收敛且无显著冲突）的工况微秒级返回 ``(False, empty_mask)``。
    ``objective_scale`` 表示目标函数中的系数（多能/电侧 ``0.5 * sum(w*r^2)`` 取 ``0.5``，流体单域 ``sum(w*r^2)`` 取 ``1.0``）。
    """
    w_arr = np.asarray(weights, dtype=np.float64).ravel()
    p_arr = np.asarray(protected_mask, dtype=bool).ravel()
    n_m = int(w_arr.size)
    empty_hi = np.zeros(n_m, dtype=bool)
    if residual is None or n_m < 6 or p_arr.size != n_m:
        return False, empty_hi
    r_arr = np.asarray(residual, dtype=np.float64).ravel()
    if r_arr.size != n_m:
        return False, empty_hi
    real_m = (~p_arr) & (w_arr > 1.0e-3) & (w_arr <= 1.0e5) & np.isfinite(r_arr) & np.isfinite(w_arr)
    if int(np.count_nonzero(real_m)) < 6:
        return False, empty_hi
    u_arr = np.zeros(n_m, dtype=np.float64)
    u_arr[real_m] = np.sqrt(w_arr[real_m]) * np.abs(r_arr[real_m])
    tau = float(threshold)
    obj_sc = max(float(objective_scale), 1.0e-12)
    jdof = (
        (float(objective) / obj_sc) / max(int(dof), 1)
        if (objective is not None and np.isfinite(objective))
        else 0.0
    )
    max_u_all = float(np.max(u_arr[real_m]))
    # 洁净直返：已收敛、宏观卡方正常且无任何非保护实测超过 0.65*tau
    if converged and jdof <= 0.5 and max_u_all <= max(2.5, 0.65 * tau):
        return False, empty_hi

    g_arr = (
        np.asarray(group_ids, dtype=np.int64).ravel()
        if (group_ids is not None and int(np.asarray(group_ids).size) == n_m)
        else np.zeros(n_m, dtype=np.int64)
    )
    hi_mask = np.zeros(n_m, dtype=bool)
    has_hetero_span = False
    group_conflict = False
    for g_val in np.unique(g_arr[real_m]).tolist():
        mg = real_m & (g_arr == int(g_val))
        n_g = int(np.count_nonzero(mg))
        if n_g < 2:
            continue
        wg = w_arr[mg]
        # 对 n_g >= 4 的常规组以中位权为基准；对仅 2~3 条测点的稀疏高权组（如小型水/气网 2 条压力表 w=10 vs w=1000），
        # 中位权会被高权点拉偏至 505 致跨度失明，改以最小正权重为参考基准检出 >=10x 权重霸权
        if n_g >= 4:
            ref_wg = float(np.median(wg))
            if ref_wg <= 0.0:
                continue
            hi_g = mg & (w_arr >= 10.0 * ref_wg)
            n_hi = int(np.count_nonzero(hi_g))
            if n_hi <= 0 or n_hi * 2 >= n_g:
                continue
        else:
            ref_wg = float(np.min(wg))
            if ref_wg <= 0.0:
                continue
            hi_g = mg & (w_arr >= 10.0 * ref_wg)
            n_hi = int(np.count_nonzero(hi_g))
            # 2 测点允许 1 条高权霸主；3 测点严格要求少数（n_hi == 1，严禁把 2/3 多数高精度表反判为高权霸主）
            if n_hi <= 0 or (n_g == 3 and n_hi * 2 >= n_g) or n_hi >= n_g:
                continue
        has_hetero_span = True
        hi_mask |= hi_g
        norm_g = mg & (~hi_g)
        ug = u_arr[mg]
        u_norm = u_arr[norm_g] if np.any(norm_g) else ug
        n_norm_conf = int(np.count_nonzero(u_norm > max(2.5, 0.65 * tau)))
        max_norm_u = float(np.max(u_norm)) if u_norm.size else 0.0
        max_ug = float(np.max(ug)) if ug.size else 0.0
        if (
            (n_norm_conf >= 2 and max_ug > max(3.0, 0.75 * tau))
            or max_norm_u > max(4.5, 1.15 * tau)
            or (n_g >= 24 and n_hi >= 4 and int(np.count_nonzero(ug > max(4.5, 1.1 * tau))) >= 6 and max_ug > max(10.0, 2.5 * tau))
        ):
            group_conflict = True

    if not has_hetero_span:
        return False, empty_hi
    if group_conflict or (not converged) or (jdof > 1.5 and max_u_all > max(3.5, 0.85 * tau)):
        return True, hi_mask
    return False, empty_hi


def run_general_hetero_dominance_gnc_screen(
    init_result: Any,
    x0_flat: np.ndarray,
    *,
    base_weights: np.ndarray,
    protected_mask: np.ndarray,
    group_ids: Optional[np.ndarray],
    base_z: np.ndarray,
    threshold: float,
    dof: int,
    estimate_weighted_fn: Callable[[np.ndarray, np.ndarray, int], Any],
    snapshot_fn: Callable[[], Any],
    restore_fn: Callable[[Any], None],
    is_state_healthy_fn: Optional[Callable[[np.ndarray], bool]] = None,
    state_violation_count_fn: Optional[Callable[[np.ndarray], Any]] = None,
    cap_mult: float = 4.0,
    max_gnc_rounds: int = 5,
    time_budget_s: float = 8.0,
    objective_scale: float = 0.5,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, List[int], Dict[int, float]]]:
    """流体单域与多能耦合通用异构高权杠杆霸权去等权化 GNC Cauchy-IRLS 显影引擎。

    全程无副作用运行于事务快照内，返回 ``(x_dom, r_dom, z_dom, cand_rows, cand_scores)``
    或 ``None``（未触发/未证伪霸权拉偏）。仅当等权化红降稳健解严格通过有界截断二次损失
    证伪验收时，才产出按综合显著度排序的粗差候选供主 BDR 优先事务试删。
    """
    if init_result is None or getattr(init_result, "residual", None) is None:
        return None
    w_base = np.asarray(base_weights, dtype=np.float64).ravel()
    prot = np.asarray(protected_mask, dtype=bool).ravel()
    r_init = np.asarray(init_result.residual, dtype=np.float64).ravel()
    z_base = np.asarray(base_z, dtype=np.float64).ravel()
    n_m = int(w_base.size)
    if n_m < 6 or r_init.size != n_m or prot.size != n_m or z_base.size != n_m:
        return None
    triggered, hi_w_mask = detect_general_hetero_weight_dominance_anomaly(
        r_init,
        w_base,
        prot,
        group_ids,
        float(threshold),
        converged=bool(getattr(init_result, "converged", False)),
        objective=getattr(init_result, "objective", None),
        dof=int(dof),
        objective_scale=float(objective_scale),
    )
    if not triggered:
        return None

    real_m = (~prot) & np.isfinite(w_base) & (w_base > 1.0e-3) & (w_base <= 1.0e5) & np.isfinite(r_init)
    if int(np.count_nonzero(real_m)) < 6:
        return None
    g_arr = (
        np.asarray(group_ids, dtype=np.int64).ravel()
        if (group_ids is not None and int(np.asarray(group_ids).size) == n_m)
        else np.zeros(n_m, dtype=np.int64)
    )
    w_eq = w_base.copy()
    group_ref_w = np.zeros(n_m, dtype=np.float64)
    for g_val in np.unique(g_arr[real_m]).tolist():
        mg = real_m & (g_arr == int(g_val))
        n_g_eq = int(np.count_nonzero(mg))
        if n_g_eq >= 4:
            med_wg = float(np.median(w_eq[mg]))
            if med_wg > 0.0:
                group_ref_w[mg] = med_wg
                n_hi_eq = int(np.count_nonzero(w_eq[mg] >= 10.0 * med_wg))
                n_lo_eq = n_g_eq - n_hi_eq
                # 若同组高权少数派封顶后总权仍可压倒低权多数派，退化为 1:1 真等权化以打破高权碾压
                cap_eff = 1.0 if (n_hi_eq > 0 and n_lo_eq > 0 and float(n_hi_eq) * float(cap_mult) >= float(n_lo_eq)) else float(cap_mult)
                w_eq[mg] = np.minimum(w_eq[mg], cap_eff * med_wg)
        elif n_g_eq >= 2:
            min_wg = float(np.min(w_eq[mg]))
            max_wg = float(np.max(w_eq[mg]))
            n_hi_eq = int(np.count_nonzero(w_eq[mg] >= 10.0 * min_wg)) if min_wg > 0.0 else 0
            n_lo_eq = n_g_eq - n_hi_eq
            if min_wg > 0.0:
                group_ref_w[mg] = min_wg
            if min_wg > 0.0 and max_wg >= 10.0 * min_wg and (n_g_eq == 2 or n_hi_eq * 2 < n_g_eq):
                # 稀疏组（2~3 条测点含 1 条超高权表）必须 1:1 真等权化，避免 4:1 或 4:2 仍由单条坏表劫持
                cap_eff = 1.0 if (n_lo_eq > 0 and float(n_hi_eq) * float(cap_mult) >= float(n_lo_eq)) else float(cap_mult)
                w_eq[mg] = np.minimum(w_eq[mg], cap_eff * min_wg)

    def _state_viol_vec(xv: Optional[np.ndarray]) -> Tuple[int, ...]:
        if xv is None or not np.all(np.isfinite(xv)):
            return (10**9,)
        if state_violation_count_fn is not None:
            try:
                raw_v = state_violation_count_fn(np.asarray(xv, dtype=np.float64))
                if isinstance(raw_v, (tuple, list)):
                    return tuple(max(0, int(c)) for c in raw_v)
                return (max(0, int(raw_v)),)
            except Exception:
                return (10**9,)
        if is_state_healthy_fn is not None:
            try:
                return (0,) if bool(is_state_healthy_fn(np.asarray(xv, dtype=np.float64))) else (1,)
            except Exception:
                return (10**9,)
        return (0,)

    init_x_g = getattr(init_result, "x", None)
    init_viol_vec = _state_viol_vec(np.asarray(init_x_g, dtype=np.float64)) if init_x_g is not None else (0,)
    init_viol_g = int(sum(init_viol_vec))

    def _is_dom_acceptable_health(xv: np.ndarray) -> bool:
        v_dom = _state_viol_vec(xv)
        if any(c >= 10**9 for c in v_dom):
            return False
        if state_violation_count_fn is not None:
            # 按子域逐项不恶化：原解健康子域保持零容忍，严禁以流体子域配额抵消电侧电压塌陷
            if len(v_dom) == len(init_viol_vec):
                return all(int(a) <= int(b) for a, b in zip(v_dom, init_viol_vec))
            return sum(v_dom) <= init_viol_g
        return sum(v_dom) == 0

    snap = snapshot_fn()
    _ = time_budget_s  # 保留参数签名兼容；严禁使用墙钟时间截断迭代，确保任意 CPU 负载下 100% 确定性复现
    x_dom = np.asarray(x0_flat, dtype=np.float64).copy()
    w_dom = w_eq.copy()
    r_dom: Optional[np.ndarray] = None
    z_dom: Optional[np.ndarray] = None
    last_res_d: Any = None
    best_settled_dom: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, Any, np.ndarray]] = None
    prev_med = float("inf")
    try:
        for ir in range(max(2, int(max_gnc_rounds))):
            iter_cap = 15 if ir == 0 else 12
            try:
                res_d = estimate_weighted_fn(x_dom, w_dom, iter_cap)
            except Exception:
                res_d = None
            if (
                res_d is None
                or getattr(res_d, "x", None) is None
                or getattr(res_d, "residual", None) is None
                or not np.all(np.isfinite(res_d.x))
                or not np.all(np.isfinite(res_d.residual))
            ):
                break
            x_cand = np.asarray(res_d.x, dtype=np.float64).copy()
            r_cand = np.asarray(res_d.residual, dtype=np.float64).ravel()
            if r_cand.size != n_m:
                break
            last_res_d = res_d
            x_dom = x_cand
            r_dom = r_cand
            z_dom = (
                np.asarray(res_d.z_est, dtype=np.float64).ravel().copy()
                if (getattr(res_d, "z_est", None) is not None and int(np.asarray(res_d.z_est).size) == n_m)
                else (z_base - r_dom)
            )
            raw_dx_cur = getattr(res_d, "max_correction", None)
            cur_settled = (
                bool(getattr(res_d, "converged", False))
                or (raw_dx_cur is None)
                or (np.isfinite(float(raw_dx_cur)) and float(raw_dx_cur) <= 0.75)
            )
            if cur_settled and _is_dom_acceptable_health(x_dom):
                best_settled_dom = (x_dom.copy(), r_dom.copy(), z_dom.copy(), res_d, w_dom.copy())
            u_eq_d = np.sqrt(np.maximum(w_eq, 0.0)) * np.abs(r_dom)
            cur_med = float(np.median(u_eq_d[real_m]))
            if ir >= 2 and np.isfinite(cur_med) and abs(prev_med - cur_med) <= 0.02 * max(prev_med, 1.0e-3):
                break
            prev_med = cur_med
            w_dom = w_eq.copy()
            sig_global = max(0.5, float(robust_half_normal_scale(u_eq_d[real_m])))
            for g_val in np.unique(g_arr[real_m]).tolist():
                mg = real_m & (g_arr == int(g_val))
                n_g = int(np.count_nonzero(mg))
                sig_g = max(0.5, float(robust_half_normal_scale(u_eq_d[mg]))) if n_g >= 8 else sig_global
                c_g = 2.5 * sig_g
                w_dom[mg] = w_eq[mg] / (1.0 + (u_eq_d[mg] / c_g) ** 2)
    finally:
        # 严守无副作用原则：显影阶段结束后无条件还原外层求解器状态，由调用方按满秩与目标严格验收决定是否采纳
        restore_fn(snap)

    if r_dom is None or z_dom is None or not np.all(np.isfinite(x_dom)):
        return None
    w_dom_used = w_dom
    if (not _is_dom_acceptable_health(x_dom)) and best_settled_dom is not None:
        x_dom, r_dom, z_dom, last_res_d, w_dom_used = best_settled_dom
    if not _is_dom_acceptable_health(x_dom):
        return None

    # 终态驻点门控（与电侧对称）：当原解已平稳收敛（max_correction <= 0.05）且物理健康时，
    # 严禁采纳仍处于剧烈飞奔态（max_correction > 0.75）的未收敛 GNC 半成品。
    init_settled = bool(getattr(init_result, "converged", False))
    init_max_dx = getattr(init_result, "max_correction", None)
    if init_settled and init_max_dx is not None and np.isfinite(float(init_max_dx)) and float(init_max_dx) <= 0.05:
        init_healthy_g = (init_viol_g == 0)
        if init_healthy_g and last_res_d is not None:
            raw_dom_dx = getattr(last_res_d, "max_correction", None)
            dom_settled_g = (
                bool(getattr(last_res_d, "converged", False))
                or (raw_dom_dx is None)
                or (np.isfinite(float(raw_dom_dx)) and float(raw_dom_dx) <= 0.75)
            )
            if (not dom_settled_g) and best_settled_dom is not None:
                x_dom, r_dom, z_dom, last_res_d, w_dom_used = best_settled_dom
                dom_settled_g = True
            if not dom_settled_g:
                return None

    u_wls_eq = np.zeros(w_eq.size, dtype=np.float64)
    u_rob_eq = np.zeros(w_eq.size, dtype=np.float64)
    all_pos_m = np.isfinite(w_eq) & (w_eq > 0.0) & np.isfinite(r_init) & np.isfinite(r_dom)
    if np.any(all_pos_m):
        sw_eq_a = np.sqrt(np.maximum(w_eq[all_pos_m], 0.0))
        u_wls_eq[all_pos_m] = sw_eq_a * np.abs(r_init[all_pos_m])
        u_rob_eq[all_pos_m] = sw_eq_a * np.abs(r_dom[all_pos_m])
    u_wls_r = u_wls_eq[real_m]
    u_rob_r = u_rob_eq[real_m]
    med_wls = float(np.median(u_wls_r))
    med_rob = float(np.median(u_rob_r))
    cap_wls = float(np.sum(np.minimum(u_wls_r * u_wls_r, 16.0)))
    cap_rob = float(np.sum(np.minimum(u_rob_r * u_rob_r, 16.0)))

    tau = float(threshold)
    u_rob_orig = np.sqrt(np.maximum(w_base, 0.0)) * np.abs(r_dom)
    # 顶壁饱和高权直暴露：当原解已被极端高权坏表拉到边界壁上（init_viol_g > 0）时，
    # 该坏表自身在原解就已因贴墙爆出巨型残差（u_wls_eq > max(12, 4*tau)），无需再要求相对原解翻倍即可直接认定显影。
    hi_wall_saturated = (
        real_m
        & hi_w_mask
        & (init_viol_g > 0)
        & (u_rob_eq > max(12.0, 4.0 * tau))
        & (u_wls_eq > max(12.0, 4.0 * tau))
    )
    # 高权缩尺补偿显影：当 w_base 被等权化压低 10~100 倍（sqrt 缩小 3~10 倍）后，
    # 若该高权表在等权稳健解下相对原解大幅暴露（> 1.8x）且原始权重标度残差已达巨型（u_rob_orig > max(12, 4*tau)）
    # 且等权残差亦显著（u_rob_eq > max(2.0, 0.7*tau)），避免被缩尺后的 gate=4.5 漏检（如 0.83 p.u. 坏电压 w=1000）。
    hi_orig_scale_exposed = (
        real_m
        & hi_w_mask
        & (u_rob_orig > max(12.0, 4.0 * tau))
        & (u_rob_eq > max(2.0, 0.7 * tau))
        & (u_rob_eq > 1.8 * np.maximum(u_wls_eq, 0.5))
    )
    hi_exposed = (
        real_m
        & hi_w_mask
        & (u_rob_eq > max(4.5, 1.15 * tau))
        & (u_rob_eq > 1.5 * np.maximum(u_wls_eq, 0.5))
    ) | hi_wall_saturated | hi_orig_scale_exposed
    global_falsified = bool(
        med_rob < 0.70 * max(med_wls, 1.0e-6)
        and cap_rob < 0.85 * max(cap_wls, 1.0e-9)
    )
    # 排除已确证显影的高权霸主自身后再评估普通测点与物理守恒方程（REG_LAW/PIPE_LAW/FLOW_BALANCE）的联合泄压：
    # 排除极弱先验伪量测 (w <= 1e-3) 防止被平启动拉偏刷出伪降幅，并对 cap_rn_w == 0 严防零基线穿透。
    phys_non_hi_falsified = False
    if bool(np.any(hi_exposed)) and med_rob <= max(med_wls * 1.05, 0.5):
        non_hi_real = real_m & (~hi_exposed)
        phys_eq_m = all_pos_m & (real_m | (prot & (w_eq >= 1.0e-2)))
        non_hi_all = phys_eq_m & (~hi_exposed)
        if np.any(non_hi_real) and np.any(non_hi_all):
            cap_rn_w = float(np.sum(np.minimum(u_wls_eq[non_hi_real] ** 2, 16.0)))
            cap_rn_r = float(np.sum(np.minimum(u_rob_eq[non_hi_real] ** 2, 16.0)))
            cap_an_w = float(np.sum(np.minimum(u_wls_eq[non_hi_all] ** 2, 16.0)))
            cap_an_r = float(np.sum(np.minimum(u_rob_eq[non_hi_all] ** 2, 16.0)))
            rn_non_worse = (cap_rn_r <= 0.98 * cap_rn_w) if cap_rn_w > 1.0e-9 else (cap_rn_r <= 1.0e-12)
            phys_non_hi_falsified = bool(
                cap_an_w > 1.0e-9
                and cap_an_r < 0.85 * cap_an_w
                and rn_non_worse
            )
    wall_hi_falsified = bool(
        np.any(hi_wall_saturated)
        and med_rob <= max(med_wls * 1.05, 0.5)
        and cap_rob <= 1.02 * max(cap_wls, 1.0e-9)
    )
    local_hi_falsified = bool(
        np.any(hi_exposed)
        and med_rob <= max(med_wls * 1.05, 0.5)
        and (
            cap_rob < 0.88 * max(cap_wls, 1.0e-9)
            or phys_non_hi_falsified
            or wall_hi_falsified
        )
    )
    if not (global_falsified or local_hi_falsified):
        return None

    # 筛选清晰现形的强离群测点：高权真凶、等权砍权高权回收与显著超限测点
    gate_eq = max(4.5, 1.15 * tau)
    sig_all_rob = max(0.5, float(robust_half_normal_scale(u_rob_r)))
    hi_reclaimed = (
        real_m
        & hi_w_mask
        & (group_ref_w > 0.0)
        & (w_base >= 20.0 * group_ref_w)
        & (w_dom_used <= 0.25 * np.maximum(w_eq, 1.0e-12))
        & (u_rob_eq > max(3.5, tau))
    )
    cand_m = real_m & (
        hi_exposed
        | hi_reclaimed
        | ((u_rob_eq > max(gate_eq, 4.0 * sig_all_rob)) & (u_rob_eq > 0.8 * gate_eq))
    )
    cand_idx = np.flatnonzero(cand_m)
    if cand_idx.size == 0:
        return None
    # 综合排序分：按原始权重标度（对高权真凶给予 1.5x 优先级加成，确保先摘霸主而非先碰邻居）
    scores: Dict[int, float] = {}
    for ri in cand_idx.tolist():
        sc = max(float(u_rob_eq[ri]), float(u_rob_orig[ri]))
        if bool(hi_w_mask[ri]):
            sc *= 1.5
        scores[int(ri)] = sc
    cand_rows = sorted(scores.keys(), key=lambda rk: scores[rk], reverse=True)
    return x_dom, r_dom, z_dom, cand_rows, scores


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
            converged=bool(
            res_obj.converged
            and not getattr(res_obj, "_iter_capped", False)
            and not getattr(res_obj, "_coarse_stopped", False)
        ),
        )
    else:
        w_cur_safe = np.where(np.isfinite(w_cur) & (w_cur > 0.0), w_cur, 0.0)
        fast_norm = np.where(
            w_cur_safe > 0.0,
            np.abs(np.asarray(res_obj.residual, dtype=np.float64)),
            0.0,
        ) * np.sqrt(w_cur_safe)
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
            jac_norms_fast = np.sqrt(sparse_row_sq_sum(H_fast_csr))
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
        converged=bool(
            res_obj.converged
            and not getattr(res_obj, "_iter_capped", False)
            and not getattr(res_obj, "_coarse_stopped", False)
        ),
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
    invalidate_factor_fn: Optional[Callable[[], None]] = None,
    continue_healthy_fn: Optional[Callable[[np.ndarray], Any]] = None,
    estimate_weighted_fn: Optional[Callable[[np.ndarray, np.ndarray, int, Any], Any]] = None,
    init_iter_cap: Optional[int] = None,
    estimator: Any = None,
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
    if base_is_pseudo is None:
        base_is_pseudo = np.zeros(base_weights.size, dtype=bool)
    prot_hub = base_is_pseudo | (base_weights > 1.0e5)

    # 异构高权杠杆霸权去等权化 Cauchy-IRLS 粗差显影（全电侧统一生效，同构/低冲突工况零触发）：
    # 当同物理量纲组内存在 >=16x 超高权跨度且首轮出现多点强冲突时，在按组 4x 封顶的等权化权重 w_eq 上
    # 执行强红降 Cauchy IRLS；仅当稳健解物理健康且在 w_eq 下的 50% 崩溃点中位残差与标准 Huber 损失
    # 同时显著优于原 WLS 解（严格证伪霸权拉偏）时采纳，优先剥离被霸权隐藏的高权真凶而不先误杀周围邻居。
    hetero_dom_anom = bool(
        detect_hetero_weight_dominance_anomaly(
            getattr(result, "residual", None),
            base_weights,
            prot_hub,
            group_ids,
            float(threshold),
        )
    )
    if (
        hetero_dom_anom
        and estimate_weighted_fn is not None
        and result.residual is not None
        and np.all(np.isfinite(result.residual))
    ):
        w_eq_dom = _build_group_equalized_weights(base_weights, prot_hub, group_ids, cap_mult=4.0)
        g_dom_arr = (
            np.asarray(group_ids, dtype=np.int64).ravel()
            if (group_ids is not None and int(np.asarray(group_ids).size) == n_base)
            else None
        )
        real_dom_m = (~prot_hub) & (base_weights > 0.5) & (base_weights <= 1.0e5)
        # 渐进非凸化（GNC）工业级 6 轮外层 Cauchy-IRLS：
        # 从无霸权偏见的初值 x0 起步：第 0 轮仅对平启动极端离群（如 10x 巨幅功率 u0 > 15 或 |V - 1| > 0.25）
        # 施加温和预降权，保留所有正常重载支路全权重，4 步稳健拉入真实潮流吸引域而不炸电压；
        # 第 1~5 轮按组稳健尺度更新红降 Cauchy 权重 1/(1+(u/c)^2)，彻底消除 50~100x 异构高权反号/归零霸主拉偏。
        x_dom_cur = x0.copy()
        w_dom_cur = w_eq_dom.copy()
        try:
            z0_dom = np.empty(n_base, dtype=np.float64)
            r0_dom = np.empty(n_base, dtype=np.float64)
            evaluate_fn(x_dom_cur, z0_dom)
            residual_fn(z0_dom, r0_dom)
            if np.all(np.isfinite(r0_dom)):
                u0_dom = np.sqrt(np.maximum(w_eq_dom, 0.0)) * np.abs(r0_dom)
                # 仅压制超过 15σ 的超极端平启动冲突（正常重载 500 MW 支路在 w_eq~8 下 u0~14 毫发无损），
                # 以及电压量测偏离额定 1.0 p.u. 超过 0.25 p.u. 的极端粗差（如 1.60 p.u.）
                ext0_m = real_dom_m & (u0_dom > 15.0)
                if np.any(ext0_m):
                    w_dom_cur[ext0_m] = w_eq_dom[ext0_m] / (1.0 + (u0_dom[ext0_m] / 15.0) ** 2)
                if g_dom_arr is not None:
                    v0_ext_m = real_dom_m & ((g_dom_arr == 11) | (g_dom_arr == 13)) & (np.abs(r0_dom) > 0.25)
                    if np.any(v0_ext_m):
                        w_dom_cur[v0_ext_m] = w_eq_dom[v0_ext_m] / (1.0 + (np.abs(r0_dom[v0_ext_m]) / 0.15) ** 2)
        except Exception:
            pass
        x_dom_last: Optional[np.ndarray] = None
        r_dom_last: Optional[np.ndarray] = None
        z_dom_last: Optional[np.ndarray] = None
        dom_res_last: Any = None
        # 追踪外层 GNC 迭代过程中最佳平稳健康快照（防止前轮已完美收敛而末轮单步震荡导致整组救命解被拒采）
        best_settled_dom: Optional[Tuple[float, np.ndarray, np.ndarray, Optional[np.ndarray], Any]] = None
        prev_med_dom = float("inf")
        # 独立局部共享符号分解句柄：6 轮外层 Cauchy-IRLS 仅做 1 次稀疏重排，既避免污染外层 shared_aat_solver，又消除超大网重复符号分解开销；
        # 进入 GNC 前拍摄完整电侧运行时事务快照，finally 强制恢复 _last_estimate_aat_runtime，杜绝已释放的局部句柄污染外层 BDR。
        _dom_rt_snap = snapshot_electric_bdr_runtime(estimator) if estimator is not None else None
        _dom_aat_solver = (
            CholmodAAtNormalEquationSolver(
                assume_fixed_pattern=True,
                ordering_method="auto",
                multi_solve=True,
                two_level_factorization=True,
            )
            if shared_aat_solver is not None
            else None
        )
        # 纯确定性轮数与平稳收敛控制：严禁依赖墙钟 time.perf_counter() 早停截断，
        # 杜绝多进程高负载下不同 CPU 速度导致 GNC 显影被随机丢弃的非确定性退化。
        _dom_adopted = False
        v_collapse_thr = max(
            float(v_min) + 0.10,
            float(v_min) + 0.20 * max(float(v_max) - float(v_min), 0.0),
        )
        try:
            for _ir_dom in range(6):
                try:
                    _cap_ir = 4 if _ir_dom == 0 else 12
                    _res_d = estimate_weighted_fn(x_dom_cur, w_dom_cur, _cap_ir, _dom_aat_solver)
                except Exception:
                    _res_d = None
                if (
                    _res_d is None
                    or getattr(_res_d, "x", None) is None
                    or getattr(_res_d, "residual", None) is None
                    or not np.all(np.isfinite(_res_d.x))
                    or not np.all(np.isfinite(_res_d.residual))
                ):
                    break
                x_dom_cur = np.asarray(_res_d.x, dtype=np.float64).copy()
                x_dom_last = x_dom_cur.copy()
                r_dom_last = np.asarray(_res_d.residual, dtype=np.float64)
                z_dom_last = (
                    np.asarray(_res_d.z_est, dtype=np.float64)
                    if getattr(_res_d, "z_est", None) is not None
                    else None
                )
                dom_res_last = _res_d
                u_eq_d = np.sqrt(np.maximum(w_eq_dom, 0.0)) * np.abs(r_dom_last)
                cur_med_dom = float(np.median(u_eq_d[real_dom_m])) if np.any(real_dom_m) else float("inf")
                if _ir_dom >= 1 and np.any(real_dom_m):
                    _dx_ir = getattr(_res_d, "max_correction", None)
                    _ir_settled = bool(getattr(_res_d, "converged", False)) or (
                        _dx_ir is not None and np.isfinite(float(_dx_ir)) and float(_dx_ir) <= 0.75
                    )
                    if _ir_settled:
                        _v_ir_s = x_dom_last[v_cols] if v_cols.size else np.empty(0, dtype=np.float64)
                        _oob_ir_s = (
                            int(np.count_nonzero((_v_ir_s < v_collapse_thr) | (_v_ir_s > float(v_max) - 0.10)))
                            if _v_ir_s.size
                            else 0
                        )
                        _sp_b_s = int(0.002 * int(_v_ir_s.size)) if _v_ir_s.size else 0
                        if _oob_ir_s <= _sp_b_s:
                            _cap_ir_s = float(np.sum(np.minimum(u_eq_d[real_dom_m] ** 2, 16.0)))
                            if best_settled_dom is None or _cap_ir_s <= best_settled_dom[0]:
                                best_settled_dom = (
                                    _cap_ir_s,
                                    x_dom_last.copy(),
                                    r_dom_last.copy(),
                                    z_dom_last.copy() if z_dom_last is not None else None,
                                    _res_d,
                                )
                if _ir_dom >= 3 and np.isfinite(cur_med_dom) and abs(prev_med_dom - cur_med_dom) <= 0.02 * max(prev_med_dom, 1.0e-3):
                    break
                prev_med_dom = cur_med_dom
                w_dom_cur = w_eq_dom.copy()
                if g_dom_arr is not None and np.any(real_dom_m):
                    for _gv_d in np.unique(g_dom_arr[real_dom_m]).tolist():
                        _mg_d = real_dom_m & (g_dom_arr == int(_gv_d))
                        if int(np.count_nonzero(_mg_d)) >= 8:
                            _is_v_grp = int(_gv_d) in (11, 13)
                            # 保持统一安全尺度地板 0.5 防止误砍正常电压锚定引发大网贴边/步长抖动；
                            # 对远离额定域（|z - 1.0| > 0.35）的极端假电压由下方 _v_ext_ir 精准物理红降封顶。
                            _sig_d = max(0.5, float(robust_half_normal_scale(u_eq_d[_mg_d])))
                            _c_d = 2.5 * _sig_d
                            w_dom_cur[_mg_d] = w_eq_dom[_mg_d] / (1.0 + (u_eq_d[_mg_d] / _c_d) ** 2)
                            if _is_v_grp:
                                # 弱支撑终端母线超高权坏电压表防正反馈自举护栏：
                                # 仅对标称值本身远离额定域（|z - 1.0| > 0.35）且在当前稳健解下仍存在显著物理偏差（|r| > 0.12 p.u.）
                                # 的极端坏电压表施加物理红降封顶，防止其跨轮逐步拖偏孤立母线电压后隐身逃逸。
                                _v_ext_ir = _mg_d & (np.abs(base_z - 1.0) > 0.35) & (np.abs(r_dom_last) > 0.12)
                                if np.any(_v_ext_ir):
                                    _w_v_phys = w_eq_dom[_v_ext_ir] / (1.0 + (np.abs(r_dom_last[_v_ext_ir]) / 0.10) ** 2)
                                    w_dom_cur[_v_ext_ir] = np.minimum(w_dom_cur[_v_ext_ir], _w_v_phys)
                elif np.any(real_dom_m):
                    _sig_d = max(0.5, float(robust_half_normal_scale(u_eq_d[real_dom_m])))
                    _c_d = 2.5 * _sig_d
                    w_dom_cur[real_dom_m] = w_eq_dom[real_dom_m] / (1.0 + (u_eq_d[real_dom_m] / _c_d) ** 2)
                # 鞍结高压分支重投影：仅在还有下一轮迭代（_ir_dom < 5）时才重投影下一轮种子 x_dom_cur，
                # 严禁篡改末轮或退出后的真实 x_dom_last，杜绝绕过 dom_healthy 护栏及 (x, H) 与 (z_est, residual) 撕裂。
                if _ir_dom < 5 and v_cols.size > 0:
                    _v_cur_ir = x_dom_cur[v_cols]
                    _coll_ir = _v_cur_ir < v_collapse_thr
                    _n_coll_ir = int(np.count_nonzero(_coll_ir))
                    if 0 < _n_coll_ir <= max(3, int(0.005 * int(v_cols.size))):
                        x_dom_cur[v_cols[_coll_ir]] = x0[v_cols[_coll_ir]]

            if dom_res_last is not None and x_dom_last is not None and r_dom_last is not None and np.all(np.isfinite(x_dom_last)):
                # 若末轮出现单步步长飞跃（未平稳）而前序轮次已存在物理健康平稳快照，优先回退至最佳平稳健康快照
                _last_dx_chk = getattr(dom_res_last, "max_correction", None)
                _last_settled_chk = bool(getattr(dom_res_last, "converged", False)) or (
                    _last_dx_chk is None
                ) or (np.isfinite(float(_last_dx_chk)) and float(_last_dx_chk) <= 0.75)
                if (not _last_settled_chk) and best_settled_dom is not None:
                    _, x_dom_last, r_dom_last, z_dom_last, dom_res_last = best_settled_dom
                x_dom = x_dom_last
                r_dom = r_dom_last
                z_dom = z_dom_last if z_dom_last is not None else (base_z - r_dom)
                v_dom_arr = x_dom[v_cols] if v_cols.size else np.empty(0, dtype=np.float64)
                # 规模无关高压分支健康护栏（与下方 v_cur_ok_chk / _cur_v_ok_hard 同口径）：
                # 对中小网 (<500 节点) 要求严格零贴边/零新增低压崩溃；对大型电网允许极稀疏 (<= 0.2%) 孤立贴边节点，
                # 避免因个别孤立节点受零注入/坏表拉扯贴边而丢弃全网 99.9%+ 母线已归真压降千倍目标的 GNC 救命解。
                n_dom_oob_mask = (
                    (v_dom_arr < v_collapse_thr) | (v_dom_arr > float(v_max) - 0.10)
                    if v_dom_arr.size
                    else np.empty(0, dtype=bool)
                )
                n_dom_oob = int(np.count_nonzero(n_dom_oob_mask)) if v_dom_arr.size else 0
                n_dom_coll = int(np.count_nonzero(v_dom_arr < v_collapse_thr)) if v_dom_arr.size else 0
                n_orig_coll = (
                    int(np.count_nonzero(v_chk_anom < v_collapse_thr))
                    if (v_chk_anom is not None and v_chk_anom.size > 0 and np.all(np.isfinite(v_chk_anom)))
                    else 0
                )
                sparse_oob_budget = int(0.002 * int(v_dom_arr.size)) if v_dom_arr.size else 0
                dom_healthy = (
                    n_dom_oob <= sparse_oob_budget
                    and n_dom_coll <= max(n_orig_coll, sparse_oob_budget)
                )
                if dom_healthy and int(np.count_nonzero(real_dom_m)) >= 16:
                    sw_eq_d = np.sqrt(np.maximum(w_eq_dom[real_dom_m], 0.0))
                    u_wls_d = sw_eq_d * np.abs(np.asarray(result.residual, dtype=np.float64)[real_dom_m])
                    u_rob_d = sw_eq_d * np.abs(r_dom[real_dom_m])
                    med_wls_d = float(np.median(u_wls_d))
                    med_rob_d = float(np.median(u_rob_d))
                    # 驻点性与局部尾部非退化联合护栏：仅当原 WLS 初解本身无电压贴墙且已接近平稳（max_dx <= 0.05）时，
                    # 严禁采纳仍处于剧烈飞奔态（max_correction > 0.75 rad）或造成极端离群数局部塌方的未收敛 GNC 状态；
                    # 若原 WLS 自身已发散（max_dx > 0.05，如高权霸主绑架致初算崩盘），绝不误拦能压降千倍目标的 GNC 救命解。
                    wls_tail_guard_ok = True
                    wls_max_dx_d = float(getattr(result, "max_correction", float("inf")))
                    wls_v_ok_d = (
                        v_chk_anom is None
                        or v_chk_anom.size == 0
                        or (
                            np.all(np.isfinite(v_chk_anom))
                            and float(np.min(v_chk_anom)) >= float(v_min) + 0.08
                            and float(np.max(v_chk_anom)) <= float(v_max) - 0.08
                        )
                    )
                    if wls_v_ok_d and np.isfinite(wls_max_dx_d) and wls_max_dx_d <= 0.05:
                        _raw_dom_dx = getattr(dom_res_last, "max_correction", None)
                        dom_settled = (
                            bool(getattr(dom_res_last, "converged", False))
                            or (_raw_dom_dx is None)
                            or (np.isfinite(float(_raw_dom_dx)) and float(_raw_dom_dx) <= 0.75)
                        )
                        if not dom_settled:
                            wls_tail_guard_ok = False
                        else:
                            ext_cut_d = max(4.0 * float(threshold), 16.0)
                            n_ext_wls_d = int(np.count_nonzero(u_wls_d > ext_cut_d))
                            n_ext_rob_d = int(np.count_nonzero(u_rob_d > ext_cut_d))
                            if n_ext_rob_d > max(2 * n_ext_wls_d + 6, n_ext_wls_d + 12):
                                wls_tail_guard_ok = False
                    # 有界截断二次稳健损失 min(u^2, 16.0)：单点 1000σ 巨型粗差现形时损失严格封顶于 16，
                    # 严禁像无界线性 Huber 那样被 1 条巨型粗差反杀数百条正常测点归零的压倒性收益。
                    # 兼容“全局拉偏（全网中位降 >=35%）”与“局部子网高权霸权（全网中位不恶化且截断损失降 >=35% 且 Q90 降 >=30%）”。
                    cap_wls_d = float(np.sum(np.minimum(u_wls_d * u_wls_d, 16.0)))
                    cap_rob_d = float(np.sum(np.minimum(u_rob_d * u_rob_d, 16.0)))
                    q90_wls_d = float(np.percentile(u_wls_d, 90.0))
                    q90_rob_d = float(np.percentile(u_rob_d, 90.0))
                    global_dom_ok = (
                        med_rob_d < 0.65 * max(med_wls_d, 1.0e-6)
                        and cap_rob_d < 0.85 * max(cap_wls_d, 1.0e-9)
                    )
                    local_dom_ok = (
                        med_rob_d <= 1.15 * max(med_wls_d, 0.25)
                        and cap_rob_d < 0.65 * max(cap_wls_d, 1.0e-9)
                        and q90_rob_d < 0.70 * max(q90_wls_d, 1.0e-6)
                    )
                    if wls_tail_guard_ok and (global_dom_ok or local_dom_ok):
                        cand_d, scores_d = screen_huber_warmup_outliers(
                            r_dom,
                            w_eq_dom,
                            prot_hub,
                            float(base_threshold),
                            group_ids=group_ids,
                            z_values=base_z,
                            z_est=z_dom,
                            hub_healthy=True,
                            extreme_multiplier=1.2,
                            min_score=max(float(threshold) * 1.15, 4.5),
                        )
                        # 全通道对称等权化砍权补偿：当通道中位权重较低导致正常高精度高权表（如电压 w=1000 或功率/电流 w=200~250）
                        # 被封顶压低 20~25 倍至 w_eq 后，即使物理残差已极其巨大，在 w_eq 下仍可能因 sqrt(w_eq)*|r| < hard_thr 而漏检，
                        # 回归原权 WLS 后瞬间反噬屠杀周边正常邻居。按电压与率通道分别以严格物理/背景倍数/相对偏差护栏予以回收。
                        if g_dom_arr is not None:
                            _rec_add_rows: List[int] = []
                            _existing_c = set(int(r_c) for r_c in cand_d.tolist())
                            _u_orig_all = np.sqrt(np.maximum(base_weights, 0.0)) * np.abs(r_dom)
                            _u_eq_all = np.sqrt(np.maximum(w_eq_dom, 0.0)) * np.abs(r_dom)
                            # 1) 电压通道（gid in (11, 13)）：物理残差 >= max(0.20, 6*sigma_V) 且原权 >= max(2*thr, 8)
                            _v_rec_m = real_dom_m & ((g_dom_arr == 11) | (g_dom_arr == 13)) & (base_weights > w_eq_dom * 1.5)
                            if np.any(_v_rec_m):
                                _v_all_m = real_dom_m & ((g_dom_arr == 11) | (g_dom_arr == 13))
                                _sig_v_phys = float(robust_half_normal_scale(np.abs(r_dom[_v_all_m]))) if int(np.count_nonzero(_v_all_m)) >= 6 else 0.01
                                _v_phys_gate = max(0.20, 6.0 * _sig_v_phys)
                                _v_hit = np.flatnonzero(
                                    _v_rec_m
                                    & (np.abs(r_dom) >= _v_phys_gate)
                                    & (_u_orig_all >= max(2.0 * float(threshold), 8.0))
                                )
                                for _r_v in _v_hit.tolist():
                                    if int(_r_v) not in _existing_c:
                                        _rec_add_rows.append(int(_r_v))
                                        _existing_c.add(int(_r_v))
                            # 2) 功率/电流率通道（gid in (12, 14)）：砍权后仍 u_eq >= 2.5、原权 >= max(3*thr, 12)、
                            #    物理残差 >= max(0.50, 12*sigma_phys) 且相对偏差 >= 15%（严防误伤大值正常比例噪声）
                            for _rg_code in (12, 14):
                                _r_rec_m = real_dom_m & (g_dom_arr == _rg_code) & (base_weights > w_eq_dom * 1.5)
                                if not np.any(_r_rec_m):
                                    continue
                                _r_all_m = real_dom_m & (g_dom_arr == _rg_code)
                                _sig_r_phys = float(robust_half_normal_scale(np.abs(r_dom[_r_all_m]))) if int(np.count_nonzero(_r_all_m)) >= 8 else 0.05
                                _r_phys_gate = max(0.50, 12.0 * _sig_r_phys)
                                _r_ref_mag = np.maximum(np.maximum(np.abs(base_z), np.abs(z_dom)), 1.0)
                                _r_rel_err = np.abs(r_dom) / _r_ref_mag
                                _r_hit = np.flatnonzero(
                                    _r_rec_m
                                    & (_u_eq_all >= 2.5)
                                    & (_u_orig_all >= max(3.0 * float(threshold), 12.0))
                                    & (np.abs(r_dom) >= _r_phys_gate)
                                    & (_r_rel_err >= 0.15)
                                )
                                for _r_i in _r_hit.tolist():
                                    if int(_r_i) not in _existing_c:
                                        _rec_add_rows.append(int(_r_i))
                                        _existing_c.add(int(_r_i))
                            if _rec_add_rows:
                                _add_rec_arr = np.asarray(_rec_add_rows, dtype=np.intp)
                                _add_sc_arr = _u_eq_all[_add_rec_arr]
                                cand_d = np.concatenate([cand_d, _add_rec_arr]) if cand_d.size else _add_rec_arr
                                scores_d = np.concatenate([scores_d, _add_sc_arr]) if scores_d.size else _add_sc_arr
                        if cand_d.size > 0:
                            # 筛选严格在公平等权化 w_eq 上完成（杜绝正常高权误杀），
                            # 排序时按原权重放大因子将已确证的高权霸主真凶置顶，首轮优先解除霸权绑架。
                            rank_d = scores_d * np.sqrt(
                                np.maximum(base_weights[cand_d] / np.maximum(w_eq_dom[cand_d], 1.0e-12), 1.0)
                            )
                            ord_d = np.argsort(-rank_d, kind="stable")
                            cand_d = cand_d[ord_d]
                            scores_d = np.maximum(scores_d[ord_d], rank_d[ord_d])
                            x_dom_out = x_dom.copy()
                            z_dom_out = z_dom.copy()
                            r_dom_out = r_dom.copy()
                            _dom_handoff_ok = True
                            if n_dom_oob > 0 and v_cols.size > 0:
                                # 移交外层前先将极稀疏孤立贴边母线安全复位回高压初值并同步刷新 (z, r)，
                                # 若重算失败则严禁吐出状态-残差撕裂解；随后按一致的 (r_dom_out, z_dom_out) 生成移交清单。
                                x_dom_out[v_cols[n_dom_oob_mask]] = x0[v_cols[n_dom_oob_mask]]
                                _dom_handoff_ok = False
                                try:
                                    _z_fix_d = np.empty(n_base, dtype=np.float64)
                                    _r_fix_d = np.empty(n_base, dtype=np.float64)
                                    evaluate_fn(x_dom_out, _z_fix_d)
                                    residual_fn(_z_fix_d, _r_fix_d)
                                    if np.all(np.isfinite(_z_fix_d)) and np.all(np.isfinite(_r_fix_d)):
                                        z_dom_out = _z_fix_d
                                        r_dom_out = _r_fix_d
                                        _dom_handoff_ok = True
                                except Exception:
                                    _dom_handoff_ok = False
                            if _dom_handoff_ok:
                                huber_warmup_items = [
                                    make_bad_item_fn(int(rp), float(r_dom_out[int(rp)]), float(sc_val), float(z_dom_out[int(rp)]))
                                    for rp, sc_val in zip(cand_d.tolist(), scores_d.tolist())
                                ]
                                new_res_dom = _clone_result_for_robust_handoff(
                                    result,
                                    H=clone_csr_data_shallow(jacobian_fn(x_dom_out)),
                                    x=x_dom_out,
                                    z_est=z_dom_out,
                                    residual=r_dom_out,
                                    base_weights=base_weights,
                                )
                                setattr(new_res_dom, "_gnc_dom_handoff", True)
                                _dom_adopted = True
                                return new_res_dom, x_dom_out.copy(), huber_warmup_items
        finally:
            if _dom_aat_solver is not None and hasattr(_dom_aat_solver, "_reset_pardiso"):
                try:
                    _dom_aat_solver._reset_pardiso()
                except Exception:
                    pass
            if estimator is not None and _dom_rt_snap is not None:
                if not _dom_adopted:
                    # GNC 未采纳或中途异常（含 KeyboardInterrupt）：无条件完整回滚原初算健康因子、杠杆缓存与迭代累加器
                    restore_electric_bdr_runtime(estimator, _dom_rt_snap, invalidate_factors=False)
                else:
                    # GNC 已采纳：先摘除 _last_estimate_aat_runtime 再通知 invalidate_factor_fn，
                    # 确保既完整执行外部因子缓存失效回调、又严禁对健康外层 AAT 句柄误调 invalidate_cached_factor；
                    # 随后恢复健康外层 _last_estimate_aat_runtime 并清空 4 项因子/杠杆槽位与 3 项诊断缓存。
                    estimator._last_estimate_aat_runtime = None
                    if invalidate_factor_fn is not None:
                        invalidate_factor_fn()
                    estimator._last_estimate_aat_runtime = _dom_rt_snap[2]
                    estimator._last_estimate_cholmod_factor = None
                    estimator._last_estimate_linear_factor = None
                    estimator._last_factor_snapshot = None
                    estimator._last_leverage_cache = None
                    estimator._last_adaptive_bad_threshold = None
                    estimator._last_bad_data_cache = None
                    estimator._last_unmasked_pseudo_rows = set()
            elif _dom_adopted and invalidate_factor_fn is not None:
                invalidate_factor_fn()

    if not (((not result.converged) and coarse_ok) or conv_anomaly):
        return result, x0, None
    cur_state_healthy = False
    if (
        (not conv_anomaly)
        and (not severe_init_state)
        and result.x is not None
        and result.residual is not None
        and np.all(np.isfinite(result.x))
        and np.all(np.isfinite(result.residual))
        and np.isfinite(getattr(result, "objective", float("nan")))
        and float(getattr(result, "max_correction", float("inf"))) <= 0.25
    ):
        v_cur_ok_chk = True
        if v_chk_anom is not None and v_chk_anom.size > 0:
            v_oob_cur_cnt = int(
                np.count_nonzero(
                    (v_chk_anom < float(v_min) + 0.06) | (v_chk_anom > float(v_max) - 0.06)
                )
            )
            # 规模无关电压健康判据：允许超大网中个别孤立坏电压表造成极稀疏（<= 0.2%）单点贴边，不因此误判整网崩盘
            v_cur_ok_chk = v_oob_cur_cnt <= int(0.002 * int(v_chk_anom.size))
        real_cur_m_chk = (~prot_hub) & (base_weights > 0.0)
        n_real_cur_chk = int(np.count_nonzero(real_cur_m_chk))
        n_extreme_chk = 0
        med_u_cur_chk = 0.0
        if n_real_cur_chk > 0:
            u_cur_chk = np.sqrt(base_weights[real_cur_m_chk]) * np.abs(result.residual[real_cur_m_chk])
            n_extreme_chk = int(np.count_nonzero(u_cur_chk > max(4.0 * float(threshold), 12.0)))
            med_u_cur_chk = float(np.median(u_cur_chk))
        # 规模无关异常占比门控：大网多坏数据风暴中 0.1%~5% 的真坏数据属于健康初解范畴，严禁用固定条数 (<15) 误判为发散态
        ext_cap_cur_chk = max(15, int(0.05 * n_real_cur_chk))
        cur_state_healthy = bool(
            v_cur_ok_chk
            and n_extreme_chk < ext_cap_cur_chk
            and np.isfinite(med_u_cur_chk)
            and med_u_cur_chk <= max(float(threshold), 3.0)
        )

    # 若首轮因 _iter_capped（含健康步数截断或良性不精确早停）而未收敛，
    # 且状态点健康无贴墙、无大批极端离群点、步长已进入平稳收敛区，优先从当前点短程续算至收敛，
    # 避免误送入 Huber 预热导致目标拉偏与假阳性错删。
    if (
        continue_healthy_fn is not None
        and (not result.converged)
        and cur_state_healthy
        and bool(getattr(result, "_iter_capped", False))
    ):
        _cont_rt_snap = snapshot_electric_bdr_runtime(estimator) if estimator is not None else None
        try:
            cont_res = continue_healthy_fn(result.x)
        except BaseException:
            if estimator is not None and _cont_rt_snap is not None:
                restore_electric_bdr_runtime(estimator, _cont_rt_snap, invalidate_factors=False)
            raise
        if cont_res is not None:
            prev_o = float(result.objective) if np.isfinite(result.objective) else float("inf")
            cont_o = float(cont_res.objective) if np.isfinite(cont_res.objective) else float("inf")
            if cont_res.converged or (np.isfinite(cont_o) and cont_o < prev_o):
                result = cont_res
            elif estimator is not None and _cont_rt_snap is not None:
                restore_electric_bdr_runtime(
                    estimator,
                    _cont_rt_snap,
                    invalidate_factors=bool(getattr(cont_res, "_inplace_factor_modified", False)),
                )
            if result.converged:
                v_chk_post = (
                    result.x[v_cols]
                    if (result.x is not None and v_cols.size > 0 and int(result.x.size) > int(np.max(v_cols)))
                    else None
                )
                post_anom = bool(
                    detect_converged_residual_anomaly(
                        result.residual,
                        base_weights,
                        base_is_pseudo,
                        float(threshold),
                        v_values=v_chk_post,
                        v_min=float(v_min),
                        v_max=float(v_max),
                    )
                )
                if not post_anom:
                    return result, result.x.copy(), None
                conv_anomaly = True
            elif bool(getattr(result, "_coarse_stopped", False)) and allow_coarse_skip:
                return result, x0, None
            elif (
                np.isfinite(prev_o)
                and np.isfinite(cont_o)
                and abs(cont_o - prev_o) <= 0.05 * (abs(prev_o) + 1.0)
                and float(getattr(result, "max_correction", float("inf"))) <= 5.0e-2
                and result.x is not None
                and np.all(np.isfinite(result.x))
            ):
                # 续算后已稳定在健康真解谷底（仅因少量真坏数据与严苛 tol 未置 converged），
                # 直接交回常规精确 BDR 剔除真坏数据，严禁强送 Huber IRLS 拉偏健康状态
                return result, result.x.copy(), None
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
    cur_obj_before_hub = float(result.objective) if np.isfinite(getattr(result, "objective", float("nan"))) else float("inf")
    hub_wls_obj = 0.5 * _safe_weighted_sq_sum(base_weights, r_hub)
    warm_rejected_as_worse = False
    if hub_usable:
        _warm_rt_snap = snapshot_electric_bdr_runtime(estimator) if estimator is not None else None
        try:
            warm_res = estimate_warm_fn(x_hub_seed)
        except BaseException:
            if estimator is not None and _warm_rt_snap is not None:
                restore_electric_bdr_runtime(estimator, _warm_rt_snap, invalidate_factors=False)
            raise
        warm_obj_val = float(warm_res.objective) if np.isfinite(getattr(warm_res, "objective", float("nan"))) else float("inf")
        if not conv_anomaly:
            if warm_res.converged or (
                np.isfinite(warm_obj_val)
                and (not np.isfinite(cur_obj_before_hub) or warm_obj_val < cur_obj_before_hub)
            ):
                result = warm_res
                if warm_res.converged:
                    x0 = warm_res.x.copy()
            else:
                # 仅当当前初态本身不健康（如电压越界/大发散）且 Huber 态健康并降低了目标值时，
                # 允许以健康 Huber 态替换灾难 x0；若当前初态已健康，严禁反向覆写毒初值
                warm_rejected_as_worse = True
                if (
                    (not cur_state_healthy)
                    and hub_healthy
                    and ((not np.isfinite(cur_obj_before_hub)) or hub_wls_obj < cur_obj_before_hub)
                ):
                    x0 = x_hub_seed.copy()
        elif warm_res.converged and np.isfinite(warm_obj_val) and warm_obj_val < 0.85 * cur_obj_before_hub:
            result = warm_res
            x0 = warm_res.x.copy()
            # 已收敛且获得显著更优目标值的热启动解已消除初始收敛异常，清标志防止被下方退回 Huber 粗点覆写
            conv_anomaly = False
        else:
            warm_rejected_as_worse = True
        if warm_rejected_as_worse and estimator is not None and _warm_rt_snap is not None:
            # 热启动试探被拒绝时回滚电侧运行时快照，防止脏因子/脏 AAT 句柄与废弃迭代计数污染后续 BDR
            restore_electric_bdr_runtime(
                estimator,
                _warm_rt_snap,
                invalidate_factors=bool(getattr(warm_res, "_inplace_factor_modified", False)),
            )

    # 仅在 Huber 预热态处于物理健康域（或仅极少量局部越界且热启动确有进展）时采信其离群残差；
    # 若当前状态本身电压全在物理健康窗内且目标值有限，而 Huber 预热落入显著更差盆地（目标恶化 >1.5x 或新增贴墙电压节点），
    # 严禁将劣化态假离群清单交付首轮硬删或反向覆写当前健康 result，防止大面积误杀高权健康测点。
    _cur_v_wall_cnt = 0
    _cur_v_ok_hard = False
    if v_chk_anom is not None and v_chk_anom.size > 0 and np.all(np.isfinite(v_chk_anom)):
        _cur_v_wall_cnt = int(
            np.count_nonzero((v_chk_anom < float(v_min) + 0.05) | (v_chk_anom > float(v_max) - 0.05))
        )
        _cur_v_ok_hard = _cur_v_wall_cnt <= int(0.002 * int(v_chk_anom.size))
    # 客观稳健统计证伪校验：当热启动复算被拒且 Huber 态 WLS 目标显著恶化时，
    # 仅当 Huber 态在 50% 崩溃点中位残差与有界截断二次损失 min(u^2, 16) 上同时压倒性优于原解，才允许采信其离群清单；
    # 否则判定 Huber 预热落入更差未收敛盆地（如大网 15 步截断甩飞局部相角），严禁反向覆写健康初解。
    _hub_rob_disproved_cur = False
    _real_cmp_h = (~prot_hub) & (base_weights > 0.0)
    if (
        np.any(_real_cmp_h)
        and result.residual is not None
        and np.all(np.isfinite(result.residual))
        and np.all(np.isfinite(r_hub))
    ):
        _sw_cmp_h = np.sqrt(base_weights[_real_cmp_h])
        _u_cur_cmp = _sw_cmp_h * np.abs(np.asarray(result.residual, dtype=np.float64)[_real_cmp_h])
        _u_hub_cmp = _sw_cmp_h * np.abs(r_hub[_real_cmp_h])
        _med_cur_cmp = float(np.median(_u_cur_cmp))
        _med_hub_cmp = float(np.median(_u_hub_cmp))
        _cap_cur_cmp = float(np.sum(np.minimum(_u_cur_cmp * _u_cur_cmp, 16.0)))
        _cap_hub_cmp = float(np.sum(np.minimum(_u_hub_cmp * _u_hub_cmp, 16.0)))
        _hub_rob_disproved_cur = bool(
            _med_hub_cmp < 0.70 * max(_med_cur_cmp, 1.0e-6)
            and _cap_hub_cmp < 0.85 * max(_cap_cur_cmp, 1.0e-9)
        )
    hub_basin_degraded = bool(
        np.isfinite(cur_obj_before_hub)
        and (
            (
                warm_rejected_as_worse
                and (not _hub_rob_disproved_cur)
                and (
                    (cur_state_healthy and (hub_wls_obj > 1.5 * cur_obj_before_hub + 10.0))
                    or (hub_wls_obj > 5.0 * cur_obj_before_hub + 100.0)
                )
            )
            or (
                _cur_v_ok_hard
                and (not conv_anomaly)
                and (not _hub_rob_disproved_cur)
                and (
                    (np.isfinite(hub_wls_obj) and hub_wls_obj > 1.5 * cur_obj_before_hub + 10.0)
                    or (n_v_oob_hub > _cur_v_wall_cnt)
                )
            )
        )
    )
    hub_items_trusted = bool(
        (not hub_basin_degraded)
        and (
            hub_healthy
            or (
                hub_usable
                and v_cols.size > 0
                and n_v_oob_hub <= max(2, int(v_cols.size) // 50)
            )
        )
    )
    still_needs_items = ((not result.converged) and coarse_ok) or conv_anomaly
    if still_needs_items and hub_items_trusted and cand_h.size:
        huber_warmup_items = [
            make_bad_item_fn(int(rp), float(r_hub[int(rp)]), float(sc_val), float(z_hub[int(rp)]))
            for rp, sc_val in zip(cand_h.tolist(), scores_h.tolist())
        ]
        if hub_usable:
            # 原地切换至 Huber 稳健状态点时必须同步刷新 (H, z_est, residual, objective)，
            # 尤其是当 x_hub_seed 为经部分越界 clip 后的 x_hub_safe 时，严禁混入未 clip 点的 z_hub/r_hub
            z_seed = z_hub.copy()
            r_seed = r_hub.copy()
            seed_consistent = True
            if not hub_healthy:
                seed_consistent = False
                try:
                    z_tmp = np.empty(n_base, dtype=np.float64)
                    r_tmp = np.empty(n_base, dtype=np.float64)
                    evaluate_fn(x_hub_seed, z_tmp)
                    residual_fn(z_tmp, r_tmp)
                    if np.all(np.isfinite(z_tmp)) and np.all(np.isfinite(r_tmp)):
                        z_seed = z_tmp
                        r_seed = r_tmp
                        seed_consistent = True
                except Exception:
                    seed_consistent = False
            if seed_consistent:
                huber_warmup_items = [
                    make_bad_item_fn(int(rp), float(r_seed[int(rp)]), float(sc_val), float(z_seed[int(rp)]))
                    for rp, sc_val in zip(cand_h.tolist(), scores_h.tolist())
                ]
                result.H = clone_csr_data_shallow(jacobian_fn(x_hub_seed))
                result.x = x_hub_seed.copy()
                result.z_est = z_seed
                result.residual = r_seed
                result.objective = 0.5 * float(np.sum(base_weights * (r_seed * r_seed)))
                if hasattr(result, "residual_inf"):
                    result.residual_inf = float(np.linalg.norm(r_seed, np.inf)) if r_seed.size else 0.0
                if hasattr(result, "gain"):
                    result.gain = None
                x0 = x_hub_seed.copy()
                if invalidate_factor_fn is not None:
                    invalidate_factor_fn()
    return result, x0, huber_warmup_items


def try_current_magnitude_homotopy_escape(
    result: Any,
    x0: np.ndarray,
    *,
    meas_type_codes: Optional[np.ndarray],
    base_weights: np.ndarray,
    base_z: np.ndarray,
    threshold: float,
    estimate_with_weights_fn: Callable[[np.ndarray, np.ndarray, Optional[int]], Any],
    invalidate_factor_fn: Optional[Callable[[], None]] = None,
    i_weight_floor: float = 50.0,
    homotopy_scale: float = 1.0e-4,
    pre_max_iter: int = 20,
    min_obj_ratio: float = 0.5,
    min_obj_floor: float = 1.0,
    q_min_abs: float = 1.0e-2,
    q_rel_flip_ratio: float = 1.2,
) -> Tuple[Any, np.ndarray, bool]:
    """偶对称电流幅值镜像伪根同伦逃逸（AC / 交直流微电网与混联大网通用）。

    物理与数学原理：
    交流支路/开关/换流器电流幅值量测 I = sqrt(P^2 + Q^2) / V 关于 (V_i - V_j, theta_i - theta_j)
    呈偶对称，在平启动 (V=1, theta=0) 附近高权 I 会形成圆环状非凸势阱，
    易将邻近低权 V/Q 节点锁入电压倒挂的无功反相镜像伪根，随后触发邻域好量测连环误杀。

    零开销基准无关精确指印触发：
    1) 网络存在活跃高权重交流电流幅值量测 (w_I >= 50) 且存在 >= 2 条无功量测发生显著相对反号并超阈值：
       z_Q * z_est_Q < 0，min(|z_Q|, |z_est_Q|) > q_min_abs，
       |z_Q - z_est_Q| / max(|z_Q|, |z_est_Q|, q_min_abs) > q_rel_flip_ratio，
       且 |r_Q| * sqrt(w_Q) > max(threshold, 3.0)；
       该无量纲判据对 100 MVA 输电网与 1~10 MVA 小容量微电网均具备标幺尺度不变性，
       同时通过 q_min_abs 屏蔽近零无功随机噪声过零。
    2) 仅当先将电流幅值降权至 1e-4 定出正确物理符号后再恢复原始全权重精算，
       且原始全权重目标函数严格下降超过 50% (obj_hom < 0.5 * obj_cur) 并收敛时才采纳。
    """
    if result is None or meas_type_codes is None or result.x is None:
        return result, x0, False
    z_est = getattr(result, "z_est", None)
    res_vec = getattr(result, "residual", None)
    if z_est is None or res_vec is None:
        return result, x0, False
    w_arr = np.asarray(base_weights, dtype=np.float64)
    z_arr = np.asarray(base_z, dtype=np.float64)
    mt_arr = np.asarray(meas_type_codes, dtype=np.int16)
    n_m = int(w_arr.size)
    if n_m == 0 or mt_arr.size != n_m or z_arr.size != n_m or int(np.asarray(z_est).size) != n_m or int(np.asarray(res_vec).size) != n_m:
        return result, x0, False
    obj_cur = float(getattr(result, "objective", np.nan))
    if not np.isfinite(obj_cur) or obj_cur <= float(min_obj_floor):
        return result, x0, False

    from model.meas_type import (
        MEAS_TYPE_I_AC,
        MEAS_TYPE_I_FROM,
        MEAS_TYPE_I_GEN,
        MEAS_TYPE_I_LOAD,
        MEAS_TYPE_I_THIRD,
        MEAS_TYPE_I_TO,
        MEAS_TYPE_Q_AC,
        MEAS_TYPE_Q_FROM,
        MEAS_TYPE_Q_GEN,
        MEAS_TYPE_Q_LOAD,
        MEAS_TYPE_Q_TO,
    )

    i_mask = (
        (mt_arr == MEAS_TYPE_I_FROM)
        | (mt_arr == MEAS_TYPE_I_TO)
        | (mt_arr == MEAS_TYPE_I_THIRD)
        | (mt_arr == MEAS_TYPE_I_GEN)
        | (mt_arr == MEAS_TYPE_I_LOAD)
        | (mt_arr == MEAS_TYPE_I_AC)
    ) & np.isfinite(w_arr) & (w_arr > 0.0)
    if not np.any(i_mask & (w_arr >= float(i_weight_floor))):
        return result, x0, False

    ze_arr = np.asarray(z_est, dtype=np.float64)
    r_arr = np.asarray(res_vec, dtype=np.float64)
    q_mask = (
        (mt_arr == MEAS_TYPE_Q_FROM)
        | (mt_arr == MEAS_TYPE_Q_TO)
        | (mt_arr == MEAS_TYPE_Q_GEN)
        | (mt_arr == MEAS_TYPE_Q_LOAD)
        | (mt_arr == MEAS_TYPE_Q_AC)
    ) & np.isfinite(w_arr) & (w_arr > 0.0) & np.isfinite(z_arr) & np.isfinite(ze_arr) & np.isfinite(r_arr)
    if not np.any(q_mask):
        return result, x0, False
    q_thr = max(float(threshold), 3.0)
    abs_z = np.abs(z_arr)
    abs_ze = np.abs(ze_arr)
    q_floor = max(float(q_min_abs), 1.0e-6)
    rel_flip = np.abs(z_arr - ze_arr) / np.maximum(np.maximum(abs_z, abs_ze), q_floor)
    q_flip = (
        q_mask
        & ((z_arr * ze_arr) < 0.0)
        & (np.minimum(abs_z, abs_ze) > q_floor)
        & (rel_flip > float(q_rel_flip_ratio))
        & ((np.abs(r_arr) * np.sqrt(np.maximum(w_arr, 0.0))) > q_thr)
    )
    if int(np.count_nonzero(q_flip)) < 2:
        return result, x0, False

    try:
        w_hom = w_arr.copy()
        w_hom[i_mask] *= float(homotopy_scale)
        r_pre = estimate_with_weights_fn(x0.copy(), w_hom, int(pre_max_iter))
        if r_pre is None or r_pre.x is None or not np.all(np.isfinite(r_pre.x)):
            return result, x0, False
        r_full = estimate_with_weights_fn(r_pre.x.copy(), w_arr, None)
        if r_full is None or r_full.x is None or not np.all(np.isfinite(r_full.x)):
            return result, x0, False
        obj_hom = float(getattr(r_full, "objective", np.nan))
        if bool(getattr(r_full, "converged", False)) and np.isfinite(obj_hom) and obj_hom < float(min_obj_ratio) * obj_cur:
            if invalidate_factor_fn is not None:
                invalidate_factor_fn()
            return r_full, r_full.x.copy(), True
    except Exception:
        return result, x0, False
    return result, x0, False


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
    z_values: Optional[np.ndarray] = None,
    z_est: Optional[np.ndarray] = None,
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
    sf_val = float(score_floor)
    gate = max(sf_val, 3.0) if np.isfinite(sf_val) else 3.0
    n_res = int(np.asarray(residual).size)
    z_arr_c = np.asarray(z_values, dtype=np.float64).ravel() if z_values is not None else None
    ze_arr_c = np.asarray(z_est, dtype=np.float64).ravel() if z_est is not None else None
    for r_i in cert_rows:
        if int(mt_arr[r_i]) in voltage_pseudo_codes:
            continue
        sc_cert = float(cert_str[r_i])
        if sc_cert > gate:
            # 过滤异构超高权重下相对物理偏差极微 (<2%) 的健康支路/节点测点，避免其因 w*r 梯度放大被误当成贴墙罪魁
            if z_arr_c is not None and 0 <= int(r_i) < n_res and int(r_i) < z_arr_c.size:
                r_abs_c = abs(float(residual[r_i]))
                w_c = float(masked_weights[r_i]) if int(r_i) < masked_weights.size else 0.0
                z_abs_c = abs(float(z_arr_c[r_i])) if np.isfinite(z_arr_c[r_i]) else 0.0
                ze_abs_c = (
                    abs(float(ze_arr_c[r_i]))
                    if (ze_arr_c is not None and int(r_i) < ze_arr_c.size and np.isfinite(ze_arr_c[r_i]))
                    else 0.0
                )
                ref_c = max(z_abs_c, ze_abs_c, 1.0)
                if (r_abs_c / ref_c) < 0.02 and (r_abs_c * math.sqrt(max(w_c, 0.0))) < max(3.0 * gate, 15.0):
                    continue
            meas_cand = measurement_from_table_row(base_table, r_i)
            if (int(meas_cand.idx), str(meas_cand.name)) not in protected_keys:
                out.append((1.0e6 + sc_cert, int(r_i), meas_cand))
    return out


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
    row_thresholds: Optional[np.ndarray] = None,
    removed_row_thresholds: Optional[Dict[int, float]] = None,
    eval_z_est_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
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
    frozen_thr_map: Dict[int, float] = dict(removed_row_thresholds) if removed_row_thresholds else {}
    for it in removed:
        r_idx = getattr(it, "row_pos", getattr(it, "row", None))
        if r_idx is None:
            removed_rows_by_pos.append(-1)
            continue
        r_int = int(r_idx)
        removed_rows_by_pos.append(r_int)
        _it_thr = getattr(it, "_effective_threshold", None)
        if _it_thr is not None and np.isfinite(float(_it_thr)) and float(_it_thr) > 0.0:
            prev_f = frozen_thr_map.get(r_int)
            frozen_thr_map[r_int] = min(prev_f, float(_it_thr)) if prev_f is not None else float(_it_thr)
        if r_int < 0 or r_int >= n_base or bool(act_arr[r_int]):
            excluded_rows.add(r_int)

    from secore.se_math import bdr_defer_unconv_enabled as _bdr_defer_ra

    if bool(getattr(result, "_robust_reweighted_converged", False)) and _bdr_defer_ra():
        # 终解由割线/Huber 降权收敛时原始权重重估必然发散：改为终解一致性直接恢复（不重估），
        # 仅恢复在稳健收敛终解处 sqrt(w)|r_post| <= ratio * tau 的被删量测，状态解保持不变。
        try:
            r_post_all = np.asarray(eval_residual_fn(result.x), dtype=np.float64)
        except Exception as _ra_exc:  # noqa: BLE001
            warn_suppressed_exception("稳健终解一致性重纳入", _ra_exc)
            return False, result, removed, masked_weights, masked_values
        bt_r = float(base_threshold)
        tau_r = bt_r if (np.isfinite(bt_r) and bt_r > 0.0) else 3.0
        rt_arr_r = (
            np.asarray(row_thresholds, dtype=np.float64).ravel()
            if (row_thresholds is not None and int(np.asarray(row_thresholds).size) == n_base)
            else None
        )
        ra_pos_r: List[int] = []
        ra_rows_r: List[int] = []
        seen_r: Set[int] = set()
        for pos_i, r_int in enumerate(removed_rows_by_pos):
            if r_int < 0 or r_int >= n_base or r_int >= r_post_all.size or r_int in excluded_rows:
                continue
            w_o = float(w_base_arr[r_int])
            rp = float(r_post_all[r_int])
            tau_i_r = (
                float(rt_arr_r[r_int])
                if (rt_arr_r is not None and np.isfinite(rt_arr_r[r_int]) and float(rt_arr_r[r_int]) > 0.0)
                else tau_r
            )
            if r_int in frozen_thr_map:
                _ft_r = float(frozen_thr_map[r_int])
                if np.isfinite(_ft_r) and _ft_r > 0.0:
                    tau_i_r = min(tau_i_r, max(_ft_r, min(tau_i_r, tau_r)))
            if np.isfinite(w_o) and w_o > 0.0 and np.isfinite(rp) and math.sqrt(w_o) * abs(rp) <= float(ratio) * tau_i_r:
                ra_pos_r.append(pos_i)
                if r_int not in seen_r:
                    seen_r.add(r_int)
                    ra_rows_r.append(r_int)
        if not ra_rows_r:
            return False, result, removed, masked_weights, masked_values
        w_ra_r = masked_weights.copy()
        v_ra_r = (masked_values if masked_values is not None else z_base_arr).copy()
        w_ra_r[ra_rows_r] = w_base_arr[ra_rows_r]
        v_ra_r[ra_rows_r] = z_base_arr[ra_rows_r]
        active_mask[ra_rows_r] = True
        res_vec = getattr(result, "residual", None)
        if res_vec is not None and int(np.asarray(res_vec).size) == n_base:
            res_vec = np.asarray(res_vec, dtype=np.float64).copy()
            res_vec[ra_rows_r] = r_post_all[ra_rows_r]
            result.residual = res_vec
            z_est_vec = getattr(result, "z_est", None)
            if z_est_vec is not None and int(np.asarray(z_est_vec).size) == n_base:
                z_est_vec = np.asarray(z_est_vec, dtype=np.float64).copy()
                z_est_ra = None
                if callable(eval_z_est_fn):
                    try:
                        z_est_ra = np.asarray(eval_z_est_fn(result.x), dtype=np.float64)
                    except Exception:
                        z_est_ra = None
                if z_est_ra is not None and z_est_ra.size == n_base:
                    z_est_vec[ra_rows_r] = z_est_ra[ra_rows_r]
                else:
                    z_est_vec[ra_rows_r] = z_base_arr[ra_rows_r] - r_post_all[ra_rows_r]
                result.z_est = z_est_vec
            if np.isfinite(float(getattr(result, "objective", np.nan))):
                result.objective = float(result.objective) + float(objective_scale) * float(
                    np.dot(w_base_arr[ra_rows_r], r_post_all[ra_rows_r] ** 2)
                )
            if hasattr(result, "residual_inf"):
                act_ra = w_ra_r > 0.0
                result.residual_inf = (
                    float(np.linalg.norm(np.asarray(res_vec, dtype=np.float64)[act_ra], np.inf))
                    if np.any(act_ra)
                    else 0.0
                )
        if hasattr(result, "gain"):
            result.gain = None
        result._factor_deferred = True
        drop_r = set(ra_pos_r)
        new_removed_r = [it for pos_i, it in enumerate(removed) if pos_i not in drop_r]
        return True, result, new_removed_r, w_ra_r, v_ra_r

    trial_buffers: Dict[str, np.ndarray] = {}

    def _run_trial(ra_rows: List[int]) -> Any:
        w_ra = masked_weights.copy()
        # 调用方 masked_values 惰性创建（未发生值覆写时为 None），此时以原始量测值副本为试算基底
        v_ra = (masked_values if masked_values is not None else z_base_arr).copy()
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
        row_thresholds=row_thresholds,
        removed_row_thresholds=frozen_thr_map if frozen_thr_map else None,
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
    converged: bool = True,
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
                    # 缩行模式（multi_energy_se）：严格校验被删行上一轮权重 > 0 且非删行权重未发生改权漂移
                    pw_arr = np.asarray(prev_weights, dtype=np.float64)
                    cw_arr = np.asarray(weights, dtype=np.float64)
                    if bool(np.all(pw_arr[rem_unique] > 0.0)):
                        keep_prev_m = np.ones(n_prev_rows, dtype=bool)
                        keep_prev_m[rem_unique] = False
                        if np.allclose(pw_arr[keep_prev_m], cw_arr, rtol=1e-9, atol=1e-12):
                            inc_rows_ok = True
        if inc_rows_ok:
            if sc is not None:
                # 逆向 Woodbury 传播直接调用在当前尺度 sc 空间分解的 factor，
                # 且杠杆率 h_ii = h^T G^-1 h 具备坐标缩放不变性；因此 prev_H 必须与当前 sc 保持同一标幺坐标系，
                # 严禁混用旧尺度 sc_prev 造成 (sc_prev/sc)^2 坐标错配。
                if int(sc.size) != int(prev_H.shape[1]):
                    inc_rows_ok = False
                else:
                    prev_H_pu = prev_H.tocsr(copy=True)
                    if prev_H_pu.nnz > 0:
                        prev_H_pu.data *= sc[prev_H_pu.indices]
            else:
                prev_H_pu = prev_H
        if inc_rows_ok:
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
                converged=bool(converged),
            )
            # 仅在增量传播经数学认证通过（非 need_full）时才回写 prop_lev_out，杜绝未认证脏杠杆级联污染下轮基准
            if st_inc != "need_full" and prop_lev is not None and prop_lev_out is not None:
                prop_lev_out.append(prop_lev)
            if st_inc in ("fast_clean", "verified_clean"):
                chk_mask = ~np.asarray(is_protected, dtype=bool)
                if active_mask is not None and int(np.asarray(active_mask).size) == n_rows:
                    chk_mask &= np.asarray(active_mask, dtype=bool)
                rt_arr = np.asarray(row_thresholds, dtype=np.float64).ravel()
                thr_changed = (
                    (rt_arr.size != n_rows)
                    or bool(np.any(~np.isfinite(rt_arr[chk_mask])))
                    or bool(np.any(np.abs(rt_arr[chk_mask] - float(threshold)) > float(threshold) * 1e-6))
                    if bool(np.any(chk_mask))
                    else False
                )
                # 当 verified_clean 仅由保守上界认证（prop_lev is None）且禁止免终轮复核时，
                # 或行门限相对标量门限存在双向偏离时，强制终轮全量复核且不把保守上界伪装为精确 normalized
                ub_only_verified = (st_inc == "verified_clean") and (prop_lev is None)
                need_full_verify = thr_changed or (ub_only_verified and (not bool(allow_fast_final_verify)))
                if ub_only_verified and need_full_verify:
                    norm_out_c = None
                elif st_inc == "verified_clean" and prop_lev is not None and inc_norms is not None and int(np.asarray(inc_norms).size) == n_rows:
                    norm_out_c = inc_norms
                else:
                    norm_out_c = compute_fast_clean_normalized_lower_bound(residual, weights, active_mask, is_protected)
                return True, need_full_verify, [], norm_out_c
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
            converged=bool(converged),
        )
        if fs_status == "fast_clean":
            chk_mask = (~np.asarray(is_protected, dtype=bool))
            if active_mask is not None and int(np.asarray(active_mask).size) == n_rows:
                chk_mask &= np.asarray(active_mask, dtype=bool)
            rt_arr = np.asarray(row_thresholds, dtype=np.float64).ravel()
            thr_changed = (
                (rt_arr.size != n_rows)
                or bool(np.any(~np.isfinite(rt_arr[chk_mask])))
                or bool(np.any(np.abs(rt_arr[chk_mask] - float(threshold)) > float(threshold) * 1e-6))
                if bool(np.any(chk_mask))
                else False
            )
            norm_lb = compute_fast_clean_normalized_lower_bound(residual, weights, active_mask, is_protected)
            return True, thr_changed, [], norm_lb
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
    converged: bool = True,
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
        converged=converged,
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
        w_trial_safe = np.where(np.isfinite(w_trial) & (w_trial > 0.0), w_trial, 0.0)
        sw_trial = np.sqrt(w_trial_safe)
        from secore.se_math import _row_weighted_sparse_matrix as _rw_sp_wb

        H_pu_sw = _rw_sp_wb(H_pu, sw_trial)
        safe_r_wb = np.where(w_trial_safe > 0.0, r_arr, 0.0)
        rhs_pu = np.asarray(H_pu_sw.T @ (sw_trial * safe_r_wb), dtype=np.float64).ravel()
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
        obj_pre = _safe_weighted_sq_sum(w_trial_safe, r_arr)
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
    row_thresholds: Optional[np.ndarray] = None,
    removed_row_thresholds: Optional[Dict[int, float]] = None,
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
    if bool(getattr(result, "_robust_reweighted_converged", False)):
        from secore.se_math import bdr_unconv_guard_enabled as _bdr_ug_reinc
        if _bdr_ug_reinc():
            # 终轮由割线/Huber 降权收敛时，原始权重 WLS 本身发散，跳过必败的原始权重重纳入试探
            return False, result, [], []
    bt_val = float(base_threshold)
    tau = bt_val if (np.isfinite(bt_val) and bt_val > 0.0) else 3.0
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
        rt_arr_t = (
            np.asarray(row_thresholds, dtype=np.float64).ravel()
            if (row_thresholds is not None and int(np.asarray(row_thresholds).size) == n_vec)
            else None
        )
        ra_pos: List[int] = []
        ra_rows: List[int] = []
        ra_scores: List[float] = []
        seen_ra_rows: Set[int] = set()
        for pos_i, row_i in enumerate(removed_rows_by_pos):
            r_int = int(row_i)
            if (
                r_int < 0
                or r_int >= n_vec
                or r_int >= w_arr.size
                or (r_post_vec is None and r_int >= z_arr.size)
                or r_int in excl
            ):
                continue
            w_orig = float(w_arr[r_int])
            if not np.isfinite(w_orig) or w_orig <= 0.0:
                continue
            rp = float(r_post_vec[r_int]) if r_post_vec is not None else (float(z_arr[r_int]) - float(z_post[r_int]))
            tau_i_t = (
                float(rt_arr_t[r_int])
                if (rt_arr_t is not None and np.isfinite(rt_arr_t[r_int]) and float(rt_arr_t[r_int]) > 0.0)
                else tau
            )
            if removed_row_thresholds and r_int in removed_row_thresholds:
                _ft_v = float(removed_row_thresholds[r_int])
                if np.isfinite(_ft_v) and _ft_v > 0.0:
                    # 冻结门限仅用于防止后续粗差膨胀抬高终解门限时放回真坏点，
                    # 严禁用中间轮次瞬态欠标定缩紧的极小门限 (< min(tau_i_t, tau)) 封杀终解健康测点
                    _eff_ft = max(_ft_v, min(tau_i_t, tau))
                    tau_i_t = min(tau_i_t, _eff_ft)
            u_rel_i = math.sqrt(w_orig) * abs(rp) / max(tau_i_t, 1.0e-12) if np.isfinite(rp) else float("inf")
            if np.isfinite(rp) and math.sqrt(w_orig) * abs(rp) <= float(ratio) * tau_i_t:
                ra_pos.append(pos_i)
                if r_int not in seen_ra_rows:
                    seen_ra_rows.add(r_int)
                    ra_rows.append(r_int)
                    ra_scores.append(u_rel_i)
        if not ra_rows:
            return False, result, [], []

        passed_subset_from_full: List[int] = []

        def _try_reinclusion_subset(
            sub_pos: List[int],
            sub_rows: List[int],
            *,
            record_passed_rows: bool = False,
        ) -> Tuple[bool, Any]:
            snap = snapshot_fn() if snapshot_fn is not None else None
            acc_sub = False
            trial_sub = None
            try:
                trial_sub = run_trial_fn(sub_rows)
                if (
                    trial_sub is not None
                    and bool(getattr(trial_sub, "converged", False))
                    and trial_sub.x is not None
                    and np.all(np.isfinite(trial_sub.x))
                ):
                    trial_r_sub = extract_trial_residuals_fn(trial_sub, sub_rows)
                    if trial_r_sub is not None and int(trial_r_sub.size) == len(sub_rows):
                        u_new = np.sqrt(np.maximum(w_arr[sub_rows], 0.0)) * np.abs(np.asarray(trial_r_sub, dtype=np.float64))
                        orig_obj = float(getattr(result, "objective", float("inf")))
                        trial_obj = float(getattr(trial_sub, "objective", float("inf")))
                        if rt_arr_t is not None:
                            _rt_sub = rt_arr_t[np.asarray(sub_rows, dtype=np.intp)]
                            tau_sub = np.where(np.isfinite(_rt_sub) & (_rt_sub > 0.0), _rt_sub, tau)
                        else:
                            tau_sub = np.full(len(sub_rows), tau, dtype=np.float64)
                        if removed_row_thresholds:
                            for _k_ra, _r_ra in enumerate(sub_rows):
                                if _r_ra in removed_row_thresholds:
                                    _ft_sub = float(removed_row_thresholds[_r_ra])
                                    if np.isfinite(_ft_sub) and _ft_sub > 0.0:
                                        _cur_t_sub = float(tau_sub[_k_ra])
                                        tau_sub[_k_ra] = min(_cur_t_sub, max(_ft_sub, min(_cur_t_sub, tau)))
                        add_cap = (1.6 * max(float(objective_scale), 0.25)) * float(np.dot(tau_sub, tau_sub))
                        if np.isfinite(orig_obj):
                            obj_cap = max(orig_obj * 1.5 + 1.0e-2, orig_obj + add_cap)
                        else:
                            obj_cap = add_cap + 1.0e-2
                        row_ok_mask = np.isfinite(u_new) & (u_new <= float(max_u_ratio) * tau_sub)
                        if (
                            bool(np.all(row_ok_mask))
                            and np.isfinite(trial_obj)
                            and trial_obj <= obj_cap
                        ):
                            acc_sub = True
                        elif record_passed_rows and bool(np.any(row_ok_mask)):
                            passed_subset_from_full.extend(
                                int(sub_rows[_k_ok])
                                for _k_ok in np.flatnonzero(row_ok_mask).tolist()
                            )
                return acc_sub, trial_sub
            finally:
                if not acc_sub and rollback_fn is not None:
                    rollback_fn(snap)

        ok_full, res_full = _try_reinclusion_subset(ra_pos, ra_rows, record_passed_rows=True)
        if ok_full:
            return True, res_full, ra_pos, ra_rows
        # 整批试算中部分行已精确通过试算后残差门限时，优先直接验证该达标子集，避免个别真实坏点一票否决整批健康测点
        if passed_subset_from_full and len(passed_subset_from_full) < len(ra_rows):
            pass_set = set(passed_subset_from_full)
            pass_pos = [pos_i for pos_i in ra_pos if int(removed_rows_by_pos[pos_i]) in pass_set]
            ok_pass, res_pass = _try_reinclusion_subset(pass_pos, passed_subset_from_full)
            if ok_pass:
                return True, res_pass, pass_pos, passed_subset_from_full
        # 整批重纳入未收敛或达标子集复验未过时，按归一化残差升序截取前 50% 最一致子集做一次渐进恢复
        if len(ra_rows) >= 4:
            half_n = max(1, len(ra_rows) // 2)
            row_order = sorted(range(len(ra_rows)), key=lambda k: ra_scores[k])[:half_n]
            sub_rows_h = [ra_rows[k] for k in row_order]
            sub_row_set = set(sub_rows_h)
            sub_pos_h = [pos_i for pos_i in ra_pos if int(removed_rows_by_pos[pos_i]) in sub_row_set]
            ok_half, res_half = _try_reinclusion_subset(sub_pos_h, sub_rows_h)
            if ok_half:
                return True, res_half, sub_pos_h, sub_rows_h
    except Exception as _sup_exc:
        warn_suppressed_exception("终解后验一致性重纳入", _sup_exc)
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
    objective_scale: float = 0.5,
    shared_aat_solver: Any = None,
    shared_aat_plan: Any = None,
    estimator: Any = None,
) -> Tuple[bool, Any]:
    """电侧三路统一终轮未收敛 Huber IRLS (k=4.5) 温/平双启稳健兜底。

    仅在 ``not result.converged`` 时触发：逐个尝试种子初值执行杠杆感知 Huber IRLS，
    基于 IRLS 残差对强冲突实测降权后执行精解收口；一旦收敛即回填原权重口径的目标函数并
    强制失效软权因子缓存（防下游以软权因子配原始权重误算杠杆率），未收敛时原子恢复缓存快照。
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

    saved_est_snap = None
    if estimator is not None:
        saved_est_snap = snapshot_electric_bdr_runtime(estimator)
    shared_factor_dirty = False
    succeeded = False
    try:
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
            weights_modified = False
            if np.any(real_m):
                u_hb = np.sqrt(np.maximum(w_hb_eff[real_m], 0.0)) * np.abs(r_hb[real_m])
                fin_u = u_hb[np.isfinite(u_hb)]
                bg_hb = max(1.0, float(robust_half_normal_scale(fin_u))) if fin_u.size else 1.0
                c_hb = float(huber_k) * bg_hb
                over_hb = u_hb > c_hb
                if np.any(over_hb):
                    idx_hb = np.flatnonzero(real_m)[over_hb]
                    w_hb_eff[idx_hb] *= np.maximum(c_hb / np.maximum(u_hb[over_hb], 1.0e-12), 1.0e-4)
                    weights_modified = True
            shared_factor_dirty = True
            try:
                hb_fin = estimate_final_fn(x_hb, w_hb_eff)
            except Exception:
                hb_fin = None
            if hb_fin is not None and bool(getattr(hb_fin, "converged", False)):
                if getattr(hb_fin, "residual", None) is not None and int(hb_fin.residual.size) == int(w_base.size):
                    hb_fin.objective = float(objective_scale) * _safe_weighted_sq_sum(w_base, hb_fin.residual)
                if weights_modified:
                    hb_fin._robust_reweighted_converged = True
                    # 软化权重收敛的因子与原始权重口径不一致：失效缓存并延迟精确刷新，避免杠杆率失真
                    hb_fin._factor_deferred = True
                    hb_fin.gain = None
                    if estimator is not None:
                        estimator._last_estimate_cholmod_factor = None
                        estimator._last_estimate_linear_factor = None
                        estimator._last_factor_snapshot = None
                        estimator._last_leverage_cache = None
                        estimator._last_adaptive_bad_threshold = None
                        estimator._last_bad_data_cache = None
                succeeded = True
                return True, hb_fin
        return False, result
    finally:
        if (not succeeded) and estimator is not None and saved_est_snap is not None:
            restore_electric_bdr_runtime(estimator, saved_est_snap, invalidate_factors=shared_factor_dirty)


def remap_bad_items_for_sliced_result(
    bad_items: Sequence[Any],
    active_mask: np.ndarray,
    n_base: int,
) -> List[Any]:
    """将携带未切片基础表 ``row_pos`` 的 ``BadDataItem`` 列表逆映射为切片压缩表行号。

    用于 BDR 退出写入 ``_last_bad_data_cache`` 前对齐 ``final_res.measurement_table``，
    防止 ``build_seresult_full_from_table`` 用未切片旧行号索引压缩表引发张冠李戴。
    """
    if not bad_items:
        return []
    act = np.asarray(active_mask, dtype=bool)
    if act.size != int(n_base) or bool(np.all(act)):
        return list(bad_items)
    keep_rows = np.flatnonzero(act)
    base_to_sliced = np.full(int(n_base), -1, dtype=np.int64)
    base_to_sliced[keep_rows] = np.arange(keep_rows.size, dtype=np.int64)
    remapped: List[Any] = []
    for item in bad_items:
        rp = int(getattr(item, "row_pos", -1))
        if 0 <= rp < int(n_base):
            new_rp = int(base_to_sliced[rp])
            if new_rp < 0:
                continue
            remapped.append(
                BadDataItem(
                    measurement=item.measurement,
                    residual=float(item.residual),
                    normalized_residual=float(item.normalized_residual),
                    estimated_value=float(item.estimated_value),
                    measured_value=float(item.measured_value),
                    row_pos=new_rp,
                )
            )
        else:
            remapped.append(item)
    return remapped


def run_electric_terminal_alm_projection(
    estimator: Any,
    cur_res: Any,
    *,
    weight_vec: np.ndarray,
    eq_rows: np.ndarray,
    z_vec: np.ndarray,
    evaluate_and_residual_fn: Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray]],
    residual_from_z_est_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    jacobian_fn: Callable[[np.ndarray], Any],
    clip_bounds_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    valid_state_fn: Callable[[np.ndarray], bool],
    weighted_objective_fn: Callable[[np.ndarray, np.ndarray], float],
    tol_eq: float = 1.0e-6,
    gamma: float = 1.0e3,
    max_outer: int = 5,
    max_inner: int = 3,
    cholmod_key_by_H: bool = False,
) -> Any:
    """电侧三路（AC / DC / Hybrid）统一的终端基尔霍夫守恒流形 ALM 投影算子。

    保留主循环迭代步数，按投影终态复核收敛性。对 ``eq_rows`` 执行平衡增广拉格朗日
    流形投影；若投影更新了状态，则原子同步 ``x / z_est / residual / objective / residual_inf / H``，
    清零陈旧诊断缓存，并重装配刷新未正则化因子与 ``SolveFactorSnapshot``。
    """
    n_state = int(getattr(estimator, "n_state", 0))
    if cur_res is None or cur_res.x is None or cur_res.x.size != n_state or not np.all(np.isfinite(cur_res.x)):
        return cur_res
    if eq_rows.size == 0:
        cur_res._alm_skipped = False
        return cur_res

    ze0 = (
        cur_res.z_est
        if (cur_res.z_est is not None and cur_res.z_est.size == z_vec.size)
        else evaluate_and_residual_fn(cur_res.x)[0]
    )
    r0 = residual_from_z_est_fn(z_vec, ze0)

    check = ElectricProjectionCheck()
    x_p, ze_p, r_p, did_p, _ = run_equilibrated_alm_manifold_projection(
        cur_res.x,
        ze0,
        r0,
        weight_vec,
        eq_rows,
        evaluate_fn=evaluate_and_residual_fn,
        jacobian_fn=jacobian_fn,
        electric_check=check,
        clip_bounds_fn=clip_bounds_fn,
        valid_state_fn=valid_state_fn,
        tol_eq=float(tol_eq),
        gamma=float(gamma),
        max_outer=int(max_outer),
        max_inner=int(max_inner),
    )
    cur_res._alm_skipped = False
    check.apply(cur_res)
    cur_res._alm_updated = bool(did_p)
    if did_p:
        cur_res.x = x_p
        cur_res.z_est = ze_p
        cur_res.residual = r_p
        cur_res.objective = float(weighted_objective_fn(weight_vec, r_p))
        act_m = weight_vec > 0.0
        cur_res.residual_inf = float(np.linalg.norm(r_p[act_m], np.inf)) if np.any(act_m) else 0.0
        cur_res.H = clone_csr_data_shallow(jacobian_fn(x_p))
        cur_res.gain = None
        cur_res._factor_deferred = False
        estimator._last_leverage_cache = None
        estimator._last_adaptive_bad_threshold = None
        estimator._last_bad_data_cache = None
        estimator._last_unmasked_pseudo_rows = set()
        refreshed_fac = None
        rt_pair = getattr(estimator, "_last_estimate_aat_runtime", None)
        if isinstance(rt_pair, tuple) and len(rt_pair) == 2 and rt_pair[0] is not None and cur_res.H is not None:
            try:
                w_safe_p = np.where(np.isfinite(weight_vec) & (weight_vec > 0.0), weight_vec, 0.0)
                sqrt_w_p = np.sqrt(w_safe_p)
                A_csc_p = scale_csr_transpose_to_csc_safe(cur_res.H, sqrt_w_p)
                if rt_pair[0].refresh_unregularized_factor(A_csc_p):
                    refreshed_fac = rt_pair[0].last_cholmod_factor
                elif hasattr(rt_pair[0], "invalidate_cached_factor"):
                    rt_pair[0].invalidate_cached_factor()
            except Exception:
                refreshed_fac = None
                if hasattr(rt_pair[0], "invalidate_cached_factor"):
                    try:
                        rt_pair[0].invalidate_cached_factor()
                    except Exception:
                        pass
        chol_key_obj = cur_res.H if cholmod_key_by_H else cur_res
        estimator._last_estimate_cholmod_factor = (
            (obj_id_key(chol_key_obj), refreshed_fac)
            if (refreshed_fac is not None and chol_key_obj is not None)
            else None
        )
        estimator._last_estimate_linear_factor = (
            (obj_id_key(cur_res), refreshed_fac) if refreshed_fac is not None else None
        )
        estimator._last_factor_snapshot = make_factor_snapshot(
            cur_res.H,
            rt_pair[0] if (isinstance(rt_pair, tuple) and len(rt_pair) == 2) else None,
            refreshed_fac,
            is_unscaled_undamped=True,
        )
    return cur_res


class WoodburyAnchorState:
    """跨轮持久 Woodbury 精确因子锚点上下文。

    集中托管电侧三路 BDR 延迟低秩剔除的 7 项状态（``factor / H / weights / x / leverage /
    removed_rows / u_cache``），将原本散落于三路数十处的手工 ``nonlocal`` 赋值与回滚清理收口为
    原子方法，根除回滚遗漏清理 ``u_cache`` 或残留脏因子的同源缺陷。
    """

    __slots__ = (
        "factor",
        "factor_version",
        "H",
        "weights",
        "x",
        "leverage",
        "removed_rows",
        "u_cache",
    )

    def __init__(self) -> None:
        self.factor: Any = None
        self.factor_version: Optional[int] = None
        self.H: Any = None
        self.weights: Optional[np.ndarray] = None
        self.x: Optional[np.ndarray] = None
        self.leverage: Optional[np.ndarray] = None
        self.removed_rows: List[int] = []
        self.u_cache: Dict[Any, Any] = {}

    @staticmethod
    def _dedup_rows(rows: Sequence[int]) -> List[int]:
        seen: Set[int] = set()
        out: List[int] = []
        for r in rows:
            ri = int(r)
            if ri not in seen:
                seen.add(ri)
                out.append(ri)
        return out

    def _factor_version_matches(self, fac: Any) -> bool:
        if fac is None or fac is not self.factor:
            return False
        return getattr(fac, "_numeric_version", None) == self.factor_version

    def reset(
        self,
        res_obj: Any,
        exact_fac: Any,
        lev_arr: Optional[np.ndarray],
        *,
        weights_arr: np.ndarray,
    ) -> None:
        """将持久锚点重置为当前精确解（或清空为无效态），同时清空陈旧 Woodbury 列缓存。"""
        self.u_cache.clear()
        if (
            exact_fac is not None
            and not getattr(exact_fac, "is_woodbury_solver", False)
            and res_obj is not None
            and getattr(res_obj, "H", None) is not None
            and getattr(res_obj, "x", None) is not None
        ):
            self.factor = exact_fac
            self.factor_version = getattr(exact_fac, "_numeric_version", None)
            self.H = clone_csr_data_shallow(res_obj.H)
            self.weights = weights_arr.copy()
            self.x = res_obj.x.copy()
            self.leverage = lev_arr
            self.removed_rows = []
        else:
            self.factor = None
            self.factor_version = None
            self.H = None
            self.weights = None
            self.x = None
            self.leverage = None
            self.removed_rows = []

    def clear(self) -> None:
        """彻底清空锚点及列缓存（用于试算失败回滚或软化权重重解后的强制失效）。"""
        self.factor = None
        self.factor_version = None
        self.H = None
        self.weights = None
        self.x = None
        self.leverage = None
        self.removed_rows = []
        self.u_cache.clear()

    def snapshot(self) -> Tuple[Any, ...]:
        """原子快照全部 8 个锚点槽位，供终轮试探失败时无损回滚。"""
        return (
            self.factor,
            self.factor_version,
            self.H,
            self.weights.copy() if isinstance(self.weights, np.ndarray) else self.weights,
            self.x.copy() if isinstance(self.x, np.ndarray) else self.x,
            self.leverage.copy() if isinstance(self.leverage, np.ndarray) else self.leverage,
            list(self.removed_rows),
            dict(self.u_cache),
        )

    def restore(self, snap: Tuple[Any, ...]) -> None:
        """从 ``snapshot()`` 原子恢复全部 8 个锚点槽位。"""
        (
            fac,
            fac_ver,
            h_mat,
            w_arr,
            x_arr,
            lev_arr,
            rem_rows,
            uc_map,
        ) = snap
        self.factor = fac
        self.factor_version = fac_ver
        self.H = h_mat
        self.weights = w_arr.copy() if isinstance(w_arr, np.ndarray) else w_arr
        self.x = x_arr.copy() if isinstance(x_arr, np.ndarray) else x_arr
        self.leverage = lev_arr.copy() if isinstance(lev_arr, np.ndarray) else lev_arr
        self.removed_rows = list(rem_rows)
        self.u_cache.clear()
        self.u_cache.update(uc_map)

    def begin_or_extend_deferred(
        self,
        *,
        used_anchor_wb: bool,
        wb_cum_rows: Optional[Sequence[int]],
        cur_factor: Any,
        cur_leverage: Optional[np.ndarray],
        prev_H: Any,
        prev_weights: np.ndarray,
        prev_x: np.ndarray,
        add_rows: Sequence[int],
    ) -> None:
        """在延迟低秩 Woodbury 步被接受后，延续已有锚点累计删行，或固化当前精确因子为新锚点。"""
        if used_anchor_wb and wb_cum_rows is not None:
            self.removed_rows = self._dedup_rows(wb_cum_rows)
        else:
            self.u_cache.clear()
            self.factor = cur_factor
            self.factor_version = getattr(cur_factor, "_numeric_version", None)
            self.H = prev_H
            self.weights = prev_weights.copy()
            self.x = prev_x.copy()
            self.leverage = cur_leverage
            self.removed_rows = self._dedup_rows(add_rows)

    def can_direct_propagate(self, trial_factor: Any, result_x_size: int) -> bool:
        """判断是否可直接基于持久锚点执行低秩 Woodbury 增量杠杆传播。"""
        base_fac = getattr(trial_factor, "_factor", None)
        return (
            self.leverage is not None
            and self.factor is not None
            and self.H is not None
            and self.weights is not None
            and self.x is not None
            and len(self.removed_rows) > 0
            and self._factor_version_matches(base_fac)
            and int(self.x.size) == int(result_x_size)
        )

    def snapshot_for_refresh(
        self,
    ) -> Tuple[Optional[np.ndarray], Any, Optional[np.ndarray], Optional[np.ndarray], List[int]]:
        """在刷新精确因子前保存当前锚点快照，供精确因子刷新后一次性 Block Woodbury 传播复核。"""
        return (
            self.leverage,
            self.H,
            self.weights,
            self.x,
            list(self.removed_rows),
        )

    def prepare_args(
        self,
        add_rows: Sequence[int],
        *,
        prev_x: np.ndarray,
        prev_H: Any,
        prev_weights: np.ndarray,
        cur_factor: Any,
        shared_aat_solver: Any,
        wb_max_rank: int,
    ) -> Tuple[Optional[List[int]], Optional[np.ndarray], Any, bool, bool]:
        """决定本轮是否复用跨轮持久锚点低秩 Woodbury（累计移除 <= wb_max_rank 且相对锚点位移受控）。"""
        add_list = self._dedup_rows(add_rows)
        if not add_list:
            return None, None, None, False, False
        if (
            self.factor is not None
            and self.H is not None
            and self.weights is not None
            and self.x is not None
            and shared_aat_solver is not None
            and self._factor_version_matches(shared_aat_solver.last_cholmod_factor)
            and prev_x.size == self.x.size
        ):
            cum_rows = self._dedup_rows((*self.removed_rows, *add_list))
            if 1 <= len(cum_rows) <= int(wb_max_rank):
                diff_anc = prev_x - self.x
                disp = float(np.max(np.abs(diff_anc))) if diff_anc.size else 0.0
                rms_disp = float(np.sqrt(float(np.dot(diff_anc, diff_anc)) / diff_anc.size)) if diff_anc.size else 0.0
                if disp <= 5e-2:
                    return cum_rows, self.weights, self.H, True, True
                if rms_disp <= 2e-3 and disp <= 0.35:
                    return cum_rows, self.weights, self.H, False, True
        if (
            cur_factor is not None
            and not getattr(cur_factor, "is_woodbury_solver", False)
            and prev_H is not None
            and 1 <= len(add_list) <= int(wb_max_rank)
            and shared_aat_solver is not None
            and shared_aat_solver.last_cholmod_factor is cur_factor
        ):
            return add_list, prev_weights, prev_H, True, False
        return None, None, None, False, False


def finalize_masked_electric_result(
    estimator: Any,
    cur_res: EstimateResult,
    cur_fac: Any,
    norm_arr: Optional[np.ndarray],
    *,
    need_slice_finalize: bool,
    active_mask: np.ndarray,
    n_base: int,
    masked_weights: np.ndarray,
    masked_values: Optional[np.ndarray],
    weight_boosted: bool,
    slice_container_fn: Callable[[np.ndarray], Tuple[Any, Any, Any]],
    run_terminal_alm: bool = True,
    terminal_alm_fn: Optional[Callable[[EstimateResult, Any], Tuple[EstimateResult, Any]]] = None,
    sync_plan_tables_fn: Optional[Callable[[Any, Any, np.ndarray, Optional[np.ndarray], bool], None]] = None,
    cholmod_key_by_H: bool = False,
    rebind_estimator_caches: bool = True,
) -> Tuple[EstimateResult, Optional[np.ndarray]]:
    """电侧三路（AC / DC / Hybrid）统一的掩码终态切片与因子重绑算子。

    依次完成：可选终态 ALM 守恒投影 → 活跃行切片 → ``weight_boosted`` / ``masked_values`` 同步写回
    → ``ObservabilityResult`` 透明化 → ``EstimateResult`` 组装 → CHOLMOD/linear/snapshot 三重因子重绑。
    """
    alm_updated = False
    if run_terminal_alm and terminal_alm_fn is not None:
        prev_x_ref = cur_res.x
        prev_r_ref = cur_res.residual
        if hasattr(cur_res, "_alm_updated"):
            cur_res._alm_updated = False
        new_res, new_fac = terminal_alm_fn(cur_res, cur_fac)
        if (
            (new_res is not cur_res)
            or (new_res.x is not prev_x_ref)
            or (new_res.residual is not prev_r_ref)
            or bool(getattr(new_res, "_alm_updated", False))
        ):
            alm_updated = True
        cur_res, cur_fac = new_res, new_fac
    if not need_slice_finalize:
        if cur_res.observability is None:
            # 延迟可观测性终轮兜底：未删测时优先复用初始缓存，否则按终态补算确保 API 契约非空
            cached_obs_init = getattr(estimator, "observability_result", None)
            if (
                cached_obs_init is not None
                and int(getattr(cached_obs_init, "measurement_count", -1)) == int(n_base)
            ):
                cur_res.observability = cached_obs_init
            else:
                cur_res.observability = estimator.observability_analysis(cur_res.x)
        return cur_res, (None if alm_updated else norm_arr)

    keep_rows = np.flatnonzero(active_mask).astype(np.int64, copy=False)
    sliced_table, sliced_plan_tables, sliced_measurements = slice_container_fn(keep_rows)
    if sliced_table is not None:
        synced_weights = masked_weights[keep_rows] if weight_boosted else None
        synced_values = (
            masked_values[keep_rows]
            if (masked_values is not None and int(masked_values.size) == int(n_base))
            else None
        )
        if synced_weights is not None:
            sliced_table.weight[:] = synced_weights
        if synced_values is not None:
            sliced_table.value[:] = synced_values
        if sync_plan_tables_fn is not None and sliced_plan_tables is not None:
            sync_plan_tables_fn(sliced_plan_tables, sliced_table, synced_weights, synced_values, weight_boosted)

    sliced_H = (
        cur_res.H.tocsr()[keep_rows]
        if issparse(cur_res.H)
        else (cur_res.H[keep_rows] if cur_res.H is not None else None)
    )
    sliced_res_vec = cur_res.residual[keep_rows].copy()
    sliced_z_est = cur_res.z_est[keep_rows].copy()
    obs = cur_res.observability
    if obs is None:
        obs_arg = sliced_plan_tables if sliced_plan_tables is not None else sliced_measurements
        obs = estimator.observability_analysis(cur_res.x, obs_arg)
    if obs is not None and obs.measurement_count != int(keep_rows.size):
        _q_max_fin = resolve_estimator_pseudo_quota_max(estimator)
        obs = enrich_observability_transparency(
            ObservabilityResult(
                observable=obs.observable,
                rank=obs.rank,
                state_count=obs.state_count,
                measurement_count=int(keep_rows.size),
                deficiency=obs.deficiency,
                singular_values=obs.singular_values,
                weak_states=obs.weak_states,
                numeric_deficiency=int(getattr(obs, "numeric_deficiency", 0) or 0),
                structural_certified=bool(getattr(obs, "structural_certified", False)),
                pseudo_quota_exceeded=bool(getattr(obs, "pseudo_quota_exceeded", False)),
            ),
            measurement_table=sliced_table,
            pseudo_quota_max=_q_max_fin,
        )

    res_kwargs: Dict[str, Any] = {
        "converged": cur_res.converged,
        "iterations": cur_res.iterations,
        "objective": cur_res.objective,
        "max_correction": cur_res.max_correction,
        "residual_inf": float(np.linalg.norm(sliced_res_vec, np.inf)) if sliced_res_vec.size else 0.0,
        "x": cur_res.x,
        "z_est": sliced_z_est,
        "residual": sliced_res_vec,
        "H": sliced_H,
        "gain": cur_res.gain,
        "measurements": sliced_measurements,
        "observability": obs,
        "measurement_table": sliced_table,
        # 透传收敛质量分级信息（末步修正量、容差、接受判据标签及终端流形投影诊断）
        "final_step_rel": float(getattr(cur_res, "final_step_rel", float("nan"))),
        "convergence_tol": float(getattr(cur_res, "convergence_tol", float("nan"))),
        "stall_accepted": getattr(cur_res, "stall_accepted", None),
        "projection_max_correction": float(getattr(cur_res, "projection_max_correction", 0.0) or 0.0),
        "projection_eq_error": getattr(cur_res, "projection_eq_error", None),
        "projection_eq_tolerance": getattr(cur_res, "projection_eq_tolerance", None),
        "projection_free_relative_drop": float(getattr(cur_res, "projection_free_relative_drop", 0.0) or 0.0),
    }
    if sliced_plan_tables is not None:
        res_kwargs["measurement_plan_tables"] = sliced_plan_tables
    final_res = EstimateResult(**res_kwargs)
    for diag_attr in (
        "_robust_reweighted_converged",
        "_final_lm_damping",
        "_undamped_spd_failed",
        "_coarse_stopped",
        "_alm_skipped",
        "_iter_capped",
        "_factor_deferred",
    ):
        if hasattr(cur_res, diag_attr):
            setattr(final_res, diag_attr, getattr(cur_res, diag_attr))

    cur_deferred = bool(getattr(cur_res, "_factor_deferred", False))
    exact_fac_only = (
        cur_fac
        if ((not cur_deferred) and cur_fac is not None and not getattr(cur_fac, "is_woodbury_solver", False))
        else None
    )
    prev_snap = getattr(estimator, "_last_factor_snapshot", None)
    if rebind_estimator_caches:
        if cholmod_key_by_H:
            estimator._last_estimate_cholmod_factor = (
                (obj_id_key(sliced_H), exact_fac_only) if (sliced_H is not None and exact_fac_only is not None) else None
            )
        else:
            estimator._last_estimate_cholmod_factor = (
                (obj_id_key(final_res), exact_fac_only) if exact_fac_only is not None else None
            )
        prev_lin_p = getattr(estimator, "_last_estimate_linear_factor", None)
        if (
            not cur_deferred
            and isinstance(prev_lin_p, tuple)
            and len(prev_lin_p) == 2
            and prev_lin_p[0] == id(cur_res)
            and prev_lin_p[1] is not None
            and not getattr(prev_lin_p[1], "is_woodbury_solver", False)
        ):
            estimator._last_estimate_linear_factor = (obj_id_key(final_res), prev_lin_p[1])
        elif exact_fac_only is not None and not cur_deferred:
            estimator._last_estimate_linear_factor = (obj_id_key(final_res), exact_fac_only)
        else:
            estimator._last_estimate_linear_factor = None

        if (
            (not cur_deferred)
            and exact_fac_only is not None
            and sliced_H is not None
            and prev_snap is not None
            and prev_snap.matches(cur_res.H)
        ):
            # 同步保证 _last_estimate_linear_factor 与 _last_factor_snapshot.factor 指向同一已核验因子
            if getattr(estimator, "_last_estimate_linear_factor", None) is not None:
                _cur_lin_f = estimator._last_estimate_linear_factor[1]
                if _cur_lin_f is not exact_fac_only:
                    estimator._last_estimate_linear_factor = (obj_id_key(final_res), exact_fac_only)
            estimator._last_factor_snapshot = make_factor_snapshot(
                sliced_H,
                prev_snap.solver,
                exact_fac_only,
                is_unscaled_undamped=bool(prev_snap.is_unscaled_undamped),
            )
        else:
            estimator._last_factor_snapshot = None
            if prev_snap is not None and sliced_H is not None and not prev_snap.matches(cur_res.H):
                estimator._last_estimate_cholmod_factor = None
                estimator._last_estimate_linear_factor = None
    else:
        # 临时中间切片复核：不覆写外层 estimator 因子缓存，改为挂载瞬态只读因子与快照供当次 identify_bad_data 零重分解复用
        if (
            (not cur_deferred)
            and exact_fac_only is not None
            and sliced_H is not None
            and prev_snap is not None
            and prev_snap.matches(cur_res.H)
        ):
            final_res._transient_exact_factor = exact_fac_only
            final_res._transient_factor_snapshot = make_factor_snapshot(
                sliced_H,
                prev_snap.solver,
                exact_fac_only,
                is_unscaled_undamped=bool(prev_snap.is_unscaled_undamped),
            )
    sliced_norm = (
        None
        if alm_updated
        else (
            norm_arr[keep_rows]
            if (norm_arr is not None and np.asarray(norm_arr).size == int(n_base))
            else norm_arr
        )
    )
    return final_res, sliced_norm


def apply_electric_bdr_screen_outcome(
    estimator: Any,
    *,
    result: EstimateResult,
    cur_factor: Any,
    cur_leverage: Optional[np.ndarray],
    anchor: WoodburyAnchorState,
    add_rows: Sequence[int],
    prev_x_in: np.ndarray,
    prev_H_in: Any,
    prev_weights_in: np.ndarray,
    trial_coarse: bool,
    used_anchor_wb: bool,
    wb_cum_rows: Optional[Sequence[int]],
    wb_max_rank: int,
    masked_weights: np.ndarray,
    active_mask: np.ndarray,
    base_is_pseudo: np.ndarray,
    base_table: Any,
    base_measurements: Any,
    n_base: int,
    threshold: float,
    base_threshold: float,
    fast_final_verify: bool,
    extract_factor_fn: Callable[[EstimateResult], Any],
    current_fast_row_thr_fn: Callable[[EstimateResult, np.ndarray, np.ndarray], Optional[np.ndarray]],
    filter_fast_bad_items_fn: Optional[
        Callable[[List[BadDataItem], EstimateResult, np.ndarray, np.ndarray], List[BadDataItem]]
    ] = None,
    refresh_exact_factor_fn: Callable[[Any], Tuple[bool, Any]],
    finalize_for_identify_fn: Callable[[EstimateResult, Any], EstimateResult],
    ensure_exact_on_empty_fn: Optional[Callable[[EstimateResult, Any], Tuple[bool, EstimateResult, Any]]] = None,
    require_converged_for_fast_candidates: bool = False,
    last_exact_checked_len: int = -1,
    removed_count: int = 0,
    ensure_exact_step_fn: Optional[Callable[[], Tuple[bool, EstimateResult, Any]]] = None,
) -> Dict[str, Any]:
    """电侧三路（AC / DC / Hybrid）统一的增量杠杆筛查、延迟 Woodbury 锚点复核与全量兜底复检算子。

    返回字典包含：
    - ``early_done``: ``True`` 表示终态全量复检干净且收敛，可立即跳出 BDR 主循环；否则 ``None``；
    - ``result`` / ``cur_factor`` / ``cur_leverage`` / ``bad_items`` / ``normalized`` / ``full_normalized_valid``。
    """
    trial_factor = extract_factor_fn(result)
    trial_deferred = (
        bool(getattr(result, "_factor_deferred", False))
        and not bool(getattr(result, "_inplace_factor_modified", True))
        and getattr(trial_factor, "is_woodbury_solver", False)
    )
    if trial_deferred:
        anchor.begin_or_extend_deferred(
            used_anchor_wb=used_anchor_wb,
            wb_cum_rows=wb_cum_rows,
            cur_factor=cur_factor,
            cur_leverage=cur_leverage,
            prev_H=prev_H_in,
            prev_weights=prev_weights_in,
            prev_x=prev_x_in,
            add_rows=add_rows,
        )

    state_delta = float(np.max(np.abs(result.x - prev_x_in))) if prev_x_in.size else 0.0
    rem_arg: Any = int(add_rows[0]) if len(add_rows) == 1 else list(add_rows)
    use_anc_direct_prop = trial_deferred and anchor.can_direct_propagate(trial_factor, int(result.x.size))
    screen_start = time.perf_counter() if getattr(estimator, "profile_enabled", False) else None
    fast_r_thr = current_fast_row_thr_fn(result, masked_weights, active_mask)

    if use_anc_direct_prop:
        anc_dx_vec = result.x - anchor.x
        anc_dx_inf = float(np.max(np.abs(anc_dx_vec))) if anc_dx_vec.size else 0.0
        anc_rem_arg: Any = (
            int(anchor.removed_rows[0]) if len(anchor.removed_rows) == 1 else list(anchor.removed_rows)
        )
        status, prop_lev, hit_rows, hit_norms = screen_bad_data_after_removal(
            anchor.leverage,
            anchor.H,
            anchor.weights,
            anc_rem_arg,
            anchor.factor,
            result.residual,
            result.H,
            masked_weights,
            base_is_pseudo,
            trial_factor,
            threshold,
            state_delta_inf=anc_dx_inf,
            state_delta_vec=anc_dx_vec,
            active_mask=active_mask,
            row_thresholds=fast_r_thr,
            keep_shape=True,
            allow_fast_final_verify=fast_final_verify,
            u_col_cache=anchor.u_cache,
            converged=bool(result.converged),
        )
    else:
        status, prop_lev, hit_rows, hit_norms = screen_bad_data_after_removal(
            cur_leverage,
            prev_H_in,
            prev_weights_in,
            rem_arg,
            cur_factor,
            result.residual,
            result.H,
            masked_weights,
            base_is_pseudo,
            trial_factor,
            threshold,
            state_delta_inf=state_delta,
            state_delta_vec=(result.x - prev_x_in) if prev_x_in.size else None,
            active_mask=active_mask,
            row_thresholds=fast_r_thr,
            keep_shape=True,
            allow_fast_final_verify=fast_final_verify,
            converged=bool(result.converged),
        )

    def _call_refresh_exact(tf_in: Any) -> Tuple[bool, Any]:
        nonlocal result
        ref_out = refresh_exact_factor_fn(tf_in)
        if isinstance(ref_out, tuple) and len(ref_out) >= 3:
            ok_r, fac_r, res_r = bool(ref_out[0]), ref_out[1], ref_out[2]
            if ok_r and res_r is not None:
                result = res_r
            return ok_r, fac_r
        return bool(ref_out[0]), ref_out[1]

    if status == "need_full" and trial_deferred:
        saved_anc_lev, saved_anc_H, saved_anc_w, saved_anc_x, saved_anc_rows = anchor.snapshot_for_refresh()
        ok_ref, ref_fac = _call_refresh_exact(trial_factor)
        if ok_ref:
            trial_factor = ref_fac
            trial_deferred = False
            # 精确重估刷新 result 后同步刷新 fast_r_thr，防止二次快筛沿用刷新前陈旧阈值
            fast_r_thr = current_fast_row_thr_fn(result, masked_weights, active_mask)
            if (
                saved_anc_lev is not None
                and saved_anc_H is not None
                and saved_anc_w is not None
                and saved_anc_x is not None
                and 1 <= len(saved_anc_rows) <= int(wb_max_rank)
            ):
                anc_delta_vec = (result.x - saved_anc_x) if saved_anc_x.size == result.x.size else None
                anc_delta_inf = (
                    float(np.max(np.abs(anc_delta_vec)))
                    if (anc_delta_vec is not None and anc_delta_vec.size)
                    else 0.0
                )
                anc_rem_arg = int(saved_anc_rows[0]) if len(saved_anc_rows) == 1 else saved_anc_rows
                status, prop_lev, hit_rows, hit_norms = screen_bad_data_after_removal(
                    saved_anc_lev,
                    saved_anc_H,
                    saved_anc_w,
                    anc_rem_arg,
                    trial_factor,
                    result.residual,
                    result.H,
                    masked_weights,
                    base_is_pseudo,
                    trial_factor,
                    threshold,
                    state_delta_inf=anc_delta_inf,
                    state_delta_vec=anc_delta_vec,
                    active_mask=active_mask,
                    row_thresholds=fast_r_thr,
                    keep_shape=True,
                    allow_fast_final_verify=fast_final_verify,
                    converged=bool(result.converged),
                )

    thr_relaxed = bool(
        fast_r_thr is not None
        and np.any(np.abs(np.asarray(fast_r_thr, dtype=np.float64) - float(threshold)) > 1.0e-12)
    )
    if status in ("fast_clean", "verified_clean") and not trial_coarse and bool(result.converged):
        if not trial_deferred:
            anchor.reset(result, trial_factor, prop_lev, weights_arr=masked_weights)
        if screen_start is not None:
            dt = time.perf_counter() - screen_start
            if status == "verified_clean":
                estimator._record_profile_time("bad_data.gain_inverse", dt)
            estimator._record_profile_time("bad_data.total", dt)
        # 仅当 verified_clean 且携带全量传播杠杆 prop_lev（非严格上界粗估分支）且行门限未放宽时，
        # hit_norms 才是全量精确归一化残差；否则置 None 避免把放大上界冒充精确值写入缓存
        exact_norm_ok = (status == "verified_clean") and (prop_lev is not None) and (not thr_relaxed)
        return {
            "early_done": None,
            "result": result,
            "cur_factor": trial_factor,
            "cur_leverage": prop_lev,
            "bad_items": [],
            "normalized": hit_norms if exact_norm_ok else None,
            "full_normalized_valid": bool(exact_norm_ok),
            "last_exact_checked_len": last_exact_checked_len,
        }

    if status == "candidates" and ((not require_converged_for_fast_candidates) or bool(result.converged)):
        bad_items: List[BadDataItem] = []
        for r_pos, r_norm in zip(hit_rows.tolist(), hit_norms.tolist()):
            meas = (
                measurement_from_table_row(base_table, r_pos)
                if base_table is not None
                else base_measurements[r_pos]
            )
            measured_val = float(base_table.value[r_pos]) if base_table is not None else float(meas.value)
            bad_items.append(
                BadDataItem(
                    measurement=meas,
                    residual=float(result.residual[r_pos]),
                    normalized_residual=float(r_norm),
                    estimated_value=float(result.z_est[r_pos]),
                    measured_value=measured_val,
                    row_pos=r_pos,
                )
            )
        if filter_fast_bad_items_fn is not None:
            bad_items = filter_fast_bad_items_fn(bad_items, result, masked_weights, active_mask)
        elif base_threshold > 0.0:
            bad_items = filter_electric_fast_bad_items(bad_items, fast_r_thr)
        if not trial_deferred:
            anchor.reset(result, trial_factor, prop_lev, weights_arr=masked_weights)
        if screen_start is not None:
            dt = time.perf_counter() - screen_start
            estimator._record_profile_time("bad_data.gain_inverse", dt)
            estimator._record_profile_time("bad_data.total", dt)
        return {
            "early_done": None,
            "result": result,
            "cur_factor": trial_factor,
            "cur_leverage": prop_lev,
            "bad_items": bad_items,
            "normalized": None,
            "full_normalized_valid": False,
            "last_exact_checked_len": last_exact_checked_len,
        }

    ok_ref2, ref_fac2 = _call_refresh_exact(trial_factor)
    trial_factor = ref_fac2 if ok_ref2 else None
    keep_rows_cur = np.flatnonzero(active_mask)
    sliced_res = finalize_for_identify_fn(result, trial_factor)
    bad_items, normalized_sliced = estimator.identify_bad_data(sliced_res, base_threshold)
    if not bad_items:
        updated_exact = False
        if ensure_exact_on_empty_fn is not None:
            updated_exact, result, trial_factor = ensure_exact_on_empty_fn(result, trial_factor)
        elif (
            ensure_exact_step_fn is not None
            and (getattr(result, "_coarse_stopped", False) or getattr(result, "_iter_capped", False))
            and last_exact_checked_len != int(removed_count)
        ):
            last_exact_checked_len = int(removed_count)
            updated_exact, result, trial_factor = ensure_exact_step_fn()
        if updated_exact:
            sliced_res = finalize_for_identify_fn(result, trial_factor)
            bad_items, normalized_sliced = estimator.identify_bad_data(sliced_res, base_threshold)

    # 将 identify_bad_data 在切片表上记录的伪量测配对解封行号映射回基础量测表行号，防止错位保护
    raw_unmasked_sl = getattr(estimator, "_last_unmasked_pseudo_rows", None)
    if raw_unmasked_sl:
        n_keep_u = int(keep_rows_cur.size)
        estimator._last_unmasked_pseudo_rows = {
            int(keep_rows_cur[int(r_u)])
            for r_u in raw_unmasked_sl
            if 0 <= int(r_u) < n_keep_u
        }

    lev_pair = getattr(estimator, "_last_leverage_cache", None)
    if isinstance(lev_pair, tuple) and len(lev_pair) == 3 and lev_pair[0] == id(sliced_res) and lev_pair[1] is not None:
        full_lev = np.zeros(n_base, dtype=np.float64)
        full_lev[keep_rows_cur] = lev_pair[1]
        new_leverage: Optional[np.ndarray] = full_lev
    else:
        new_leverage = None

    has_updated_row_thr = False
    updated_row_thr: Optional[np.ndarray] = None
    thr_pair_scr = getattr(estimator, "_last_adaptive_bad_threshold", None)
    if isinstance(thr_pair_scr, tuple) and len(thr_pair_scr) == 3 and thr_pair_scr[0] == id(sliced_res):
        has_updated_row_thr = True
        if thr_pair_scr[2] is not None and int(np.asarray(thr_pair_scr[2]).size) == int(keep_rows_cur.size):
            if fast_r_thr is not None and int(np.asarray(fast_r_thr).size) == n_base:
                full_thr_scr = np.asarray(fast_r_thr, dtype=np.float64).copy()
            else:
                full_thr_scr = np.full(n_base, float(thr_pair_scr[1]), dtype=np.float64)
            full_thr_scr[keep_rows_cur] = np.asarray(thr_pair_scr[2], dtype=np.float64)
            updated_row_thr = full_thr_scr
        else:
            updated_row_thr = None

    anchor.reset(result, trial_factor, new_leverage, weights_arr=masked_weights)
    if not bad_items:
        if result.converged:
            norm_out = np.zeros(n_base, dtype=np.float64)
            norm_out[keep_rows_cur] = normalized_sliced
            return {
                "early_done": True,
                "result": result,
                "cur_factor": trial_factor,
                "cur_leverage": new_leverage,
                "bad_items": [],
                "normalized": norm_out,
                "full_normalized_valid": True,
                "has_row_thr": has_updated_row_thr,
                "cur_row_thr": updated_row_thr,
                "last_exact_checked_len": last_exact_checked_len,
            }
        return {
            "early_done": None,
            "result": result,
            "cur_factor": trial_factor,
            "cur_leverage": new_leverage,
            "bad_items": [],
            "normalized": None,
            "full_normalized_valid": False,
            "has_row_thr": has_updated_row_thr,
            "cur_row_thr": updated_row_thr,
            "last_exact_checked_len": last_exact_checked_len,
        }

    for item in bad_items:
        item.row_pos = int(keep_rows_cur[int(item.row_pos)])
    norm_out = np.zeros(n_base, dtype=np.float64)
    norm_out[keep_rows_cur] = normalized_sliced
    return {
        "early_done": None,
        "result": result,
        "cur_factor": trial_factor,
        "cur_leverage": new_leverage,
        "bad_items": bad_items,
        "normalized": norm_out,
        "full_normalized_valid": True,
        "has_row_thr": has_updated_row_thr,
        "cur_row_thr": updated_row_thr,
        "last_exact_checked_len": last_exact_checked_len,
    }


def build_bucketed_cauchy_secant_weights(
    w_work: np.ndarray,
    residual: np.ndarray,
    real_rows: np.ndarray,
    c_mult: float,
    *,
    bucket_width: float = 2.0,
    min_bucket_size: int = 4,
    min_atten: float = 1.0e-4,
    bg_floor: float = 1.0,
    stat_mask: Optional[np.ndarray] = None,
    fallback_global: bool = False,
    fixed_bucket_ids: Optional[np.ndarray] = None,
) -> bool:
    """五路（AC / DC / Hybrid / Fluid / MultiEnergy）统一的分桶定权 Cauchy-Lorentz 二次衰减权重更新算子。

    原地衰减 ``w_work`` 中超出分桶鲁棒尺度门限的离群量测权重，返回是否有至少一行被衰减。
    """
    if real_rows.size == 0:
        return False
    u_all = np.sqrt(np.maximum(w_work[real_rows], 0.0)) * np.abs(residual[real_rows])
    b_ids = (
        fixed_bucket_ids
        if fixed_bucket_ids is not None
        else np.floor(np.log10(np.maximum(w_work[real_rows], 1.0e-12)) / float(bucket_width)).astype(np.int64)
    )
    uniq_b = np.unique(b_ids)
    eff_bg_floor = max(1.0e-3, float(bg_floor))
    if fallback_global:
        stat_vec = (
            np.sqrt(np.maximum(w_work[stat_mask], 0.0)) * np.abs(residual[stat_mask])
            if (stat_mask is not None and np.any(stat_mask))
            else u_all
        )
        bg_global = max(eff_bg_floor, float(robust_half_normal_scale(stat_vec)))
        c_vec = np.full(real_rows.size, float(c_mult) * bg_global, dtype=np.float64)
        if uniq_b.size >= 2:
            for b_val in uniq_b.tolist():
                bm = b_ids == int(b_val)
                if int(np.count_nonzero(bm)) >= int(min_bucket_size):
                    c_vec[bm] = float(c_mult) * max(eff_bg_floor, float(robust_half_normal_scale(u_all[bm])))
        out_m = u_all > c_vec
        if not np.any(out_m):
            return False
        hit_r = real_rows[out_m]
        ratio_sq = (u_all[out_m] / np.maximum(c_vec[out_m], 1.0e-12)) ** 2
        w_work[hit_r] *= np.maximum(1.0 / (1.0 + ratio_sq), float(min_atten))
        return True

    any_out = False
    for b_val in uniq_b.tolist():
        bm = b_ids == int(b_val)
        if int(np.count_nonzero(bm)) < int(min_bucket_size):
            continue
        u_sub = u_all[bm]
        bg_sub = max(eff_bg_floor, float(robust_half_normal_scale(u_sub)))
        c_sub = float(c_mult) * bg_sub
        out_sub = u_sub > c_sub
        if not np.any(out_sub):
            continue
        any_out = True
        hit_r = real_rows[bm][out_sub]
        ratio_sq = (u_sub[out_sub] / np.maximum(c_sub, 1.0e-12)) ** 2
        w_work[hit_r] *= np.maximum(1.0 / (1.0 + ratio_sq), float(min_atten))
    return any_out


def run_electric_secant_convexification(
    estimator: Any,
    result: EstimateResult,
    *,
    masked_weights: np.ndarray,
    real_mask: np.ndarray,
    estimate_stage_fn: Callable[[np.ndarray, np.ndarray, int], EstimateResult],
    c_mult_seq: Sequence[float] = (3.6, 2.4, 1.8),
    min_real_rows: int = 6,
    min_bucket_size: int = 4,
    bucket_width: float = 2.0,
    min_atten: float = 1.0e-4,
    bg_floor: float = 1.0,
    objective_scale: float = 0.5,
    init_x: Optional[np.ndarray] = None,
    init_residual: Optional[np.ndarray] = None,
    zi_homotopy_mask: Optional[np.ndarray] = None,
    zi_cap_seq: Optional[Sequence[Optional[float]]] = None,
) -> Tuple[bool, EstimateResult]:
    """电侧三路（AC / DC / Hybrid）统一的分桶 Cauchy-Lorentz 割线凸化阶段。

    支持可选零注入权重同伦上限序列 ``zi_cap_seq``（例如 ``(20.0, 1e3, None)``），
    用于在残留大量未删坏数据与高权零注入约束并存时同步破除 Maratos 弯曲流形锁死；
    仅在未施加零注入限幅的全权阶段收敛时才接受终解，并按真实 ``masked_weights``
    还原 ``objective``（严格遵守 ``0.5 * sum(w*r^2)``），同时清空估计算子上的软权因子缓存。
    """
    n_base = int(masked_weights.size)
    if result.converged:
        return False, result
    cur_x = init_x if init_x is not None else result.x
    cur_r = init_residual if init_residual is not None else result.residual
    if (
        cur_x is None
        or not np.all(np.isfinite(cur_x))
        or cur_r is None
        or int(cur_r.size) != n_base
    ):
        return False, result
    if int(np.count_nonzero(real_mask)) < int(min_real_rows):
        return False, result

    w_work = masked_weights.copy()
    r_idx_all = np.flatnonzero(real_mask)
    fixed_b_ids = np.floor(
        np.log10(np.maximum(w_work[r_idx_all], 1.0e-12)) / float(bucket_width)
    ).astype(np.int64)
    has_zi_hom = bool(
        zi_homotopy_mask is not None
        and zi_cap_seq is not None
        and int(np.asarray(zi_homotopy_mask).size) == n_base
        and np.any(zi_homotopy_mask)
    )
    zi_mask_b = np.asarray(zi_homotopy_mask, dtype=bool) if has_zi_hom else None

    saved_rt_snap = snapshot_electric_bdr_runtime(estimator)

    converged_sec = False
    stage_called = False
    try:
        for stg_i, c_mult in enumerate(c_mult_seq):
            any_out = build_bucketed_cauchy_secant_weights(
                w_work,
                cur_r,
                r_idx_all,
                float(c_mult),
                bucket_width=bucket_width,
                min_bucket_size=min_bucket_size,
                min_atten=min_atten,
                bg_floor=bg_floor,
                fallback_global=False,
                fixed_bucket_ids=fixed_b_ids,
            )
            zi_cap_cur = (
                zi_cap_seq[stg_i]
                if (has_zi_hom and zi_cap_seq is not None and stg_i < len(zi_cap_seq))
                else None
            )
            zi_capped = bool(zi_mask_b is not None and zi_cap_cur is not None and float(zi_cap_cur) > 0.0)
            if (not any_out) and (not zi_capped) and (stg_i == 0 or not has_zi_hom):
                break
            w_stage = (
                np.where(zi_mask_b, np.minimum(w_work, float(zi_cap_cur)), w_work)
                if zi_capped
                else w_work
            )
            stage_called = True
            sec_res = estimate_stage_fn(cur_x, w_stage, int(stg_i))
            if sec_res.converged and not zi_capped:
                if sec_res.residual is not None and int(sec_res.residual.size) == n_base:
                    sec_res.objective = float(objective_scale) * float(
                        _safe_weighted_sq_sum(masked_weights, sec_res.residual)
                    )
                if hasattr(sec_res, "gain"):
                    sec_res.gain = None
                sec_res._factor_deferred = True
                sec_res._robust_reweighted_converged = True
                estimator._last_estimate_cholmod_factor = None
                estimator._last_estimate_linear_factor = None
                estimator._last_factor_snapshot = None
                estimator._last_leverage_cache = None
                estimator._last_adaptive_bad_threshold = None
                estimator._last_bad_data_cache = None
                converged_sec = True
                return True, sec_res
            if sec_res.x is not None and np.all(np.isfinite(sec_res.x)) and sec_res.residual is not None:
                cur_x = sec_res.x
                cur_r = sec_res.residual
        return False, result
    finally:
        if not converged_sec:
            # 全部割线凸化阶梯未收敛或发生异常时原子回滚；若回调实际执行过，校验底层因子版本防复用被原位覆写的脏因子
            restore_electric_bdr_runtime(estimator, saved_rt_snap, invalidate_factors=False, verify_factor_versions=stage_called)


def extract_electric_bdr_factor(
    estimator: Any,
    res_obj: Optional[EstimateResult],
    *,
    key_by_H: bool = False,
    allow_superlu: bool = False,
) -> Any:
    """从电侧估计器实例提取与指定 EstimateResult（或 key_by_H=True 时的 result.H）严格绑定的精确线性因子。"""
    if res_obj is None:
        return None
    fp = getattr(estimator, "_last_estimate_cholmod_factor", None)
    if key_by_H:
        if fp is not None and res_obj.H is not None and fp[0] == id(res_obj.H) and fp[1] is not None:
            return fp[1]
    elif isinstance(fp, tuple) and len(fp) == 2 and fp[0] == id(res_obj) and fp[1] is not None:
        return fp[1]
    lp = getattr(estimator, "_last_estimate_linear_factor", None)
    if (
        isinstance(lp, tuple)
        and len(lp) == 2
        and lp[0] == id(res_obj)
        and lp[1] is not None
        and (allow_superlu or not getattr(lp[1], "is_superlu_factor", False))
    ):
        return lp[1]
    return None


def filter_electric_fast_bad_items(
    items_in: List[BadDataItem],
    row_thr_use: Optional[np.ndarray],
) -> List[BadDataItem]:
    """按逐行自适应门限数组过滤快速筛查路径上的假阳性坏数据候选。"""
    if not items_in or row_thr_use is None:
        return items_in
    return [
        it
        for it in items_in
        if it.row_pos is not None
        and 0 <= int(it.row_pos) < row_thr_use.size
        and float(it.normalized_residual) > float(row_thr_use[int(it.row_pos)])
    ]


def prioritize_electric_bdr_candidates(
    cands: List[BadDataItem],
    result: EstimateResult,
    masked_weights: np.ndarray,
    n_base: int,
    threshold: float,
    cur_row_thr: Optional[np.ndarray],
) -> List[BadDataItem]:
    """电侧三路（AC / DC / Hybrid）统一的未收敛显性优先排序、异方差高权微偏因果序保护与稳健态粗差过滤。"""
    out_c = prioritize_unconverged_candidates(cands, result, masked_weights, n_base, threshold)
    if bdr_defer_unconv_enabled() and bool(getattr(result, "_robust_reweighted_converged", False)) and out_c:
        out_c = filter_robust_state_gross_candidates(out_c, cur_row_thr, float(threshold))
    # 异方差高权微偏因果序保护：当网络存在 10x~100x 虚高权重错配（w >= 5 * med_w）时，
    # 正常高权测点（物理相对偏差 < 5%）受邻近巨型粗差拉偏会放大出虚高 rn 而排在真正大幅偏离粗差（rel >= 20%）之前；
    # 若同轮候选同时存在大幅物理偏离粗差（rel >= 20%）与高权微偏测点，优先仅剔除大幅物理偏离粗差，待其消除后再重估检验，
    # 从根源阻断异方差坏数据风暴中“先杀高权无辜邻点”引发的雪崩误杀。
    if len(out_c) >= 2:
        w_arr = np.asarray(masked_weights, dtype=np.float64)
        real_w = w_arr[(w_arr > 0.5) & (w_arr <= 1.0e5) & np.isfinite(w_arr)]
        if real_w.size >= 8:
            med_w = float(np.median(real_w))
            if med_w > 0.0:
                hi_w_gate = 5.0 * med_w
                primary_c: List[BadDataItem] = []
                deferred_hw_micro: List[BadDataItem] = []
                has_large_phys_gross = False
                for it in out_c:
                    rp = int(getattr(it, "row_pos", -1))
                    w_i = float(w_arr[rp]) if 0 <= rp < w_arr.size else float(getattr(it.measurement, "weight", 0.0))
                    r_i = abs(float(getattr(it, "residual", 0.0)))
                    z_i = abs(float(getattr(it, "measured_value", 0.0)))
                    ze_i = abs(float(getattr(it, "estimated_value", 0.0)))
                    ref_i = max(z_i, ze_i, 1.0)
                    rel_i = r_i / ref_i
                    if rel_i >= 0.20 and float(getattr(it, "normalized_residual", 0.0)) >= float(threshold):
                        has_large_phys_gross = True
                    if w_i >= hi_w_gate and rel_i < 0.05:
                        deferred_hw_micro.append(it)
                    else:
                        primary_c.append(it)
                if has_large_phys_gross and deferred_hw_micro and primary_c:
                    # 仅保留非高权微偏候选进入本轮剥离；待真正的大幅物理粗差清除并重估后，高权健康测点残差自然回落
                    out_c = primary_c
    return out_c


def resolve_electric_bdr_caps(
    meas_cap_base: int,
    *,
    max_remove: Optional[int],
    max_remove_per_round: Optional[int],
    param_max_remove: Optional[int],
    param_max_remove_per_round: Optional[int],
    total_ratio: Optional[float] = None,
    per_round_ratio: Optional[float] = None,
) -> Tuple[int, int, int, int, int, int]:
    """统一解析常规、自适应极端与严重突发三档 BDR 总删上限与单轮上限。"""
    mr, mpr = resolve_bad_data_limits(
        meas_cap_base,
        max_remove=max_remove,
        max_remove_per_round=max_remove_per_round,
        param_max_remove=param_max_remove,
        param_max_remove_per_round=param_max_remove_per_round,
        total_ratio=total_ratio,
        per_round_ratio=per_round_ratio,
    )
    ext_mr, ext_mpr = resolve_adaptive_bad_data_caps(
        meas_cap_base,
        max_remove=max_remove,
        max_remove_per_round=max_remove_per_round,
        param_max_remove=param_max_remove,
        param_max_remove_per_round=param_max_remove_per_round,
        total_ratio=total_ratio,
        per_round_ratio=per_round_ratio,
    )
    burst_mr, burst_mpr = resolve_severe_bad_data_burst_caps(
        meas_cap_base,
        max_remove=max_remove,
        max_remove_per_round=max_remove_per_round,
        param_max_remove=param_max_remove,
        param_max_remove_per_round=param_max_remove_per_round,
        total_ratio=total_ratio,
        per_round_ratio=per_round_ratio,
    )
    return int(mr), int(mpr), int(ext_mr), int(ext_mpr), int(burst_mr), int(burst_mpr)


def run_electric_identify_bad_data(
    estimator: Any,
    result: EstimateResult,
    threshold: Optional[float] = None,
    *,
    apply_envelope_fn: Callable[..., Optional[np.ndarray]],
) -> Tuple[List[BadDataItem], np.ndarray]:
    """电侧（AC / DC）统一坏数据归一化残差识别内核。"""
    profile_start = time.perf_counter() if estimator.profile_enabled else None
    plan_tables = getattr(result, "measurement_plan_tables", None)
    if plan_tables is None:
        estimator._warn_required_runtime_missing(
            "measurement_plan_tables",
            "bad-data identification",
        )
    plan_table = estimator._common_measurement_plan_table(plan_tables)
    measurement_table = plan_table.table
    if measurement_table is None:
        estimator._warn_required_runtime_missing(
            "measurement_table",
            "bad-data identification",
        )
    base_threshold = float(estimator.params.bad_threshold if threshold is None else threshold)
    weights = np.asarray(measurement_table.weight, dtype=np.float64)
    is_pseudo = estimator._bad_data_protected_mask(measurement_table)
    n_eff_init = int(np.count_nonzero((~is_pseudo) & (weights > 0.0)))
    eff_threshold, _ = compute_adaptive_bad_threshold(base_threshold, n_eff_init)
    if result.residual.size and eff_threshold > 0.0 and np.all(np.isfinite(result.residual)):
        # 仅当所有非保护活跃行在保守下界 Ω_floor = min(1e-12, 1e-12 / max(w, 1)) 及严格下界 |r|*sqrt(w) 下均低于门限时快退；
        # 避免 w_i > 1e12 的超高权量测因 1/w_i < 1e-12 导致 |r|/sqrt(1e-12) 失效而漏报坏数据
        cand_mask = (~is_pseudo) & (weights > 0.0) & np.isfinite(weights)
        if np.any(cand_mask):
            r_cand = np.abs(result.residual[cand_mask])
            w_cand = weights[cand_mask]
            omega_floor = np.minimum(1e-12, 1e-12 / np.maximum(w_cand, 1.0))
            max_upper = float(np.max(r_cand / np.sqrt(omega_floor)))
            max_lower = float(np.max(r_cand * np.sqrt(w_cand)))
        else:
            max_upper = 0.0
            max_lower = 0.0
        weak_pseudo_active = is_pseudo & (weights > 0.0) & (weights <= 1.0) & np.isfinite(weights)
        has_large_pseudo_res = bool(
            np.any(weak_pseudo_active) and float(np.max(np.abs(result.residual[weak_pseudo_active]))) > 0.05
        )
        if max_upper <= float(eff_threshold) and max_lower <= float(eff_threshold) and not has_large_pseudo_res:
            estimator._record_profile_time("bad_data.fast_residual_bound", 0.0)
            if profile_start is not None:
                estimator._record_profile_time("bad_data.total", time.perf_counter() - profile_start)
            estimator._last_leverage_cache = None
            estimator._last_adaptive_bad_threshold = (obj_id_key(result), float(eff_threshold), None)
            estimator._last_unmasked_pseudo_rows = set()
            clean_norm = np.zeros(weights.size, dtype=np.float64)
            clean_valid = (~is_pseudo) & np.isfinite(weights) & (weights > 0.0) & np.isfinite(result.residual)
            if np.any(clean_valid):
                clean_norm[clean_valid] = np.abs(result.residual[clean_valid]) * np.sqrt(weights[clean_valid])
            return [], clean_norm

    res_deferred = bool(getattr(result, "_factor_deferred", False))
    transient_snap = getattr(result, "_transient_factor_snapshot", None)
    transient_fac = getattr(result, "_transient_exact_factor", None)
    snap = transient_snap if transient_snap is not None else getattr(estimator, "_last_factor_snapshot", None)
    snap_ok = bool(
        (not res_deferred)
        and snap is not None
        and result.H is not None
        and snap.matches(result.H, require_unscaled_undamped=True)
    )

    def _valid_exact_factor(fac: Any) -> bool:
        if fac is None or getattr(fac, "is_woodbury_solver", False):
            return False
        if bool(getattr(fac, "_closed", False)) or not bool(getattr(fac, "_factorized", True)):
            return False
        return True

    if transient_snap is not None and snap_ok and _valid_exact_factor(transient_fac) and (snap.factor is transient_fac):
        cached_factor = transient_fac
        cached_lin_factor = transient_fac
    else:
        valid_ids = {id(result)}
        if result.H is not None:
            valid_ids.add(id(result.H))
        cached_pair = getattr(estimator, "_last_estimate_cholmod_factor", None)
        cached_factor = (
            cached_pair[1]
            if (
                snap_ok
                and isinstance(cached_pair, tuple)
                and len(cached_pair) >= 2
                and cached_pair[0] in valid_ids
                and _valid_exact_factor(cached_pair[1])
                and (snap.factor is cached_pair[1])
            )
            else None
        )
        lin_pair = getattr(estimator, "_last_estimate_linear_factor", None)
        cached_lin_factor = (
            lin_pair[1]
            if (
                snap_ok
                and isinstance(lin_pair, tuple)
                and len(lin_pair) >= 2
                and lin_pair[0] in valid_ids
                and _valid_exact_factor(lin_pair[1])
                and (snap.factor is lin_pair[1])
            )
            else cached_factor
        )
    if result.H is None:
        H_recomp = estimator.jacobian_sparse(result.x, plan_tables)
        result.H = clone_csr_data_shallow(H_recomp) if issparse(H_recomp) else H_recomp
        cached_factor = None
        cached_lin_factor = None
    if result.gain is None and cached_factor is None and cached_lin_factor is None:
        result.gain, _ = build_normal_equations(
            result.H,
            result.residual,
            weights,
        )
    gain_inverse_start = time.perf_counter() if estimator.profile_enabled else None
    cached_aat_rt = getattr(estimator, "_last_estimate_aat_runtime", None)
    cached_aat_op = (
        cached_aat_rt[0].last_normal_operand
        if (
            cached_factor is not None
            and isinstance(cached_aat_rt, tuple)
            and len(cached_aat_rt) == 2
            and cached_aat_rt[0] is not None
            and cached_aat_rt[0].last_cholmod_factor is cached_factor
        )
        else None
    )
    leverage = measurement_leverage_for_bad_data(
        result.H,
        result.gain,
        cholmod_factor=cached_factor,
        aat_operand=cached_aat_op,
        linear_factor=cached_lin_factor,
        weights=weights,
        residual=result.residual,
        is_pseudo=is_pseudo,
    )
    if leverage is None and result.gain is None:
        result.gain, _ = build_normal_equations(
            result.H,
            result.residual,
            weights,
        )
        leverage = measurement_leverage_for_bad_data(
            result.H,
            result.gain,
            weights=weights,
            residual=result.residual,
            is_pseudo=is_pseudo,
        )
    if gain_inverse_start is not None:
        estimator._record_profile_time("bad_data.gain_inverse", time.perf_counter() - gain_inverse_start)

    la_fac = cached_lin_factor if cached_lin_factor is not None else (cached_factor if callable(cached_factor) else None)
    normalized, critical_mask, thr_conv, _la_used = compute_electric_lookahead_conjunctive_residuals(
        result.H,
        result.residual,
        weights,
        leverage,
        is_pseudo=is_pseudo,
        converged=bool(result.converged),
        factor=la_fac,
        gain=result.gain,
        final_lm_damping=float(getattr(result, "_final_lm_damping", 0.0)),
        max_step_pu=0.5,
        allow_lookahead=bool(getattr(estimator, "BDR_NEWTON_LOOKAHEAD", True)),
    )
    unmasked_pp = unmask_pseudo_paired_gross_errors(
        result.H,
        result.residual,
        weights,
        leverage,
        normalized,
        critical_mask,
        is_pseudo=is_pseudo,
        z_values=np.asarray(measurement_table.value, dtype=np.float64),
    )
    estimator._last_unmasked_pseudo_rows = set(int(r) for r in unmasked_pp.tolist())
    n_eff_nc = int(np.count_nonzero((~is_pseudo) & (weights > 0.0) & (~critical_mask)))
    elec_group_ids = build_electric_measurement_group_ids(
        measurement_table,
        VOLTAGE_PSEUDO_MEAS_TYPE_CODES,
    )
    z_vals = np.asarray(measurement_table.value, dtype=np.float64)
    jac_norms: Optional[np.ndarray] = None
    if result.H is not None and is_sparse_matrix(result.H) and int(result.H.shape[0]) == normalized.size:
        H_id = result.H if getattr(result.H, "format", None) == "csr" else result.H.tocsr()
        if H_id.nnz > 0:
            jac_norms = np.sqrt(sparse_row_sq_sum(H_id))
    z_est_thr = deleted_prediction_magnitude_proxy(
        z_vals,
        result.z_est,
        result.residual,
        weights,
        leverage,
    )
    update_mem = bool(getattr(estimator, "_bdr_update_scale_memory", False) or result.converged)
    eff_threshold, per_row_thr = compute_adaptive_bad_threshold(
        base_threshold,
        n_eff_nc if n_eff_nc > 0 else n_eff_init,
        normalized=normalized,
        weights=weights,
        residual=result.residual,
        active_mask=(weights > 0.0),
        protected_mask=is_pseudo,
        critical_mask=critical_mask,
        group_ids=elec_group_ids,
        z_values=z_vals,
        z_est=z_est_thr,
        leverage=leverage,
        jacobian_row_norms=jac_norms,
        bucket_scale_memory=getattr(estimator, "_bdr_bucket_scale_memory", None),
        update_scale_memory=update_mem,
        converged=bool(
            thr_conv
            and not getattr(result, "_iter_capped", False)
            and not getattr(result, "_coarse_stopped", False)
        ),
        min_bucket_size=12 if elec_group_ids is not None else 30,
    )
    per_row_thr = apply_envelope_fn(
        per_row_thr,
        float(eff_threshold),
        measurement_table,
        result=result,
        normalized=normalized,
        weights=weights,
        z_values=z_vals,
        z_est_thr=z_est_thr,
        leverage=leverage,
        protected_mask=is_pseudo,
        critical_mask=critical_mask,
        update_scale_memory=update_mem,
    )
    estimator._last_adaptive_bad_threshold = (obj_id_key(result), float(eff_threshold), per_row_thr)

    bad_items: List[BadDataItem] = []
    hit_indices = (
        np.where(normalized > per_row_thr)[0]
        if per_row_thr is not None
        else np.where(normalized > eff_threshold)[0]
    )
    for idx in hit_indices:
        row_pos = int(idx)
        if is_pseudo is not None and row_pos < is_pseudo.size and bool(is_pseudo[row_pos]):
            continue
        meas = measurement_from_table_row(measurement_table, row_pos)
        bad_items.append(
            BadDataItem(
                measurement=meas,
                residual=float(result.residual[row_pos]),
                normalized_residual=float(normalized[row_pos]),
                estimated_value=float(result.z_est[row_pos]),
                measured_value=float(measurement_table.value[row_pos]),
                row_pos=row_pos,
            )
        )
    if per_row_thr is not None and len(bad_items) > 1:
        bad_items.sort(
            key=lambda item: float(item.normalized_residual)
            / max(float(per_row_thr[int(item.row_pos)]), 1.0e-12),
            reverse=True,
        )
    else:
        bad_items.sort(key=lambda item: item.normalized_residual, reverse=True)
    populate_bad_data_device_names(bad_items, estimator.measurement_device_names)
    estimator._last_leverage_cache = (obj_id_key(result), leverage, cached_factor)
    if profile_start is not None:
        estimator._record_profile_time("bad_data.total", time.perf_counter() - profile_start)
    return bad_items, normalized


def try_refresh_aat_factor_inplace(
    estimator: Any,
    result: EstimateResult,
    *,
    shared_aat_solver: Any,
    shared_aat_plan: Any,
    masked_weights: np.ndarray,
    key_by_H: bool = False,
) -> Optional[Any]:
    """在当前状态点 (result.H, masked_weights) 纯原位刷新一次无阻尼精确 PARDISO/CHOLMOD 因子（不触发重求解）。"""
    has_refresh_method = hasattr(shared_aat_solver, "refresh_unregularized_factor")
    if not (
        result is not None
        and result.H is not None
        and shared_aat_solver is not None
        and shared_aat_plan is not None
        and (has_refresh_method or getattr(shared_aat_solver, "last_cholmod_factor", None) is not None)
        and is_sparse_matrix(result.H)
        and tuple(result.H.shape) == shared_aat_plan.shape
        and int(result.H.nnz) == int(shared_aat_plan.h_indices.size)
        and bool(shared_aat_plan.matches(result.H))
    ):
        return None
    try:
        t_ref = time.perf_counter() if getattr(estimator, "profile_enabled", False) else None
        normal_operand, _ = shared_aat_plan.assemble(
            result.H,
            result.residual,
            masked_weights,
            uniform_weight=None,
            weights_are_uniform=False,
            weighted_residual=None,
            assume_fixed_weights=False,
            copy_rhs=False,
            assume_pattern_matches=True,
        )
        if has_refresh_method:
            refreshed_ok = bool(shared_aat_solver.refresh_unregularized_factor(normal_operand))
        else:
            fac_in = shared_aat_solver.last_cholmod_factor
            fac_in.cholesky_AAt_inplace(normal_operand)
            try:
                fac_in._numeric_version = int(getattr(fac_in, "_numeric_version", 0)) + 1
            except Exception:
                pass
            shared_aat_solver._last_normal_operand = normal_operand
            refreshed_ok = True
        new_factor = shared_aat_solver.last_cholmod_factor if refreshed_ok else None
        if new_factor is not None:
            result._factor_deferred = False
            result._inplace_factor_modified = True
            chol_key = obj_id_key(result.H) if key_by_H else obj_id_key(result)
            estimator._last_estimate_cholmod_factor = (chol_key, new_factor)
            estimator._last_estimate_linear_factor = (obj_id_key(result), new_factor)
            estimator._last_factor_snapshot = make_factor_snapshot(
                result.H,
                shared_aat_solver,
                new_factor,
                is_unscaled_undamped=True,
            )
            if t_ref is not None:
                estimator._record_profile_time("solve.linear_solve", time.perf_counter() - t_ref)
            return new_factor
    except Exception:
        pass
    if hasattr(shared_aat_solver, "invalidate_cached_factor"):
        try:
            shared_aat_solver.invalidate_cached_factor()
        except Exception:
            pass
    estimator._last_estimate_cholmod_factor = None
    estimator._last_estimate_linear_factor = None
    estimator._last_factor_snapshot = None
    return None


def refresh_electric_bdr_exact_factor(
    estimator: Any,
    result: EstimateResult,
    cur_factor: Any,
    *,
    shared_aat_solver: Any,
    shared_aat_plan: Any,
    masked_weights: np.ndarray,
    refine_estimate_fn: Optional[Callable[[], EstimateResult]] = None,
    extract_factor_fn: Callable[[EstimateResult], Any],
    key_by_H: bool = False,
    estimate_input: Any = None,
    use_keyword_measurements: bool = False,
    verbose: bool = False,
    need_slice_finalize: bool = False,
    masked_values: Optional[np.ndarray] = None,
) -> Tuple[bool, EstimateResult, Any]:
    """统一电侧 BDR（AC / DC / Hybrid）延迟 Woodbury 或缺失无阻尼因子的精确刷新器。

    优先在最新状态点原位做一次精确无阻尼 PARDISO / CHOLMOD 数值分解；若当前解为稳健改权收敛解则禁止用原始权重重跑覆盖；
    否则调用 ``refine_estimate_fn``（或按标准参数直接调用 ``estimator.estimate``）做一次精确求解并同步因子。
    """
    if not getattr(result, "_factor_deferred", False) and not getattr(cur_factor, "is_woodbury_solver", False):
        return True, result, cur_factor
    new_fac = try_refresh_aat_factor_inplace(
        estimator,
        result,
        shared_aat_solver=shared_aat_solver,
        shared_aat_plan=shared_aat_plan,
        masked_weights=masked_weights,
        key_by_H=key_by_H,
    )
    if new_fac is not None:
        return True, result, new_fac
    if bool(getattr(result, "_robust_reweighted_converged", False)) and bool(getattr(result, "converged", False)):
        result._factor_deferred = False
        cur_factor = None
        estimator._last_estimate_cholmod_factor = None
        estimator._last_estimate_linear_factor = None
        estimator._last_factor_snapshot = None
        return False, result, None
    if refine_estimate_fn is not None:
        refined = refine_estimate_fn()
    else:
        common_kwargs = dict(
            x0=result.x,
            verbose=verbose,
            _defer_observability=need_slice_finalize,
            _weight_override=masked_weights if need_slice_finalize else None,
            _value_override=masked_values,
            _shared_aat_solver=shared_aat_solver,
            _shared_aat_plan=shared_aat_plan,
            _skip_terminal_alm=True,
            _max_iter_cap=None,
            _allow_bdr_coarse_stop=False,
        )
        if use_keyword_measurements:
            refined = estimator.estimate(measurements=estimate_input, **common_kwargs)
        else:
            refined = estimator.estimate(estimate_input, **common_kwargs)
    if refined.converged or not result.converged:
        result = refined
        cur_factor = extract_factor_fn(result)
        return (cur_factor is not None), result, cur_factor
    result._factor_deferred = False
    estimator._last_estimate_cholmod_factor = None
    estimator._last_estimate_linear_factor = None
    estimator._last_factor_snapshot = None
    return False, result, None


def run_initial_electric_bad_data_screen(
    estimator: Any,
    *,
    result: EstimateResult,
    cur_factor: Any,
    huber_warmup_items: Optional[List[BadDataItem]],
    fast_init_screen_enabled: bool,
    max_remove: int,
    base_weights: np.ndarray,
    active_mask: np.ndarray,
    base_is_pseudo: np.ndarray,
    base_table: Any,
    base_measurements: Any,
    threshold: float,
    base_threshold: float,
    cur_row_thr: Optional[np.ndarray],
    current_fast_row_thr_fn: Callable[[EstimateResult, np.ndarray, np.ndarray], Optional[np.ndarray]],
    anchor: WoodburyAnchorState,
    masked_weights: np.ndarray,
    shared_aat_solver: Any = None,
    shared_aat_plan: Any = None,
    key_by_H: bool = False,
    ensure_exact_on_coarse_empty_fn: Optional[Callable[[], Tuple[bool, EstimateResult, Any]]] = None,
) -> Dict[str, Any]:
    """电侧三路（AC / DC / Hybrid）统一的首轮坏数据快速筛查、粗停无坏数据直通精算与锚点初始化。"""
    cur_leverage: Optional[np.ndarray] = None
    normalized: Optional[np.ndarray] = None
    full_normalized_valid = False
    bad_items: List[BadDataItem] = []
    init_fast_done = False

    def _screen_once(
        res_cur: EstimateResult,
        fac_cur: Any,
        *,
        allow_refresh: bool = False,
    ) -> Tuple[str, List[BadDataItem], Optional[np.ndarray], Any, Optional[np.ndarray]]:
        if (
            allow_refresh
            and fac_cur is None
            and res_cur.H is not None
            and shared_aat_solver is not None
            and shared_aat_plan is not None
        ):
            fac_cur = try_refresh_aat_factor_inplace(
                estimator,
                res_cur,
                shared_aat_solver=shared_aat_solver,
                shared_aat_plan=shared_aat_plan,
                masked_weights=base_weights,
                key_by_H=key_by_H,
            )
        if fac_cur is None or res_cur.H is None:
            return "no_factor", [], None, fac_cur, None
        t0_scr = time.perf_counter() if getattr(estimator, "profile_enabled", False) else None
        r_thr = current_fast_row_thr_fn(res_cur, base_weights, active_mask)
        st, rows_hit, norms_hit = screen_initial_bad_data_fast(
            res_cur.residual,
            res_cur.H,
            base_weights,
            base_is_pseudo,
            fac_cur,
            threshold,
            row_thresholds=r_thr,
            converged=bool(res_cur.converged),
        )
        if st == "fast_clean":
            if t0_scr is not None and not getattr(res_cur, "_coarse_stopped", False):
                estimator._record_profile_time("bad_data.total", time.perf_counter() - t0_scr)
            return "fast_clean", [], norms_hit, fac_cur, r_thr
        if st == "candidates":
            items: List[BadDataItem] = []
            for r_pos, r_norm in zip(rows_hit.tolist(), norms_hit.tolist()):
                meas = (
                    measurement_from_table_row(base_table, r_pos)
                    if base_table is not None
                    else base_measurements[r_pos]
                )
                m_val = float(base_table.value[r_pos]) if base_table is not None else float(meas.value)
                items.append(
                    BadDataItem(
                        measurement=meas,
                        residual=float(res_cur.residual[r_pos]),
                        normalized_residual=float(r_norm),
                        estimated_value=float(res_cur.z_est[r_pos]),
                        measured_value=m_val,
                        row_pos=r_pos,
                    )
                )
            if base_threshold > 0.0:
                items = filter_electric_fast_bad_items(items, r_thr)
            if t0_scr is not None:
                dt = time.perf_counter() - t0_scr
                estimator._record_profile_time("bad_data.gain_inverse", dt)
                estimator._record_profile_time("bad_data.total", dt)
            return "candidates", items, None, fac_cur, r_thr
        return st, [], None, fac_cur, r_thr

    if huber_warmup_items:
        bad_items = huber_warmup_items
        init_fast_done = True
    elif fast_init_screen_enabled and max_remove > 0 and result.H is not None:
        had_clean_init_fac = cur_factor is not None
        is_coarse_init = bool(getattr(result, "_coarse_stopped", False))
        st_init, items_init, norms_init, cur_factor, r_thr_init = _screen_once(
            result,
            cur_factor,
            allow_refresh=(not had_clean_init_fac and is_coarse_init),
        )
        if r_thr_init is not None:
            cur_row_thr = r_thr_init
        if st_init == "fast_clean" and (bool(result.converged) or is_coarse_init):
            if not is_coarse_init:
                # fast_clean 返回的是快速残差上界而非精确归一化残差，不标 full_normalized_valid=True 防止伪值入缓存
                bad_items = []
                normalized = None
                full_normalized_valid = False
                init_fast_done = True
            else:
                # 粗停点连严格杠杆上界都已确认无坏数据，免除粗停点无效选逆与重复预精算，直通终局统一精算收敛
                bad_items = []
                normalized = None
                full_normalized_valid = False
                init_fast_done = True
        elif had_clean_init_fac and st_init == "candidates" and items_init:
            bad_items = items_init
            init_fast_done = True

    if not init_fast_done:
        was_coarse = bool(getattr(result, "_coarse_stopped", False))
        bad_items, normalized = estimator.identify_bad_data(result, base_threshold)
        if was_coarse and (not bad_items) and ensure_exact_on_coarse_empty_fn is not None:
            refined_ok, result, cur_factor = ensure_exact_on_coarse_empty_fn()
            if refined_ok:
                cur_row_thr = None
                if fast_init_screen_enabled and max_remove > 0 and result.H is not None and result.converged:
                    st_ref2, items_ref2, norms_ref2, cur_factor, r_thr_ref2 = _screen_once(
                        result, cur_factor, allow_refresh=True
                    )
                    if r_thr_ref2 is not None:
                        cur_row_thr = r_thr_ref2
                    if st_ref2 == "fast_clean" and bool(result.converged) and not getattr(result, "_coarse_stopped", False):
                        bad_items = []
                        normalized = None
                        full_normalized_valid = False
                        init_fast_done = True
                    elif st_ref2 == "candidates" and items_ref2:
                        bad_items = items_ref2
                        normalized = None
                        init_fast_done = True
                if not init_fast_done:
                    bad_items, normalized = estimator.identify_bad_data(result, base_threshold)
        if not init_fast_done:
            lev_pair = getattr(estimator, "_last_leverage_cache", None)
            cur_leverage = (
                lev_pair[1]
                if (isinstance(lev_pair, tuple) and len(lev_pair) == 3 and lev_pair[0] == id(result))
                else None
            )
            thr_pair = getattr(estimator, "_last_adaptive_bad_threshold", None)
            if isinstance(thr_pair, tuple) and len(thr_pair) == 3 and thr_pair[0] == id(result):
                cur_row_thr = thr_pair[2]
            full_normalized_valid = True

    anchor.reset(result, cur_factor, cur_leverage, weights_arr=masked_weights)
    return {
        "result": result,
        "cur_factor": cur_factor,
        "cur_leverage": cur_leverage,
        "bad_items": bad_items,
        "normalized": normalized,
        "full_normalized_valid": full_normalized_valid,
        "cur_row_thr": cur_row_thr,
    }


def check_electric_removal_singularity(
    trial_res: EstimateResult,
    prev_res: EstimateResult,
    *,
    n_state: int,
    n_base: int,
    active_mask: np.ndarray,
    masked_weights: np.ndarray,
    check_coarse_stopped: bool = True,
) -> bool:
    """统一电侧 BDR（AC / DC / Hybrid）剔除试探结构/数值奇异性判定。"""
    t_obs = getattr(trial_res, "observability", None)
    if t_obs is not None and not t_obs.observable:
        return True
    prev_spd_bad = bool(getattr(prev_res, "_undamped_spd_failed", False))
    trial_spd_bad = bool(getattr(trial_res, "_undamped_spd_failed", False))
    coarse_flag = bool(getattr(trial_res, "_coarse_stopped", False)) if check_coarse_stopped else False
    skip_capped_rank_chk = (
        not trial_spd_bad
        and (bool(getattr(trial_res, "_iter_capped", False)) or coarse_flag)
    )
    if (trial_spd_bad or (not trial_res.converged)) and not skip_capped_rank_chk:
        H_chk = trial_res.H if trial_res.H is not None else prev_res.H
        if H_chk is not None and int(H_chk.shape[0]) == int(n_base):
            if not check_active_structural_full_rank(H_chk, active_mask, masked_weights):
                return True
            if is_sparse_matrix(H_chk) and H_chk.shape[1] == n_state:
                keep = np.asarray(active_mask, dtype=bool) & (np.asarray(masked_weights) > 0)
                active_h = H_chk.tocsr()[keep]
                if observability_rank_details(active_h, n_state)[1]:
                    return True
    if trial_spd_bad and not prev_spd_bad:
        return True
    return False


def _extract_entry_factor_version(entry: Any) -> Optional[int]:
    """提取缓存条目或快照中底层可变稀疏因子的数值版本号（不存在时返回 None）。"""
    if entry is None:
        return None
    fac = entry[1] if (isinstance(entry, tuple) and len(entry) >= 2) else getattr(entry, "factor", entry)
    ver = getattr(fac, "_numeric_version", None)
    return int(ver) if ver is not None else None


def snapshot_electric_bdr_runtime(estimator: Any) -> tuple:
    """捕获电侧估计器 BDR 因子/杠杆/阈值/坏数据/分桶记忆缓存与迭代累加器快照，供事务性试探失败回滚使用。"""
    acc = getattr(estimator, "_bdr_iter_accum", None)
    bmem = getattr(estimator, "_bdr_bucket_scale_memory", None)
    bmem_snap = copy.deepcopy(bmem) if isinstance(bmem, dict) else bmem
    chol_entry = getattr(estimator, "_last_estimate_cholmod_factor", None)
    lin_entry = getattr(estimator, "_last_estimate_linear_factor", None)
    fac_snap = getattr(estimator, "_last_factor_snapshot", None)
    lev_cache = getattr(estimator, "_last_leverage_cache", None)
    lev_fac_ver = (
        getattr(lev_cache[2], "_numeric_version", None)
        if (isinstance(lev_cache, tuple) and len(lev_cache) >= 3 and lev_cache[2] is not None)
        else None
    )
    fac_vers = (
        _extract_entry_factor_version(chol_entry),
        _extract_entry_factor_version(lin_entry),
        _extract_entry_factor_version(fac_snap),
        lev_fac_ver,
    )
    _missing = object()
    extra_attrs: Dict[str, Any] = {}
    for _aname in (
        "_last_unmasked_pseudo_rows",
        "_last_adaptive_bad_groups",
        "_last_me_critical_mask",
        "_last_decoupled_thermal_bad_rows",
    ):
        if hasattr(estimator, _aname):
            _aval = getattr(estimator, _aname)
            if isinstance(_aval, set):
                extra_attrs[_aname] = set(_aval)
            elif isinstance(_aval, np.ndarray):
                extra_attrs[_aname] = _aval.copy()
            else:
                extra_attrs[_aname] = _aval
        else:
            extra_attrs[_aname] = _missing
    return (
        chol_entry,
        lin_entry,
        getattr(estimator, "_last_estimate_aat_runtime", None),
        fac_snap,
        list(acc) if isinstance(acc, list) else None,
        getattr(estimator, "_last_leverage_cache", None),
        getattr(estimator, "_last_adaptive_bad_threshold", None),
        getattr(estimator, "_last_bad_data_cache", None),
        bmem_snap,
        fac_vers,
        (extra_attrs, _missing),
    )


def restore_electric_bdr_runtime(
    estimator: Any,
    snap: tuple,
    *,
    invalidate_factors: bool = False,
    verify_factor_versions: bool = True,
) -> None:
    """将电侧估计器 BDR 因子/诊断缓存与迭代累加器恢复至 ``snapshot_electric_bdr_runtime`` 保存的状态。"""
    fac_vers = snap[9] if len(snap) >= 10 else (None, None, None)

    def _entry_clean(entry: Any, saved_ver: Optional[int]) -> bool:
        if entry is None or invalidate_factors:
            return False
        fac = entry[1] if (isinstance(entry, tuple) and len(entry) >= 2) else getattr(entry, "factor", entry)
        if bool(getattr(fac, "_closed", False)) or not bool(getattr(fac, "_factorized", True)):
            return False
        if verify_factor_versions and saved_ver is not None:
            cur_ver = getattr(fac, "_numeric_version", None)
            if cur_ver is None or int(cur_ver) != int(saved_ver):
                return False
        return True

    estimator._last_estimate_cholmod_factor = snap[0] if _entry_clean(snap[0], fac_vers[0]) else None
    estimator._last_estimate_linear_factor = snap[1] if _entry_clean(snap[1], fac_vers[1]) else None
    estimator._last_estimate_aat_runtime = snap[2]
    estimator._last_factor_snapshot = snap[3] if _entry_clean(snap[3], fac_vers[2]) else None
    acc = getattr(estimator, "_bdr_iter_accum", None)
    if isinstance(acc, list) and snap[4] is not None and len(acc) == len(snap[4]):
        acc[:] = snap[4]
    if len(snap) >= 9:
        lev_snap = snap[5]
        if isinstance(lev_snap, tuple) and len(lev_snap) >= 3 and lev_snap[2] is not None:
            lev_ver = fac_vers[3] if len(fac_vers) >= 4 else None
            if not _entry_clean(lev_snap[2], lev_ver):
                lev_snap = (lev_snap[0], lev_snap[1], None, *lev_snap[3:])
        estimator._last_leverage_cache = lev_snap
        estimator._last_adaptive_bad_threshold = snap[6]
        estimator._last_bad_data_cache = snap[7]
        cur_bmem = getattr(estimator, "_bdr_bucket_scale_memory", None)
        saved_bmem = snap[8]
        if isinstance(cur_bmem, dict) and isinstance(saved_bmem, dict) and type(cur_bmem) is type(saved_bmem):
            try:
                cur_bmem.clear()
                cur_bmem.update(copy.deepcopy(saved_bmem))
            except Exception:
                estimator._bdr_bucket_scale_memory = copy.deepcopy(saved_bmem)
        else:
            estimator._bdr_bucket_scale_memory = copy.deepcopy(saved_bmem) if isinstance(saved_bmem, dict) else saved_bmem
    if len(snap) >= 11 and isinstance(snap[10], tuple) and len(snap[10]) == 2:
        extra_attrs, _missing = snap[10]
        if isinstance(extra_attrs, dict):
            for _aname, _aval in extra_attrs.items():
                if _aval is _missing:
                    if hasattr(estimator, _aname):
                        try:
                            delattr(estimator, _aname)
                        except Exception:
                            setattr(estimator, _aname, None)
                elif isinstance(_aval, set):
                    setattr(estimator, _aname, set(_aval))
                elif isinstance(_aval, np.ndarray):
                    setattr(estimator, _aname, _aval.copy())
                else:
                    setattr(estimator, _aname, _aval)


def run_electric_bdr_final_restart(
    result: EstimateResult,
    *,
    flat_seed_estimate_fn: Callable[[], EstimateResult],
    secant_retry_fn: Callable[[EstimateResult, bool], Tuple[bool, EstimateResult]],
    real_mask: Optional[np.ndarray] = None,
    weights: Optional[np.ndarray] = None,
    already_flat_origin: bool = False,
    prefer_flat_zi_on_seed_fail: bool = True,
    estimator: Any = None,
) -> Tuple[bool, EstimateResult]:
    """统一电侧 BDR 终轮平启动无偏重解（AC / Hybrid 共享）。

    当终解经割线/Huber 降权收敛时，在清洗后量测集上从平启动复验无偏解：
    1. 若本身源于平启动且活跃真实量测的加权残差已高度一致（稳健半正态尺度 <= 1.25 且 P95 <= 2.5），
       直接判定当前解无显著局部盆地偏置，跳过昂贵的 7 遍全量重解；
    2. 触发重解后，若平启动短程 ``flat_seed_estimate_fn`` 未直接收敛，优先向割线凸化传递
       ``prefer_flat_zi=True``，跳过 3 遍高权零注入锁死普通割线，直接走零注入权同伦快速收敛；
    3. 当传入 ``estimator`` 时对试探过程实施事务性快照与失败回滚，避免失败重解污染外层因子/诊断缓存。
    """
    if (
        already_flat_origin
        and not bool(getattr(result, "_secant_degraded_orig_wls", False))
        and result.residual is not None
        and real_mask is not None
        and weights is not None
        and int(result.residual.size) == int(weights.size)
        and np.any(real_mask)
    ):
        u_chk = np.sqrt(np.maximum(weights[real_mask], 0.0)) * np.abs(result.residual[real_mask])
        if u_chk.size >= 8 and np.all(np.isfinite(u_chk)):
            r_scale = robust_half_normal_scale(u_chk)
            p95_u = float(np.percentile(u_chk, 95.0))
            if np.isfinite(r_scale) and r_scale <= 1.25 and p95_u <= 2.5:
                return False, result

    saved_res = result
    saved_obj = float(getattr(saved_res, "objective", float("inf")))
    saved_conv = bool(getattr(saved_res, "converged", False))
    rt_snap = snapshot_electric_bdr_runtime(estimator) if estimator is not None else None
    adopted = False

    def _restart_acceptable(cand_res: Any) -> bool:
        if cand_res is None or not bool(getattr(cand_res, "converged", False)):
            return False
        cand_obj = float(getattr(cand_res, "objective", float("inf")))
        if not np.isfinite(cand_obj):
            return False
        if (not saved_conv) or (not np.isfinite(saved_obj)):
            return True
        # 目标劣化保护：禁止表观收敛但落入更差局部极小的重解覆盖原更优终解
        return cand_obj <= 1.05 * saved_obj + 1.0e-4

    try:
        seed_rs = flat_seed_estimate_fn()
        if _restart_acceptable(seed_rs):
            adopted = True
            return True, seed_rs
        ok_sec, sec_res = secant_retry_fn(seed_rs, bool(prefer_flat_zi_on_seed_fail))
        if ok_sec and _restart_acceptable(sec_res):
            adopted = True
            return True, sec_res
        return False, saved_res
    finally:
        if (not adopted) and estimator is not None and rt_snap is not None:
            restore_electric_bdr_runtime(estimator, rt_snap, invalidate_factors=False, verify_factor_versions=True)


def electric_single_reject_limit(*, result_converged: bool, batch_fail_streak: int) -> int:
    """统一电侧三路（AC / DC / Hybrid）BDR 单删连续拒绝熔断上限。

    已收敛基态允许最多 12 次单删保护试探；未收敛粗解上连拒 2~3 次即熔断盲删，
    优先镇定基准解后再按准确残差复检。
    """
    if result_converged:
        return 12
    return 2 if int(batch_fail_streak) >= 1 else 3


def resolve_electric_batch_rejection_split(
    orig_batch_items: Sequence[Any],
    cur_batch_items: Sequence[Any],
    *,
    half_attempt: int,
    dynamic_batch_cap: Optional[int],
    batch_fail_streak: int,
    result_converged: bool,
    is_singular: bool,
    prev_obj: float,
    cur_obj: float,
    fallback_cap_hopeless: bool = False,
) -> Tuple[bool, List[Any], Optional[int], int, int]:
    """统一电侧三路（AC / DC / Hybrid）批删被拒后的折半试探与早止损决策。

    返回 ``(should_continue, next_trial_items, next_dynamic_batch_cap, next_fail_streak, next_cooldown)``：
    - 当 ``fallback_cap_hopeless`` 触发，或在未收敛态且非结构奇异的情况下整批目标显著恶化
      （``cur_obj >= 1.15 * prev_obj``）或左半批仍恶化（``half_attempt >= 1 and cur_obj >= prev_obj``）时，
      直接终止剩余无谓折半试探并进入冷却，转由单删或基准镇定处理；
    - 否则按经典二分（左半 → 右半）拆解潜在临界对。
    """
    if fallback_cap_hopeless:
        nf = int(batch_fail_streak) + 1
        return False, list(cur_batch_items), dynamic_batch_cap, nf, min(4, nf)

    unconv_obj_worsened = (
        (not result_converged)
        and (not is_singular)
        and np.isfinite(prev_obj)
        and np.isfinite(cur_obj)
        and (
            (half_attempt == 0 and cur_obj >= prev_obj * 1.15)
            or (half_attempt >= 1 and cur_obj >= prev_obj)
        )
    )
    if unconv_obj_worsened:
        nf = int(batch_fail_streak) + 1
        return False, list(cur_batch_items), max(2, len(cur_batch_items) // 2), nf, min(4, nf)

    split_mid = len(orig_batch_items) // 2
    if half_attempt == 0 and split_mid >= 2:
        return True, list(orig_batch_items[:split_mid]), max(2, split_mid), int(batch_fail_streak), 0
    if half_attempt == 1 and (len(orig_batch_items) - split_mid) >= 2:
        return True, list(orig_batch_items[split_mid:]), dynamic_batch_cap, int(batch_fail_streak), 0

    nf = int(batch_fail_streak) + 1
    return False, list(cur_batch_items), max(2, len(cur_batch_items) // 2), nf, min(4, nf)
