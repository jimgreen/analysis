# -*- coding: utf-8 -*-
"""多能流系统（电–气–热–氢–蒸汽–水耦合）高可靠潮流计算三位一体核心引擎（ME-ESPR）。

包含三大闭环柱石：
1. 柱石 I（跨能域两层快速可解性判据 + 瓶颈能域归因）：
   - Tier 1：电侧 Banach 压缩指标 + 流体管网线性压降真空裕度快检；
   - Tier 2A：多能分域物理预热 + 跨量纲 Ruiz 均衡大踏步 + Golub-Pereyra 热力投影快速探针；
   - Tier 2B：免 J^T J 平方化 2n×2n SQD 边界正交驻点判别，导出最近边界点 x*、外法向量 w* 与逐能域瓶颈占比 beta_d；
   - 极窄灰区按需触发多能协同自适应物理同伦仲裁。
2. 柱石 II（ME-ESPR-Newton 高可靠极速求解器）：
   - 多能分域物理线性预热（电侧复导纳/直流电导 + 流体光滑等效电导势场 + 热/蒸汽线性传输一步精确初始化）；
   - 3 轮 Ruiz 双侧行列均衡（消除电/气/热/蒸汽 10^9 跨量纲病态）+ 多物理域正界护栏；
   - 远解区 Zhang-Hager 非单调大踏步 + Golub-Pereyra 热力变量投影 + Shamanskii 零分解追步；
   - 近解区（均衡残差 < 1e-2）无回溯 2 步纯牛顿二次精修；
   - 免平方化 SQD 增广 LM（复用 MKL PARDISO mtype=-2）+ 零分解开销二阶校正 SOC + 按需多能协同物理同伦。
3. 柱石 III（ME-SG-MCFR 多能互补协同最小代价可行性恢复）：
   - 复用柱石 I 外法向量 w* 评估跨能域灵敏度并构造限幅初值；
   - 分层经济控制权重（柔性调压/调增压比/调温 w=0.25~0.5 → 跨能源耦合替代转带 w=1.0 → 有界平滑 l1 靶向多能切负荷 w=10.0）；
   - 联合稀疏免平方化 SQD-KKT 优化 + 1.04x 安全裕度 + 调整后独立标准多能牛顿与 ME-ESPR 双重验证。
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple
import warnings

import numpy as np
from scipy.sparse import bmat, csc_matrix, csr_matrix, diags, eye as speye
from scipy.sparse.linalg import MatrixRankWarning, splu, spsolve

from lfcore.ill_conditioned_solver import (
    ESPRConfig,
    SquareFreeAugmentedSolver,
    compute_complex_admittance_warm_start,
    ruiz_equilibrate_csc,
)


# =============================================================================
# 1. 配置与诊断数据结构
# =============================================================================

@dataclass
class MEESPRConfig:
    """多能流 ME-ESPR-Newton 求解器配置。"""

    tol: float = 1e-8
    max_iter_damped: int = 24
    max_iter_sqd_lm: int = 38
    max_homotopy_steps: int = 32
    ruiz_sweeps: int = 3
    use_warm_start: bool = True
    use_ruiz: bool = True
    use_nonmonotone: bool = True
    use_shamanskii: bool = True
    use_thermal_vp: bool = True
    use_sqd_lm: bool = True
    use_soc: bool = True
    use_homotopy: bool = True
    polish_threshold: float = 1e-2
    max_polish_steps: int = 3
    zhang_hager_eta: float = 0.50
    max_shamanskii_substeps: int = 2
    lm_mu_init: float = 1e-3
    lm_mu_min: float = 1e-11
    lm_mu_max: float = 1e6
    electric_v_floor: float = 0.05
    max_angle_step: float = 0.65
    prefer_mkl_pardiso: bool = True
    large_grid_given_first_dim: int = 500
    verbose: bool = False


@dataclass
class MEESPRDiagnostics:
    """多能流求解全过程诊断信息。"""

    converged: bool = False
    stage_used: str = ""
    iterations: int = 0
    factorizations: int = 0
    soc_steps: int = 0
    vp_steps: int = 0
    polish_steps: int = 0
    residual_inf: float = np.inf
    eq_residual_inf: float = np.inf
    elapsed_ms: float = 0.0
    domain_residuals: Dict[str, float] = field(default_factory=dict)
    homotopy_status: str = "not_triggered"
    homotopy_max_loading: Optional[float] = None
    failure_reason: str = ""


@dataclass
class MESolvabilityScreenResult:
    """柱石 I：多能流跨能域快速可解性判别与瓶颈归因结果。"""

    verdict: str  # "solvable" | "unsolvable" | "uncertain"
    tier_decided: str
    confidence: float
    elapsed_ms: float
    elec_rho_fp: float
    min_fluid_pressure_margin: float
    stationarity_ratio: float
    residual_inf: float
    eq_residual_inf: float
    homotopy_max_loading: Optional[float] = None
    closest_state: Optional[np.ndarray] = None
    boundary_normal: Optional[np.ndarray] = None
    bottleneck_domain: str = ""
    domain_normal_shares: Dict[str, float] = field(default_factory=dict)
    converged_state: Optional[np.ndarray] = None
    local_regularity_ok: bool = True
    kantorovich_h_est: float = float("nan")
    message: str = ""


@dataclass
class MEControlActionItem:
    """柱石 III：单条跨能域可行性恢复调度指令。"""

    control_type: str  # "elec_q"|"fluid_ctrl"|"heat_tset"|"coupling_shift"|"load_shed_*"
    domain: str
    device_name: str
    device_idx: int
    delta_value: float
    unit: str
    weight: float
    cost_contribution: float


@dataclass
class MERestorationResult:
    """柱石 III：多能互补最小代价可行性恢复结果。"""

    restored: bool
    weighted_cost: float
    total_elec_shed_mw: float
    total_fluid_shed_by_domain: Dict[str, float]
    total_equivalent_shed_mw: float
    total_coupling_shift_mw: float
    total_flex_adj_score: float
    bottleneck_domain: str
    post_nr_converged: bool
    post_nr_iterations: int
    post_espr_converged: bool
    post_residual_inf: float
    elapsed_ms: float
    restored_min_v_ac: float = float("nan")
    restored_min_fluid_pot_ratio: float = float("nan")
    restored_temp_min: float = float("nan")
    restored_temp_max: float = float("nan")
    actions: List[MEControlActionItem] = field(default_factory=list)
    restored_state: Optional[np.ndarray] = None
    message: str = ""


# =============================================================================
# 2. 多能流物理上下文工具（边界投影、分域残差、热力变量投影）
# =============================================================================

def _extract_domain_slices(calc) -> Dict[str, slice]:
    """提取统一多能流状态/残差中各能域的精确切片。"""
    slices: Dict[str, slice] = {}
    if getattr(calc, "ac_eq", 0) > 0:
        slices["ac"] = slice(0, int(calc.ac_eq))
    if getattr(calc, "dc_eq", 0) > 0:
        s0 = int(getattr(calc, "ac_eq", 0))
        slices["dc"] = slice(s0, s0 + int(calc.dc_eq))
    if getattr(calc, "dcac_eq", 0) > 0:
        s0 = int(getattr(calc, "ac_eq", 0)) + int(getattr(calc, "dc_eq", 0))
        slices["vsc"] = slice(s0, s0 + int(calc.dcac_eq))
    for name, sl in getattr(calc, "fluid_eq_slices", {}).items():
        if sl.stop > sl.start:
            slices[str(name)] = sl
    cpl_sl = getattr(calc, "energy_coupling_state_slice", slice(0, 0))
    if cpl_sl.stop > cpl_sl.start:
        slices["coupling"] = cpl_sl
    return slices


def _compute_domain_residuals(calc, f_vec: np.ndarray) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for dom, sl in _extract_domain_slices(calc).items():
        if sl.stop <= f_vec.size and sl.stop > sl.start:
            out[dom] = float(np.linalg.norm(f_vec[sl], np.inf))
    return out


def _get_kw_to_pu_scale(calc) -> float:
    p_base_kw = float(getattr(calc.network, "p_base_kW", 0.0) or 0.0)
    if p_base_kw <= 0.0:
        for sub_net in (getattr(calc.network, "ac", None), getattr(calc.network, "dc", None)):
            if sub_net is None:
                continue
            sub_kw = float(getattr(sub_net, "p_base_kW", 0.0) or 0.0)
            if sub_kw > 0.0:
                p_base_kw = sub_kw
                break
            sub_pb = float(getattr(sub_net, "p_base", 0.0) or 0.0)
            sub_ps = float(getattr(sub_net, "p_scale", 1.0) or 1.0)
            if sub_pb > 0.0 and sub_ps > 0.0:
                p_base_kw = sub_pb / sub_ps
                break
    p_base_mw = (p_base_kw / 1.0e3) if p_base_kw > 0.0 else 100.0
    return 1.0 / max(p_base_mw * 1.0e3, 1.0e3)


def _build_masks(calc) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """返回 (ac_v_idx, ac_a_idx, thermal_kw_mask, fluid_hyd_mask)。"""
    n_eq = int(calc.total_eq)
    ac_v_idx = np.empty(0, dtype=np.int64)
    ac_a_idx = np.empty(0, dtype=np.int64)
    if calc.ac_calc is not None and calc.ac_size > 0:
        n_th = int(calc.ac_calc.n_theta)
        n_v = int(calc.ac_calc.n_V)
        ac_a_idx = np.arange(0, n_th, dtype=np.int64)
        ac_v_idx = np.arange(n_th, n_th + n_v, dtype=np.int64)

    t_mask = np.zeros(n_eq, dtype=bool)
    h_mask = np.zeros(n_eq, dtype=bool)
    for s_name, s_calc in calc.fluid_calcs.items():
        e_sl = calc.fluid_eq_slices[s_name]
        n_hyd = min(int(s_calc.hydraulic_state_count), max(0, int(e_sl.stop - e_sl.start)))
        if n_hyd > 0:
            h_mask[e_sl.start : e_sl.start + n_hyd] = True
        if (getattr(s_calc.network, "steam", False) or getattr(s_calc.network, "thermal", False)) and (
            e_sl.stop > e_sl.start + n_hyd
        ):
            t_mask[e_sl.start + n_hyd : e_sl.stop] = True
    for plan in calc.energy_coupling_plans:
        eq_r = int(plan.eq_row)
        if 0 <= eq_r < n_eq:
            if getattr(plan, "electric_heat", False) or getattr(plan, "gas_heat", False):
                t_mask[eq_r] = True
            else:
                h_mask[eq_r] = True
    return ac_v_idx, ac_a_idx, t_mask, h_mask


def _project_multi_energy_state(
    calc,
    x_cand: np.ndarray,
    *,
    v_floor: float = 0.05,
) -> np.ndarray:
    """将多能流候选状态投影到各物理子域正界与有效区间内。"""
    cand = np.asarray(x_cand, dtype=np.float64).copy()
    if calc.ac_calc is not None and calc.ac_size > 0 and calc.ac_calc.n_V > 0:
        s0 = int(calc.ac_calc.n_theta)
        s1 = s0 + int(calc.ac_calc.n_V)
        cand[s0:s1] = np.maximum(cand[s0:s1], v_floor)
    if calc.dc_calc is not None and calc.dc_size > 0 and calc.dc_calc.N > 0:
        d0 = int(calc.ac_size)
        d1 = d0 + int(calc.dc_calc.N)
        cand[d0:d1] = np.maximum(cand[d0:d1], v_floor)

    for name, f_calc in calc.fluid_calcs.items():
        if f_calc.total_vars == 0:
            continue
        sl = calc.fluid_state_slices[name]
        n_free = int(f_calc.network.free_node_pos.size)
        if n_free > 0:
            min_pot = float(f_calc._minimum_potential())
            cand[sl.start : sl.start + n_free] = np.maximum(
                cand[sl.start : sl.start + n_free], min_pot
            )
        if f_calc.network.steam:
            h_s = sl.start + int(f_calc.base_enthalpy)
            h_e = sl.stop
            min_h = max(
                float(f_calc.network.medium.feedwater_enthalpy),
                float(np.max(f_calc.network.load_condensate_enthalpy))
                if f_calc.network.load_condensate_enthalpy.size
                else -np.inf,
            ) + 1.0e-6
            raw_max_h = max(
                float(np.max(f_calc.network.source_enthalpy_set))
                if f_calc.network.source_enthalpy_set.size
                else -np.inf,
                float(np.max(f_calc.network.node_enthalpy))
                if f_calc.network.node_enthalpy.size
                else -np.inf,
            )
            max_h = max(raw_max_h + 500.0, min_h + 100.0)
            cand[h_s:h_e] = np.clip(cand[h_s:h_e], min_h, max_h)

    if calc.energy_coupling_state_slice.stop > calc.energy_coupling_state_slice.start:
        for plan in calc.energy_coupling_plans:
            if (
                plan.hydrogen_electric
                or plan.gas_electric
                or plan.steam_electric
                or plan.water_electric
                or (plan.electric_heat and plan.coupling.control_type == "T_OUT")
                or (plan.gas_heat and plan.coupling.control_type == "T_OUT")
            ):
                if cand[plan.state_col] < 0.0:
                    cand[plan.state_col] = 0.0
    return cand


def _check_multi_energy_physical_valid(calc, x_vec: np.ndarray, *, v_floor: float = 0.05) -> bool:
    if not np.all(np.isfinite(x_vec)):
        return False
    if calc.ac_calc is not None and calc.ac_size > 0 and calc.ac_calc.n_V > 0:
        s0 = int(calc.ac_calc.n_theta)
        s1 = s0 + int(calc.ac_calc.n_V)
        if bool(np.any(x_vec[s0:s1] <= v_floor)):
            return False
    if calc.dc_calc is not None and calc.dc_size > 0 and calc.dc_calc.N > 0:
        d0 = int(calc.ac_size)
        d1 = d0 + int(calc.dc_calc.N)
        if bool(np.any(x_vec[d0:d1] <= v_floor)):
            return False
    for name, f_calc in calc.fluid_calcs.items():
        if f_calc.total_vars == 0:
            continue
        sl = calc.fluid_state_slices[name]
        n_free = int(f_calc.network.free_node_pos.size)
        if n_free > 0:
            pots = x_vec[sl.start : sl.start + n_free]
            if bool(np.any(pots <= 0.0)):
                return False
    if calc._has_dcdc_loss_infeasible():
        return False
    return True


def _is_me_converged(
    f_vec: np.ndarray,
    tol: float,
    *,
    row_inv_scale: Optional[np.ndarray],
    thermal_kw_mask: np.ndarray,
    fluid_hyd_mask: np.ndarray,
    kw_to_pu_scale: float,
    row_fp_floor: Optional[np.ndarray] = None,
) -> bool:
    """与 HybridPowerFlowCalc 严格同口径的跨量纲多能流物理收敛判据。"""
    if f_vec.size == 0:
        return True
    raw_inf = float(np.linalg.norm(f_vec, np.inf))
    if not np.isfinite(raw_inf):
        return False
    if raw_inf < tol:
        return True
    if row_inv_scale is None or row_inv_scale.size != f_vec.size:
        return False
    has_th = bool(np.any(thermal_kw_mask))
    if has_th:
        th_inf_kw = float(np.linalg.norm(f_vec[thermal_kw_mask], np.inf))
        if th_inf_kw * kw_to_pu_scale >= tol or th_inf_kw > max(tol * 100.0, 1.0e-3):
            return False
        non_th_mask = ~thermal_kw_mask
    else:
        non_th_mask = np.ones(f_vec.size, dtype=bool)
    if np.any(non_th_mask):
        abs_non_th = np.abs(f_vec[non_th_mask])
        if float(np.max(abs_non_th)) >= tol:
            if row_fp_floor is None or row_fp_floor.size != f_vec.size:
                return False
            row_allow = np.maximum(float(tol), row_fp_floor[non_th_mask])
            if bool(np.any(abs_non_th > row_allow)):
                return False
    eq_inf = float(np.linalg.norm(f_vec * row_inv_scale, np.inf))
    return bool(np.isfinite(eq_inf) and eq_inf < tol)


def _compute_row_scaling_and_fp_floor(
    J_mat: csc_matrix,
    x_vec: np.ndarray,
    fluid_hyd_mask: np.ndarray,
    tol: float,
) -> Tuple[np.ndarray, np.ndarray]:
    n_eq = int(J_mat.shape[0])
    if n_eq == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    J_csc = J_mat if getattr(J_mat, "format", None) == "csc" else csc_matrix(J_mat)
    data = np.asarray(J_csc.data, dtype=np.float64)
    indices = J_csc.indices
    j_sq = np.bincount(indices, weights=data * data, minlength=n_eq)
    row_inv = 1.0 / np.maximum(np.sqrt(np.maximum(j_sq, 0.0)), 1.0)
    ulp_unit = 16.0 * float(np.finfo(np.float64).eps)
    hyd_fp_cap = max(float(tol) * 50.0, 5.0e-5)
    fp_vec = np.zeros(n_eq, dtype=np.float64)
    if np.any(fluid_hyd_mask) and J_csc.shape[1] == x_vec.size and data.size > 0:
        x_mag = np.maximum(np.abs(x_vec), 1.0)
        col_counts = np.diff(J_csc.indptr)
        x_nz = np.repeat(x_mag, col_counts)
        cond_r = np.bincount(indices, weights=np.abs(data) * x_nz, minlength=n_eq)
        fp_vec[fluid_hyd_mask] = np.minimum(cond_r[fluid_hyd_mask] * ulp_unit, hyd_fp_cap)
    return row_inv, fp_vec


def _apply_thermal_variable_projection(
    calc,
    x_cand: np.ndarray,
    *,
    v_floor: float = 0.05,
) -> Tuple[bool, np.ndarray]:
    """Golub-Pereyra 块三角热力/蒸汽变量精确线性投影。

    固定当前电侧状态与流体水力流量场后，热网供回水温度、蒸汽比焓与定功率电/气制热出口温度
    方程构成严格线性稀疏子系统；单步稀疏求解即可彻底消除微流双线性乘积 q*T、q*h 引起的过冲。
    """
    th_rows_l = []
    th_cols_l = []
    for s_name, s_calc in calc.fluid_calcs.items():
        if s_calc.total_vars <= s_calc.hydraulic_state_count:
            continue
        if not (getattr(s_calc.network, "steam", False) or getattr(s_calc.network, "thermal", False)):
            continue
        s_sl = calc.fluid_state_slices[s_name]
        e_sl = calc.fluid_eq_slices[s_name]
        n_hyd = int(s_calc.hydraulic_state_count)
        th_cols_l.append(np.arange(s_sl.start + n_hyd, s_sl.stop, dtype=np.int64))
        th_rows_l.append(np.arange(e_sl.start + n_hyd, e_sl.stop, dtype=np.int64))
    for plan in calc.energy_coupling_plans:
        if (plan.electric_heat and plan.coupling.control_type == "P") or (
            plan.gas_heat and plan.coupling.control_type == "FLOW"
        ):
            th_cols_l.append(np.asarray([int(plan.state_col)], dtype=np.int64))
            th_rows_l.append(np.asarray([int(plan.eq_row)], dtype=np.int64))
    if not th_rows_l:
        return False, x_cand

    th_rows = np.concatenate(th_rows_l)
    th_cols = np.concatenate(th_cols_l)
    if th_rows.size != th_cols.size or th_rows.size == 0:
        return False, x_cand

    cand_proj = x_cand.copy()
    try:
        f_full, j_full = calc._build_newton_system(
            cand_proj,
            return_jacobian=True,
            jacobian_format="csr",
            thermal_only_jacobian=True,
        )
        j_csr = j_full if getattr(j_full, "format", None) == "csr" else j_full.tocsr()
        j_sub = j_csr[th_rows][:, th_cols].tocsc()
        # 防止零入流孤立节点导致绝对零行奇异：仅对无穷范数极小的行叠加微小对角正则
        row_abs = np.asarray(np.abs(j_sub).sum(axis=1)).ravel()
        if bool(np.any(row_abs < 1e-14)):
            reg_diag = np.where(row_abs < 1e-14, 1e-12, 0.0)
            j_sub = (j_sub + diags(reg_diag, format="csc")).tocsc()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", MatrixRankWarning)
            d_th = np.asarray(spsolve(j_sub, f_full[th_rows]), dtype=np.float64)
        if not np.all(np.isfinite(d_th)):
            return False, x_cand
        cand_proj[th_cols] -= d_th
        cand_proj = _project_multi_energy_state(calc, cand_proj, v_floor=v_floor)
        return True, cand_proj
    except Exception:
        return False, x_cand


# =============================================================================
# 3. 关键一：多能分域物理线性预热初值（电 + 流体水力 + 热/蒸汽线性投影）
# =============================================================================

def _warm_start_fluid_hydraulics(f_calc, x_sub: np.ndarray, n_sweeps: int = 2) -> np.ndarray:
    """对单个流体子网执行光滑等效线性电导势场预热，快速建立物理压力梯度与流向。"""
    net = f_calc.network
    n_free = int(net.free_node_pos.size)
    if n_free == 0 or f_calc.hydraulic_state_count == 0:
        return x_sub.copy()

    out = x_sub.copy()
    min_pot = float(f_calc._minimum_potential())
    n_nodes = len(net.nodes)
    fixed_pos = net.fixed_node_pos
    free_pos = net.free_node_pos
    passive = net.passive_edge_pos

    # 仅在存在无源管道且无复杂非对称压比环冲突时执行光滑等价拉普拉斯预热
    if passive.size == 0 or fixed_pos.size == 0:
        return out

    pot = net.initial_potential().copy()
    pot[free_pos] = np.maximum(out[:n_free], min_pot)
    ref_pot = float(np.median(pot[fixed_pos])) if fixed_pos.size else 1.0
    ref_pot = max(ref_pot, min_pot * 10.0)

    # 先按等效线性阻力做 2 轮阻尼 Picard 预热，使平启动/错乱初值立即确立正确压降方向
    # 对无源管：q = K * sign(dPi) * sqrt(|dPi|) ≈ G_eff * dPi, G_eff = K / sqrt(max(|dPi|, d_scale))
    net_inj = np.asarray(net.fixed_injection - net.demand, dtype=np.float64).copy()
    # 计入已知调节支路初值流量
    if net.regulated_edge_pos.size:
        reg_flows = out[n_free : f_calc.base_pressure_source_group_flow]
        for k_loc, ep in enumerate(net.regulated_edge_pos.tolist()):
            net_inj[int(net.edge_i[ep])] -= float(reg_flows[k_loc])
            net_inj[int(net.edge_j[ep])] += float(reg_flows[k_loc])

    pi_arr = net.edge_i[passive]
    pj_arr = net.edge_j[passive]
    k_arr = np.maximum(np.asarray(net.edge_conductance[passive], dtype=np.float64), 1e-8)
    d_scale = max(0.05 * ref_pot, 1e-4)

    for sw in range(max(1, int(n_sweeps))):
        d_pi = pot[pi_arr] - pot[pj_arr]
        g_eff = k_arr / np.sqrt(np.maximum(np.abs(d_pi), d_scale if sw == 0 else 0.02 * d_scale))
        rows = np.concatenate((pi_arr, pj_arr, pi_arr, pj_arr))
        cols = np.concatenate((pi_arr, pj_arr, pj_arr, pi_arr))
        vals = np.concatenate((g_eff, g_eff, -g_eff, -g_eff))
        L_full = csc_matrix((vals, (rows, cols)), shape=(n_nodes, n_nodes))
        # 对角微正锚防止孤立子块奇异
        L_ff = L_full[free_pos][:, free_pos] + speye(n_free, format="csc") * (1e-9 * float(np.median(g_eff)))
        rhs = net_inj[free_pos] - L_full[free_pos][:, fixed_pos] @ pot[fixed_pos]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", MatrixRankWarning)
                pot_new = np.asarray(spsolve(L_ff, rhs), dtype=np.float64)
            if np.all(np.isfinite(pot_new)):
                # 限幅并阻尼混合，防止过低压降导致非物理负压方
                pot_clamped = np.clip(pot_new, max(min_pot * 10.0, 0.08 * ref_pot), 2.2 * ref_pot)
                pot[free_pos] = 0.70 * pot_clamped + 0.30 * pot[free_pos]
        except Exception:
            break

    out[:n_free] = pot[free_pos]
    # 紧接最多 3 步局部阻尼水力牛顿预热（含压缩机/调压阀等调节支路），在 <1 ms 内快速对齐压比与流向
    hyd_x = out[: f_calc.hydraulic_state_count].copy()
    for _hi in range(3):
        try:
            r_h, j_h, _, _ = f_calc._hydraulic_residual_and_jacobian(hyd_x, return_jacobian=True)
            n_h = float(np.linalg.norm(r_h, np.inf)) if r_h.size else 0.0
            l2_h = float(np.linalg.norm(r_h)) if r_h.size else 0.0
            if not np.isfinite(n_h) or n_h < 1e-7:
                break
            j_h_csc = j_h if isinstance(j_h, csc_matrix) else csc_matrix(j_h)
            j_eq_h, dr_h, dc_h, _, _ = ruiz_equilibrate_csc(j_h_csc, num_iters=2)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", MatrixRankWarning)
                dx_h = dc_h * np.asarray(spsolve(j_eq_h, -(dr_h * r_h)), dtype=np.float64)
            if not np.all(np.isfinite(dx_h)):
                break
            alp_h = 1.0
            step_ok = False
            for _ls_h in range(8):
                cand_h = hyd_x + alp_h * dx_h
                cand_h[:n_free] = np.maximum(cand_h[:n_free], min_pot)
                r_c = f_calc._hydraulic_residual_and_jacobian(cand_h, return_jacobian=False)[0]
                if np.all(np.isfinite(r_c)) and (
                    float(np.linalg.norm(r_c)) < l2_h or float(np.linalg.norm(r_c, np.inf)) < n_h
                ):
                    hyd_x = cand_h
                    step_ok = True
                    break
                alp_h *= 0.5
            if not step_ok:
                break
        except Exception:
            break
    out[: f_calc.hydraulic_state_count] = hyd_x
    return out


def _has_poor_me_init(calc, x_vec: np.ndarray) -> bool:
    """快速检测多能流给定初值是否落入恶劣非物理或深度扰动区间。"""
    if not np.all(np.isfinite(x_vec)):
        return True
    if calc.ac_calc is not None and calc.ac_size > 0:
        n_th = int(calc.ac_calc.n_theta)
        n_v = int(calc.ac_calc.n_V)
        if n_th > 0 and bool(np.any(np.abs(x_vec[:n_th]) > 0.35)):
            return True
        if n_v > 0:
            v_ac = x_vec[n_th : n_th + n_v]
            if bool(np.any(v_ac < 0.78)) or bool(np.any(v_ac > 1.22)):
                return True
    if calc.dc_calc is not None and calc.dc_size > 0 and calc.dc_calc.N > 0:
        v_dc = x_vec[int(calc.ac_size) : int(calc.ac_size) + int(calc.dc_calc.N)]
        if bool(np.any(v_dc < 0.75)) or bool(np.any(v_dc > 1.25)):
            return True
    for name, f_calc in calc.fluid_calcs.items():
        if f_calc.total_vars == 0:
            continue
        sl = calc.fluid_state_slices[name]
        net = f_calc.network
        n_free = int(net.free_node_pos.size)
        if n_free > 0 and net.fixed_node_pos.size > 0:
            ref_pot = float(np.median(net.initial_potential()[net.fixed_node_pos]))
            if ref_pot > 1e-6:
                pots = x_vec[sl.start : sl.start + n_free]
                if bool(np.any(pots < 0.72 * ref_pot)) or bool(np.any(pots > 1.8 * ref_pot)):
                    return True
        if getattr(net, "thermal", False) and sl.stop > sl.start + int(f_calc.base_temperature):
            t_cur = x_vec[sl.start + int(f_calc.base_temperature) : sl.stop]
            t_def = calc.x[sl.start + int(f_calc.base_temperature) : sl.stop]
            if t_cur.size and float(np.max(np.abs(t_cur - t_def))) > 15.0:
                return True
        if getattr(net, "steam", False) and sl.stop > sl.start + int(f_calc.base_enthalpy):
            h_cur = x_vec[sl.start + int(f_calc.base_enthalpy) : sl.stop]
            h_def = calc.x[sl.start + int(f_calc.base_enthalpy) : sl.stop]
            if h_cur.size and float(np.max(np.abs(h_cur - h_def))) > 150.0:
                return True
    return False


def compute_multi_energy_physical_warm_start(
    calc,
    x_init: Optional[np.ndarray],
    *,
    v_floor: float = 0.05,
    ignore_input_noise: bool = True,
) -> np.ndarray:
    """生成多能流全物理域协同预热初值（电侧复导纳/直流 + 流体光滑势场 + 热/蒸汽线性投影）。

    当 ignore_input_noise=True 且检测到输入初值偏离正常物理区间时，自动以网络标称物理基态
    calc.x 为起点构造无记忆物理预热初值，彻底免疫恶劣初值对耦合变量与调节支路流量的污染。
    """
    x_in = np.asarray(calc.x if x_init is None else x_init, dtype=np.float64).copy()
    if ignore_input_noise and (x_init is None or _has_poor_me_init(calc, x_in)):
        x_warm = np.asarray(calc.x, dtype=np.float64).copy()
    else:
        x_warm = x_in

    # 1) 电侧物理预热（在物理合理区间内对比复导纳预热、物理平启动与基态，择优取残差最小者）
    if calc.ac_calc is not None and calc.ac_size > 0:
        ac_sz = int(calc.ac_size)
        n_th = int(calc.ac_calc.n_theta)
        n_v = int(calc.ac_calc.n_V)
        cand_ac_list = []
        x_base_ac = x_warm[:ac_sz].copy()
        if n_v == 0 or (bool(np.all(x_base_ac[n_th : n_th + n_v] >= 0.72)) and bool(np.all(np.abs(x_base_ac[:n_th]) <= 0.5))):
            cand_ac_list.append(x_base_ac)
        # 物理平启动候选（theta=0, V=1.0）
        x_ac_flat = np.zeros(ac_sz, dtype=np.float64)
        if n_v > 0:
            x_ac_flat[n_th : n_th + n_v] = 1.0
        cand_ac_list.append(x_ac_flat)
        try:
            x_ac_w = compute_complex_admittance_warm_start(calc.ac_calc, n_sweeps=3)
            if x_ac_w is not None and x_ac_w.size == ac_sz and np.all(np.isfinite(x_ac_w)):
                cand_ac_list.append(x_ac_w)
        except Exception:
            pass
        best_ac_x = cand_ac_list[0]
        best_ac_n = np.inf
        for cand_ac in cand_ac_list:
            try:
                f_ac = calc.ac_calc.get_f(cand_ac)
                n_ac = float(np.linalg.norm(f_ac, np.inf)) if f_ac.size else 0.0
                if np.isfinite(n_ac) and n_ac < best_ac_n:
                    best_ac_n = n_ac
                    best_ac_x = cand_ac
            except Exception:
                pass
        x_warm[:ac_sz] = best_ac_x
    if calc.dc_calc is not None and calc.dc_size > 0:
        d0 = int(calc.ac_size)
        d1 = d0 + int(calc.dc_calc.N)
        if d1 <= x_warm.size:
            x_warm[d0:d1] = np.clip(x_warm[d0:d1], 0.85, 1.15)

    # 2) 各流体子网水力光滑势场 + 3 步局部阻尼水力预热
    for name, f_calc in calc.fluid_calcs.items():
        if f_calc.total_vars == 0:
            continue
        sl = calc.fluid_state_slices[name]
        x_sub = x_warm[sl].copy()
        try:
            x_sub_w = _warm_start_fluid_hydraulics(f_calc, x_sub, n_sweeps=2)
            r_old = f_calc._hydraulic_residual_and_jacobian(x_sub[: f_calc.hydraulic_state_count], return_jacobian=False)[0]
            r_new = f_calc._hydraulic_residual_and_jacobian(x_sub_w[: f_calc.hydraulic_state_count], return_jacobian=False)[0]
            n_old = float(np.linalg.norm(r_old, np.inf)) if r_old.size else 0.0
            n_new = float(np.linalg.norm(r_new, np.inf)) if r_new.size else 0.0
            if np.isfinite(n_new) and n_new < 0.95 * n_old:
                x_warm[sl] = x_sub_w
        except Exception:
            pass

    x_warm = _project_multi_energy_state(calc, x_warm, v_floor=v_floor)

    # 3) 热网/蒸汽传输方程严格线性：1 步 Golub-Pereyra 精确变量投影直接对齐全网温度/比焓初值
    vp_ok, x_vp = _apply_thermal_variable_projection(calc, x_warm, v_floor=v_floor)
    if vp_ok and np.all(np.isfinite(x_vp)):
        x_warm = x_vp

    return x_warm


# =============================================================================
# 4. 柱石 II：ME-ESPR-Newton 高可靠极速求解器
# =============================================================================

def _local_fluid_hydraulic_refine(
    calc,
    x_vec: np.ndarray,
    F_full: np.ndarray,
    fn: str,
    *,
    max_steps: int = 8,
) -> Tuple[np.ndarray, bool]:
    """异步慢收敛流体子域局部水力精修（冻结当前跨能域耦合注入偏移 delta_cpl）。

    当多能流系统整体进入近解邻域（其余电/热子域残差已显著收缩）、仅个别非热力流体子域
    （气/水/氢）因局部压方平方根曲率残留非线性失配时，冻结外部耦合偏移并就地对该流体子域
    执行若干步极轻水力牛顿校正（免除全网热力与电网重复装配），随后返回全网联合牛顿收口。
    """
    fc = calc.fluid_calcs[fn]
    sl_s = calc.fluid_state_slices[fn]
    sl_e = calc.fluid_eq_slices[fn]
    n_hyd = int(fc.hydraulic_state_count)
    if n_hyd <= 0:
        return x_vec, False
    hyd_x = x_vec[sl_s.start : sl_s.start + n_hyd].copy()
    r_h0, j_h0, _, _ = fc._hydraulic_residual_and_jacobian(hyd_x, return_jacobian=True)
    if r_h0.size != n_hyd:
        return x_vec, False
    delta_cpl = np.asarray(F_full[sl_e.start : sl_e.start + n_hyd], dtype=np.float64) - np.asarray(r_h0, dtype=np.float64)
    n_free = int(fc.network.free_node_pos.size)
    min_pot = float(fc._minimum_potential())
    moved = False
    r_eff = np.asarray(r_h0, dtype=np.float64) + delta_cpl
    j_h = j_h0
    for st in range(max_steps):
        if st > 0:
            r_h, j_h, _, _ = fc._hydraulic_residual_and_jacobian(hyd_x, return_jacobian=True)
            r_eff = np.asarray(r_h, dtype=np.float64) + delta_cpl
        n_h = float(np.linalg.norm(r_eff, np.inf))
        if not np.isfinite(n_h) or n_h < 1.0e-9:
            break
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", MatrixRankWarning)
                dx_h = np.asarray(spsolve(j_h.tocsc(), -r_eff), dtype=np.float64)
        except Exception:
            break
        if not np.all(np.isfinite(dx_h)):
            break
        l2_h = float(np.linalg.norm(r_eff))
        alp_h = 1.0
        ok_h = False
        for _ls in range(6):
            ch = hyd_x + alp_h * dx_h
            if n_free > 0:
                ch[:n_free] = np.maximum(ch[:n_free], min_pot)
            rc = np.asarray(fc._hydraulic_residual_and_jacobian(ch, return_jacobian=False)[0], dtype=np.float64) + delta_cpl
            if np.all(np.isfinite(rc)) and float(np.linalg.norm(rc)) < l2_h:
                hyd_x = ch
                ok_h = True
                moved = True
                break
            alp_h *= 0.5
        if not ok_h:
            break
    if not moved:
        return x_vec, False
    out = x_vec.copy()
    out[sl_s.start : sl_s.start + n_hyd] = hyd_x
    return out, True


def _run_me_equilibrated_stride_nr(
    calc,
    x0: np.ndarray,
    cfg: MEESPRConfig,
    *,
    max_iter: Optional[int] = None,
) -> Tuple[bool, np.ndarray, np.ndarray, float, float, int, int, int, int, str]:
    """多能流阶段一：Ruiz 跨量纲均衡 + 非单调大踏步 + 热力投影 + Shamanskii 复用 + 近解 2 步二次精修。"""
    x = _project_multi_energy_state(calc, x0, v_floor=cfg.electric_v_floor)
    n = x.size
    lim = int(cfg.max_iter_damped if max_iter is None else max_iter)
    ac_v_idx, ac_a_idx, thermal_kw_mask, fluid_hyd_mask = _build_masks(calc)
    kw_to_pu = _get_kw_to_pu_scale(calc)

    F_cur, J_cur = calc._build_newton_system(x, return_jacobian=True, jacobian_format="csc")
    F_cur = np.asarray(F_cur, dtype=np.float64).copy()
    row_inv, fp_floor = _compute_row_scaling_and_fp_floor(J_cur, x, fluid_hyd_mask, cfg.tol)

    n_fac = 0
    n_vp = 0
    n_polish = 0
    iters = 0
    stall_cnt = 0

    eq_f = F_cur * row_inv
    C_zh = 0.5 * float(np.dot(eq_f, eq_f))
    Q_zh = 1.0
    polish_used = 0
    has_thermal = any(
        getattr(c.network, "steam", False) or getattr(c.network, "thermal", False)
        for c in calc.fluid_calcs.values()
    )
    permc = "MMD_AT_PLUS_A" if n >= 3000 else "COLAMD"
    last_lu = None
    last_dr = None
    last_dc = None
    last_scaled = False
    last_async_it = -10
    non_thermal_fluids = [
        fn for fn, fc in calc.fluid_calcs.items()
        if not (getattr(fc.network, "thermal", False) or getattr(fc.network, "steam", False))
        and int(fc.hydraulic_state_count) > 0
    ]

    for it in range(lim):
        iters = it + 1
        raw_inf = float(np.linalg.norm(F_cur, np.inf)) if n else 0.0
        eq_inf = float(np.linalg.norm(F_cur * row_inv, np.inf)) if n else 0.0

        if _is_me_converged(
            F_cur,
            cfg.tol,
            row_inv_scale=row_inv,
            thermal_kw_mask=thermal_kw_mask,
            fluid_hyd_mask=fluid_hyd_mask,
            kw_to_pu_scale=kw_to_pu,
            row_fp_floor=fp_floor,
        ) and _check_multi_energy_physical_valid(calc, x, v_floor=cfg.electric_v_floor):
            return True, x, F_cur, raw_inf, eq_inf, iters - 1, n_fac, n_vp, n_polish, "ok"

        # ---------- 异步慢收敛流体子域局部水力精修（仅精修单一主导残差非热力流体子域） ----------
        if (
            cfg.use_shamanskii
            and non_thermal_fluids
            and it >= 3
            and (it - last_async_it) >= 3
            and 1.0e-8 < eq_inf < 2.0e-3
        ):
            f_eq_abs = np.abs(F_cur * row_inv)
            best_fn = None
            best_dom_eq = 0.0
            for fn in non_thermal_fluids:
                sl_e = calc.fluid_eq_slices[fn]
                n_hyd = int(calc.fluid_calcs[fn].hydraulic_state_count)
                dom_eq = float(np.max(f_eq_abs[sl_e.start : sl_e.start + n_hyd]))
                if dom_eq > best_dom_eq:
                    best_dom_eq = dom_eq
                    best_fn = fn
            if best_fn is not None and best_dom_eq > max(1.0e-7, 0.55 * eq_inf):
                cand_a, mv = _local_fluid_hydraulic_refine(calc, x, F_cur, best_fn, max_steps=5)
                if mv:
                    F_a, J_a = calc._build_newton_system(cand_a, return_jacobian=True, jacobian_format="csc")
                    F_a = np.asarray(F_a, dtype=np.float64).copy()
                    if float(np.linalg.norm(F_a * row_inv)) < 0.72 * float(np.linalg.norm(F_cur * row_inv)):
                        x, F_cur, J_cur = cand_a, F_a, J_a
                        row_inv, fp_floor = _compute_row_scaling_and_fp_floor(J_cur, x, fluid_hyd_mask, cfg.tol)
                        last_async_it = it
                        last_lu = None
                        raw_inf = float(np.linalg.norm(F_cur, np.inf))
                        eq_inf = float(np.linalg.norm(F_cur * row_inv, np.inf))
                        if _is_me_converged(
                            F_cur, cfg.tol, row_inv_scale=row_inv,
                            thermal_kw_mask=thermal_kw_mask, fluid_hyd_mask=fluid_hyd_mask,
                            kw_to_pu_scale=kw_to_pu, row_fp_floor=fp_floor,
                        ) and _check_multi_energy_physical_valid(calc, x, v_floor=cfg.electric_v_floor):
                            return True, x, F_cur, raw_inf, eq_inf, iters, n_fac, n_vp, n_polish, "ok"

        # ---------- 近解区零分解 Shamanskii 优先尝试（免除大网末步重复全网装配与 LU） ----------
        if (
            cfg.use_shamanskii
            and J_cur is None
            and last_lu is not None
            and eq_inf < cfg.polish_threshold
            and raw_inf < max(cfg.polish_threshold * 1e4, 1.0)
        ):
            try:
                rhs_re = -(last_dr * F_cur) if last_scaled else -F_cur
                dx_re = last_lu.solve(rhs_re)
                if last_scaled:
                    dx_re = last_dc * dx_re
                if np.all(np.isfinite(dx_re)):
                    x_re = _project_multi_energy_state(calc, x + dx_re, v_floor=cfg.electric_v_floor)
                    F_re, _ = calc._build_newton_system(x_re, return_jacobian=False)
                    F_re = np.asarray(F_re, dtype=np.float64).copy()
                    eq_re = float(np.linalg.norm(F_re * row_inv, np.inf))
                    if _is_me_converged(
                        F_re, cfg.tol, row_inv_scale=row_inv,
                        thermal_kw_mask=thermal_kw_mask, fluid_hyd_mask=fluid_hyd_mask,
                        kw_to_pu_scale=kw_to_pu, row_fp_floor=fp_floor,
                    ) and _check_multi_energy_physical_valid(calc, x_re, v_floor=cfg.electric_v_floor):
                        return True, x_re, F_re, float(np.linalg.norm(F_re, np.inf)), eq_re, iters, n_fac, n_vp, n_polish, "ok"
                    if np.isfinite(eq_re) and eq_re < 0.35 * eq_inf:
                        x, F_cur, J_cur = x_re, F_re, None
                        phi_re = 0.5 * float(np.dot(F_cur * row_inv, F_cur * row_inv))
                        Q_zh = cfg.zhang_hager_eta * Q_zh + 1.0
                        C_zh = (cfg.zhang_hager_eta * (Q_zh - 1.0) * C_zh + phi_re) / Q_zh
                        continue
            except Exception:
                pass
            last_lu = None

        if J_cur is None:
            _, J_cur = calc._build_newton_system(x, return_jacobian=True, jacobian_format="csc")
            row_inv, fp_floor = _compute_row_scaling_and_fp_floor(J_cur, x, fluid_hyd_mask, cfg.tol)

        J_csc = J_cur if isinstance(J_cur, csc_matrix) else csc_matrix(J_cur)
        if cfg.use_ruiz:
            J_eq, dr, dc, _, _ = ruiz_equilibrate_csc(
                J_csc, num_iters=min(int(cfg.ruiz_sweeps), 2), skip_threshold=1.0e3
            )
            is_scaled = J_eq is not J_csc
        else:
            dr = None
            dc = None
            J_eq = J_csc
            is_scaled = False

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", MatrixRankWarning)
                lu = splu(J_eq, permc_spec=permc)
                n_fac += 1
                rhs_s = -(dr * F_cur) if is_scaled else -F_cur
                dx_eq = lu.solve(rhs_s)
        except Exception:
            return False, x, F_cur, raw_inf, eq_inf, iters, n_fac, n_vp, n_polish, "singular_lu"

        dx = (dc * dx_eq) if is_scaled else dx_eq
        if not np.all(np.isfinite(dx)):
            return False, x, F_cur, raw_inf, eq_inf, iters, n_fac, n_vp, n_polish, "nonfinite_step"
        last_lu, last_dr, last_dc, last_scaled = lu, dr, dc, is_scaled

        # ---------- 近解区：无回溯纯牛顿二次修正（若未达标则把首试残差带入线搜索，避免重复求 F） ----------
        in_polish_basin = bool(
            eq_inf < cfg.polish_threshold
            and raw_inf < max(cfg.polish_threshold * 1e4, 1.0)
            and polish_used < cfg.max_polish_steps
        )
        pol_tried_full = False
        pol_cand = None
        pol_F = None
        pol_phi = np.inf
        if in_polish_basin:
            x_pol = _project_multi_energy_state(calc, x + dx, v_floor=cfg.electric_v_floor)
            F_pol, _ = calc._build_newton_system(x_pol, return_jacobian=False)
            F_pol = np.asarray(F_pol, dtype=np.float64).copy()
            eq_pol = float(np.linalg.norm(F_pol * row_inv, np.inf))
            phi_pol = 0.5 * float(np.dot(F_pol * row_inv, F_pol * row_inv))
            phi_cur_chk = 0.5 * float(np.dot(F_cur * row_inv, F_cur * row_inv))
            pol_tried_full, pol_cand, pol_F, pol_phi = True, x_pol, F_pol, phi_pol
            if np.isfinite(eq_pol) and (
                (eq_pol < 0.55 * eq_inf and phi_pol < phi_cur_chk)
                or _is_me_converged(
                    F_pol, cfg.tol, row_inv_scale=row_inv,
                    thermal_kw_mask=thermal_kw_mask, fluid_hyd_mask=fluid_hyd_mask,
                    kw_to_pu_scale=kw_to_pu, row_fp_floor=fp_floor,
                )
            ):
                x = x_pol
                F_cur = F_pol
                J_cur = None
                n_polish += 1
                polish_used += 1
                if _is_me_converged(
                    F_cur, cfg.tol, row_inv_scale=row_inv,
                    thermal_kw_mask=thermal_kw_mask, fluid_hyd_mask=fluid_hyd_mask,
                    kw_to_pu_scale=kw_to_pu, row_fp_floor=fp_floor,
                ) and _check_multi_energy_physical_valid(calc, x, v_floor=cfg.electric_v_floor):
                    return True, x, F_cur, float(np.linalg.norm(F_cur, np.inf)), eq_pol, iters, n_fac, n_vp, n_polish, "ok"
                phi_new = 0.5 * float(np.dot(F_cur * row_inv, F_cur * row_inv))
                Q_zh = cfg.zhang_hager_eta * Q_zh + 1.0
                C_zh = (cfg.zhang_hager_eta * (Q_zh - 1.0) * C_zh + phi_new) / Q_zh
                continue

        # ---------- 远解区：物理正界护栏 + Zhang-Hager 非单调大踏步 ----------
        alpha_cap = 1.0
        if ac_v_idx.size and not calc.fluid_calcs:
            vc = x[ac_v_idx]
            dv = dx[ac_v_idx]
            cr = (vc > cfg.electric_v_floor) & ((vc + dv) <= cfg.electric_v_floor) & (dv < 0.0)
            if np.any(cr):
                alpha_cap = min(alpha_cap, float(np.clip(0.85 * np.min((vc[cr] - cfg.electric_v_floor) / (-dv[cr])), 1e-6, 1.0)))
        if ac_a_idx.size and not calc.fluid_calcs:
            max_da = float(np.max(np.abs(dx[ac_a_idx])))
            if max_da > cfg.max_angle_step:
                alpha_cap = min(alpha_cap, cfg.max_angle_step / max_da)

        phi_cur = 0.5 * float(np.dot(F_cur * row_inv, F_cur * row_inv))
        if cfg.use_nonmonotone:
            C_zh = float(np.clip(C_zh, phi_cur, 1.45 * phi_cur))
        accepted = False
        alpha = alpha_cap
        x_next = x
        F_next = F_cur
        phi_next = phi_cur

        for ls_i in range(12):
            ref_phi = (
                (phi_cur if ls_i <= 3 else C_zh)
                if cfg.use_nonmonotone
                else phi_cur
            )
            if ls_i == 0 and pol_tried_full and alpha >= 0.999:
                cand, cand_F, cand_phi = pol_cand, pol_F, pol_phi
            else:
                cand = _project_multi_energy_state(calc, x + alpha * dx, v_floor=cfg.electric_v_floor)
                cand_F, _ = calc._build_newton_system(cand, return_jacobian=False)
                cand_F = np.asarray(cand_F, dtype=np.float64).copy()
                cand_eq = cand_F * row_inv
                cand_phi = 0.5 * float(np.dot(cand_eq, cand_eq))
            if np.isfinite(cand_phi) and (
                cand_phi < ref_phi
                or _is_me_converged(
                    cand_F, cfg.tol, row_inv_scale=row_inv,
                    thermal_kw_mask=thermal_kw_mask, fluid_hyd_mask=fluid_hyd_mask,
                    kw_to_pu_scale=kw_to_pu, row_fp_floor=fp_floor,
                )
            ):
                x_next, F_next, phi_next = cand, cand_F, cand_phi
                accepted = True
                break

            # 双线性热力/蒸汽确实遇回溯阻滞（ls_i in (2, 3)）时按需触发 Golub-Pereyra 精确变量投影
            if cfg.use_thermal_vp and has_thermal and ls_i in (2, 3):
                vp_ok, cand_vp = _apply_thermal_variable_projection(calc, cand, v_floor=cfg.electric_v_floor)
                if vp_ok:
                    n_vp += 1
                    vp_F, _ = calc._build_newton_system(cand_vp, return_jacobian=False)
                    vp_F = np.asarray(vp_F, dtype=np.float64).copy()
                    vp_eq = vp_F * row_inv
                    vp_phi = 0.5 * float(np.dot(vp_eq, vp_eq))
                    if np.isfinite(vp_phi) and vp_phi < cand_phi and vp_phi <= ref_phi * (1.0 - 1e-4 * alpha):
                        x_next, F_next, phi_next = cand_vp, vp_F, vp_phi
                        accepted = True
                        break
            alpha *= 0.5

        if not accepted:
            return False, x, F_cur, raw_inf, eq_inf, iters, n_fac, n_vp, n_polish, "line_search_stall"

        eq_next_inf = float(np.linalg.norm(F_next * row_inv, np.inf))
        rel_drop = (eq_inf - eq_next_inf) / max(eq_inf, 1e-16)
        x = x_next
        F_cur = F_next
        J_cur = None
        Q_zh = cfg.zhang_hager_eta * Q_zh + 1.0
        C_zh = (cfg.zhang_hager_eta * (Q_zh - 1.0) * C_zh + phi_next) / Q_zh

        if _is_me_converged(
            F_cur, cfg.tol, row_inv_scale=row_inv,
            thermal_kw_mask=thermal_kw_mask, fluid_hyd_mask=fluid_hyd_mask,
            kw_to_pu_scale=kw_to_pu, row_fp_floor=fp_floor,
        ) and _check_multi_energy_physical_valid(calc, x, v_floor=cfg.electric_v_floor):
            return True, x, F_cur, float(np.linalg.norm(F_cur, np.inf)), eq_next_inf, iters, n_fac, n_vp, n_polish, "ok"

        if rel_drop < 1e-3 and phi_next > 0.995 * phi_cur:
            stall_cnt += 1
            if stall_cnt >= 5:
                return False, x, F_cur, float(np.linalg.norm(F_cur, np.inf)), eq_next_inf, iters, n_fac, n_vp, n_polish, "stalled"
        else:
            stall_cnt = 0

        # ---------- 满步显著收缩进入近解收敛盆地时复用 LU 执行最多 2 步 Shamanskii 零分解追步 ----------
        if (
            cfg.use_shamanskii
            and alpha >= 0.90 * alpha_cap
            and eq_next_inf < 5.0e-3
            and eq_next_inf >= cfg.tol
        ):
            cur_sub_eq = eq_next_inf
            for _sub in range(cfg.max_shamanskii_substeps):
                if cur_sub_eq < cfg.tol:
                    break
                try:
                    rhs_sub = -(dr * F_cur) if is_scaled else -F_cur
                    dx_s = lu.solve(rhs_sub)
                    if is_scaled:
                        dx_s = dc * dx_s
                except Exception:
                    break
                if not np.all(np.isfinite(dx_s)):
                    break
                cand_s = _project_multi_energy_state(calc, x + dx_s, v_floor=cfg.electric_v_floor)
                cand_s_F, _ = calc._build_newton_system(cand_s, return_jacobian=False)
                cand_s_F = np.asarray(cand_s_F, dtype=np.float64).copy()
                cand_s_eq = float(np.linalg.norm(cand_s_F * row_inv, np.inf))
                if _is_me_converged(
                    cand_s_F, cfg.tol, row_inv_scale=row_inv,
                    thermal_kw_mask=thermal_kw_mask, fluid_hyd_mask=fluid_hyd_mask,
                    kw_to_pu_scale=kw_to_pu, row_fp_floor=fp_floor,
                ) and _check_multi_energy_physical_valid(calc, cand_s, v_floor=cfg.electric_v_floor):
                    return True, cand_s, cand_s_F, float(np.linalg.norm(cand_s_F, np.inf)), cand_s_eq, iters, n_fac, n_vp, n_polish, "ok"
                if np.isfinite(cand_s_eq) and cand_s_eq < 0.80 * cur_sub_eq:
                    x = cand_s
                    F_cur = cand_s_F
                    cur_sub_eq = cand_s_eq
                    phi_s = 0.5 * float(np.dot(F_cur * row_inv, F_cur * row_inv))
                    Q_zh = cfg.zhang_hager_eta * Q_zh + 1.0
                    C_zh = (cfg.zhang_hager_eta * (Q_zh - 1.0) * C_zh + phi_s) / Q_zh
                else:
                    last_lu = None
                    break

    raw_inf = float(np.linalg.norm(F_cur, np.inf)) if n else 0.0
    eq_inf = float(np.linalg.norm(F_cur * row_inv, np.inf)) if n else 0.0
    ok_end = _is_me_converged(
        F_cur, cfg.tol, row_inv_scale=row_inv,
        thermal_kw_mask=thermal_kw_mask, fluid_hyd_mask=fluid_hyd_mask,
        kw_to_pu_scale=kw_to_pu, row_fp_floor=fp_floor,
    ) and _check_multi_energy_physical_valid(calc, x, v_floor=cfg.electric_v_floor)
    return ok_end, x, F_cur, raw_inf, eq_inf, iters, n_fac, n_vp, n_polish, ("ok" if ok_end else "max_iter")


def _run_me_sqd_augmented_lm(
    calc,
    x0: np.ndarray,
    cfg: MEESPRConfig,
    *,
    max_iter: Optional[int] = None,
    stop_on_stationary: bool = False,
) -> Tuple[bool, np.ndarray, np.ndarray, float, float, int, int, int, float, np.ndarray, str]:
    """多能流阶段二：免 J^T J 条件数平方化 SQD 增广 LM + 零分解 SOC + 驻点检测。

    返回：(converged, x, F, raw_inf, eq_inf, iters, facs, soc_cnt, gamma_stat, dr_last, reason)
    """
    x = _project_multi_energy_state(calc, x0, v_floor=cfg.electric_v_floor)
    n = x.size
    lim = int(cfg.max_iter_sqd_lm if max_iter is None else max_iter)
    _, _, thermal_kw_mask, fluid_hyd_mask = _build_masks(calc)
    kw_to_pu = _get_kw_to_pu_scale(calc)

    F_cur, J_cur = calc._build_newton_system(x, return_jacobian=True, jacobian_format="csc")
    F_cur = np.asarray(F_cur, dtype=np.float64).copy()
    row_inv, fp_floor = _compute_row_scaling_and_fp_floor(J_cur, x, fluid_hyd_mask, cfg.tol)

    sqd_solver = SquareFreeAugmentedSolver(use_mkl=cfg.prefer_mkl_pardiso)
    mu = float(cfg.lm_mu_init)
    nu = 2.0
    n_fac = 0
    n_soc = 0
    iters = 0
    stagnation_steps = 0
    gamma_stat = 1.0
    dr_last = row_inv.copy()

    try:
        for it in range(lim):
            iters = it + 1
            raw_inf = float(np.linalg.norm(F_cur, np.inf)) if n else 0.0
            eq_inf = float(np.linalg.norm(F_cur * row_inv, np.inf)) if n else 0.0

            if _is_me_converged(
                F_cur, cfg.tol, row_inv_scale=row_inv,
                thermal_kw_mask=thermal_kw_mask, fluid_hyd_mask=fluid_hyd_mask,
                kw_to_pu_scale=kw_to_pu, row_fp_floor=fp_floor,
            ) and _check_multi_energy_physical_valid(calc, x, v_floor=cfg.electric_v_floor):
                return True, x, F_cur, raw_inf, eq_inf, iters - 1, n_fac, n_soc, 0.0, dr_last, "ok"

            if J_cur is None:
                _, J_cur = calc._build_newton_system(x, return_jacobian=True, jacobian_format="csc")
                row_inv, fp_floor = _compute_row_scaling_and_fp_floor(J_cur, x, fluid_hyd_mask, cfg.tol)

            J_csc = J_cur if isinstance(J_cur, csc_matrix) else csc_matrix(J_cur)
            J_eq, dr, dc, _, _ = ruiz_equilibrate_csc(J_csc, num_iters=cfg.ruiz_sweeps)
            sqd_solver.update_jacobian(J_eq)
            dr_last = dr
            f_eq = dr * F_cur
            phi_cur = 0.5 * float(np.dot(f_eq, f_eq))
            g_eq = np.asarray(J_eq.T @ f_eq, dtype=np.float64)
            f_eq_n2 = float(np.linalg.norm(f_eq))
            g_eq_n2 = float(np.linalg.norm(g_eq))
            j_fro = float(np.sqrt(np.sum(J_eq.data * J_eq.data))) if J_eq.nnz else 1.0
            gamma_stat = g_eq_n2 / max(j_fro * f_eq_n2 / max(np.sqrt(float(n)), 1.0), f_eq_n2, 1e-12)

            if stop_on_stationary and stagnation_steps >= 2 and gamma_stat < 5.0e-3 and eq_inf > 1e-4:
                return False, x, F_cur, raw_inf, eq_inf, iters, n_fac, n_soc, gamma_stat, dr_last, "stationary_boundary"

            accepted = False
            for _trial in range(8):
                delta_sqd = float(np.sqrt(max(mu, cfg.lm_mu_min)))
                try:
                    dx_eq = sqd_solver.factor_and_solve(delta_sqd, -f_eq)
                    n_fac += 1
                except Exception:
                    mu = min(mu * 10.0, cfg.lm_mu_max)
                    continue

                if dx_eq is None or not np.all(np.isfinite(dx_eq)):
                    mu = min(mu * 10.0, cfg.lm_mu_max)
                    continue

                dx = dc * dx_eq
                cand = _project_multi_energy_state(calc, x + dx, v_floor=cfg.electric_v_floor)
                cand_F, _ = calc._build_newton_system(cand, return_jacobian=False)
                cand_F = np.asarray(cand_F, dtype=np.float64).copy()
                cand_f_eq = dr * cand_F
                phi_cand = 0.5 * float(np.dot(cand_f_eq, cand_f_eq))

                # 零分解开销二阶校正（SOC）：当曲率过冲导致 phi 未充分下降时，直接复用 SQD 因子回代
                if cfg.use_soc and (not np.isfinite(phi_cand) or phi_cand >= 0.92 * phi_cur):
                    try:
                        dx_soc_eq = sqd_solver.solve_reused(-cand_f_eq)
                        if dx_soc_eq is not None and np.all(np.isfinite(dx_soc_eq)):
                            cand_soc = _project_multi_energy_state(
                                calc, cand + dc * dx_soc_eq, v_floor=cfg.electric_v_floor
                            )
                            soc_F, _ = calc._build_newton_system(cand_soc, return_jacobian=False)
                            soc_F = np.asarray(soc_F, dtype=np.float64).copy()
                            phi_soc = 0.5 * float(np.dot(dr * soc_F, dr * soc_F))
                            if np.isfinite(phi_soc) and phi_soc < phi_cand:
                                cand, cand_F, phi_cand = cand_soc, soc_F, phi_soc
                                dx_eq = dx_eq + dx_soc_eq
                                n_soc += 1
                    except Exception:
                        pass

                pred_red = 0.5 * float(np.dot(dx_eq, mu * dx_eq - g_eq))
                if np.isfinite(phi_cand) and phi_cand < phi_cur:
                    rho = (phi_cur - phi_cand) / max(pred_red, 1e-18)
                    rel_impr = (phi_cur - phi_cand) / max(phi_cur, 1e-18)
                    x = cand
                    F_cur = cand_F
                    J_cur = None
                    mu = max(cfg.lm_mu_min, mu * max(1.0 / 3.0, 1.0 - (2.0 * rho - 1.0) ** 3))
                    nu = 2.0
                    stagnation_steps = stagnation_steps + 1 if rel_impr < 1e-4 else 0
                    accepted = True
                    break
                else:
                    mu = min(cfg.lm_mu_max, mu * nu)
                    nu = min(nu * 2.0, 64.0)

            if not accepted:
                stagnation_steps += 1
                if stop_on_stationary and stagnation_steps >= 2 and gamma_stat < 1.5e-2 and eq_inf > 1e-4:
                    return False, x, F_cur, raw_inf, eq_inf, iters, n_fac, n_soc, gamma_stat, dr_last, "stationary_boundary"
                if stagnation_steps >= 4:
                    return False, x, F_cur, raw_inf, eq_inf, iters, n_fac, n_soc, gamma_stat, dr_last, "sqd_stalled"

            # 残差进入近解区后直接触发 2 步纯牛顿精修快速封口
            new_eq_inf = float(np.linalg.norm(F_cur * row_inv, np.inf))
            if new_eq_inf < cfg.polish_threshold:
                ok_p, x_p, F_p, raw_p, eq_p, it_p, fac_p, _, _, _ = _run_me_equilibrated_stride_nr(
                    calc, x, cfg, max_iter=5
                )
                n_fac += fac_p
                iters += it_p
                if ok_p:
                    return True, x_p, F_p, raw_p, eq_p, iters, n_fac, n_soc, 0.0, dr_last, "sqd_polished"
                if eq_p < new_eq_inf:
                    x, F_cur, J_cur = x_p, F_p, None
    finally:
        sqd_solver.close()

    raw_inf = float(np.linalg.norm(F_cur, np.inf)) if n else 0.0
    eq_inf = float(np.linalg.norm(F_cur * row_inv, np.inf)) if n else 0.0
    return False, x, F_cur, raw_inf, eq_inf, iters, n_fac, n_soc, gamma_stat, dr_last, "max_iter"


# =============================================================================
# 5. 多能流协同参数缩放上下文（用于同伦延拓与不可解负荷极限标定）
# =============================================================================

class MultiEnergyLoadScaler:
    """原子级、100% 可逆的多能流全系统负荷/注入缩放器。

    可同时缩放：
    - 交流/直流有功与无功负荷（及非平衡发电机计划有功）；
    - 各流体网络（gas/heat/hydro/steam/water）的 nodal demand、load_flow_set、load_heat_power 与流量源注入；
    - 跨能源耦合设备控制设定点（controlled_setpoint）。
    """

    def __init__(self, calc):
        self.calc = calc
        self._saved: dict = {}
        self._capture_base()

    def _capture_base(self) -> None:
        c = self.calc
        if c.ac_calc is not None:
            ac = c.ac_calc
            self._saved["ac_P_spec"] = ac.P_spec.copy()
            self._saved["ac_Q_spec"] = ac.Q_spec.copy()
            self._saved["ac_const_p"] = ac._const_p_load.copy()
            self._saved["ac_const_q"] = ac._const_q_load.copy()
            self._saved["ac_pv0"] = ac.load_pv0.copy()
            self._saved["ac_pv1"] = ac.load_pv1.copy()
            self._saved["ac_pv2"] = ac.load_pv2.copy()
            self._saved["ac_qv0"] = ac.load_qv0.copy()
            self._saved["ac_qv1"] = ac.load_qv1.copy()
            self._saved["ac_qv2"] = ac.load_qv2.copy()
        if c.dc_calc is not None:
            dc = c.dc_calc
            self._saved["dc_P_const"] = dc.P_const.copy()
            self._saved["dc_I_shunt"] = dc.I_shunt.copy()
        if int(getattr(c, "N_dcac", 0)) > 0:
            self._saved["dcac_p_ac"] = c.dcac_p_ac_set.copy()
            self._saved["dcac_p_dc"] = c.dcac_p_dc_set.copy()
            self._saved["dcac_q_ac"] = c.dcac_q_ac_set.copy()
        fl_saved = {}
        for name, fc in c.fluid_calcs.items():
            net = fc.network
            fl_saved[name] = {
                "demand": net.demand.copy(),
                "fixed_injection": net.fixed_injection.copy(),
                "load_flow_set": net.load_flow_set.copy(),
                "load_heat_power": net.load_heat_power.copy(),
                "source_flow_set": net.source_flow_set.copy(),
            }
        self._saved["fluids"] = fl_saved
        cpl_saved = []
        for plan in c.energy_coupling_plans:
            cpl_saved.append(
                (
                    float(getattr(plan, "controlled_setpoint", 0.0)),
                    float(getattr(plan, "electric_setpoint", 0.0)),
                    float(getattr(plan, "gas_setpoint", 0.0)),
                )
            )
        self._saved["couplings"] = cpl_saved

    def apply_scale(self, t: float, *, domain_scales: Optional[Dict[str, float]] = None) -> None:
        """按标量 t（或按域字典 domain_scales）原位缩放全部多能流负荷。"""
        c = self.calc
        t_e = float(domain_scales.get("electric", t)) if domain_scales else float(t)
        if c.ac_calc is not None:
            ac = c.ac_calc
            ac.P_spec[:] = self._saved["ac_P_spec"] * t_e
            ac.Q_spec[:] = self._saved["ac_Q_spec"] * t_e
            ac._const_p_load[:] = self._saved["ac_const_p"] * t_e
            ac._const_q_load[:] = self._saved["ac_const_q"] * t_e
            ac.load_pv0[:] = self._saved["ac_pv0"] * t_e
            ac.load_pv1[:] = self._saved["ac_pv1"] * t_e
            ac.load_pv2[:] = self._saved["ac_pv2"] * t_e
            ac.load_qv0[:] = self._saved["ac_qv0"] * t_e
            ac.load_qv1[:] = self._saved["ac_qv1"] * t_e
            ac.load_qv2[:] = self._saved["ac_qv2"] * t_e
        if c.dc_calc is not None:
            dc = c.dc_calc
            dc.P_const[:] = self._saved["dc_P_const"] * t_e
            dc.I_shunt[:] = self._saved["dc_I_shunt"] * t_e
        if "dcac_p_ac" in self._saved:
            c.dcac_p_ac_set[:] = self._saved["dcac_p_ac"] * t_e
            c.dcac_p_dc_set[:] = self._saved["dcac_p_dc"] * t_e
            c.dcac_q_ac_set[:] = self._saved["dcac_q_ac"] * t_e
        for name, fc in c.fluid_calcs.items():
            t_f = float(domain_scales.get(name, t)) if domain_scales else float(t)
            if fc.network.thermal:
                t_f_eff = max(t_f, 0.12)
            else:
                t_f_eff = max(t_f, 0.02)
            base_d = self._saved["fluids"][name]
            net = fc.network
            net.demand[:] = base_d["demand"] * t_f_eff
            net.fixed_injection[:] = base_d["fixed_injection"] * t_f_eff
            net.load_flow_set[:] = base_d["load_flow_set"] * t_f_eff
            net.load_heat_power[:] = base_d["load_heat_power"] * t_f_eff
            net.source_flow_set[:] = base_d["source_flow_set"] * t_f_eff
        t_c = float(domain_scales.get("coupling", t)) if domain_scales else float(t)
        for plan, (cs0, es0, gs0) in zip(c.energy_coupling_plans, self._saved["couplings"]):
            if hasattr(plan, "controlled_setpoint"):
                plan.controlled_setpoint = cs0 * max(t_c, 0.05)
            if hasattr(plan, "electric_setpoint"):
                plan.electric_setpoint = es0 * max(t_c, 0.05)
            if hasattr(plan, "gas_setpoint"):
                plan.gas_setpoint = gs0 * max(t_c, 0.05)

    def restore(self) -> None:
        c = self.calc
        if c.ac_calc is not None:
            ac = c.ac_calc
            ac.P_spec[:] = self._saved["ac_P_spec"]
            ac.Q_spec[:] = self._saved["ac_Q_spec"]
            ac._const_p_load[:] = self._saved["ac_const_p"]
            ac._const_q_load[:] = self._saved["ac_const_q"]
            ac.load_pv0[:] = self._saved["ac_pv0"]
            ac.load_pv1[:] = self._saved["ac_pv1"]
            ac.load_pv2[:] = self._saved["ac_pv2"]
            ac.load_qv0[:] = self._saved["ac_qv0"]
            ac.load_qv1[:] = self._saved["ac_qv1"]
            ac.load_qv2[:] = self._saved["ac_qv2"]
        if c.dc_calc is not None:
            dc = c.dc_calc
            dc.P_const[:] = self._saved["dc_P_const"]
            dc.I_shunt[:] = self._saved["dc_I_shunt"]
        if "dcac_p_ac" in self._saved:
            c.dcac_p_ac_set[:] = self._saved["dcac_p_ac"]
            c.dcac_p_dc_set[:] = self._saved["dcac_p_dc"]
            c.dcac_q_ac_set[:] = self._saved["dcac_q_ac"]
        for name, fc in c.fluid_calcs.items():
            base_d = self._saved["fluids"][name]
            net = fc.network
            net.demand[:] = base_d["demand"]
            net.fixed_injection[:] = base_d["fixed_injection"]
            net.load_flow_set[:] = base_d["load_flow_set"]
            net.load_heat_power[:] = base_d["load_heat_power"]
            net.source_flow_set[:] = base_d["source_flow_set"]
        for plan, (cs0, es0, gs0) in zip(c.energy_coupling_plans, self._saved["couplings"]):
            if hasattr(plan, "controlled_setpoint"):
                plan.controlled_setpoint = cs0
            if hasattr(plan, "electric_setpoint"):
                plan.electric_setpoint = es0
            if hasattr(plan, "gas_setpoint"):
                plan.gas_setpoint = gs0


def _run_me_adaptive_physical_homotopy(
    calc,
    x_init: np.ndarray,
    cfg: MEESPRConfig,
    *,
    max_steps: Optional[int] = None,
) -> Tuple[bool, np.ndarray, np.ndarray, float, float, int, int, str, float]:
    """多能协同自适应物理同伦延拓（t: 0.15 -> 1.0），收敛至 t=1 或返回崩溃极限 t_max。"""
    scaler = MultiEnergyLoadScaler(calc)
    lim_steps = int(cfg.max_homotopy_steps if max_steps is None else max_steps)
    total_iters = 0
    total_facs = 0
    t_cur = 0.15
    dt = 0.25
    x_cur = _project_multi_energy_state(calc, x_init, v_floor=cfg.electric_v_floor)
    x_prev = x_cur.copy()
    t_prev = 0.0

    try:
        # 1) 在轻载 t=0.15 处锚定可靠起点
        scaler.apply_scale(t_cur)
        x_w0 = compute_multi_energy_physical_warm_start(calc, x_cur, v_floor=cfg.electric_v_floor)
        ok0, x0, F0, _, _, it0, fac0, _, _, _ = _run_me_equilibrated_stride_nr(calc, x_w0, cfg, max_iter=18)
        total_iters += it0
        total_facs += fac0
        if not ok0:
            ok0, x0, F0, _, _, it0b, fac0b, _, _, _, _ = _run_me_sqd_augmented_lm(calc, x0, cfg, max_iter=24)
            total_iters += it0b
            total_facs += fac0b
        if not ok0:
            return False, x_cur, F0, float(np.linalg.norm(F0, np.inf)), np.inf, total_iters, total_facs, "base_failed", 0.0

        x_cur = x0.copy()
        x_prev = x0.copy()
        t_prev = t_cur

        # 2) 自适应切线外推 + 均衡牛顿/按需轻量 SQD-LM 校正推进至 t = 1.0
        sqd_rescue_used = 0
        fail_streak = 0
        for _step in range(lim_steps):
            if t_cur >= 1.0 - 1e-12:
                break
            t_try = min(1.0, t_cur + dt)
            scaler.apply_scale(t_try)

            if t_cur > t_prev + 1e-9:
                x_pred = _project_multi_energy_state(
                    calc,
                    x_cur + ((t_try - t_cur) / (t_cur - t_prev)) * (x_cur - x_prev),
                    v_floor=cfg.electric_v_floor,
                )
            else:
                x_pred = x_cur.copy()

            ok_s, x_s, F_s, raw_s, eq_s, it_s, fac_s, _, _, _ = _run_me_equilibrated_stride_nr(
                calc, x_pred, cfg, max_iter=(7 if fail_streak >= 1 else 10)
            )
            total_iters += it_s
            total_facs += fac_s
            if not ok_s and fail_streak == 0 and dt <= 0.12 and sqd_rescue_used < 1:
                sqd_rescue_used += 1
                ok_s, x_s, F_s, raw_s, eq_s, it_sb, fac_sb, _, _, _, _ = _run_me_sqd_augmented_lm(
                    calc, x_s, cfg, max_iter=6, stop_on_stationary=True
                )
                total_iters += it_sb
                total_facs += fac_sb

            if ok_s:
                x_prev = x_cur
                t_prev = t_cur
                x_cur = x_s
                t_cur = t_try
                sqd_rescue_used = 0
                fail_streak = 0
                if it_s <= 6:
                    dt = min(0.40, dt * 1.45)
                if t_cur >= 1.0 - 1e-12:
                    scaler.restore()
                    F_fin, J_fin = calc._build_newton_system(x_cur, return_jacobian=True, jacobian_format="csc")
                    F_fin = np.asarray(F_fin, dtype=np.float64).copy()
                    _, _, t_m, h_m = _build_masks(calc)
                    r_inv, _ = _compute_row_scaling_and_fp_floor(J_fin, x_cur, h_m, cfg.tol)
                    return (
                        True,
                        x_cur,
                        F_fin,
                        float(np.linalg.norm(F_fin, np.inf)),
                        float(np.linalg.norm(F_fin * r_inv, np.inf)),
                        total_iters,
                        total_facs,
                        "target_reached",
                        1.0,
                    )
            else:
                fail_streak += 1
                dt *= 0.45
                if dt < 1.2e-2:
                    break

        scaler.restore()
        F_end, J_end = calc._build_newton_system(x_cur, return_jacobian=True, jacobian_format="csc")
        F_end = np.asarray(F_end, dtype=np.float64).copy()
        _, _, _, h_m = _build_masks(calc)
        r_inv, _ = _compute_row_scaling_and_fp_floor(J_end, x_cur, h_m, cfg.tol)
        return (
            False,
            x_cur,
            F_end,
            float(np.linalg.norm(F_end, np.inf)),
            float(np.linalg.norm(F_end * r_inv, np.inf)),
            total_iters,
            total_facs,
            "unsolvable_limit",
            float(t_cur),
        )
    finally:
        scaler.restore()


def run_me_espr_newton(
    calc,
    x_init: Optional[np.ndarray] = None,
    *,
    tol: Optional[float] = None,
    config: Optional[MEESPRConfig] = None,
) -> Tuple[bool, np.ndarray, np.ndarray, float, MEESPRDiagnostics]:
    """柱石 II 顶层入口：多能流高可靠极速求解器 ME-ESPR-Newton。"""
    t0 = time.perf_counter()
    if not getattr(calc, "_prepared", False):
        calc.prepare()
    cfg = config or MEESPRConfig(tol=float(calc.tol if tol is None else tol))
    if tol is not None:
        cfg = MEESPRConfig(**{**vars(cfg), "tol": float(tol)})

    x_given = np.asarray(calc.x if x_init is None else x_init, dtype=np.float64).copy()
    diag = MEESPRDiagnostics()
    if x_given.size == 0:
        diag.converged = True
        diag.stage_used = "empty"
        diag.residual_inf = 0.0
        diag.eq_residual_inf = 0.0
        diag.elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return True, x_given, np.empty(0, dtype=np.float64), 0.0, diag

    # 智能按需预热策略：
    # - 检测到恶劣初值（低电压/大相角/低流体势/异常温焓）时，直接生成无记忆多能物理预热初值起步；
    # - 给定初值处于正常物理区间时，零预热直接进入 Stage 1 极速通道（避免冗余预热与雅可比重复装配），
    #   仅当首轮未收敛时立即补算多能物理预热初值。
    poor_init = _has_poor_me_init(calc, x_given)
    defer_warm = cfg.use_warm_start and (not poor_init)
    starts: List[Tuple[str, np.ndarray]] = []
    if cfg.use_warm_start and (not defer_warm):
        x_warm = compute_multi_energy_physical_warm_start(calc, None, v_floor=cfg.electric_v_floor, ignore_input_noise=True)
        starts = [("me_phys_warm", x_warm), ("given_start", x_given)]
    else:
        starts = [("given_start", x_given)]

    best_x = x_given
    best_F = np.empty(0, dtype=np.float64)
    best_raw = np.inf
    best_eq = np.inf

    # Stage 1：均衡大踏步 + 按需热力投影 + Shamanskii 复用 + 2 步纯牛顿修正
    for label, x_s0 in starts:
        ok, x_s, F_s, raw_s, eq_s, it_s, fac_s, vp_s, pol_s, reason_s = _run_me_equilibrated_stride_nr(
            calc, x_s0, cfg
        )
        diag.iterations += it_s
        diag.factorizations += fac_s
        diag.vp_steps += vp_s
        diag.polish_steps += pol_s
        if ok:
            diag.converged = True
            diag.stage_used = f"me_equil_stride_nr({label})"
            diag.residual_inf = raw_s
            diag.eq_residual_inf = eq_s
            diag.domain_residuals = _compute_domain_residuals(calc, F_s)
            diag.elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return True, x_s, F_s, raw_s, diag
        if eq_s < best_eq:
            best_x, best_F, best_raw, best_eq = x_s, F_s, raw_s, eq_s

    # 常规初值首轮受阻时，补算无记忆多能物理预热再走 Stage 1
    if defer_warm:
        x_warm = compute_multi_energy_physical_warm_start(calc, None, v_floor=cfg.electric_v_floor, ignore_input_noise=True)
        ok_w, x_w, F_w, raw_w, eq_w, it_w, fac_w, vp_w, pol_w, _ = _run_me_equilibrated_stride_nr(
            calc, x_warm, cfg
        )
        diag.iterations += it_w
        diag.factorizations += fac_w
        diag.vp_steps += vp_w
        diag.polish_steps += pol_w
        if ok_w:
            diag.converged = True
            diag.stage_used = "me_equil_stride_nr(me_phys_warm)"
            diag.residual_inf = raw_w
            diag.eq_residual_inf = eq_w
            diag.domain_residuals = _compute_domain_residuals(calc, F_w)
            diag.elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return True, x_w, F_w, raw_w, diag
        if eq_w < best_eq:
            best_x, best_F, best_raw, best_eq = x_w, F_w, raw_w, eq_w

    # Stage 2：免平方化 SQD 增广 LM + 零分解开销 SOC
    if cfg.use_sqd_lm:
        ok2, x2, F2, raw2, eq2, it2, fac2, soc2, _, _, reason2 = _run_me_sqd_augmented_lm(
            calc, best_x, cfg
        )
        diag.iterations += it2
        diag.factorizations += fac2
        diag.soc_steps += soc2
        if ok2:
            diag.converged = True
            diag.stage_used = f"me_sqd_lm({reason2})"
            diag.residual_inf = raw2
            diag.eq_residual_inf = eq2
            diag.domain_residuals = _compute_domain_residuals(calc, F2)
            diag.elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return True, x2, F2, raw2, diag
        if eq2 < best_eq:
            best_x, best_F, best_raw, best_eq = x2, F2, raw2, eq2

    # Stage 3：按需多能协同物理同伦延拓（始终从干净物理基态起步，免疫恶劣初值污染）
    if cfg.use_homotopy:
        ok3, x3, F3, raw3, eq3, it3, fac3, h_stat, h_tmax = _run_me_adaptive_physical_homotopy(
            calc, np.asarray(calc.x, dtype=np.float64).copy(), cfg
        )
        diag.iterations += it3
        diag.factorizations += fac3
        diag.homotopy_status = h_stat
        diag.homotopy_max_loading = h_tmax
        if ok3:
            diag.converged = True
            diag.stage_used = "me_adaptive_homotopy"
            diag.residual_inf = raw3
            diag.eq_residual_inf = eq3
            diag.domain_residuals = _compute_domain_residuals(calc, F3)
            diag.elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return True, x3, F3, raw3, diag
        if eq3 < best_eq:
            best_x, best_F, best_raw, best_eq = x3, F3, raw3, eq3
        diag.failure_reason = f"multi-energy unsolvable (t_max={h_tmax:.4f}, eq_res={best_eq:.2e})"
    else:
        diag.failure_reason = f"not converged (eq_res={best_eq:.2e}, raw_res={best_raw:.2e})"

    diag.converged = False
    diag.stage_used = "failed"
    diag.residual_inf = best_raw
    diag.eq_residual_inf = best_eq
    diag.domain_residuals = _compute_domain_residuals(calc, best_F) if best_F.size else {}
    diag.elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return False, best_x, best_F, best_raw, diag


# =============================================================================
# 6. 柱石 I：跨能域两层快速可解性判据 + 瓶颈能域归因
# =============================================================================

def _compute_tier1_multi_energy_metrics(calc) -> Tuple[float, float, bool]:
    """Tier 1：极速计算电侧收缩比 rho_fp_e 与各流体管网线性压降真空裕度。

    返回：(elec_rho_fp, min_fluid_pressure_margin, strong_solvable_flag)
    """
    elec_rho = 0.0
    if calc.ac_calc is not None and calc.ac_calc.N > 1:
        try:
            ac = calc.ac_calc
            Y = ac.Ybus.tocsc() if hasattr(ac, "Ybus") and ac.Ybus is not None else None
            if Y is not None:
                slack_set = set(int(i) for i in getattr(ac, "slack_indices", [0]))
                all_idx = np.arange(ac.N, dtype=np.int64)
                l_idx = np.array([i for i in all_idx if i not in slack_set], dtype=np.int64)
                s_idx = np.array(sorted(slack_set), dtype=np.int64)
                if l_idx.size > 0 and s_idx.size > 0:
                    Y_ll = Y[l_idx][:, l_idx].tocsc()
                    Y_ls = Y[l_idx][:, s_idx].tocsc()
                    V_s = np.ones(s_idx.size, dtype=np.complex128)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", MatrixRankWarning)
                        V_0 = -spsolve(Y_ll, Y_ls @ V_s)
                    v_abs = np.maximum(np.abs(V_0), 0.1)
                    S_eff = np.zeros(l_idx.size, dtype=np.complex128)
                    p_sp = getattr(ac, "P_spec", None)
                    q_sp = getattr(ac, "Q_spec", None)
                    p_ld = getattr(ac, "_const_p_load", None)
                    q_ld = getattr(ac, "_const_q_load", None)
                    if p_sp is not None and p_sp.size >= ac.N:
                        S_eff += (p_sp[l_idx] - (p_ld[l_idx] if p_ld is not None else 0.0))
                    if q_sp is not None and q_sp.size >= ac.N:
                        S_eff += 1j * (q_sp[l_idx] - (q_ld[l_idx] if q_ld is not None else 0.0))
                    I_eq = np.conj(S_eff) / np.conj(V_0)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", MatrixRankWarning)
                        dV = spsolve(Y_ll, I_eq)
                    eta_ac = float(np.max(np.abs(dV) / v_abs))
                    elec_rho = 4.0 * eta_ac
        except Exception:
            elec_rho = 99.0

    # 流体管网线性压降裕度：检查预热后最低节点广义势相对参考势的剩余比例
    min_fl_margin = 1.0
    for name, fc in calc.fluid_calcs.items():
        net = fc.network
        if net.free_node_pos.size == 0 or net.fixed_node_pos.size == 0:
            continue
        try:
            pot0 = net.initial_potential()
            ref_pot = max(float(np.median(pot0[net.fixed_node_pos])), 1e-6)
            x_w = _warm_start_fluid_hydraulics(fc, fc.x.copy(), n_sweeps=1)
            min_p = float(np.min(x_w[: net.free_node_pos.size]))
            margin = (min_p - float(fc._minimum_potential())) / ref_pot
            min_fl_margin = min(min_fl_margin, margin)
        except Exception:
            min_fl_margin = 0.0

    strong_ok = bool(
        elec_rho < 0.65
        and min_fl_margin > 0.35
        and len(calc.energy_coupling_plans) <= 4
        and not any(getattr(fc.network, "steam", False) for fc in calc.fluid_calcs.values())
    )
    return float(elec_rho), float(min_fl_margin), strong_ok


def _verify_me_local_regularity(calc, x_cand: np.ndarray, *, ruiz_sweeps: int = 3) -> Tuple[bool, float]:
    """在候选解处执行 Ruiz 均衡局部正则校验（1 次稀疏 LU + 2 步回代估算局部 Kantorovich 曲率比 h_est）。"""
    try:
        F0, J0 = calc._build_newton_system(x_cand, return_jacobian=True, jacobian_format="csc")
        F0 = np.asarray(F0, dtype=np.float64).copy()
        J_csc = J0 if isinstance(J0, csc_matrix) else csc_matrix(J0)
        J_eq, dr, dc, _, _ = ruiz_equilibrate_csc(J_csc, num_iters=ruiz_sweeps)
        lu = splu(J_eq, permc_spec="COLAMD")
        dx0_eq = np.asarray(lu.solve(-(dr * F0)), dtype=np.float64)
        if not np.all(np.isfinite(dx0_eq)):
            return False, float("inf")
        x1 = x_cand + dc * dx0_eq
        F1, _ = calc._build_newton_system(x1, return_jacobian=False)
        F1 = np.asarray(F1, dtype=np.float64).copy()
        dx1_eq = np.asarray(lu.solve(-(dr * F1)), dtype=np.float64)
        if not np.all(np.isfinite(dx1_eq)):
            return False, float("inf")
        n0 = float(np.linalg.norm(dx0_eq, np.inf))
        n1 = float(np.linalg.norm(dx1_eq, np.inf))
        # 当首步缩放牛顿修正已落入双精度舍入底噪区间（n0 <= 1e-11 且 n1 <= 1e-10）时，
        # 比值 n1/(2*n0) 受舍入噪声支配，以 1e-10 作为底噪基准避免把机器精度真解误判为非正则
        if n0 <= 1.0e-11 and n1 <= 1.0e-10:
            h_est = n1 / max(2.0 * n0, 1.0e-10)
            return True, float(min(h_est, 1.0e-3))
        h_est = n1 / max(2.0 * n0, 1.0e-12)
        return bool(np.isfinite(h_est) and h_est < 0.5), float(h_est)
    except Exception:
        return False, float("inf")


def _attribute_bottleneck_domain(
    calc,
    f_vec: np.ndarray,
    dr: np.ndarray,
) -> Tuple[str, Dict[str, float]]:
    """根据均衡边界残差能量占比定位导致多能流无解的主导瓶颈能域。"""
    f_eq = dr * f_vec
    tot_e = float(np.dot(f_eq, f_eq))
    shares: Dict[str, float] = {}
    if tot_e <= 1e-24:
        return "none", shares
    for dom, sl in _extract_domain_slices(calc).items():
        if sl.stop <= f_eq.size and sl.stop > sl.start:
            sub = f_eq[sl]
            shares[dom] = float(np.dot(sub, sub) / tot_e)
    # 合并 ac/dc/vsc 为 electric 便于高层汇总，同时保留各流体细粒度域
    dom_rank = sorted(shares.items(), key=lambda kv: kv[1], reverse=True)
    top_dom = dom_rank[0][0] if dom_rank else "unknown"
    return top_dom, shares


def screen_multi_energy_solvability(
    calc,
    x_init: Optional[np.ndarray] = None,
    *,
    tol: float = 1e-8,
    enable_homotopy_verify: bool = True,
    probe_max_iter: int = 12,
    sqd_max_iter: int = 24,
) -> MESolvabilityScreenResult:
    """柱石 I：跨能域两层快速可解性判据与瓶颈能域归因。"""
    t0 = time.perf_counter()
    if not getattr(calc, "_prepared", False):
        calc.prepare()
    x_given = np.asarray(calc.x if x_init is None else x_init, dtype=np.float64).copy()

    # Tier 1：极速耦合指标检查
    elec_rho, fl_margin, _strong_t1 = _compute_tier1_multi_energy_metrics(calc)

    cfg_probe = MEESPRConfig(
        tol=tol,
        max_iter_damped=probe_max_iter,
        max_iter_sqd_lm=sqd_max_iter,
        use_homotopy=False,
    )

    # Tier 2A：多能物理预热 + 跨量纲均衡大踏步快速探针
    x_warm = compute_multi_energy_physical_warm_start(calc, x_given, v_floor=cfg_probe.electric_v_floor)
    F_g, J_g = calc._build_newton_system(x_given, return_jacobian=True, jacobian_format="csc")
    _, _, _, h_m = _build_masks(calc)
    r_inv_g, _ = _compute_row_scaling_and_fp_floor(J_g, x_given, h_m, tol)
    F_w, _ = calc._build_newton_system(x_warm, return_jacobian=False)
    eq_g = float(np.linalg.norm(np.asarray(F_g, dtype=np.float64) * r_inv_g, np.inf))
    eq_w = float(np.linalg.norm(np.asarray(F_w, dtype=np.float64) * r_inv_g, np.inf))

    # 大网且给定初值更优时先走 given，否则先走物理预热
    probe_order = (
        [x_given, x_warm]
        if (x_given.size >= cfg_probe.large_grid_given_first_dim and eq_g <= eq_w * 1.15)
        or (eq_g < eq_w * 0.85)
        else [x_warm, x_given]
    )

    best_x = probe_order[0]
    best_F = np.asarray(F_w if probe_order[0] is x_warm else F_g, dtype=np.float64).copy()
    best_raw = float(np.linalg.norm(best_F, np.inf))
    best_eq = min(eq_g, eq_w)

    for idx_s, x_s0 in enumerate(probe_order):
        ok_p, x_p, F_p, raw_p, eq_p, _, _, _, _, _ = _run_me_equilibrated_stride_nr(
            calc, x_s0, cfg_probe, max_iter=(probe_max_iter if idx_s == 0 else max(8, probe_max_iter - 2))
        )
        if ok_p:
            reg_ok, h_est = _verify_me_local_regularity(calc, x_p, ruiz_sweeps=cfg_probe.ruiz_sweeps)
            if reg_ok:
                return MESolvabilityScreenResult(
                    verdict="solvable",
                    tier_decided=("tier1_contraction_fast" if (_strong_t1 and idx_s == 0) else "tier2a_me_stride_probe"),
                    confidence=1.0,
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    elec_rho_fp=elec_rho,
                    min_fluid_pressure_margin=fl_margin,
                    stationarity_ratio=0.0,
                    residual_inf=raw_p,
                    eq_residual_inf=eq_p,
                    homotopy_max_loading=1.0,
                    converged_state=x_p,
                    local_regularity_ok=reg_ok,
                    kantorovich_h_est=h_est,
                    message="converged within fast multi-energy stride probe",
                )
        if eq_p < best_eq:
            best_x, best_F, best_raw, best_eq = x_p, F_p, raw_p, eq_p

    # Tier 2B：免平方化 SQD 边界正交驻点判别 + 瓶颈能域归因
    ok_s, x_s, F_s, raw_s, eq_s, _, _, _, gamma_stat, dr_s, reason_s = _run_me_sqd_augmented_lm(
        calc, best_x, cfg_probe, max_iter=sqd_max_iter, stop_on_stationary=True
    )
    if ok_s:
        reg_ok_s, h_est_s = _verify_me_local_regularity(calc, x_s, ruiz_sweeps=cfg_probe.ruiz_sweeps)
        if reg_ok_s:
            return MESolvabilityScreenResult(
                verdict="solvable",
                tier_decided="tier2b_sqd_converged",
                confidence=1.0,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                elec_rho_fp=elec_rho,
                min_fluid_pressure_margin=fl_margin,
                stationarity_ratio=0.0,
                residual_inf=raw_s,
                eq_residual_inf=eq_s,
                homotopy_max_loading=1.0,
                converged_state=x_s,
                local_regularity_ok=reg_ok_s,
                kantorovich_h_est=h_est_s,
                message="converged in SQD-LM stage",
            )

    w_normal = (dr_s * dr_s) * F_s
    b_dom, dom_shares = _attribute_bottleneck_domain(calc, F_s, dr_s)

    if reason_s == "stationary_boundary" or (gamma_stat < 2.5e-2 and eq_s > 1e-3):
        return MESolvabilityScreenResult(
            verdict="unsolvable",
            tier_decided="tier2b_sqd_boundary_normal",
            confidence=float(np.clip(1.0 - gamma_stat * 10.0, 0.85, 0.995)),
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            elec_rho_fp=elec_rho,
            min_fluid_pressure_margin=fl_margin,
            stationarity_ratio=gamma_stat,
            residual_inf=raw_s,
            eq_residual_inf=eq_s,
            closest_state=x_s,
            boundary_normal=w_normal,
            bottleneck_domain=b_dom,
            domain_normal_shares=dom_shares,
            message=f"certified unsolvable via SQD boundary orthogonality (bottleneck={b_dom}, gamma={gamma_stat:.2e})",
        )

    # 极窄灰区：按需触发多能协同物理同伦仲裁
    if enable_homotopy_verify:
        cfg_h = MEESPRConfig(tol=tol, max_homotopy_steps=26)
        ok_h, x_h, F_h, raw_h, eq_h, _, _, h_stat, t_max = _run_me_adaptive_physical_homotopy(
            calc, x_warm, cfg_h, max_steps=26
        )
        if ok_h:
            reg_ok_h, h_est_h = _verify_me_local_regularity(calc, x_h, ruiz_sweeps=cfg_h.ruiz_sweeps)
            if reg_ok_h:
                return MESolvabilityScreenResult(
                    verdict="solvable",
                    tier_decided="tier2c_me_homotopy_arbiter",
                    confidence=1.0,
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    elec_rho_fp=elec_rho,
                    min_fluid_pressure_margin=fl_margin,
                    stationarity_ratio=0.0,
                    residual_inf=raw_h,
                    eq_residual_inf=eq_h,
                    homotopy_max_loading=1.0,
                    converged_state=x_h,
                    local_regularity_ok=reg_ok_h,
                    kantorovich_h_est=h_est_h,
                    message="verified solvable via adaptive multi-energy homotopy",
                )
        # 用同伦终止点附近重算外法向量供柱石 III 使用
        _, J_h = calc._build_newton_system(x_h, return_jacobian=True, jacobian_format="csc")
        _, dr_h, _, _, _ = ruiz_equilibrate_csc(J_h, num_iters=3)
        w_h = (dr_h * dr_h) * F_h
        b_dom_h, dom_shares_h = _attribute_bottleneck_domain(calc, F_h, dr_h)
        return MESolvabilityScreenResult(
            verdict="unsolvable",
            tier_decided="tier2c_me_homotopy_arbiter",
            confidence=0.99,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            elec_rho_fp=elec_rho,
            min_fluid_pressure_margin=fl_margin,
            stationarity_ratio=gamma_stat,
            residual_inf=raw_h,
            eq_residual_inf=eq_h,
            homotopy_max_loading=float(t_max),
            closest_state=x_h,
            boundary_normal=w_h,
            bottleneck_domain=b_dom_h,
            domain_normal_shares=dom_shares_h,
            message=f"certified unsolvable via multi-energy homotopy (t_max={t_max:.4f}, bottleneck={b_dom_h})",
        )

    return MESolvabilityScreenResult(
        verdict="unsolvable",
        tier_decided="tier2b_sqd_residual_gate",
        confidence=0.80,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        elec_rho_fp=elec_rho,
        min_fluid_pressure_margin=fl_margin,
        stationarity_ratio=gamma_stat,
        residual_inf=raw_s,
        eq_residual_inf=eq_s,
        closest_state=x_s,
        boundary_normal=w_normal,
        bottleneck_domain=b_dom,
        domain_normal_shares=dom_shares,
        message=f"classified unsolvable by SQD residual gate (bottleneck={b_dom})",
    )


# =============================================================================
# 7. 柱石 III：多能互补协同最小代价可行性恢复（ME-SG-MCFR）
# =============================================================================

@dataclass
class _MEControlDef:
    kind: str  # "ac_load_shed" | "fluid_load_shed" | "coupling_shift" | "fluid_ratio_boost" | "heat_tset_boost" | "ac_q_support"
    domain: str
    device_name: str
    device_idx: int
    unit: str
    mw_equiv_factor: float  # 折算为等值功率 MW 便于跨能域可比统计
    weight: float
    is_shed: bool
    u_lo: float
    u_hi: float
    meta: dict


def _collect_me_controls(calc) -> Tuple[List[_MEControlDef], dict]:
    """收集全多能流系统的分层可控资源，并快照基态以便原子更新与恢复。"""
    ctrls: List[_MEControlDef] = []
    snapshot: dict = {"fluids": {}, "couplings": []}

    p_base_mw = 1.0 / max(_get_kw_to_pu_scale(calc) * 1.0e3, 1.0)
    if calc.ac_calc is not None:
        ac = calc.ac_calc
        snapshot["ac_P_spec"] = ac.P_spec.copy()
        snapshot["ac_Q_spec"] = ac.Q_spec.copy()
        snapshot["ac_const_p"] = ac._const_p_load.copy()
        snapshot["ac_const_q"] = ac._const_q_load.copy()
        snapshot["ac_pv0"] = ac.load_pv0.copy()
        snapshot["ac_qv0"] = ac.load_qv0.copy()

        # Tier 1：交流弱负荷节点无功支撑（权重 0.25，作用在 Q_spec[bus]）
        pq_idx = np.asarray(getattr(ac, "pq_indices", []), dtype=np.int64)
        for bus_i in pq_idx.tolist():
            q_load_bus = float(ac._const_q_load[bus_i] - ac.Q_spec[bus_i])
            if q_load_bus > 1e-4:
                ctrls.append(
                    _MEControlDef(
                        kind="ac_q_support",
                        domain="ac",
                        device_name=f"AC_VarComp_{bus_i + 1}",
                        device_idx=int(bus_i + 1),
                        unit="p.u.",
                        mw_equiv_factor=p_base_mw,
                        weight=0.25,
                        is_shed=False,
                        u_lo=0.0,
                        u_hi=min(0.60 * q_load_bus, 0.60),
                        meta={"bus_i": int(bus_i)},
                    )
                )

        # Tier 2：交流非平衡发电机有功再调度（权重 1.0，缓解送受端严重失衡与发电过载）
        slack_set = set(int(i) for i in getattr(ac, "slack_indices", [0]))
        pq_set = set(pq_idx.tolist())
        for bus_i in range(int(ac.N)):
            if bus_i in slack_set:
                continue
            p_gen_net = float(ac.P_spec[bus_i])
            if p_gen_net > 1e-3:
                ctrls.append(
                    _MEControlDef(
                        kind="ac_gen_redispatch",
                        domain="ac",
                        device_name=f"AC_Gen_{bus_i + 1}",
                        device_idx=int(bus_i + 1),
                        unit="MW",
                        mw_equiv_factor=p_base_mw,
                        weight=1.0,
                        is_shed=False,
                        u_lo=0.0,
                        u_hi=0.85 * p_gen_net,
                        meta={"bus_i": int(bus_i)},
                    )
                )

        # Tier 3：交流有功负荷靶向削减（恒功率因数，权重 10.0）
        for bus_i in range(int(ac.N)):
            if bus_i in slack_set:
                continue
            p_ld = float(ac._const_p_load[bus_i])
            if p_ld > 1e-4:
                q_ld = float(ac._const_q_load[bus_i]) if bus_i in pq_set else 0.0
                pf_ratio = float(np.clip(q_ld / p_ld, -0.5, 1.0)) if p_ld > 1e-6 else 0.0
                ctrls.append(
                    _MEControlDef(
                        kind="ac_load_shed",
                        domain="ac",
                        device_name=f"AC_Bus_{bus_i + 1}",
                        device_idx=int(bus_i + 1),
                        unit="MW",
                        mw_equiv_factor=p_base_mw,
                        weight=10.0,
                        is_shed=True,
                        u_lo=0.0,
                        u_hi=0.90 * p_ld,
                        meta={"bus_i": int(bus_i), "pf_ratio": pf_ratio, "is_pq": bus_i in pq_set},
                    )
                )

    # 流体各域：Tier 1 压缩机增压比/热源温度微调 + Tier 3 流体负荷靶向削减
    # 能量折算因子（典型物理低位热值/焓差折算为等值 MW，供跨能源成本统一量纲对比）
    fluid_mw_factors = {
        "gas": 38.0,    # ~38 MJ/Nm3 或等效标度
        "hydro": 120.0, # ~120 MJ/kg H2
        "heat": 0.16,   # 1 kg/s * 4.186 kJ/(kg·K) * 38 K ≈ 0.16 MW
        "steam": 0.65,  # 1 t/h * 2340 kJ/kg / 3600 ≈ 0.65 MW
        "water": 0.05,  # 供水等效泵功/服务权重
    }
    for name, fc in calc.fluid_calcs.items():
        net = fc.network
        snapshot["fluids"][name] = {
            "demand": net.demand.copy(),
            "load_flow_set": net.load_flow_set.copy(),
            "load_heat_power": net.load_heat_power.copy(),
            "edge_ratio": net.edge_ratio.copy(),
            "source_supply_temperature_set": net.source_supply_temperature_set.copy(),
        }
        mw_f = fluid_mw_factors.get(name, 1.0)

        # Tier 1：气/氢/蒸汽压缩机压比微调（权重 0.35）
        for e_pos in net.regulated_edge_pos.tolist():
            if str(net.edge_control_type[e_pos]) == "RATIO":
                r0 = float(net.edge_ratio[e_pos])
                if r0 > 0.5:
                    ctrls.append(
                        _MEControlDef(
                            kind="fluid_ratio_boost",
                            domain=name,
                            device_name=f"{name}_comp_{net.edge_name[e_pos]}",
                            device_idx=int(e_pos),
                            unit="ratio",
                            mw_equiv_factor=1.0,
                            weight=0.35,
                            is_shed=False,
                            u_lo=-0.10 * r0,
                            u_hi=0.22 * r0,
                            meta={"fluid": name, "edge_pos": int(e_pos), "r0": r0},
                        )
                    )

        # Tier 1：热网源供水温度微调（权重 0.40）
        if net.thermal and net.source_supply_temperature_set.size:
            for s_pos in range(net.source_supply_temperature_set.size):
                ts0 = float(net.source_supply_temperature_set[s_pos])
                if np.isfinite(ts0) and ts0 > 40.0:
                    ctrls.append(
                        _MEControlDef(
                            kind="heat_tset_boost",
                            domain=name,
                            device_name=f"heat_src_{net.source_name[s_pos]}",
                            device_idx=int(s_pos),
                            unit="degC",
                            mw_equiv_factor=0.1,
                            weight=0.40,
                            is_shed=False,
                            u_lo=-5.0,
                            u_hi=12.0,
                            meta={"fluid": name, "src_pos": int(s_pos), "ts0": ts0},
                        )
                    )

        # Tier 3：各流体域节点刚性负荷靶向削减（权重 10.0）
        for l_pos in range(len(net.loads)):
            q0 = float(net.load_flow_set[l_pos])
            if q0 > 1e-6:
                node_pos = int(net.load_node_pos[l_pos]) if hasattr(net, "load_node_pos") else int(net.load_supply_node_pos[l_pos])
                # 跳过与能量耦合直接绑定的内部转换负荷（由 Tier 2 耦合转带控制）
                is_cpl_ld = any(
                    (
                        (getattr(p.t1, "domain", "") == name and getattr(p.t1, "kind", "") == "load" and int(getattr(p.t1, "device_pos", -1)) == l_pos)
                        or (getattr(p.t2, "domain", "") == name and getattr(p.t2, "kind", "") == "load" and int(getattr(p.t2, "device_pos", -1)) == l_pos)
                    )
                    for p in calc.energy_coupling_plans
                )
                if is_cpl_ld:
                    continue
                ctrls.append(
                    _MEControlDef(
                        kind="fluid_load_shed",
                        domain=name,
                        device_name=f"{name}_load_{net.load_name[l_pos]}",
                        device_idx=int(l_pos),
                        unit="flow",
                        mw_equiv_factor=mw_f,
                        weight=10.0,
                        is_shed=True,
                        u_lo=0.0,
                        u_hi=0.85 * q0,
                        meta={
                            "fluid": name,
                            "load_pos": int(l_pos),
                            "node_pos": node_pos,
                            "q0": q0,
                            "hp0": float(net.load_heat_power[l_pos]),
                            "ret_node_pos": int(net.load_return_node_pos[l_pos]) if net.thermal else -1,
                        },
                    )
                )

    # Tier 2：跨能源耦合设备转带/多能互补替代（权重 1.0，优先于刚性切负荷 10 倍！）
    for c_idx, plan in enumerate(calc.energy_coupling_plans):
        cs0 = float(getattr(plan, "controlled_setpoint", 0.0))
        es0 = float(getattr(plan, "electric_setpoint", 0.0))
        gs0 = float(getattr(plan, "gas_setpoint", 0.0))
        snapshot["couplings"].append((cs0, es0, gs0))
        if abs(cs0) > 1e-8 or abs(es0) > 1e-8:
            base_v = cs0 if abs(cs0) > 1e-8 else es0
            # 允许向下削减或向上增发转带，提供双向跨能源互补空间
            u_lo = -0.85 * abs(base_v)
            u_hi = 1.20 * abs(base_v)
            mw_eq = p_base_mw if plan.controlled.domain in ("ac", "dc") else fluid_mw_factors.get(plan.controlled.domain, 10.0)
            ctrls.append(
                _MEControlDef(
                    kind="coupling_shift",
                    domain=f"cpl_{plan.coupling.table_name}",
                    device_name=str(plan.coupling.name),
                    device_idx=int(c_idx),
                    unit="p.u./flow",
                    mw_equiv_factor=mw_eq,
                    weight=1.0,
                    is_shed=False,
                    u_lo=u_lo,
                    u_hi=u_hi,
                    meta={"cpl_idx": int(c_idx), "cs0": cs0, "es0": es0, "gs0": gs0},
                )
            )

    return ctrls, snapshot


def _apply_me_controls(calc, ctrls: Sequence[_MEControlDef], snapshot: dict, u_vec: np.ndarray) -> None:
    """将控制向量 u_vec 原子应用到多能流求解器参数（每次从 snapshot 干净重建）。"""
    if calc.ac_calc is not None:
        ac = calc.ac_calc
        ac.P_spec[:] = snapshot["ac_P_spec"]
        ac.Q_spec[:] = snapshot["ac_Q_spec"]
        ac._const_p_load[:] = snapshot["ac_const_p"]
        ac._const_q_load[:] = snapshot["ac_const_q"]
        ac.load_pv0[:] = snapshot["ac_pv0"]
        ac.load_qv0[:] = snapshot["ac_qv0"]
    for name, fc in calc.fluid_calcs.items():
        sn = snapshot["fluids"][name]
        net = fc.network
        net.demand[:] = sn["demand"]
        net.load_flow_set[:] = sn["load_flow_set"]
        net.load_heat_power[:] = sn["load_heat_power"]
        net.edge_ratio[:] = sn["edge_ratio"]
        net.source_supply_temperature_set[:] = sn["source_supply_temperature_set"]
    for plan, (cs0, es0, gs0) in zip(calc.energy_coupling_plans, snapshot["couplings"]):
        if hasattr(plan, "controlled_setpoint"):
            plan.controlled_setpoint = cs0
        if hasattr(plan, "electric_setpoint"):
            plan.electric_setpoint = es0
        if hasattr(plan, "gas_setpoint"):
            plan.gas_setpoint = gs0

    for j, cd in enumerate(ctrls):
        val = float(u_vec[j])
        if abs(val) < 1e-15:
            continue
        if cd.kind == "ac_q_support":
            calc.ac_calc.Q_spec[cd.meta["bus_i"]] += val
        elif cd.kind == "ac_gen_redispatch":
            calc.ac_calc.P_spec[cd.meta["bus_i"]] = max(0.0, calc.ac_calc.P_spec[cd.meta["bus_i"]] - val)
        elif cd.kind == "ac_load_shed":
            b_i = cd.meta["bus_i"]
            calc.ac_calc._const_p_load[b_i] = max(0.0, calc.ac_calc._const_p_load[b_i] - val)
            if cd.meta["is_pq"]:
                calc.ac_calc._const_q_load[b_i] = max(0.0, calc.ac_calc._const_q_load[b_i] - val * cd.meta["pf_ratio"])
        elif cd.kind == "fluid_ratio_boost":
            fc = calc.fluid_calcs[cd.meta["fluid"]]
            fc.network.edge_ratio[cd.meta["edge_pos"]] = max(0.5, cd.meta["r0"] + val)
        elif cd.kind == "heat_tset_boost":
            fc = calc.fluid_calcs[cd.meta["fluid"]]
            fc.network.source_supply_temperature_set[cd.meta["src_pos"]] = cd.meta["ts0"] + val
        elif cd.kind == "fluid_load_shed":
            fc = calc.fluid_calcs[cd.meta["fluid"]]
            net = fc.network
            l_pos = cd.meta["load_pos"]
            q0 = cd.meta["q0"]
            new_q = max(0.0, q0 - val)
            dq = q0 - new_q
            net.load_flow_set[l_pos] = new_q
            if q0 > 1e-12:
                net.load_heat_power[l_pos] = cd.meta["hp0"] * (new_q / q0)
            net.demand[cd.meta["node_pos"]] -= dq
            if net.thermal and cd.meta["ret_node_pos"] >= 0 and cd.meta["ret_node_pos"] != cd.meta["node_pos"]:
                net.demand[cd.meta["ret_node_pos"]] += dq
        elif cd.kind == "coupling_shift":
            plan = calc.energy_coupling_plans[cd.meta["cpl_idx"]]
            if abs(cd.meta["cs0"]) > 1e-8 and hasattr(plan, "controlled_setpoint"):
                plan.controlled_setpoint = max(0.0, cd.meta["cs0"] + val)
            elif abs(cd.meta["es0"]) > 1e-8 and hasattr(plan, "electric_setpoint"):
                plan.electric_setpoint = max(0.0, cd.meta["es0"] + val)


def _compute_control_jacobian_Bu(
    calc,
    ctrls: Sequence[_MEControlDef],
    snapshot: dict,
    x_ref: np.ndarray,
    u_ref: np.ndarray,
    f_ref: np.ndarray,
    linear_cache: Optional[Dict[int, Tuple[np.ndarray, np.ndarray]]] = None,
) -> csc_matrix:
    """稀疏构建多能流控制-残差雅可比 B_u = dF/du。

    对于负荷削减与无功支持控制（ac_load_shed / ac_q_support / fluid_load_shed），
    其对残差向量的偏导在固定拓扑下为状态无关的稀疏常数列，仅首轮求取并缓存复用；
    仅对少量非线性柔性/耦合控制（压比、供温、耦合单元）每步刷新有限差分，可将大网恢复耗时降低一个数量级以上。
    """
    n = f_ref.size
    m = len(ctrls)
    if m == 0:
        return csc_matrix((n, 0), dtype=np.float64)

    cols_data: List[np.ndarray] = []
    cols_rows: List[np.ndarray] = []
    cols_idx: List[np.ndarray] = []

    const_kinds = ("ac_load_shed", "ac_q_support", "ac_gen_redispatch", "fluid_load_shed")
    need_restore = False

    for j, cd in enumerate(ctrls):
        if linear_cache is not None and cd.kind in const_kinds and j in linear_cache:
            nz_r, nz_d = linear_cache[j]
            if nz_r.size:
                cols_rows.append(nz_r)
                cols_idx.append(np.full(nz_r.size, j, dtype=np.int32))
                cols_data.append(nz_d)
            continue

        span = max(abs(cd.u_hi - cd.u_lo), 1.0)
        eps = max(1e-6 * span, 1e-7)
        if u_ref[j] + eps > cd.u_hi and u_ref[j] - eps >= cd.u_lo:
            eps = -eps
        u_pert = u_ref.copy()
        u_pert[j] += eps
        _apply_me_controls(calc, ctrls, snapshot, u_pert)
        need_restore = True
        f_pert, _ = calc._build_newton_system(x_ref, return_jacobian=False)
        df = (np.asarray(f_pert, dtype=np.float64) - f_ref) / eps
        nz = np.flatnonzero(np.abs(df) > 1e-12)
        nz_r = nz.astype(np.int32)
        nz_d = df[nz].copy()
        if linear_cache is not None and cd.kind in const_kinds:
            linear_cache[j] = (nz_r, nz_d)
        if nz_r.size:
            cols_rows.append(nz_r)
            cols_idx.append(np.full(nz_r.size, j, dtype=np.int32))
            cols_data.append(nz_d)

    if need_restore:
        _apply_me_controls(calc, ctrls, snapshot, u_ref)
    if not cols_rows:
        return csc_matrix((n, m), dtype=np.float64)
    return csc_matrix(
        (np.concatenate(cols_data), (np.concatenate(cols_rows), np.concatenate(cols_idx))),
        shape=(n, m),
    )


def restore_multi_energy_feasibility_min_cost(
    calc,
    *,
    screen_result: Optional[MESolvabilityScreenResult] = None,
    x_init: Optional[np.ndarray] = None,
    security_margin: float = 1.04,
    max_iter: int = 24,
    tol: float = 1e-8,
    v_safe: float = 0.0,
    w_v_safe: float = 12.0,
    pot_safe_ratio: float = 0.0,
    apply_to_calc: bool = False,
) -> MERestorationResult:
    """柱石 III：ME-SG-MCFR 多能互补协同最小代价可行性恢复。"""
    t0 = time.perf_counter()
    if not getattr(calc, "_prepared", False):
        calc.prepare()
    x_base = np.asarray(calc.x if x_init is None else x_init, dtype=np.float64).copy()

    if screen_result is None or screen_result.closest_state is None or screen_result.boundary_normal is None:
        screen_result = screen_multi_energy_solvability(calc, x_base, tol=tol, enable_homotopy_verify=True)

    if screen_result.verdict == "solvable" and screen_result.converged_state is not None:
        return MERestorationResult(
            restored=True,
            weighted_cost=0.0,
            total_elec_shed_mw=0.0,
            total_fluid_shed_by_domain={},
            total_equivalent_shed_mw=0.0,
            total_coupling_shift_mw=0.0,
            total_flex_adj_score=0.0,
            bottleneck_domain="none",
            post_nr_converged=True,
            post_nr_iterations=0,
            post_espr_converged=True,
            post_residual_inf=screen_result.residual_inf,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            restored_state=screen_result.converged_state,
            message="already solvable; zero restoration needed",
        )

    ctrls, snapshot = _collect_me_controls(calc)
    m = len(ctrls)
    n = x_base.size
    if m == 0:
        return MERestorationResult(
            restored=False, weighted_cost=np.inf, total_elec_shed_mw=0.0,
            total_fluid_shed_by_domain={}, total_equivalent_shed_mw=0.0,
            total_coupling_shift_mw=0.0, total_flex_adj_score=0.0,
            bottleneck_domain=screen_result.bottleneck_domain,
            post_nr_converged=False, post_nr_iterations=0, post_espr_converged=False,
            post_residual_inf=np.inf, elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            message="no controllable multi-energy resources available",
        )

    u_lo = np.array([c.u_lo for c in ctrls], dtype=np.float64)
    u_hi = np.array([c.u_hi for c in ctrls], dtype=np.float64)
    w_vec = np.array([c.weight for c in ctrls], dtype=np.float64)
    is_shed = np.array([c.is_shed for c in ctrls], dtype=bool)
    mw_fac = np.array([c.mw_equiv_factor for c in ctrls], dtype=np.float64)
    u_scale = np.maximum(np.maximum(np.abs(u_hi), np.abs(u_lo)), 1e-3)
    # 跨量纲成本标准化：使相同等值 MW 切负荷在不同能源域承受一致经济惩罚
    w_eff_base = w_vec * np.maximum(mw_fac / 100.0, 0.05) / np.maximum(u_scale, 1e-3)

    x_cur = screen_result.closest_state.copy()
    w_star = screen_result.boundary_normal.copy()
    u_cur = np.zeros(m, dtype=np.float64)

    _, _, thermal_kw_mask, fluid_hyd_mask = _build_masks(calc)
    kw_to_pu = _get_kw_to_pu_scale(calc)
    cfg_check = MEESPRConfig(tol=tol, max_iter_damped=18, max_iter_sqd_lm=20, use_homotopy=False)

    # 识别交流电压未知状态索引与各流体自由势参考值，供可选积极集运行安全下界使用
    ac_v_idx = np.empty(0, dtype=np.int64)
    if calc.ac_calc is not None and int(getattr(calc, "ac_size", 0)) > 0 and int(calc.ac_calc.n_V) > 0:
        ac_v_idx = np.arange(int(calc.ac_calc.n_theta), int(calc.ac_calc.n_theta + calc.ac_calc.n_V), dtype=np.int64)
    pot_safe_indices: List[int] = []
    pot_safe_targets: List[float] = []
    if pot_safe_ratio > 0.0:
        for s_name, s_calc in calc.fluid_calcs.items():
            sl_s = calc.fluid_state_slices[s_name]
            n_free_s = int(s_calc.network.free_node_pos.size)
            if n_free_s > 0:
                p_ref = float(np.median(s_calc.network.fixed_potential)) if s_calc.network.fixed_potential.size else 1.0
                p_tgt = float(pot_safe_ratio) * max(p_ref, 1e-6)
                for off_i in range(n_free_s):
                    pot_safe_indices.append(sl_s.start + off_i)
                    pot_safe_targets.append(p_tgt)
    pot_safe_idx_arr = np.array(pot_safe_indices, dtype=np.int64)
    pot_safe_tgt_arr = np.array(pot_safe_targets, dtype=np.float64)

    def _bounds_satisfied(x_chk: np.ndarray) -> bool:
        if v_safe > 0.0 and ac_v_idx.size > 0 and bool(np.any(x_chk[ac_v_idx] < v_safe - 1e-3)):
            return False
        if pot_safe_ratio > 0.0 and pot_safe_idx_arr.size > 0 and bool(np.any(x_chk[pot_safe_idx_arr] < pot_safe_tgt_arr * 0.999)):
            return False
        return True

    bu_linear_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

    try:
        # 1) 边界法向灵敏度引导限幅初值（优先柔性调控与跨能域替代，切负荷封顶 22%）
        F0, J0 = calc._build_newton_system(x_cur, return_jacobian=True, jacobian_format="csc")
        F0 = np.asarray(F0, dtype=np.float64).copy()
        B0 = _compute_control_jacobian_Bu(calc, ctrls, snapshot, x_cur, u_cur, F0, linear_cache=bu_linear_cache)
        sens = np.asarray(B0.T @ w_star, dtype=np.float64)
        # 灵敏度方向：向 -sens/w_eff 移动以缩小残差能量
        raw_dir = -sens / np.maximum(w_eff_base, 1e-6)
        # 归一化步长并限幅
        step_dir = np.zeros(m, dtype=np.float64)
        for j in range(m):
            if raw_dir[j] > 0.0 and u_hi[j] > 0.0:
                step_dir[j] = raw_dir[j]
            elif raw_dir[j] < 0.0 and u_lo[j] < 0.0:
                step_dir[j] = raw_dir[j]
        max_rel = float(np.max(np.abs(step_dir) / u_scale)) if m else 0.0
        if max_rel > 1e-12:
            norm_step = step_dir / max_rel
            for j in range(m):
                cap = 0.22 if is_shed[j] else 0.65
                u_cur[j] = float(np.clip(cap * norm_step[j], u_lo[j], u_hi[j]))

        # 2) 联合免平方化稀疏 SQD-KKT 优化（有界平滑 l1 IRLS 聚焦少数瓶颈节点）
        tau_s = 0.12
        delta_k = 1e-2
        delta_x2 = 1e-4

        for _it in range(max_iter):
            _apply_me_controls(calc, ctrls, snapshot, u_cur)
            F_k, J_k = calc._build_newton_system(x_cur, return_jacobian=True, jacobian_format="csc")
            F_k = np.asarray(F_k, dtype=np.float64).copy()
            J_csc = J_k if isinstance(J_k, csc_matrix) else csc_matrix(J_k)
            row_inv, fp_floor = _compute_row_scaling_and_fp_floor(J_csc, x_cur, fluid_hyd_mask, tol)

            if _is_me_converged(
                F_k, tol * 10.0, row_inv_scale=row_inv,
                thermal_kw_mask=thermal_kw_mask, fluid_hyd_mask=fluid_hyd_mask,
                kw_to_pu_scale=kw_to_pu, row_fp_floor=fp_floor,
            ) and _check_multi_energy_physical_valid(calc, x_cur) and _bounds_satisfied(x_cur):
                break

            _, dr, _, _, _ = ruiz_equilibrate_csc(J_csc, num_iters=2)
            B_k = _compute_control_jacobian_Bu(calc, ctrls, snapshot, x_cur, u_cur, F_k, linear_cache=bu_linear_cache)

            # 有界平滑 l1 (pseudo-Huber) 局部二次刚度与梯度（零点严格有界，不发生 50x 刚度暴涨）
            u_rel = u_cur / np.maximum(u_scale, 1e-3)
            h_u = np.empty(m, dtype=np.float64)
            g_u = np.empty(m, dtype=np.float64)
            for j in range(m):
                if is_shed[j]:
                    denom = float(np.sqrt((u_rel[j] / tau_s) ** 2 + 1.0))
                    h_u[j] = w_eff_base[j] / denom
                    g_u[j] = w_eff_base[j] * u_cur[j] / denom
                else:
                    h_u[j] = w_eff_base[j]
                    g_u[j] = w_eff_base[j] * u_cur[j]

            # 组装免平方化 (2n + m [+ m_safe]) x (2n + m [+ m_safe]) 方阵对称准定 SQD-KKT 系统
            Dr_mat = diags(dr, format="csc")
            J_s = Dr_mat @ J_csc
            B_s = Dr_mat @ B_k

            # 若启用了运行安全下界（v_safe / pot_safe_ratio），收集当前越界节点构成方阵积极集对偶块
            safe_rows: List[int] = []
            safe_cols: List[int] = []
            safe_vals: List[float] = []
            safe_rhs_list: List[float] = []
            if v_safe > 0.0 and ac_v_idx.size > 0:
                v_viol = v_safe - x_cur[ac_v_idx]
                act_v = np.flatnonzero(v_viol > 0.0)
                w_vp = float(np.sqrt(max(w_v_safe, 0.5)))
                for loc_r, vi_loc in enumerate(act_v.tolist()):
                    safe_rows.append(len(safe_rhs_list))
                    safe_cols.append(int(ac_v_idx[vi_loc]))
                    safe_vals.append(w_vp)
                    safe_rhs_list.append(w_vp * float(v_viol[vi_loc]))
            if pot_safe_ratio > 0.0 and pot_safe_idx_arr.size > 0:
                p_viol = pot_safe_tgt_arr - x_cur[pot_safe_idx_arr]
                act_p = np.flatnonzero(p_viol > 0.0)
                w_pp = float(np.sqrt(max(w_v_safe, 0.5)))
                for pi_loc in act_p.tolist():
                    denom_p = max(float(pot_safe_tgt_arr[pi_loc]), 1.0)
                    safe_rows.append(len(safe_rhs_list))
                    safe_cols.append(int(pot_safe_idx_arr[pi_loc]))
                    safe_vals.append(w_pp / denom_p)
                    safe_rhs_list.append(w_pp * float(p_viol[pi_loc]) / denom_p)

            n_safe = len(safe_rhs_list)
            if n_safe > 0:
                C_safe = csc_matrix((safe_vals, (safe_rows, safe_cols)), shape=(n_safe, n), dtype=np.float64)
                K_kkt = bmat(
                    [
                        [delta_k * speye(n, format="csc"), None, J_s, B_s],
                        [None, delta_k * speye(n_safe, format="csc"), C_safe, None],
                        [J_s.T, C_safe.T, -delta_x2 * speye(n, format="csc"), None],
                        [B_s.T, None, None, -diags(np.maximum(h_u, 1e-8), format="csc")],
                    ],
                    format="csc",
                )
                rhs_kkt = np.concatenate((-(dr * F_k), np.array(safe_rhs_list, dtype=np.float64), np.zeros(n, dtype=np.float64), g_u))
            else:
                K_kkt = bmat(
                    [
                        [delta_k * speye(n, format="csc"), J_s, B_s],
                        [J_s.T, -delta_x2 * speye(n, format="csc"), None],
                        [B_s.T, None, -diags(np.maximum(h_u, 1e-8), format="csc")],
                    ],
                    format="csc",
                )
                rhs_kkt = np.concatenate((-(dr * F_k), np.zeros(n, dtype=np.float64), g_u))

            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", MatrixRankWarning)
                    sol_kkt = np.asarray(spsolve(K_kkt, rhs_kkt), dtype=np.float64)
            except Exception:
                delta_k = min(delta_k * 10.0, 10.0)
                continue

            if not np.all(np.isfinite(sol_kkt)):
                delta_k = min(delta_k * 10.0, 10.0)
                continue

            dx_k = sol_kkt[n + n_safe : 2 * n + n_safe]
            du_k = sol_kkt[2 * n + n_safe :]
            safe_pen_cur = 0.0
            if v_safe > 0.0 and ac_v_idx.size > 0:
                safe_pen_cur += 0.5 * float(w_v_safe) * float(np.sum(np.maximum(v_safe - x_cur[ac_v_idx], 0.0) ** 2))
            if pot_safe_ratio > 0.0 and pot_safe_idx_arr.size > 0:
                safe_pen_cur += 0.5 * float(w_v_safe) * float(np.sum((np.maximum(pot_safe_tgt_arr - x_cur[pot_safe_idx_arr], 0.0) / np.maximum(pot_safe_tgt_arr, 1.0)) ** 2))
            phi_cur = 0.5 * float(np.dot(dr * F_k, dr * F_k)) + safe_pen_cur

            # 回溯线搜索接受
            step_acc = False
            alp = 1.0
            for _ls in range(8):
                x_try = _project_multi_energy_state(calc, x_cur + alp * dx_k, v_floor=cfg_check.electric_v_floor)
                u_try = np.clip(u_cur + alp * du_k, u_lo, u_hi)
                _apply_me_controls(calc, ctrls, snapshot, u_try)
                F_try, _ = calc._build_newton_system(x_try, return_jacobian=False)
                F_try = np.asarray(F_try, dtype=np.float64).copy()
                safe_pen_try = 0.0
                if v_safe > 0.0 and ac_v_idx.size > 0:
                    safe_pen_try += 0.5 * float(w_v_safe) * float(np.sum(np.maximum(v_safe - x_try[ac_v_idx], 0.0) ** 2))
                if pot_safe_ratio > 0.0 and pot_safe_idx_arr.size > 0:
                    safe_pen_try += 0.5 * float(w_v_safe) * float(np.sum((np.maximum(pot_safe_tgt_arr - x_try[pot_safe_idx_arr], 0.0) / np.maximum(pot_safe_tgt_arr, 1.0)) ** 2))
                phi_try = 0.5 * float(np.dot(dr * F_try, dr * F_try)) + safe_pen_try
                if np.isfinite(phi_try) and phi_try < phi_cur * 0.995:
                    x_cur, u_cur = x_try, u_try
                    delta_k = max(delta_k * 0.5, 1e-5)
                    step_acc = True
                    break
                alp *= 0.5
            if not step_acc:
                delta_k = min(delta_k * 4.0, 10.0)

        # 3) 安全裕度校验：施加 security_margin（1.04x）并用 ME-ESPR 验证；若仍未达稳态或欠压则做靶向最小比例放大兜底
        u_final = np.clip(u_cur * float(security_margin), u_lo, u_hi)
        _apply_me_controls(calc, ctrls, snapshot, u_final)
        ok_espr, x_espr, F_espr, raw_espr, _ = run_me_espr_newton(calc, x_cur, tol=tol, config=cfg_check)
        if ok_espr and (not _bounds_satisfied(x_espr)):
            ok_espr = False

        if not ok_espr:
            # 沿着当前优化出的稀疏靶向控制方向二分搜索最小可行倍率（仍保持极低总切负荷）
            u_dir = u_cur.copy()
            if float(np.linalg.norm(u_dir)) < 1e-9:
                u_dir = np.clip(-sens / np.maximum(w_eff_base, 1e-6), u_lo, u_hi)
            # 若高权重切负荷仍不够，允许沿瓶颈域灵敏度补齐
            lo_s, hi_s = 1.0, 1.0
            found_hi = False
            for mult in (1.25, 1.6, 2.2, 3.5, 6.0):
                u_t = np.clip(u_dir * mult, u_lo, u_hi)
                _apply_me_controls(calc, ctrls, snapshot, u_t)
                ok_t, x_t, F_t, raw_t, _ = run_me_espr_newton(calc, x_cur, tol=tol, config=cfg_check)
                if ok_t and _bounds_satisfied(x_t):
                    hi_s = mult
                    x_espr, F_espr, raw_espr = x_t, F_t, raw_t
                    found_hi = True
                    break
                lo_s = mult

            if not found_hi:
                # 兜底：在瓶颈域非零切负荷上温和补充使之可解，再二分精修
                b_dom = screen_result.bottleneck_domain
                u_full = u_hi.copy()
                for j, cd in enumerate(ctrls):
                    if cd.kind == "ac_gen_redispatch":
                        u_full[j] = 0.85 * u_hi[j]
                    elif not cd.is_shed:
                        u_full[j] = u_final[j]
                    elif b_dom not in ("", "none", "unknown", "coupling") and cd.domain != b_dom:
                        u_full[j] = min(u_hi[j], max(u_cur[j], 0.35 * u_hi[j]))
                _apply_me_controls(calc, ctrls, snapshot, u_full)
                ok_f, x_f, F_f, raw_f, _ = run_me_espr_newton(calc, x_cur, tol=tol, config=cfg_check)
                if ok_f and _bounds_satisfied(x_f):
                    # 在 u_final 与 u_full 之间 6 步二分找最小恢复点
                    a_b, b_b = 0.0, 1.0
                    best_u_b, best_x_b, best_F_b, best_r_b = u_full, x_f, F_f, raw_f
                    for _bi in range(6):
                        mid = 0.5 * (a_b + b_b)
                        u_m = np.clip((1.0 - mid) * u_final + mid * u_full, u_lo, u_hi)
                        _apply_me_controls(calc, ctrls, snapshot, u_m)
                        ok_m, x_m, F_m, raw_m, _ = run_me_espr_newton(calc, best_x_b, tol=tol, config=cfg_check)
                        if ok_m and _bounds_satisfied(x_m):
                            b_b = mid
                            best_u_b, best_x_b, best_F_b, best_r_b = u_m, x_m, F_m, raw_m
                        else:
                            a_b = mid
                    u_final = np.clip(best_u_b * security_margin, u_lo, u_hi)
                    _apply_me_controls(calc, ctrls, snapshot, u_final)
                    ok_espr, x_espr, F_espr, raw_espr, _ = run_me_espr_newton(calc, best_x_b, tol=tol, config=cfg_check)
            else:
                for _bi in range(5):
                    mid = 0.5 * (lo_s + hi_s)
                    u_m = np.clip(u_dir * mid, u_lo, u_hi)
                    _apply_me_controls(calc, ctrls, snapshot, u_m)
                    ok_m, x_m, F_m, raw_m, _ = run_me_espr_newton(calc, x_espr, tol=tol, config=cfg_check)
                    if ok_m and _bounds_satisfied(x_m):
                        hi_s = mid
                        x_espr, F_espr, raw_espr = x_m, F_m, raw_m
                    else:
                        lo_s = mid
                u_final = np.clip(u_dir * (hi_s * security_margin), u_lo, u_hi)
                _apply_me_controls(calc, ctrls, snapshot, u_final)
                ok_espr, x_espr, F_espr, raw_espr, _ = run_me_espr_newton(calc, x_espr, tol=tol, config=cfg_check)

        # 3b) 可行域内切负荷回调压缩：保持非切负荷柔性调节不变，先整体二分再按域分项压缩直至紧贴安全裕度下界
        if ok_espr and np.any(is_shed) and float(np.sum(np.abs(u_final[is_shed]))) > 1e-6:
            def _compress_mask(u_in: np.ndarray, mask_c: np.ndarray, x_seed: np.ndarray, F_seed: np.ndarray, r_seed: float):
                lo_c, hi_c = 0.0, 1.0
                best_u_c = u_in.copy()
                best_x_c, best_F_c, best_r_c = x_seed, F_seed, r_seed
                for _bi in range(6):
                    mid_c = 0.5 * (lo_c + hi_c)
                    u_t = u_in.copy()
                    u_t[mask_c] = u_in[mask_c] * mid_c
                    _apply_me_controls(calc, ctrls, snapshot, u_t)
                    ok_t, x_t, F_t, r_t, _ = run_me_espr_newton(calc, best_x_c, tol=tol, config=cfg_check)
                    if ok_t and _bounds_satisfied(x_t):
                        hi_c = mid_c
                        best_u_c, best_x_c, best_F_c, best_r_c = u_t, x_t, F_t, r_t
                    else:
                        lo_c = mid_c
                if hi_c < 0.97:
                    u_comp = best_u_c.copy()
                    margin_c = float(security_margin) if hi_c > 0.05 else 1.02
                    u_comp[mask_c] = np.clip(best_u_c[mask_c] * margin_c, u_lo[mask_c], u_hi[mask_c])
                    _apply_me_controls(calc, ctrls, snapshot, u_comp)
                    ok_c, x_c, F_c, r_c, _ = run_me_espr_newton(calc, best_x_c, tol=tol, config=cfg_check)
                    if ok_c and _bounds_satisfied(x_c):
                        return u_comp, x_c, F_c, r_c
                _apply_me_controls(calc, ctrls, snapshot, u_in)
                return u_in, x_seed, F_seed, r_seed

            u_final, x_espr, F_espr, raw_espr = _compress_mask(u_final, is_shed, x_espr, F_espr, raw_espr)
            # 若存在多个域同时切负荷，分别对非零切负荷域再做一轮定向回调，消除跨能域错配切负荷
            active_shed_doms = sorted(
                set(ctrls[j].domain for j in range(m) if is_shed[j] and abs(u_final[j]) > 1e-6 * u_scale[j])
            )
            if len(active_shed_doms) >= 2:
                for dom_k in active_shed_doms:
                    dom_mask = np.array([is_shed[j] and ctrls[j].domain == dom_k for j in range(m)], dtype=bool)
                    if np.any(dom_mask):
                        u_final, x_espr, F_espr, raw_espr = _compress_mask(u_final, dom_mask, x_espr, F_espr, raw_espr)

        # 4) 调整后独立标准多能流牛顿复验（无增强标准 NR 能否快速收敛）
        post_nr_ok = False
        post_nr_it = 0
        if ok_espr:
            _apply_me_controls(calc, ctrls, snapshot, u_final)
            cfg_plain_nr = MEESPRConfig(
                tol=tol,
                max_iter_damped=30,
                use_warm_start=False,
                use_ruiz=False,
                use_nonmonotone=False,
                use_shamanskii=False,
                use_thermal_vp=True,
                use_sqd_lm=False,
                use_homotopy=False,
            )
            post_nr_ok, _, _, _, _, post_nr_it, _, _, _, _ = _run_me_equilibrated_stride_nr(
                calc, x_base, cfg_plain_nr, max_iter=30
            )

        # 5) 汇总分层动作与等值切负荷指标
        actions: List[MEControlActionItem] = []
        elec_shed_mw = 0.0
        fluid_shed: Dict[str, float] = {}
        eq_shed_mw = 0.0
        cpl_shift_mw = 0.0
        flex_score = 0.0
        weighted_cost = 0.0

        for j, cd in enumerate(ctrls):
            val = float(u_final[j])
            if abs(val) < 1e-6 * u_scale[j]:
                continue
            mw_v = abs(val) * cd.mw_equiv_factor
            cost_j = cd.weight * mw_v
            weighted_cost += cost_j
            if cd.kind == "ac_load_shed":
                elec_shed_mw += mw_v
                eq_shed_mw += mw_v
            elif cd.kind == "fluid_load_shed":
                fluid_shed[cd.domain] = fluid_shed.get(cd.domain, 0.0) + abs(val)
                eq_shed_mw += mw_v
            elif cd.kind == "coupling_shift":
                cpl_shift_mw += mw_v
            else:
                flex_score += abs(val)
            actions.append(
                MEControlActionItem(
                    control_type=cd.kind,
                    domain=cd.domain,
                    device_name=cd.device_name,
                    device_idx=cd.device_idx,
                    delta_value=val * (cd.mw_equiv_factor if cd.kind == "ac_load_shed" else 1.0),
                    unit=cd.unit,
                    weight=cd.weight,
                    cost_contribution=cost_j,
                )
            )
        actions.sort(key=lambda a: a.cost_contribution, reverse=True)

        # 统计恢复后各物理域状态边界（电压、流体势比、热网温度）
        r_min_v = float("nan")
        r_min_pot_ratio = float("nan")
        r_t_min = float("nan")
        r_t_max = float("nan")
        if ok_espr and x_espr is not None:
            if calc.ac_calc is not None and calc.ac_size > 0:
                _, v_fin, _, _ = calc.ac_calc._extract_state_vars(x_espr[: calc.ac_size], update_cache=False)
                if v_fin.size:
                    r_min_v = float(np.min(v_fin))
            pot_ratios = []
            t_vals = []
            for s_name, s_calc in calc.fluid_calcs.items():
                sl_s = calc.fluid_state_slices[s_name]
                n_free_s = int(s_calc.network.free_node_pos.size)
                if n_free_s > 0:
                    pots = x_espr[sl_s.start : sl_s.start + n_free_s]
                    p_ref = float(np.median(s_calc.network.fixed_potential)) if s_calc.network.fixed_potential.size else 1.0
                    pot_ratios.append(float(np.min(pots) / max(p_ref, 1e-6)))
                if getattr(s_calc.network, "thermal", False) and sl_s.stop > sl_s.start + int(s_calc.hydraulic_state_count):
                    tv = x_espr[sl_s.start + int(s_calc.hydraulic_state_count) : sl_s.stop]
                    if tv.size:
                        t_vals.append(tv)
            if pot_ratios:
                r_min_pot_ratio = float(min(pot_ratios))
            if t_vals:
                all_t = np.concatenate(t_vals)
                r_t_min = float(np.min(all_t))
                r_t_max = float(np.max(all_t))

        if not apply_to_calc:
            _apply_me_controls(calc, ctrls, snapshot, np.zeros(m, dtype=np.float64))

        return MERestorationResult(
            restored=bool(ok_espr),
            weighted_cost=float(weighted_cost),
            total_elec_shed_mw=float(elec_shed_mw),
            total_fluid_shed_by_domain=fluid_shed,
            total_equivalent_shed_mw=float(eq_shed_mw),
            total_coupling_shift_mw=float(cpl_shift_mw),
            total_flex_adj_score=float(flex_score),
            bottleneck_domain=screen_result.bottleneck_domain,
            post_nr_converged=bool(post_nr_ok),
            post_nr_iterations=int(post_nr_it),
            post_espr_converged=bool(ok_espr),
            post_residual_inf=float(raw_espr),
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            restored_min_v_ac=r_min_v,
            restored_min_fluid_pot_ratio=r_min_pot_ratio,
            restored_temp_min=r_t_min,
            restored_temp_max=r_t_max,
            actions=actions,
            restored_state=(x_espr if ok_espr else None),
            message=("restored successfully" if ok_espr else "restoration failed"),
        )
    finally:
        if not apply_to_calc:
            _apply_me_controls(calc, ctrls, snapshot, np.zeros(m, dtype=np.float64))


def solve_me_with_q_limits(
    calc,
    *,
    q_limits: Optional[Dict[int, Tuple[float, float]]] = None,
    tol: float = 1e-8,
    max_passes: int = 15,
    config: Optional[MEESPRConfig] = None,
    solver_fn: Optional[Callable[[object, np.ndarray], Tuple[bool, np.ndarray, float, int, int]]] = None,
    detect_lib: bool = True,
    restore_original_ppc: bool = True,
):
    """面向六域耦合多能流系统的无功限值 PV-PQ 双向切换与限幅诱导分岔（LIB）识别接口。

    复用交直流双向 PV-PQ 切换外环与热启动映射，内层默认调用 ME-ESPR-Newton，
    也可通过 solver_fn 接入 NR-Damped / CPF-ME 等算法进行同口径公平对比。
    """
    from lfcore.ill_conditioned_solver import QLimitSwitchResult, solve_hybrid_with_q_limits

    me_cfg = config or MEESPRConfig(tol=tol)

    def _me_inner(c_cur, x0):
        ok, x_s, _, raw_nf, diag = run_me_espr_newton(c_cur, x0, tol=tol, config=me_cfg)
        return ok, x_s, float(raw_nf), int(diag.iterations), int(diag.factorizations)

    inner_fn = solver_fn if solver_fn is not None else _me_inner
    res = solve_hybrid_with_q_limits(
        calc,
        q_limits=q_limits,
        tol=tol,
        max_passes=max_passes,
        solver_fn=inner_fn,
        detect_lib=False,
        restore_original_ppc=restore_original_ppc,
    )
    if (not res.converged) and detect_lib and res.final_calc is not None:
        scr = screen_multi_energy_solvability(res.final_calc, tol=tol, enable_homotopy_verify=True)
        if scr.verdict == "unsolvable":
            return QLimitSwitchResult(
                status="lib_unsolvable",
                converged=False,
                passes=res.passes,
                total_iterations=res.total_iterations,
                total_factorizations=res.total_factorizations,
                elapsed_ms=res.elapsed_ms,
                limited_gen_rows=res.limited_gen_rows,
                limited_gen_bounds=res.limited_gen_bounds,
                pv_to_pq_events=res.pv_to_pq_events,
                pq_to_pv_releases=res.pq_to_pv_releases,
                residual_norm=res.residual_norm,
                min_v_ac=res.min_v_ac,
                final_x=res.final_x,
                final_calc=res.final_calc,
                lib_screen_result=scr,
                message=f"多能流无功限值切换触发跨能域 LIB（瓶颈能域={scr.bottleneck_domain}）",
            )
    return res

