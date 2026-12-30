#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""纯交流微电网（Pure-AC IEEE33/69-MG）与纯直流微电网（Pure-DC 24-bus MG）专项公平无偏基准实验。

全部严格采用标准统计权重 w_k = 1 / sigma_k^2（s_0 = 1.0）、统一 CHOLMOD AAT 稀疏后端、
统一外部对称验收门槛（reported_conv 且 ||dx||_inf <= 5e-5），验证本文方法在 K_vsc = empty 时
无损退化并全面优于常规算法。
"""

from __future__ import annotations

import math
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.sparse import csc_matrix, diags

ROOT = Path(r"d:\codex\analysis")
SCRIPTS_DIR = ROOT / "docs" / "paper" / "ieee_tsg_microgrid_se" / "scripts"
for p in (ROOT, SCRIPTS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from algorithm_parameters import StateEstimationParameters
from lfcore.ac_lf import ACPowerFlowCalc
from lfcore.dc_lf import DCPowerFlowCalc
from model.ac_array_model import BRANCH_COLS as AC_BR, BREAK_COLS as AC_BK, BUS_COLS as AC_BUS, LOAD_COLS as AC_LD, build_ac_ppc_from_e_file
from model.dc_array_model import BRANCH_COLS as DC_BR, BREAK_COLS as DC_BK, BUS_COLS as DC_BUS, LOAD_COLS as DC_LD, build_dc_ppc_from_e_file
from model.meas_type import (
    DEVICE_TYPE_ACBranch,
    DEVICE_TYPE_ACBreak,
    DEVICE_TYPE_ACGenerator,
    DEVICE_TYPE_ACLoad,
    DEVICE_TYPE_ACZeroBranch,
    MEAS_TYPE_I_FROM,
    MEAS_TYPE_I_GEN,
    MEAS_TYPE_I_LOAD,
    MEAS_TYPE_I_TO,
)
from secore.ac_se import ACStateEstimator
from secore.dc_se import DCStateEstimator
from secore.se_math import CholmodAAtNormalEquationSolver
from run_ieee33_69_experiments import IEEE33_BRANCHES, IEEE33_LOADS, IEEE69_BRANCHES, IEEE69_LOADS, LF_PARAMS
from run_mg_experiments import SE_PARAMS_BASE, write_meas

WEIGHT_SCALE_S0 = 1.0
UNIFIED_STAT_TOL = 5e-5


def _w_sigma(sigma: float) -> float:
    return float(WEIGHT_SCALE_S0 / (sigma * sigma))


def _is_unified_conv(reported: bool, last_step: float) -> bool:
    return bool(reported) and math.isfinite(last_step) and (last_step <= UNIFIED_STAT_TOL)


def _active_table_single(est):
    if hasattr(est, "_common_measurement_plan_table"):
        plans = getattr(est, "_measurement_plan_tables", None)
        if plans is not None:
            return est._common_measurement_plan_table(plans).table
    if hasattr(est, "_active_measurements") and est._active_measurements is not None:
        return getattr(est._active_measurements, "table", None)
    return getattr(getattr(est, "measurements", None), "table", None)


def _compute_cond_single(est) -> float:
    x0 = est.initial_state(flat=True)
    tbl = _active_table_single(est)
    H = est.jacobian_sparse(x0)
    w = np.maximum(np.asarray(tbl.weight, dtype=np.float64), 0.0)
    G = (H.T @ (diags(w) @ H)).toarray()
    ev = np.linalg.eigvalsh(0.5 * (G + G.T))
    ev = ev[ev > 1e-12]
    if ev.size < 2:
        return float("inf")
    return float(ev[-1] / ev[0])


def _compute_diag_scaled_cond_single(est) -> float:
    """计算对角均衡后正规矩阵 D^{-1/2} G D^{-1/2} 的条件数。"""
    x0 = est.initial_state(flat=True)
    tbl = _active_table_single(est)
    H = est.jacobian_sparse(x0)
    w = np.maximum(np.asarray(tbl.weight, dtype=np.float64), 0.0)
    G = (H.T @ (diags(w) @ H)).toarray()
    G = 0.5 * (G + G.T)
    d = np.sqrt(np.maximum(np.diag(G), 1e-18))
    Gs = G / np.outer(d, d)
    ev = np.linalg.eigvalsh(0.5 * (Gs + Gs.T))
    ev = ev[ev > 1e-12]
    if ev.size < 2:
        return float("inf")
    return float(ev[-1] / ev[0])


def _solve_fair_baseline_single(est, mode: str, *, tol: float = 1e-6, stat_tol: float = UNIFIED_STAT_TOL, max_iter: int = 80):
    """纯交流/纯直流通用公平基线求解器（与主求解器共享同一 CHOLMOD AAT 稀疏后端）。"""
    x = est.initial_state(flat=True).copy()
    tbl = _active_table_single(est)
    z = np.asarray(tbl.value, dtype=np.float64)
    w = np.asarray(tbl.weight, dtype=np.float64)
    dt = np.asarray(tbl.device_type_code, dtype=np.int16)
    mt = np.asarray(tbl.meas_type_code, dtype=np.int16)

    curr_mask = np.isin(mt, (MEAS_TYPE_I_FROM, MEAS_TYPE_I_TO, MEAS_TYPE_I_GEN, MEAS_TYPE_I_LOAD)) & np.isin(
        dt, (DEVICE_TYPE_ACBranch, DEVICE_TYPE_ACBreak, DEVICE_TYPE_ACZeroBranch, DEVICE_TYPE_ACGenerator, DEVICE_TYPE_ACLoad)
    )
    is_sq = (mode == "sq_curr") and bool(np.any(curr_mask))
    is_lm = (mode == "std_lm")
    lam = 1e-3 if is_lm else 0.0

    v_cols = np.asarray(getattr(est, "voltage_cols", ()), dtype=np.int32)
    if v_cols.size == 0 and hasattr(est, "n_angle") and hasattr(est, "base_switch_re"):
        v_cols = np.arange(int(est.n_angle), int(est.base_switch_re), dtype=np.int32)
    elif v_cols.size == 0 and hasattr(est, "n_bus"):
        v_cols = np.arange(0, int(est.n_bus), dtype=np.int32)
    v_lo, v_hi = float(est._effective_voltage_min()), float(est.voltage_max)

    aat = CholmodAAtNormalEquationSolver(assume_fixed_pattern=False, ordering_method="amd", two_level_factorization=True)
    t0 = time.perf_counter()
    conv = False
    last_step = float("inf")
    iters = 0

    def _eval_obj(xv):
        h = np.asarray(est.evaluate(xv), dtype=np.float64)
        if is_sq:
            r = z - h
            r_sq = r.copy()
            r_sq[curr_mask] = (z[curr_mask] ** 2) - (h[curr_mask] ** 2)
            w_eff = w.copy()
            w_eff[curr_mask] = w[curr_mask] / np.maximum(4.0 * (np.maximum(z[curr_mask], 1e-3) ** 2), 1e-6)
            return h, r_sq, w_eff, 0.5 * float(np.sum(w_eff * (r_sq ** 2)))
        r = z - h
        return h, r, w, 0.5 * float(np.sum(w * (r ** 2)))

    h, r, w_eff, obj = _eval_obj(x)
    for it in range(1, max_iter + 1):
        iters = it
        H = est.jacobian_sparse(x).tocsr()
        if is_sq:
            scale = np.ones_like(z)
            scale[curr_mask] = 2.0 * h[curr_mask]
            H_eff = diags(scale) @ H
        else:
            H_eff = H
        sw = np.sqrt(np.maximum(w_eff, 0.0))
        A = (diags(sw) @ H_eff).tocsr()
        rhs = np.asarray(H_eff.T @ (w_eff * r), dtype=np.float64).ravel()
        try:
            dx, _ = aat.solve(csc_matrix(A.T), rhs, damping=max(lam, 1e-11), return_factor_diag=False, allow_slow_fallback=True)
        except Exception:
            break
        if dx is None or not np.all(np.isfinite(dx)):
            break
        max_dx_raw = float(np.max(np.abs(dx)))
        if max_dx_raw > 0.5:
            dx = dx * (0.5 / max_dx_raw)

        accepted = False
        best_x, best_h, best_r, best_w, best_obj, best_step = x, h, r, w_eff, obj, 0.0
        for alpha in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125):
            xc = x + alpha * dx
            if v_cols.size:
                xc[v_cols] = np.clip(xc[v_cols], v_lo, v_hi)
            hc, rc, wc, objc = _eval_obj(xc)
            if np.isfinite(objc) and objc < obj:
                best_x, best_h, best_r, best_w, best_obj, best_step = xc, hc, rc, wc, objc, float(np.max(np.abs(xc - x)))
                accepted = True
                break
        if accepted:
            obj_drop = abs(obj - best_obj)
            x, h, r, w_eff, obj = best_x, best_h, best_r, best_w, best_obj
            last_step = best_step
            if is_lm:
                lam = max(lam * 0.3, 1e-10)
            if last_step <= tol:
                conv = True
                break
            if last_step <= stat_tol and obj_drop <= max(1e-12, 1e-10 * (abs(obj) + 1.0)):
                conv = True
                break
        else:
            if is_lm:
                lam = min(max(lam * 10.0, 1e-4), 1e4)
                if lam >= 1e4:
                    break
            else:
                break
    ms = (time.perf_counter() - t0) * 1000.0
    return _is_unified_conv(conv, last_step), iters, x, ms, last_step


# ==============================================================================
# 1. 纯交流微电网（Pure-AC IEEE33-MG / IEEE69-MG，K_vsc = empty）
# ==============================================================================
def build_pure_ac_mg_e(which: str, *, light_standby: bool = True, artificial_small_x: float | None = None) -> tuple[str, dict]:
    v_ac = 12.66
    p_base = 10.0
    z_base = (v_ac ** 2) / p_base
    if which == "IEEE33":
        orig_brs = IEEE33_BRANCHES
        orig_lds = list(IEEE33_LOADS)
        ac_n = 36
        ac_branches = []
        for k, (u, v, r, x) in enumerate(orig_brs, 1):
            uu = 35 if u == 1 else u
            ac_branches.append((k, f"ac_ln_{uu}_{v}", uu, v, r / z_base, x / z_base, 0.0))
        ac_branches.append((len(ac_branches) + 1, "ac_short_36_6", 36, 6, 1.0e-4, 1.5e-4, 0.001))
        ac_breakers = [
            (1, "ac_bk_pcc", 1, 34),
            (2, "ac_bk_tie1", 34, 35),
            (3, "ac_bk_tie2", 34, 35),
            (4, "ac_bk_f_sub", 35, 36),
            (5, "ac_bk_tie_12_22", 12, 22),
            (6, "ac_bk_tie_8_21", 8, 21),
        ]
        light_nodes = {17, 18, 32, 33}
        pv_ac = [(1, "ac_pv_14", 14, 0.45, 0.10), (2, "ac_pv_30", 30, 0.55, 0.12)]
    else:
        orig_brs = IEEE69_BRANCHES
        orig_lds = list(IEEE69_LOADS)
        ac_n = 72
        ac_branches = []
        for k, (u, v, r, x) in enumerate(orig_brs, 1):
            uu = 71 if u == 1 else u
            ac_branches.append((k, f"ac_ln_{uu}_{v}", uu, v, r / z_base, x / z_base, 0.0))
        ac_branches.append((len(ac_branches) + 1, "ac_short_72_9", 72, 9, 1.0e-4, 1.2e-4, 0.001))
        ac_breakers = [
            (1, "ac_bk_pcc", 1, 70),
            (2, "ac_bk_tie1", 70, 71),
            (3, "ac_bk_tie2", 70, 71),
            (4, "ac_bk_f_sub", 71, 72),
            (5, "ac_bk_tie_11_43", 11, 43),
            (6, "ac_bk_tie_15_46", 15, 46),
            (7, "ac_bk_tie_50_59", 50, 59),
            (8, "ac_bk_tie_27_65", 27, 65),
        ]
        light_nodes = {26, 27, 34, 35, 64, 65}
        pv_ac = [(1, "ac_pv_21", 21, 0.50, 0.12), (2, "ac_pv_49", 49, 0.65, 0.15), (3, "ac_pv_61", 61, 0.70, 0.18)]

    ac_loads = []
    for k, (b, p_kw, q_kvar) in enumerate(orig_lds, 1):
        if light_standby and b in light_nodes:
            p_mw, q_mvar = 0.0005, 0.0002
        else:
            p_mw, q_mvar = p_kw / 1000.0, q_kvar / 1000.0
        ac_loads.append((k, f"ac_ld_{b}", b, p_mw, q_mvar))

    if artificial_small_x is not None:
        nxt = len(ac_branches) + 1
        for _, nm, u, v in ac_breakers:
            ac_branches.append((nxt, nm, u, v, artificial_small_x * 0.2, artificial_small_x, 0.0))
            nxt += 1
        bk_block = ""
    else:
        bk_lines = "\n".join(f"# {i} {nm} {u} {v} 1 1" for i, nm, u, v in ac_breakers)
        bk_block = f"<ACBreak>\n@ idx name i_node j_node closed_status run_stat\n{bk_lines}\n</ACBreak>\n"

    ac_nodes = "\n".join(f"# {i} ac_b{i} {v_ac} {v_ac} 0.0 1 1" for i in range(1, ac_n + 1))
    ac_br_lines = "\n".join(f"# {i} {nm} {u} {v} {r:.8f} {x:.8f} {b:.6f} 1 10.0" for i, nm, u, v, r, x, b in ac_branches)
    ac_gen_lines = "\n".join(
        [f"# 1 ac_pcc 1 SLACK 0.0 0.0 {v_ac * 1.02:.5f} 1.0 -20.0 30.0 -20.0 20.0 1"]
        + [f"# {k+1} {nm} {b} PQ {p:.5f} {q:.5f} {v_ac} 1.0 0.0 10.0 -5.0 5.0 1" for k, nm, b, p, q in pv_ac]
    )
    ac_ld_lines = "\n".join(f"# {i} {nm} {b} {p:.6f} 1.0 0.0 0.0 {q:.6f} 1.0 0.0 0.0 1" for i, nm, b, p, q in ac_loads)

    e_txt = f"""<!System=PureAC_{which}_MG!>
<Model>
@ p_base u_unit p_unit i_unit
# {p_base} kV MW kA
</Model>

<ACNode>
@ idx name vbase voltage angle isl run_stat
{ac_nodes}
</ACNode>

<ACBranch>
@ idx name i_node j_node r x b run_stat i_max
{ac_br_lines}
</ACBranch>

{bk_block}

<ACGenerator>
@ idx name node control_type p_set q_set v_set alpha p_min p_max q_min q_max run_stat
{ac_gen_lines}
</ACGenerator>

<ACLoad>
@ idx name node pbase pv0 pv1 pv2 qbase qv0 qv1 qv2 run_stat
{ac_ld_lines}
</ACLoad>
"""
    meta = {
        "ac_buses": ac_n,
        "ac_breakers": len(ac_breakers),
        "small_z_count": sum(1 for _, _, _, _, r, x, _ in ac_branches if (r < 5e-4 and x < 5e-4)),
        "light_nodes": sorted(light_nodes),
    }
    return e_txt, meta


def generate_pure_ac_meas(
    ac_lf: ACPowerFlowCalc,
    rng: np.random.Generator,
    *,
    include_zib_meas: bool = True,
    include_ac_curr: bool = True,
    artificial_small_x: bool = False,
) -> list[tuple]:
    rows = []
    idx = 1

    def add(dt, dn, mt, val, sigma):
        nonlocal idx
        rows.append(f"# {idx} m_{idx} {dt} {dn} {mt} {_w_sigma(sigma):.6f} 1 {float(val):.8f}")
        idx += 1

    res = ac_lf.result
    ppc = ac_lf.ppc
    bus = res["bus"]
    v_base = float(bus[0, AC_BUS["vbase"]])
    p_base = float(ppc.get("baseMVA", 10.0))
    i_base = p_base / (math.sqrt(3.0) * v_base)

    # 母线电压（全网约 55% 母线装表）
    for r in range(bus.shape[0]):
        b_idx = int(bus[r, AC_BUS["idx"]])
        if b_idx == 1 or (b_idx % 2 == 0) or b_idx >= bus.shape[0] - 4:
            v_kv = float(bus[r, AC_BUS["voltage"]]) * v_base
            add("ACNode", str(ppc["bus_name"][r]), "V", v_kv + rng.normal(0.0, 0.004 * v_base), 0.004)

    # 常规支路（主干 + 末端轻载交流电流幅值量测，无偏置截断）
    br = res["branch"]
    for r in range(br.shape[0]):
        nm = str(ppc["branch_name"][r])
        is_bk_art = ("ac_bk_" in nm)
        if is_bk_art and not include_zib_meas:
            continue
        p_mw = float(br[r, AC_BR["i_p"]]) * p_base
        q_mvar = float(br[r, AC_BR["i_q"]]) * p_base
        i_ka = float(br[r, AC_BR["i_c"]]) * i_base
        if is_bk_art or (r % 2 == 0) or ("short" in nm):
            add("ACBranch", nm, "P_FROM", p_mw + rng.normal(0.0, 0.015 * p_base), 0.015)
            add("ACBranch", nm, "Q_FROM", q_mvar + rng.normal(0.0, 0.015 * p_base), 0.015)
        if include_ac_curr and (is_bk_art or True):
            # 覆盖常规与极轻载支路交流电流幅值（物理非负截断零均值高斯噪声）
            i_meas = max(0.0, i_ka + rng.normal(0.0, 0.010 * i_base))
            add("ACBranch", nm, "I_FROM", i_meas, 0.010)

    # 断路器量测（含双母联断路器环电流与功率）
    if (not artificial_small_x) and include_zib_meas and "break" in res and res["break"].shape[0] > 0:
        bk = res["break"]
        for r in range(bk.shape[0]):
            nm = str(ppc["break_name"][r])
            p_mw = float(bk[r, AC_BK["p"]]) * p_base
            q_mvar = float(bk[r, AC_BK["q"]]) * p_base
            i_ka = float(bk[r, AC_BK["current"]]) * i_base
            add("ACBreak", nm, "P_FROM", p_mw + rng.normal(0.0, 0.015 * p_base), 0.015)
            add("ACBreak", nm, "Q_FROM", q_mvar + rng.normal(0.0, 0.015 * p_base), 0.015)
            if include_ac_curr:
                i_meas = max(0.0, i_ka + rng.normal(0.0, 0.010 * i_base))
                add("ACBreak", nm, "I_FROM", i_meas, 0.010)

    # 负荷注入量测（带噪）
    ld = res["load"]
    for r in range(ld.shape[0]):
        nm = str(ppc["load_name"][r])
        p_mw = float(ld[r, AC_LD["p"]]) * p_base
        q_mvar = float(ld[r, AC_LD["q"]]) * p_base
        add("ACLoad", nm, "P_LOAD", p_mw + rng.normal(0.0, 0.030 * p_base), 0.030)
        add("ACLoad", nm, "Q_LOAD", q_mvar + rng.normal(0.0, 0.030 * p_base), 0.030)

    return rows


def extract_pure_ac_errors(est: ACStateEstimator, x: np.ndarray, truth_lf: ACPowerFlowCalc) -> dict:
    est.apply_state(x)
    ppc_e = est._ac_ppc_dict()
    bus_t = truth_lf.result["bus"]
    t_v = {int(bus_t[r, AC_BUS["idx"]]): float(bus_t[r, AC_BUS["voltage"]]) for r in range(bus_t.shape[0])}
    t_a = {int(bus_t[r, AC_BUS["idx"]]): float(bus_t[r, AC_BUS["angle"]]) for r in range(bus_t.shape[0])}
    bus_e = ppc_e["bus"]
    ev, tv, ea, ta = [], [], [], []
    for r in range(bus_e.shape[0]):
        idx = int(bus_e[r, AC_BUS["idx"]])
        if idx in t_v:
            ev.append(float(bus_e[r, AC_BUS["voltage"]]))
            tv.append(t_v[idx])
            ea.append(float(bus_e[r, AC_BUS["angle"]]))
            ta.append(t_a[idx])
    ev, tv = np.asarray(ev), np.asarray(tv)
    ea = np.asarray(ea) - ea[0]
    ta = np.asarray(ta) - ta[0]
    ang_deg = np.degrees(np.arctan2(np.sin(ea - ta), np.cos(ea - ta)))

    br_t = truth_lf.result["branch"]
    t_bi = {str(truth_lf.ppc["branch_name"][r]): float(br_t[r, AC_BR["i_c"]]) for r in range(br_t.shape[0])}
    br_e = ppc_e["branch"]
    ebi, tbi, lerrs = [], [], []
    for r in range(br_e.shape[0]):
        nm = str(ppc_e["branch_name"][r])
        if nm in t_bi and "ac_bk_" not in nm:
            ev_i = float(br_e[r, AC_BR["i_c"]])
            tv_i = t_bi[nm]
            ebi.append(ev_i)
            tbi.append(tv_i)
            if tv_i < 0.03:
                lerrs.append(abs(ev_i - tv_i))
    bk_t = truth_lf.result["break"]
    t_sw = {str(truth_lf.ppc["break_name"][r]): float(bk_t[r, AC_BK["current"]]) for r in range(bk_t.shape[0])}
    esw, tsw = [], []
    if "break" in ppc_e and ppc_e["break"].shape[0] > 0:
        for r in range(ppc_e["break"].shape[0]):
            nm = str(ppc_e["break_name"][r])
            if nm in t_sw:
                esw.append(float(ppc_e["break"][r, AC_BK["current"]]))
                tsw.append(t_sw[nm])
    else:
        for r in range(br_e.shape[0]):
            nm = str(ppc_e["branch_name"][r])
            if nm in t_sw:
                esw.append(float(br_e[r, AC_BR["i_c"]]))
                tsw.append(t_sw[nm])

    tbl = _active_table_single(est)
    z = np.asarray(tbl.value, dtype=np.float64)
    w = np.asarray(tbl.weight, dtype=np.float64)
    h = np.asarray(est.evaluate(x), dtype=np.float64)
    rm = (w > 0.0) & (w < 5e5)
    chi2 = float(np.sum(w[rm] * ((z[rm] - h[rm]) ** 2)))
    return {
        "v_ac_rmse": float(np.sqrt(np.mean((ev - tv) ** 2))),
        "ang_rmse_deg": float(np.sqrt(np.mean(ang_deg ** 2))),
        "i_br_rmse": float(np.sqrt(np.mean((np.asarray(ebi) - np.asarray(tbi)) ** 2))) if ebi else float("nan"),
        "i_sw_rmse": float(np.sqrt(np.mean((np.asarray(esw) - np.asarray(tsw)) ** 2))) if esw else float("nan"),
        "i_light_max": float(np.max(lerrs)) if lerrs else 0.0,
        "chi2": chi2,
    }


def _solve_ac_proposed(ep: Path, mp: Path, *, disable_curvature: bool = False, params: StateEstimationParameters = SE_PARAMS_BASE):
    se = ACStateEstimator(ep, mp, parameters=params, flat_start=True)
    if disable_curvature:
        se._build_ac_current_curvature_matrix = lambda *a, **k: (None, False)
    t0 = time.perf_counter()
    res = se.estimate()
    ms = (time.perf_counter() - t0) * 1000.0
    return se, res, ms


# ==============================================================================
# 2. 纯直流微电网（Pure-DC 24-bus 光储充微电网，K_vsc = empty）
# ==============================================================================
def build_pure_dc_mg_e(*, artificial_small_r: float | None = None) -> tuple[str, dict]:
    v_dc = 1.5
    p_base = 10.0
    dc_n = 24
    # 拓扑：bus 1 主母线I (储能定压站), bus 2 主母线II (由双母联零阻抗直流开关 dc_bk_tie1/2 闭环互联)
    # 4 条辐射/环网馈线经由 4 台直流出线断路器接出，末端有 2 台环网直流联络断路器及 2 条极短低阻母排
    dc_branches = [
        # Feeder 1: 3 -> 4 -> 5 -> 6 -> 7 (PV @ 6, EV @ 5, Light @ 7)
        (1, "dc_ln_3_4", 3, 4, 0.015),
        (2, "dc_ln_4_5", 4, 5, 0.020),
        (3, "dc_ln_5_6", 5, 6, 0.018),
        (4, "dc_ln_6_7", 6, 7, 0.024),
        # Feeder 2: 8 -> 9 -> 10 -> 11 -> 12 (PV @ 10, EV @ 11)
        (5, "dc_ln_8_9", 8, 9, 0.016),
        (6, "dc_ln_9_10", 9, 10, 0.022),
        (7, "dc_ln_10_11", 10, 11, 0.019),
        (8, "dc_ln_11_12", 11, 12, 0.025),
        # Feeder 3: 13 -> 14 -> 15 -> 16 -> 17 -> 18 (PV @ 18, Load @ 15, 17)
        (9, "dc_ln_13_14", 13, 14, 0.014),
        (10, "dc_ln_14_15", 14, 15, 0.021),
        (11, "dc_ln_15_16", 15, 16, 0.017),
        (12, "dc_ln_16_17", 16, 17, 0.020),
        (13, "dc_ln_17_18", 17, 18, 0.023),
        # Feeder 4: 19 -> 20 -> 21 -> 22 -> 23 -> 24 (FuelCell @ 24, EV @ 21, Light @ 23)
        (14, "dc_ln_19_20", 19, 20, 0.016),
        (15, "dc_ln_20_21", 20, 21, 0.019),
        (16, "dc_ln_21_22", 21, 22, 0.022),
        (17, "dc_ln_22_23", 22, 23, 0.018),
        (18, "dc_ln_23_24", 23, 24, 0.021),
        # 2 条极短低阻母排电缆（自动归类至零阻抗组）
        (19, "dc_short_4_9", 4, 9, 1.5e-4),
        (20, "dc_short_14_20", 14, 20, 1.2e-4),
    ]
    dc_breakers = [
        (1, "dc_bk_tie1", 1, 2),       # 双母联零阻抗闭环开关 1
        (2, "dc_bk_tie2", 1, 2),       # 双母联零阻抗闭环开关 2
        (3, "dc_bk_f1", 1, 3),         # 馈线 1 出线断路器
        (4, "dc_bk_f2", 2, 8),         # 馈线 2 出线断路器
        (5, "dc_bk_f3", 1, 13),        # 馈线 3 出线断路器
        (6, "dc_bk_f4", 2, 19),        # 馈线 4 出线断路器
        (7, "dc_bk_ring_7_12", 7, 12), # 环网联络开关 1
        (8, "dc_bk_ring_17_22", 17, 22), # 环网联络开关 2
    ]
    dc_gens = [
        (1, "dc_bess_main", 1, "V", 0.0, 1.53),
        (2, "dc_pv_1", 6, "P", 0.45, 1.50),
        (3, "dc_pv_2", 10, "P", 0.50, 1.50),
        (4, "dc_pv_3", 18, "P", 0.40, 1.50),
        (5, "dc_fc_aux", 24, "P", 0.35, 1.50),
    ]
    dc_lds = [
        (1, "dc_ev_5", 5, 0.65),
        (2, "dc_ld_7", 7, 0.004),
        (3, "dc_ev_11", 11, 0.72),
        (4, "dc_ld_12", 12, 0.30),
        (5, "dc_ld_15", 15, 0.55),
        (6, "dc_ld_17", 17, 0.38),
        (7, "dc_ev_21", 21, 0.68),
        (8, "dc_ld_23", 23, 0.005),
    ]

    if artificial_small_r is not None:
        nxt = len(dc_branches) + 1
        for _, nm, u, v in dc_breakers:
            dc_branches.append((nxt, nm, u, v, artificial_small_r))
            nxt += 1
        bk_block = ""
    else:
        bk_lines = "\n".join(f"# {i} {nm} {u} {v} 1 1" for i, nm, u, v in dc_breakers)
        bk_block = f"<DCBreak>\n@ idx name i_node j_node closed_status run_stat\n{bk_lines}\n</DCBreak>\n"

    dc_nodes = "\n".join(f"# {i} dc_b{i} {v_dc} {v_dc} 1 1" for i in range(1, dc_n + 1))
    dc_br_lines = "\n".join(f"# {i} {nm} {u} {v} {r:.8f} 1 10.0" for i, nm, u, v, r in dc_branches)
    dc_gen_lines = "\n".join(f"# {i} {nm} {b} {ct} {p:.5f} {v:.5f} 0.0 1" for i, nm, b, ct, p, v in dc_gens)
    dc_ld_lines = "\n".join(f"# {i} {nm} {b} {p:.6f} 1.0 0.0 0.0 1" for i, nm, b, p in dc_lds)

    e_txt = f"""<!System=PureDC_24bus_MG!>
<Model>
@ p_base u_unit p_unit i_unit
# {p_base} kV MW kA
</Model>

<DCNode>
@ idx name vbase voltage isl run_stat
{dc_nodes}
</DCNode>

<DCBranch>
@ idx name i_node j_node r run_stat i_max
{dc_br_lines}
</DCBranch>

{bk_block}

<DCGenerator>
@ idx name node control_type p_set v_set droop run_stat
{dc_gen_lines}
</DCGenerator>

<DCLoad>
@ idx name node pbase pv0 pv1 pv2 run_stat
{dc_ld_lines}
</DCLoad>
"""
    meta = {
        "dc_buses": dc_n,
        "dc_breakers": len(dc_breakers),
        "small_r_count": sum(1 for _, _, _, _, r in dc_branches if r < 5e-4),
    }
    return e_txt, meta


def generate_pure_dc_meas(
    dc_lf: DCPowerFlowCalc,
    rng: np.random.Generator,
    *,
    include_zib_meas: bool = True,
    artificial_small_r: bool = False,
    inject_bad: bool = False,
) -> list[tuple]:
    rows = []
    idx = 1

    def add(dt, dn, mt, val, sigma):
        nonlocal idx
        rows.append(f"# {idx} m_{idx} {dt} {dn} {mt} {_w_sigma(sigma):.6f} 1 {float(val):.8f}")
        idx += 1

    res = dc_lf.result
    ppc = dc_lf.ppc
    bus = res["bus"]
    v_base = float(bus[0, DC_BUS["vbase"]])
    p_base = float(ppc.get("baseMVA", 10.0))
    i_base = p_base / v_base

    # 直流母线电压量测（约 60% 母线装表）
    for r in range(bus.shape[0]):
        b_idx = int(bus[r, DC_BUS["idx"]])
        if b_idx in (1, 2) or (b_idx % 2 == 1):
            v_kv = float(bus[r, DC_BUS["voltage"]]) * v_base
            add("DCNode", str(ppc["bus_name"][r]), "V", v_kv + rng.normal(0.0, 0.004 * v_base), 0.004)

    # 直流支路功率与电流量测
    br = res["branch"]
    for r in range(br.shape[0]):
        nm = str(ppc["branch_name"][r])
        is_bk_art = ("dc_bk_" in nm)
        if is_bk_art and not include_zib_meas:
            continue
        p_mw = float(br[r, DC_BR["i_p"]]) * p_base
        i_ka = float(br[r, DC_BR["current"]]) * i_base
        add("DCBranch", nm, "P_FROM", p_mw + rng.normal(0.0, 0.015 * p_base), 0.015)
        if is_bk_art or (r % 2 == 0) or ("short" in nm):
            add("DCBranch", nm, "I_FROM", i_ka + rng.normal(0.0, 0.010 * i_base), 0.010)

    # 直流断路器量测（含双母联断路器电流与功率）
    if (not artificial_small_r) and include_zib_meas and "break" in res and res["break"].shape[0] > 0:
        bk = res["break"]
        for r in range(bk.shape[0]):
            nm = str(ppc["break_name"][r])
            p_mw = float(bk[r, DC_BK["p"]]) * p_base
            i_ka = float(bk[r, DC_BK["current"]]) * i_base
            p_val = p_mw + rng.normal(0.0, 0.015 * p_base)
            i_val = i_ka + rng.normal(0.0, 0.010 * i_base)
            if inject_bad and nm == "dc_bk_f1":
                p_val += 0.25 * p_base  # +16.7 sigma 粗差
            add("DCBreak", nm, "P_FROM", p_val, 0.015)
            add("DCBreak", nm, "I_FROM", i_val, 0.010)

    # 直流负荷量测
    ld = res["load"]
    for r in range(ld.shape[0]):
        nm = str(ppc["load_name"][r])
        p_mw = float(ld[r, DC_LD["p"]]) * p_base
        p_val = p_mw + rng.normal(0.0, 0.030 * p_base)
        if inject_bad and nm == "dc_ev_11":
            p_val += 0.45 * p_base  # +15 sigma 并发粗差
        add("DCLoad", nm, "P_LOAD", p_val, 0.030)

    return rows


def extract_pure_dc_errors(est: DCStateEstimator, x: np.ndarray, truth_lf: DCPowerFlowCalc) -> dict:
    est.apply_state(x)
    ppc_e = est._dc_ppc_dict()
    bus_t = truth_lf.result["bus"]
    t_v = {int(bus_t[r, DC_BUS["idx"]]): float(bus_t[r, DC_BUS["voltage"]]) for r in range(bus_t.shape[0])}
    bus_e = ppc_e["bus"]
    ev, tv = [], []
    for r in range(bus_e.shape[0]):
        idx = int(bus_e[r, DC_BUS["idx"]])
        if idx in t_v:
            ev.append(float(bus_e[r, DC_BUS["voltage"]]))
            tv.append(t_v[idx])
    ev, tv = np.asarray(ev), np.asarray(tv)

    br_t = truth_lf.result["branch"]
    t_bi = {str(truth_lf.ppc["branch_name"][r]): float(br_t[r, DC_BR["current"]]) for r in range(br_t.shape[0])}
    br_e = ppc_e["branch"]
    ebi, tbi = [], []
    for r in range(br_e.shape[0]):
        nm = str(ppc_e["branch_name"][r])
        if nm in t_bi and "dc_bk_" not in nm:
            ebi.append(float(br_e[r, DC_BR["current"]]))
            tbi.append(t_bi[nm])

    bk_t = truth_lf.result["break"]
    t_sw = {str(truth_lf.ppc["break_name"][r]): float(bk_t[r, DC_BK["current"]]) for r in range(bk_t.shape[0])}
    esw, tsw = [], []
    if "break" in ppc_e and ppc_e["break"].shape[0] > 0:
        for r in range(ppc_e["break"].shape[0]):
            nm = str(ppc_e["break_name"][r])
            if nm in t_sw:
                esw.append(float(ppc_e["break"][r, DC_BK["current"]]))
                tsw.append(t_sw[nm])
    else:
        for r in range(br_e.shape[0]):
            nm = str(ppc_e["branch_name"][r])
            if nm in t_sw:
                esw.append(float(br_e[r, DC_BR["current"]]))
                tsw.append(t_sw[nm])

    tbl = _active_table_single(est)
    z = np.asarray(tbl.value, dtype=np.float64)
    w = np.asarray(tbl.weight, dtype=np.float64)
    h = np.asarray(est.evaluate(x), dtype=np.float64)
    rm = (w > 0.0) & (w < 5e5)
    chi2 = float(np.sum(w[rm] * ((z[rm] - h[rm]) ** 2)))
    return {
        "v_dc_rmse": float(np.sqrt(np.mean((ev - tv) ** 2))),
        "i_br_rmse": float(np.sqrt(np.mean((np.asarray(ebi) - np.asarray(tbi)) ** 2))) if ebi else float("nan"),
        "i_sw_rmse": float(np.sqrt(np.mean((np.asarray(esw) - np.asarray(tsw)) ** 2))) if esw else float("nan"),
        "chi2": chi2,
    }


def _agg_dict(recs: list[dict]) -> dict:
    out = {
        "n_trials": len(recs),
        "conv_pct": float(100.0 * sum(1 for r in recs if r["conv"]) / max(1, len(recs))),
        "avg_iter": float(np.mean([r["iters"] for r in recs])),
        "std_iter": float(np.std([r["iters"] for r in recs])),
        "med_ms": float(np.median([r["ms"] for r in recs])),
        "med_last_step": float(np.median([r["last_step"] for r in recs])),
        "cond": float(recs[0]["cond"]),
    }
    for k in ("v_ac_rmse", "ang_rmse_deg", "v_dc_rmse", "i_br_rmse", "i_sw_rmse", "i_light_max", "chi2"):
        vals = [r[k] for r in recs if k in r and np.isfinite(r[k])]
        if vals:
            out[k] = float(np.mean(vals))
    return out


def run_exp6_pure_ac_dc(tmp: Path, *, n_trials: int = 30) -> dict:
    print(f"\n[Exp6] Pure-AC (IEEE33/69-MG) & Pure-DC (24-bus MG) Benchmarks ({n_trials} trials, K_vsc=empty)...")
    out = {"pure_ac": {}, "pure_dc": {}, "pure_dc_bdr": {}}

    # --- Part A: Pure-AC IEEE33-MG & IEEE69-MG (S2_cone) ---
    ac_methods = ["Proposed", "Proposed_wo_Curv", "ArtSmallX_1e-5", "DropZIBMeas", "DropACCurr", "GN_LS_WLS", "SqCurr_I2_WLS", "StdLM_WLS"]
    for which in ("IEEE33", "IEEE69"):
        e_txt, meta = build_pure_ac_mg_e(which, light_standby=True)
        ep = tmp / f"pure_ac_{which}.e"
        ep.write_text(e_txt, encoding="utf-8")
        ppc = build_ac_ppc_from_e_file(str(ep))
        lf = ACPowerFlowCalc(ppc, parameters=LF_PARAMS.with_overrides(zero_impedance_threshold=5e-4), keep_node_objects=False, verbose=False)
        lf.prepare()
        assert lf.run(result_mode="array") == 0

        e_art_txt, _ = build_pure_ac_mg_e(which, light_standby=True, artificial_small_x=1e-5)
        ep_art = tmp / f"pure_ac_{which}_art.e"
        ep_art.write_text(e_art_txt, encoding="utf-8")
        ppc_art = build_ac_ppc_from_e_file(str(ep_art))
        lf_art = ACPowerFlowCalc(ppc_art, parameters=LF_PARAMS.with_overrides(zero_impedance_threshold=0.0), keep_node_objects=False, verbose=False)
        lf_art.prepare()
        assert lf_art.run(result_mode="array") == 0

        # Warmup
        mw = write_meas(tmp / f"pac_{which}_w.meas", generate_pure_ac_meas(lf, np.random.default_rng(1)))
        _solve_ac_proposed(ep, mw)

        per_m = {m: [] for m in ac_methods}
        cond_c = {}
        for tr in range(n_trials):
            seed = 12000 + tr * 53 + (33 if which == "IEEE33" else 69)
            m_full = write_meas(tmp / f"pac_{which}_{tr}_f.meas", generate_pure_ac_meas(lf, np.random.default_rng(seed)))
            m_art = write_meas(tmp / f"pac_{which}_{tr}_a.meas", generate_pure_ac_meas(lf_art, np.random.default_rng(seed), artificial_small_x=True))
            m_noz = write_meas(tmp / f"pac_{which}_{tr}_z.meas", generate_pure_ac_meas(lf, np.random.default_rng(seed), include_zib_meas=False))
            m_noc = write_meas(tmp / f"pac_{which}_{tr}_c.meas", generate_pure_ac_meas(lf, np.random.default_rng(seed), include_ac_curr=False))

            se_p, rp, msp = _solve_ac_proposed(ep, m_full, disable_curvature=False)
            if "Proposed" not in cond_c:
                cond_c["Proposed"] = _compute_cond_single(se_p)
            ls_p = float(getattr(rp, "max_correction", 0.0))
            per_m["Proposed"].append({"conv": _is_unified_conv(bool(rp.converged), ls_p), "iters": int(rp.iterations), "ms": msp, "last_step": ls_p, "cond": cond_c["Proposed"], **extract_pure_ac_errors(se_p, rp.x, lf)})

            se_wc, rwc, mswc = _solve_ac_proposed(ep, m_full, disable_curvature=True)
            ls_wc = float(getattr(rwc, "max_correction", 0.0))
            per_m["Proposed_wo_Curv"].append({"conv": _is_unified_conv(bool(rwc.converged), ls_wc), "iters": int(rwc.iterations), "ms": mswc, "last_step": ls_wc, "cond": cond_c["Proposed"], **extract_pure_ac_errors(se_wc, rwc.x, lf)})

            se_a, ra, msa = _solve_ac_proposed(ep_art, m_art, disable_curvature=False, params=SE_PARAMS_BASE.with_overrides(zero_impedance_threshold=0.0))
            if "ArtSmallX" not in cond_c:
                cond_c["ArtSmallX"] = _compute_cond_single(se_a)
            ls_a = float(getattr(ra, "max_correction", 0.0))
            per_m["ArtSmallX_1e-5"].append({"conv": _is_unified_conv(bool(ra.converged), ls_a), "iters": int(ra.iterations), "ms": msa, "last_step": ls_a, "cond": cond_c["ArtSmallX"], **extract_pure_ac_errors(se_a, ra.x, lf)})

            se_z, rz, msz = _solve_ac_proposed(ep, m_noz, disable_curvature=False)
            ls_z = float(getattr(rz, "max_correction", 0.0))
            per_m["DropZIBMeas"].append({"conv": _is_unified_conv(bool(rz.converged), ls_z), "iters": int(rz.iterations), "ms": msz, "last_step": ls_z, "cond": cond_c["Proposed"], **extract_pure_ac_errors(se_z, rz.x, lf)})

            se_c, rc, msc = _solve_ac_proposed(ep, m_noc, disable_curvature=False)
            ls_c = float(getattr(rc, "max_correction", 0.0))
            per_m["DropACCurr"].append({"conv": _is_unified_conv(bool(rc.converged), ls_c), "iters": int(rc.iterations), "ms": msc, "last_step": ls_c, "cond": cond_c["Proposed"], **extract_pure_ac_errors(se_c, rc.x, lf)})

            for m_lbl, m_code in (("GN_LS_WLS", "gn_ls"), ("SqCurr_I2_WLS", "sq_curr"), ("StdLM_WLS", "std_lm")):
                se_b = ACStateEstimator(ep, m_full, parameters=SE_PARAMS_BASE, flat_start=True)
                cb, itb, xb, msb, lsb = _solve_fair_baseline_single(se_b, m_code)
                per_m[m_lbl].append({"conv": cb, "iters": itb, "ms": msb, "last_step": lsb, "cond": cond_c["Proposed"], **extract_pure_ac_errors(se_b, xb, lf)})

        key = f"PureAC_{which}_S2"
        out["pure_ac"][key] = {"meta": meta, "methods": {}}
        print(f"  --- {key} (cond Prop={cond_c['Proposed']:.2e} vs ArtSmallX={cond_c['ArtSmallX']:.2e}) ---")
        for m in ac_methods:
            ag = _agg_dict(per_m[m])
            out["pure_ac"][key]["methods"][m] = ag
            print(f"    {m:<17} Conv={ag['conv_pct']:5.1f}% It={ag['avg_iter']:4.1f} t={ag['med_ms']:5.1f}ms Vac={ag['v_ac_rmse']:.5f} Ibr={ag['i_br_rmse']:.5f} Isw={ag['i_sw_rmse']:.5f} Ilt={ag['i_light_max']:.5f}")

    # --- Part B: Pure-DC 24-bus MG ---
    dc_methods = ["Proposed", "ArtSmallR_1e-5", "DropZIBMeas", "GN_LS_WLS", "StdLM_WLS"]
    e_dc, meta_dc = build_pure_dc_mg_e()
    ep_dc = tmp / "pure_dc24.e"
    ep_dc.write_text(e_dc, encoding="utf-8")
    ppc_dc = build_dc_ppc_from_e_file(str(ep_dc))
    lf_dc = DCPowerFlowCalc(ppc_dc, parameters=LF_PARAMS.with_overrides(zero_impedance_threshold=5e-4), keep_node_objects=False, verbose=False)
    lf_dc.prepare()
    assert lf_dc.run(result_mode="array") == 0

    e_dc_art, _ = build_pure_dc_mg_e(artificial_small_r=1e-5)
    ep_dc_art = tmp / "pure_dc24_art.e"
    ep_dc_art.write_text(e_dc_art, encoding="utf-8")
    ppc_dc_art = build_dc_ppc_from_e_file(str(ep_dc_art))
    lf_dc_art = DCPowerFlowCalc(ppc_dc_art, parameters=LF_PARAMS.with_overrides(zero_impedance_threshold=0.0), keep_node_objects=False, verbose=False)
    lf_dc_art.prepare()
    assert lf_dc_art.run(result_mode="array") == 0

    # Warmup
    mw_dc = write_meas(tmp / "pdc_w.meas", generate_pure_dc_meas(lf_dc, np.random.default_rng(1)))
    _ = DCStateEstimator(ep_dc, mw_dc, parameters=SE_PARAMS_BASE, flat_start=True).estimate()

    per_dc = {m: [] for m in dc_methods}
    cond_dc = {}
    for tr in range(n_trials):
        seed = 15000 + tr * 47
        m_full = write_meas(tmp / f"pdc_{tr}_f.meas", generate_pure_dc_meas(lf_dc, np.random.default_rng(seed)))
        m_art = write_meas(tmp / f"pdc_{tr}_a.meas", generate_pure_dc_meas(lf_dc_art, np.random.default_rng(seed), artificial_small_r=True))
        m_noz = write_meas(tmp / f"pdc_{tr}_z.meas", generate_pure_dc_meas(lf_dc, np.random.default_rng(seed), include_zib_meas=False))

        se_p = DCStateEstimator(ep_dc, m_full, parameters=SE_PARAMS_BASE, flat_start=True)
        if "Proposed" not in cond_dc:
            cond_dc["Proposed"] = _compute_cond_single(se_p)
            cond_dc["Proposed_diag"] = _compute_diag_scaled_cond_single(se_p)
        t0 = time.perf_counter()
        rp = se_p.estimate()
        msp = (time.perf_counter() - t0) * 1000.0
        ls_p = float(getattr(rp, "max_correction", 0.0))
        per_dc["Proposed"].append({"conv": _is_unified_conv(bool(rp.converged), ls_p), "iters": int(rp.iterations), "ms": msp, "last_step": ls_p, "cond": cond_dc["Proposed"], **extract_pure_dc_errors(se_p, rp.x, lf_dc)})

        se_a = DCStateEstimator(ep_dc_art, m_art, parameters=SE_PARAMS_BASE.with_overrides(zero_impedance_threshold=0.0), flat_start=True)
        if "ArtSmallR" not in cond_dc:
            cond_dc["ArtSmallR"] = _compute_cond_single(se_a)
            cond_dc["ArtSmallR_diag"] = _compute_diag_scaled_cond_single(se_a)
        t0 = time.perf_counter()
        ra = se_a.estimate()
        msa = (time.perf_counter() - t0) * 1000.0
        ls_a = float(getattr(ra, "max_correction", 0.0))
        per_dc["ArtSmallR_1e-5"].append({"conv": _is_unified_conv(bool(ra.converged), ls_a), "iters": int(ra.iterations), "ms": msa, "last_step": ls_a, "cond": cond_dc["ArtSmallR"], **extract_pure_dc_errors(se_a, ra.x, lf_dc)})

        se_z = DCStateEstimator(ep_dc, m_noz, parameters=SE_PARAMS_BASE, flat_start=True)
        t0 = time.perf_counter()
        rz = se_z.estimate()
        msz = (time.perf_counter() - t0) * 1000.0
        ls_z = float(getattr(rz, "max_correction", 0.0))
        per_dc["DropZIBMeas"].append({"conv": _is_unified_conv(bool(rz.converged), ls_z), "iters": int(rz.iterations), "ms": msz, "last_step": ls_z, "cond": cond_dc["Proposed"], **extract_pure_dc_errors(se_z, rz.x, lf_dc)})

        for m_lbl, m_code in (("GN_LS_WLS", "gn_ls"), ("StdLM_WLS", "std_lm")):
            se_b = DCStateEstimator(ep_dc, m_full, parameters=SE_PARAMS_BASE, flat_start=True)
            cb, itb, xb, msb, lsb = _solve_fair_baseline_single(se_b, m_code)
            per_dc[m_lbl].append({"conv": cb, "iters": itb, "ms": msb, "last_step": lsb, "cond": cond_dc["Proposed"], **extract_pure_dc_errors(se_b, xb, lf_dc)})

    out["pure_dc"]["PureDC_24bus"] = {
        "meta": meta_dc,
        "diag_cond": {
            "Proposed": float(cond_dc.get("Proposed_diag", float("nan"))),
            "ArtSmallR_1e-5": float(cond_dc.get("ArtSmallR_diag", float("nan"))),
        },
        "methods": {},
    }
    print(
        f"  --- PureDC_24bus (cond Prop={cond_dc['Proposed']:.2e} [diag={cond_dc['Proposed_diag']:.2e}] "
        f"vs ArtSmallR={cond_dc['ArtSmallR']:.2e} [diag={cond_dc['ArtSmallR_diag']:.2e}]) ---"
    )
    for m in dc_methods:
        ag = _agg_dict(per_dc[m])
        out["pure_dc"]["PureDC_24bus"]["methods"][m] = ag
        print(f"    {m:<17} Conv={ag['conv_pct']:5.1f}% It={ag['avg_iter']:4.1f} t={ag['med_ms']:5.1f}ms Vdc={ag['v_dc_rmse']:.5f} Ibr={ag['i_br_rmse']:.5f} Isw={ag['i_sw_rmse']:.5f}")

    # --- Part C: Pure-DC 24-bus BDR (20 trials, 2 concurrent gross errors on breaker + EV load) ---
    bdr_b, bdr_a = [], []
    exact_det, fp_tot = 0, 0
    n_bdr = min(20, max(5, n_trials))
    for tr in range(n_bdr):
        mb = write_meas(tmp / f"pdc_bd_{tr}.meas", generate_pure_dc_meas(lf_dc, np.random.default_rng(18000 + tr * 29), inject_bad=True))
        se_pre = DCStateEstimator(ep_dc, mb, parameters=SE_PARAMS_BASE, flat_start=True)
        r_pre = se_pre.estimate()
        bdr_b.append({"conv": _is_unified_conv(bool(r_pre.converged), float(r_pre.max_correction)), "iters": int(r_pre.iterations), "ms": 0.0, "last_step": float(r_pre.max_correction), "cond": 1.0, **extract_pure_dc_errors(se_pre, r_pre.x, lf_dc)})

        se_bd = DCStateEstimator(ep_dc, mb, parameters=SE_PARAMS_BASE.with_overrides(max_remove=8, bad_threshold=3.5), flat_start=True)
        t0 = time.perf_counter()
        r_bd, bad_items = se_bd.estimate_with_bad_data_removal()
        ms_bd = (time.perf_counter() - t0) * 1000.0
        bdr_a.append({"conv": _is_unified_conv(bool(r_bd.converged), float(r_bd.max_correction)), "iters": int(r_bd.iterations), "ms": ms_bd, "last_step": float(r_bd.max_correction), "cond": 1.0, **extract_pure_dc_errors(se_bd, r_bd.x, lf_dc)})
        devs = {str(getattr(it.measurement, "device_name", "")) for it in bad_items}
        h1 = "dc_bk_f1" in devs
        h2 = "dc_ev_11" in devs
        if h1 and h2:
            exact_det += 1
        fp_tot += max(0, len(bad_items) - (int(h1) + int(h2)))
    out["pure_dc_bdr"] = {
        "n_trials": n_bdr,
        "gross_detection_rate_pct": float(100.0 * exact_det / n_bdr),
        "avg_false_removals": float(fp_tot / n_bdr),
        "before_bdr": _agg_dict(bdr_b),
        "after_bdr": _agg_dict(bdr_a),
    }
    print(f"  Pure-DC BDR ({n_bdr} trials): det={out['pure_dc_bdr']['gross_detection_rate_pct']:.1f}%, fp={out['pure_dc_bdr']['avg_false_removals']:.2f}, Vdc {out['pure_dc_bdr']['before_bdr']['v_dc_rmse']:.5f}->{out['pure_dc_bdr']['after_bdr']['v_dc_rmse']:.5f}, Isw {out['pure_dc_bdr']['before_bdr']['i_sw_rmse']:.5f}->{out['pure_dc_bdr']['after_bdr']['i_sw_rmse']:.5f}")
    return out


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as td:
        run_exp6_pure_ac_dc(Path(td), n_trials=5)
