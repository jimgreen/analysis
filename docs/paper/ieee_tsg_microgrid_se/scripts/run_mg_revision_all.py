#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""IEEE TSG 第3篇论文全量公平、无偏置且统计自洽实验脚本（大修定稿版）。

核心改进（逐条落实审稿要求）：
1. 严格标准统计权重 w_k = 1 / sigma_k^2（s_0 = 1.0），从而无量纲卡方统计量严格满足
   chi2 = sum((r_k / sigma_k)^2) = 2 * J_real(x)，且 |r_k| * sqrt(w_k) = |r_k| / sigma_k
   直接等价于标准 sigma 检验，彻底消除 s_0 缩放导致的公式与门槛失配。
2. 全部 9 种方法统一使用同一套 CHOLMOD AAT 稀疏对称正定后端，并执行完全对称的双条件
   收敛判据与外部统一验收门槛（reported_conv 且 ||dx||_inf <= 5e-5），同时公开汇报
   严格步长（<1e-6）达标率、中位终端步长与缩放 KKT 残差。
3. 专项实验全量升级并统一口径：
   - Exp1（26~312 节点可扩展性）：由单种子升级为 10 轮独立噪声蒙特卡洛；
   - Exp5-B（误遥信辨识）：IEEE33-ACDC 全网候选开关 chi2 排序 + 双向（误报合/误报开）10 轮统计；
   - Exp5-D（Power-GSE 对照）：3 节点低电压算例 + 6 节点含近零流断路器双母联微电网开关站 30 轮对比；
   - Exp5-F（不良数据辨识 BDR）：迁入无偏 w_k = 1/sigma_k^2 框架并跑 20 轮蒙特卡洛统计。
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
import time
import zlib
from pathlib import Path

import numpy as np
from scipy.sparse import diags

ROOT = Path(r"d:\codex\analysis")
SCRIPTS_DIR = ROOT / "docs" / "paper" / "ieee_tsg_microgrid_se" / "scripts"
DATA_DIR = ROOT / "docs" / "paper" / "ieee_tsg_microgrid_se" / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
for p in (ROOT, SCRIPTS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from algorithm_parameters import StateEstimationParameters
from lfcore.hybrid_lf import HybridPowerFlowCalc
from model.ac_array_model import BRANCH_COLS as AC_BR, BREAK_COLS as AC_BK, BUS_COLS as AC_BUS, GEN_COLS as AC_GEN, LOAD_COLS as AC_LD
from model.dc_array_model import BRANCH_COLS as DC_BR, BREAK_COLS as DC_BK, BUS_COLS as DC_BUS, GEN_COLS as DC_GEN, LOAD_COLS as DC_LD
from model.meas_type import (
    DEVICE_TYPE_ACBranch,
    DEVICE_TYPE_ACBreak,
    DEVICE_TYPE_ACGenerator,
    DEVICE_TYPE_ACLoad,
    DEVICE_TYPE_ACZeroBranch,
    DEVICE_TYPE_DCACConverter,
    MEAS_TYPE_I_AC,
    MEAS_TYPE_I_FROM,
    MEAS_TYPE_I_GEN,
    MEAS_TYPE_I_LOAD,
    MEAS_TYPE_I_TO,
)
from secore.hybrid_se import HybridStateEstimator
from secore.se_math import CholmodAAtNormalEquationSolver
from run_mg_experiments import (
    SE_PARAMS_BASE,
    _get_active_table,
    build_scalable_acdc_microgrid_e,
    compute_cond,
    solve_truth,
    write_meas,
)
from run_ieee33_69_experiments import (
    build_ieee_acdc_microgrid_e,
    verify_pure_ac_standards,
)
from run_pure_ac_dc_mg import run_exp6_pure_ac_dc

# 严格标准统计权重：s_0 = 1.0 => w_k = 1 / sigma_k^2，J_real = 0.5 * chi2
WEIGHT_SCALE_S0 = 1.0
# 全部 9 种方法共享的统一外部收敛验收阈值（严格步长 tol = 1e-6，对称驻点步长上限 stat_tol = 5e-5）
STRICT_TOL = 1e-6
UNIFIED_STAT_TOL = 5e-5


def _w_from_sigma(sigma_pu: float) -> float:
    return float(WEIGHT_SCALE_S0 / (sigma_pu * sigma_pu))


def _is_unified_converged(reported_conv: bool, last_step: float) -> bool:
    """全部方法共享的对称外部收敛验收：必须已声明收敛且末步步长不超过统一门槛 5e-5。"""
    return bool(reported_conv) and math.isfinite(last_step) and (last_step <= UNIFIED_STAT_TOL)


def _compute_scaled_kkt_from_table(est: HybridStateEstimator, x: np.ndarray) -> float:
    """计算基于当前求解器加权量测表的无量纲对角缩放一阶梯度残差 max_j |g_j|/max(G_jj, 1)。"""
    tbl = _get_active_table(est)
    z = np.asarray(tbl.value, dtype=np.float64)
    w = np.asarray(tbl.weight, dtype=np.float64)
    h = np.asarray(est.evaluate(x), dtype=np.float64)
    r = z - h
    H = est.jacobian_sparse(x).tocsr()
    rhs = np.asarray(H.T @ (w * r), dtype=np.float64).ravel()
    w_pos = np.maximum(w, 0.0)
    dg = np.asarray((diags(w_pos) @ H.multiply(H)).sum(axis=0), dtype=np.float64).ravel()
    return float(np.max(np.abs(rhs) / np.maximum(dg, 1.0))) if rhs.size else 0.0


def extract_errors_v2(
    est: HybridStateEstimator,
    x: np.ndarray,
    truth_hc: HybridPowerFlowCalc,
    *,
    active_bus_only: bool = False,
) -> dict:
    """提取全网 RMSE、轻载支路局部最大电流误差（|I_true|<0.03 p.u.）与严格卡方统计量 chi2。"""
    est.apply_state(x)
    ac_sub = est._ac_sub_estimator
    dc_sub = est._dc_sub_estimator

    ac_bus_t = truth_hc.result["ac"]["bus"]
    t_v = {int(ac_bus_t[r, AC_BUS["idx"]]): float(ac_bus_t[r, AC_BUS["voltage"]]) for r in range(ac_bus_t.shape[0])}
    t_a = {int(ac_bus_t[r, AC_BUS["idx"]]): float(ac_bus_t[r, AC_BUS["angle"]]) for r in range(ac_bus_t.shape[0])}
    ac_ppc_e = ac_sub._ac_ppc_dict()
    ac_bus_e = ac_ppc_e["bus"]
    ev, tv, ea, ta = [], [], [], []
    for r in range(ac_bus_e.shape[0]):
        idx = int(ac_bus_e[r, AC_BUS["idx"]])
        if idx in t_v:
            if active_bus_only and t_v[idx] < 0.1:
                continue
            ev.append(float(ac_bus_e[r, AC_BUS["voltage"]]))
            tv.append(t_v[idx])
            ea.append(float(ac_bus_e[r, AC_BUS["angle"]]))
            ta.append(t_a[idx])
    ev, tv = np.asarray(ev), np.asarray(tv)
    ea = np.asarray(ea) - ea[0]
    ta = np.asarray(ta) - ta[0]
    ang_deg = np.degrees(np.arctan2(np.sin(ea - ta), np.cos(ea - ta)))

    dc_bus_t = truth_hc.result["dc"]["bus"]
    tdv = {int(dc_bus_t[r, DC_BUS["idx"]]): float(dc_bus_t[r, DC_BUS["voltage"]]) for r in range(dc_bus_t.shape[0])}
    dc_bus_e = dc_sub._dc_ppc_dict()["bus"]
    edv, tdv_l = [], []
    for r in range(dc_bus_e.shape[0]):
        idx = int(dc_bus_e[r, DC_BUS["idx"]])
        if idx in tdv:
            if active_bus_only and tdv[idx] < 0.1:
                continue
            edv.append(float(dc_bus_e[r, DC_BUS["voltage"]]))
            tdv_l.append(tdv[idx])
    edv, tdv_l = np.asarray(edv), np.asarray(tdv_l)

    ac_br_t = truth_hc.result["ac"]["branch"]
    t_br_i = {str(truth_hc.ac_calc.ppc["branch_name"][r]): float(ac_br_t[r, AC_BR["i_c"]]) for r in range(ac_br_t.shape[0])}
    ac_br_e = ac_ppc_e["branch"]
    ac_br_en = ac_ppc_e["branch_name"]
    ebi, tbi, light_errs = [], [], []
    for r in range(ac_br_e.shape[0]):
        nm = str(ac_br_en[r])
        if nm in t_br_i and "ac_bk_" not in nm:
            e_val = float(ac_br_e[r, AC_BR["i_c"]])
            t_val = t_br_i[nm]
            ebi.append(e_val)
            tbi.append(t_val)
            if t_val < 0.03:
                light_errs.append(abs(e_val - t_val))
    i_br_rmse = float(np.sqrt(np.mean((np.asarray(ebi) - np.asarray(tbi)) ** 2))) if ebi else float("nan")
    i_light_max = float(np.max(light_errs)) if light_errs else (float(np.max(np.abs(np.asarray(ebi) - np.asarray(tbi)))) if ebi else 0.0)

    ac_bk_t = truth_hc.result["ac"]["break"]
    t_bk_i = {str(truth_hc.ac_calc.ppc["break_name"][r]): float(ac_bk_t[r, AC_BK["current"]]) for r in range(ac_bk_t.shape[0])}
    eswi, tswi = [], []
    if "break" in ac_ppc_e and ac_ppc_e["break"].shape[0] > 0:
        for r in range(ac_ppc_e["break"].shape[0]):
            nm = str(ac_ppc_e["break_name"][r])
            if nm in t_bk_i:
                eswi.append(float(ac_ppc_e["break"][r, AC_BK["current"]]))
                tswi.append(t_bk_i[nm])
    else:
        for r in range(ac_br_e.shape[0]):
            nm = str(ac_br_en[r])
            if nm in t_bk_i:
                eswi.append(float(ac_br_e[r, AC_BR["i_c"]]))
                tswi.append(t_bk_i[nm])
    i_sw_rmse = float(np.sqrt(np.mean((np.asarray(eswi) - np.asarray(tswi)) ** 2))) if eswi else float("nan")

    tbl = _get_active_table(est)
    z = np.asarray(tbl.value, dtype=np.float64)
    w = np.asarray(tbl.weight, dtype=np.float64)
    h = np.asarray(est.evaluate(x), dtype=np.float64)
    r = z - h
    # 在 s_0 = 1.0 下，真实量测权重 <= 1/0.004^2 = 62500，等式约束权重 >= 1e7
    real_mask = (w > 0.0) & (w < 5e5)
    chi2 = float(np.sum(w[real_mask] * (r[real_mask] ** 2)) / WEIGHT_SCALE_S0)

    return {
        "v_ac_rmse": float(np.sqrt(np.mean((ev - tv) ** 2))),
        "ang_rmse_deg": float(np.sqrt(np.mean(ang_deg ** 2))),
        "v_dc_rmse": float(np.sqrt(np.mean((edv - tdv_l) ** 2))),
        "i_br_rmse": i_br_rmse,
        "i_sw_rmse": i_sw_rmse,
        "i_light_max": i_light_max,
        "chi2": chi2,
        "n_real_meas": int(np.sum(real_mask)),
    }


def generate_unbiased_mg_meas(
    hc: HybridPowerFlowCalc,
    rng: np.random.Generator,
    *,
    scenario: str = "S1_std",
    include_zib_meas: bool = True,
    include_ac_curr: bool = True,
    artificial_small_x: bool = False,
    meter_tie2: bool = False,
    inject_bad_data: bool = False,
) -> list[str]:
    """严格方差倒数权重（w_k = 1 / sigma_k^2）+ 零均值物理噪声生成器。"""
    ac_ppc, dc_ppc = hc.ac_calc.ppc, hc.dc_calc.ppc
    ac_res, dc_res, dcac_res = hc.result["ac"], hc.result["dc"], hc.result["dcac"]

    p_base = float(ac_ppc["base"]["p_base"])
    ac_bus = ac_res["bus"]
    ac_bus_map = {int(ac_bus[r, AC_BUS["idx"]]): r for r in range(ac_bus.shape[0])}
    ac_vbase = np.abs(ac_bus[:, AC_BUS["vbase"]])
    ac_ibase = p_base / (np.sqrt(3.0) * ac_vbase)

    dc_bus = dc_res["bus"]
    dc_bus_map = {int(dc_bus[r, DC_BUS["idx"]]): r for r in range(dc_bus.shape[0])}
    dc_vbase = np.abs(dc_bus[:, DC_BUS["vbase"]])
    dc_ibase = p_base / dc_vbase

    rows: list[str] = []
    mid = 1

    sig_v = 0.004
    sig_sw_pq = 0.004
    sig_br_pq = 0.012
    sig_ld_pq = 0.030
    sig_i = 0.005
    if scenario == "S3_low_q":
        sig_v = 0.010
        sig_br_pq = 0.025
        sig_ld_pq = 0.045
        sig_i = 0.004

    w_sw_pq = _w_from_sigma(sig_sw_pq)
    w_i = _w_from_sigma(sig_i)

    def add(dt: str, dname: str, mt: str, sig_pu: float, base_unit: float, val_phys: float, *, nonneg: bool = False):
        nonlocal mid
        w = _w_from_sigma(sig_pu)
        noisy = float(val_phys + rng.normal(0.0, sig_pu * base_unit))
        if nonneg:
            noisy = max(0.0, noisy)
        rows.append(f"# {mid} m_{mid} {dt} {dname} {mt} {w:.6g} 1 {noisy:.10g} 0")
        mid += 1

    ac_v_local = {1, 2, 3, 10, 18} if scenario != "S2_cone" else {1, 2, 3, 6, 10, 13, 18}
    for r in range(ac_bus.shape[0]):
        b_idx = int(ac_bus[r, AC_BUS["idx"]])
        loc = ((b_idx - 1) % 18) + 1
        if loc in ac_v_local:
            add("ACNode", ac_ppc["bus_name"][r], "V", sig_v, ac_vbase[r], float(ac_bus[r, AC_BUS["voltage"]] * ac_vbase[r]), nonneg=True)
    for r in range(dc_bus.shape[0]):
        b_idx = int(dc_bus[r, DC_BUS["idx"]])
        loc = ((b_idx - 1) % 8) + 1
        if loc in {1, 2, 4, 7}:
            add("DCNode", dc_ppc["bus_name"][r], "V", sig_v, dc_vbase[r], float(dc_bus[r, DC_BUS["voltage"]] * dc_vbase[r]), nonneg=True)

    ac_br = ac_res["branch"]
    ac_br_names = ac_ppc["branch_name"]
    bad_neg_done = False
    bad_i_done = False
    for r in range(ac_br.shape[0]):
        bname = str(ac_br_names[r])
        ri = ac_bus_map[int(ac_br[r, AC_BR["i_node"]])]
        rj = ac_bus_map[int(ac_br[r, AC_BR["j_node"]])]
        if "ac_bk_" in bname:
            if not include_zib_meas or ((not meter_tie2) and bname.endswith("ac_bk_tie2")):
                continue
            add("ACBranch", bname, "P_FROM", sig_sw_pq, p_base, float(ac_br[r, AC_BR["i_p"]] * p_base))
            add("ACBranch", bname, "Q_FROM", sig_sw_pq, p_base, float(ac_br[r, AC_BR["i_q"]] * p_base))
            if include_ac_curr:
                add("ACBranch", bname, "I_FROM", sig_i, ac_ibase[ri], float(ac_br[r, AC_BR["i_c"]] * ac_ibase[ri]), nonneg=True)
            continue

        if any(bname.endswith(s) for s in ("ac_ln_4_5", "ac_ln_8_9", "ac_short_5_15", "ac_short_9_17")) or bname.startswith("tie_ac_"):
            add("ACBranch", bname, "P_FROM", sig_br_pq, p_base, float(ac_br[r, AC_BR["i_p"]] * p_base))
            if scenario != "S3_low_q" or bname.startswith("tie_ac_"):
                add("ACBranch", bname, "Q_FROM", sig_br_pq, p_base, float(ac_br[r, AC_BR["i_q"]] * p_base))
        elif scenario == "S3_low_q" and any(bname.endswith(s) for s in ("ac_ln_12_13", "ac_ln_13_14")):
            add("ACBranch", bname, "P_FROM", sig_br_pq, p_base, float(ac_br[r, AC_BR["i_p"]] * p_base))
            add("ACBranch", bname, "Q_FROM", 0.050, p_base, float(ac_br[r, AC_BR["i_q"]] * p_base))

        if include_ac_curr:
            ic_f = float(ac_br[r, AC_BR["i_c"]] * ac_ibase[ri])
            ic_t = float(ac_br[r, AC_BR["j_c"]] * ac_ibase[rj])
            if inject_bad_data and (not bad_neg_done) and bname.endswith("ac_ln_5_6"):
                rows.append(f"# {mid} m_{mid} ACBranch {bname} I_FROM {w_i:.6g} 1 -0.05 0"); mid += 1
                bad_neg_done = True
            elif inject_bad_data and (not bad_i_done) and bname.endswith("ac_ln_8_9"):
                rows.append(f"# {mid} m_{mid} ACBranch {bname} I_FROM {w_i:.6g} 1 {ic_f + 0.85 * ac_ibase[ri]:.10g} 0"); mid += 1
                bad_i_done = True
            else:
                add("ACBranch", bname, "I_FROM", sig_i, ac_ibase[ri], ic_f, nonneg=True)
                add("ACBranch", bname, "I_TO", sig_i, ac_ibase[rj], ic_t, nonneg=True)

    bad_sw_done = False
    if (not artificial_small_x) and include_zib_meas and "break" in ac_res and ac_res["break"].shape[0] > 0:
        ac_bk = ac_res["break"]
        for r in range(ac_bk.shape[0]):
            bname = str(ac_ppc["break_name"][r])
            if (not meter_tie2) and bname.endswith("ac_bk_tie2"):
                continue
            ri = ac_bus_map[int(ac_bk[r, AC_BK["i_node"]])]
            p_val = float(ac_bk[r, AC_BK["p"]] * p_base)
            if inject_bad_data and (not bad_sw_done) and bname.endswith("ac_bk_f1"):
                rows.append(f"# {mid} m_{mid} ACBreak {bname} P_FROM {w_sw_pq:.6g} 1 {p_val + 4.5:.10g} 0"); mid += 1
                bad_sw_done = True
            else:
                add("ACBreak", bname, "P_FROM", sig_sw_pq, p_base, p_val)
            add("ACBreak", bname, "Q_FROM", sig_sw_pq, p_base, float(ac_bk[r, AC_BK["q"]] * p_base))
            if include_ac_curr:
                add("ACBreak", bname, "I_FROM", sig_i, ac_ibase[ri], float(ac_bk[r, AC_BK["current"]] * ac_ibase[ri]), nonneg=True)

    ac_ld = ac_res["load"]
    for r in range(ac_ld.shape[0]):
        rn = ac_bus_map[int(ac_ld[r, AC_LD["node"]])]
        lname = str(ac_ppc["load_name"][r])
        add("ACLoad", lname, "P_LOAD", sig_ld_pq, p_base, float(ac_ld[r, AC_LD["p"]] * p_base))
        add("ACLoad", lname, "Q_LOAD", sig_ld_pq, p_base, float(ac_ld[r, AC_LD["q"]] * p_base))
        if include_ac_curr:
            add("ACLoad", lname, "I_LOAD", sig_i, ac_ibase[rn], float(ac_ld[r, AC_LD["current"]] * ac_ibase[rn]), nonneg=True)

    ac_gen = ac_res["gen"]
    for r in range(ac_gen.shape[0]):
        rn = ac_bus_map[int(ac_gen[r, AC_GEN["node"]])]
        gname = str(ac_ppc["gen_name"][r])
        add("ACGenerator", gname, "P_GEN", sig_br_pq, p_base, float(ac_gen[r, AC_GEN["p"]] * p_base))
        add("ACGenerator", gname, "Q_GEN", sig_br_pq, p_base, float(ac_gen[r, AC_GEN["q"]] * p_base))
        if include_ac_curr:
            add("ACGenerator", gname, "I_GEN", sig_i, ac_ibase[rn], float(ac_gen[r, AC_GEN["current"]] * ac_ibase[rn]), nonneg=True)

    dc_br = dc_res["branch"]
    for r in range(dc_br.shape[0]):
        bname = str(dc_ppc["branch_name"][r])
        ri = dc_bus_map[int(dc_br[r, DC_BR["i_node"]])]
        if "dc_bk_" in bname:
            if not include_zib_meas:
                continue
            add("DCBranch", bname, "P_FROM", sig_sw_pq, p_base, float(dc_br[r, DC_BR["i_p"]] * p_base))
            add("DCBranch", bname, "I_FROM", sig_i, dc_ibase[ri], float(dc_br[r, DC_BR["current"]] * dc_ibase[ri]))
        else:
            if any(bname.endswith(s) for s in ("dc_ln_3_4", "dc_ln_6_7")) or bname.startswith("tie_dc_"):
                add("DCBranch", bname, "P_FROM", sig_br_pq, p_base, float(dc_br[r, DC_BR["i_p"]] * p_base))
            add("DCBranch", bname, "I_FROM", sig_i, dc_ibase[ri], float(dc_br[r, DC_BR["current"]] * dc_ibase[ri]))

    if (not artificial_small_x) and include_zib_meas and "break" in dc_res and dc_res["break"].shape[0] > 0:
        dc_bk = dc_res["break"]
        for r in range(dc_bk.shape[0]):
            bname = str(dc_ppc["break_name"][r])
            ri = dc_bus_map[int(dc_bk[r, DC_BK["i_node"]])]
            add("DCBreak", bname, "P_FROM", sig_sw_pq, p_base, float(dc_bk[r, DC_BK["p"]] * p_base))
            add("DCBreak", bname, "I_FROM", sig_i, dc_ibase[ri], float(dc_bk[r, DC_BK["current"]] * dc_ibase[ri]))

    dc_ld = dc_res["load"]
    for r in range(dc_ld.shape[0]):
        rn = dc_bus_map[int(dc_ld[r, DC_LD["node"]])]
        add("DCLoad", dc_ppc["load_name"][r], "P_LOAD", sig_ld_pq, p_base, float(dc_ld[r, DC_LD["p"]] * p_base))
        add("DCLoad", dc_ppc["load_name"][r], "I_LOAD", sig_i, dc_ibase[rn], float(dc_ld[r, DC_LD["current"]] * dc_ibase[rn]))

    dc_gen = dc_res["gen"]
    for r in range(dc_gen.shape[0]):
        add("DCGenerator", dc_ppc["gen_name"][r], "P_GEN", sig_br_pq, p_base, float(dc_gen[r, DC_GEN["p"]] * p_base))

    dcac_names = list(getattr(hc, "dcac_names", []))
    ac_i_base_vsc = p_base / (math.sqrt(3.0) * 10.0)
    for r in range(dcac_res.shape[0]):
        cname = str(dcac_names[r]) if r < len(dcac_names) else f"vsc_{r+1}"
        p_dc, p_ac, q_ac, i_dc, i_ac = [float(dcac_res[r, c]) for c in range(5)]
        add("DCACConverter", cname, "P_AC", sig_br_pq, p_base, p_ac * p_base)
        add("DCACConverter", cname, "Q_AC", sig_br_pq, p_base, q_ac * p_base)
        add("DCACConverter", cname, "P_DC", sig_br_pq, p_base, p_dc * p_base)
        if include_ac_curr:
            add("DCACConverter", cname, "I_AC", sig_i, ac_i_base_vsc, i_ac * ac_i_base_vsc, nonneg=True)

    return rows


def generate_unbiased_ieee_meas(
    hc,
    meta: dict,
    rng: np.random.Generator,
    *,
    include_zib_meas: bool = True,
    include_ac_curr: bool = True,
    artificial_small_x: bool = False,
    omit_breaker_names: set[str] | None = None,
) -> list[str]:
    """IEEE 33/69 严格方差倒数权重（w_k = 1 / sigma_k^2）+ 零均值物理噪声生成器。"""
    omit_set = omit_breaker_names or set()
    ac_ppc, dc_ppc = hc.ac_calc.ppc, hc.dc_calc.ppc
    ac_res, dc_res, dcac_res = hc.result["ac"], hc.result["dc"], hc.result["dcac"]
    p_base = float(ac_ppc["base"]["p_base"])
    ac_bus = ac_res["bus"]
    ac_bus_map = {int(ac_bus[r, AC_BUS["idx"]]): r for r in range(ac_bus.shape[0])}
    ac_vbase = np.abs(ac_bus[:, AC_BUS["vbase"]])
    ac_ibase = p_base / (np.sqrt(3.0) * ac_vbase)

    dc_bus = dc_res["bus"]
    dc_bus_map = {int(dc_bus[r, DC_BUS["idx"]]): r for r in range(dc_bus.shape[0])}
    dc_vbase = np.abs(dc_bus[:, DC_BUS["vbase"]])
    dc_ibase = p_base / dc_vbase

    rows: list[str] = []
    mid = 1
    sig_v, sig_sw_pq, sig_br_pq, sig_ld_pq, sig_i = 0.004, 0.004, 0.012, 0.030, 0.005

    def add(dt: str, dname: str, mt: str, sig_pu: float, base_unit: float, val_phys: float, *, nonneg: bool = False):
        nonlocal mid
        w = _w_from_sigma(sig_pu)
        noisy = float(val_phys + rng.normal(0.0, sig_pu * base_unit))
        if nonneg:
            noisy = max(0.0, noisy)
        rows.append(f"# {mid} m_{mid} {dt} {dname} {mt} {w:.6g} 1 {noisy:.10g} 0")
        mid += 1

    for r in range(ac_bus.shape[0]):
        b_idx = int(ac_bus[r, AC_BUS["idx"]])
        if b_idx in (1, 2, 3, 6, 12, 22, meta["ac_bus"], meta["ac_bus"] - 1, meta["ac_bus"] - 2) or (b_idx % 5 == 0):
            add("ACNode", ac_ppc["bus_name"][r], "V", sig_v, ac_vbase[r], float(ac_bus[r, AC_BUS["voltage"]] * ac_vbase[r]), nonneg=True)
    for r in range(dc_bus.shape[0]):
        b_idx = int(dc_bus[r, DC_BUS["idx"]])
        if b_idx in (1, 2, 4, 7, 10):
            add("DCNode", dc_ppc["bus_name"][r], "V", sig_v, dc_vbase[r], float(dc_bus[r, DC_BUS["voltage"]] * dc_vbase[r]), nonneg=True)

    ac_br = ac_res["branch"]
    for r in range(ac_br.shape[0]):
        bname = str(ac_ppc["branch_name"][r])
        ri = ac_bus_map[int(ac_br[r, AC_BR["i_node"]])]
        rj = ac_bus_map[int(ac_br[r, AC_BR["j_node"]])]
        if "ac_bk_" in bname:
            if (not include_zib_meas) or bname.endswith("ac_bk_tie2") or (bname in omit_set):
                continue
            add("ACBranch", bname, "P_FROM", sig_sw_pq, p_base, float(ac_br[r, AC_BR["i_p"]] * p_base))
            add("ACBranch", bname, "Q_FROM", sig_sw_pq, p_base, float(ac_br[r, AC_BR["i_q"]] * p_base))
            if include_ac_curr:
                add("ACBranch", bname, "I_FROM", sig_i, ac_ibase[ri], float(ac_br[r, AC_BR["i_c"]] * ac_ibase[ri]), nonneg=True)
            continue

        if r % 4 == 0:
            add("ACBranch", bname, "P_FROM", sig_br_pq, p_base, float(ac_br[r, AC_BR["i_p"]] * p_base))
            add("ACBranch", bname, "Q_FROM", sig_br_pq, p_base, float(ac_br[r, AC_BR["i_q"]] * p_base))
        if include_ac_curr:
            add("ACBranch", bname, "I_FROM", sig_i, ac_ibase[ri], float(ac_br[r, AC_BR["i_c"]] * ac_ibase[ri]), nonneg=True)
            if r % 2 == 0:
                add("ACBranch", bname, "I_TO", sig_i, ac_ibase[rj], float(ac_br[r, AC_BR["j_c"]] * ac_ibase[rj]), nonneg=True)

    if (not artificial_small_x) and include_zib_meas and "break" in ac_res and ac_res["break"].shape[0] > 0:
        ac_bk = ac_res["break"]
        for r in range(ac_bk.shape[0]):
            bname = str(ac_ppc["break_name"][r])
            if bname.endswith("ac_bk_tie2") or (bname in omit_set):
                continue
            ri = ac_bus_map[int(ac_bk[r, AC_BK["i_node"]])]
            add("ACBreak", bname, "P_FROM", sig_sw_pq, p_base, float(ac_bk[r, AC_BK["p"]] * p_base))
            add("ACBreak", bname, "Q_FROM", sig_sw_pq, p_base, float(ac_bk[r, AC_BK["q"]] * p_base))
            if include_ac_curr:
                add("ACBreak", bname, "I_FROM", sig_i, ac_ibase[ri], float(ac_bk[r, AC_BK["current"]] * ac_ibase[ri]), nonneg=True)

    ac_ld = ac_res["load"]
    for r in range(ac_ld.shape[0]):
        rn = ac_bus_map[int(ac_ld[r, AC_LD["node"]])]
        lname = str(ac_ppc["load_name"][r])
        add("ACLoad", lname, "P_LOAD", sig_ld_pq, p_base, float(ac_ld[r, AC_LD["p"]] * p_base))
        add("ACLoad", lname, "Q_LOAD", sig_ld_pq, p_base, float(ac_ld[r, AC_LD["q"]] * p_base))
        if include_ac_curr and (r % 2 == 0 or int(ac_ld[r, AC_LD["node"]]) in meta["light_nodes"]):
            add("ACLoad", lname, "I_LOAD", sig_i, ac_ibase[rn], float(ac_ld[r, AC_LD["current"]] * ac_ibase[rn]), nonneg=True)

    ac_gen = ac_res["gen"]
    for r in range(ac_gen.shape[0]):
        rn = ac_bus_map[int(ac_gen[r, AC_GEN["node"]])]
        gname = str(ac_ppc["gen_name"][r])
        add("ACGenerator", gname, "P_GEN", sig_br_pq, p_base, float(ac_gen[r, AC_GEN["p"]] * p_base))
        add("ACGenerator", gname, "Q_GEN", sig_br_pq, p_base, float(ac_gen[r, AC_GEN["q"]] * p_base))
        if include_ac_curr:
            add("ACGenerator", gname, "I_GEN", sig_i, ac_ibase[rn], float(ac_gen[r, AC_GEN["current"]] * ac_ibase[rn]), nonneg=True)

    dc_br = dc_res["branch"]
    for r in range(dc_br.shape[0]):
        bname = str(dc_ppc["branch_name"][r])
        ri = dc_bus_map[int(dc_br[r, DC_BR["i_node"]])]
        if "dc_bk_" in bname:
            if not include_zib_meas:
                continue
            add("DCBranch", bname, "P_FROM", sig_sw_pq, p_base, float(dc_br[r, DC_BR["i_p"]] * p_base))
            add("DCBranch", bname, "I_FROM", sig_i, dc_ibase[ri], float(dc_br[r, DC_BR["current"]] * dc_ibase[ri]))
        else:
            if r % 2 == 0:
                add("DCBranch", bname, "P_FROM", sig_br_pq, p_base, float(dc_br[r, DC_BR["i_p"]] * p_base))
            add("DCBranch", bname, "I_FROM", sig_i, dc_ibase[ri], float(dc_br[r, DC_BR["current"]] * dc_ibase[ri]))

    if (not artificial_small_x) and include_zib_meas and "break" in dc_res and dc_res["break"].shape[0] > 0:
        dc_bk = dc_res["break"]
        for r in range(dc_bk.shape[0]):
            bname = str(dc_ppc["break_name"][r])
            ri = dc_bus_map[int(dc_bk[r, DC_BK["i_node"]])]
            add("DCBreak", bname, "P_FROM", sig_sw_pq, p_base, float(dc_bk[r, DC_BK["p"]] * p_base))
            add("DCBreak", bname, "I_FROM", sig_i, dc_ibase[ri], float(dc_bk[r, DC_BK["current"]] * dc_ibase[ri]))

    dc_ld = dc_res["load"]
    for r in range(dc_ld.shape[0]):
        rn = dc_bus_map[int(dc_ld[r, DC_LD["node"]])]
        add("DCLoad", dc_ppc["load_name"][r], "P_LOAD", sig_ld_pq, p_base, float(dc_ld[r, DC_LD["p"]] * p_base))
        add("DCLoad", dc_ppc["load_name"][r], "I_LOAD", sig_i, dc_ibase[rn], float(dc_ld[r, DC_LD["current"]] * dc_ibase[rn]))

    dc_gen = dc_res["gen"]
    for r in range(dc_gen.shape[0]):
        add("DCGenerator", dc_ppc["gen_name"][r], "P_GEN", sig_br_pq, p_base, float(dc_gen[r, DC_GEN["p"]] * p_base))

    dcac_names = list(getattr(hc, "dcac_names", []))
    ac_i_base_vsc = p_base / (math.sqrt(3.0) * 12.66)
    for r in range(dcac_res.shape[0]):
        cname = str(dcac_names[r]) if r < len(dcac_names) else f"vsc_{r+1}"
        p_dc, p_ac, q_ac, i_dc, i_ac = [float(dcac_res[r, c]) for c in range(5)]
        add("DCACConverter", cname, "P_AC", sig_br_pq, p_base, p_ac * p_base)
        add("DCACConverter", cname, "Q_AC", sig_br_pq, p_base, q_ac * p_base)
        add("DCACConverter", cname, "P_DC", sig_br_pq, p_base, p_dc * p_base)
        if include_ac_curr:
            add("DCACConverter", cname, "I_AC", sig_i, ac_i_base_vsc, i_ac * ac_i_base_vsc, nonneg=True)
    return rows


def solve_fair_baseline(
    est: HybridStateEstimator,
    mode: str,
    *,
    max_iter: int = 80,
    tol: float = STRICT_TOL,
    stat_tol: float = UNIFIED_STAT_TOL,
) -> tuple[bool, int, np.ndarray, float, float, float]:
    """与 Proposed 使用同一 CHOLMOD AAT 稀疏后端 + 对称双条件停机判据的公平基线。

    返回: (converged, iters, x, elapsed_ms, last_step_inf, scaled_kkt)
    """
    t0 = time.perf_counter()
    x = est.initial_state(flat=True).copy()
    tbl = _get_active_table(est)
    z_base = np.asarray(tbl.value, dtype=np.float64).copy()
    w_base = np.asarray(tbl.weight, dtype=np.float64).copy()
    mt = np.asarray(tbl.meas_type_code, dtype=np.int16)
    dev_t = np.asarray(tbl.device_type_code, dtype=np.int16)
    ac_dev_mask = np.isin(
        dev_t,
        (
            DEVICE_TYPE_ACBranch,
            DEVICE_TYPE_ACBreak,
            DEVICE_TYPE_ACGenerator,
            DEVICE_TYPE_ACLoad,
            DEVICE_TYPE_ACZeroBranch,
            DEVICE_TYPE_DCACConverter,
        ),
    )
    ac_i_mask = ac_dev_mask & np.isin(mt, (MEAS_TYPE_I_FROM, MEAS_TYPE_I_TO, MEAS_TYPE_I_LOAD, MEAS_TYPE_I_GEN, MEAS_TYPE_I_AC))

    aat = CholmodAAtNormalEquationSolver(assume_fixed_pattern=True)
    lam = 1e-3 if mode == "std_lm" else 0.0
    converged = False
    iters = 0
    last_step_inf = 1.0
    last_kkt = 1.0

    for it in range(1, max_iter + 1):
        iters = it
        z_est = est.evaluate(x)
        H = est.jacobian_sparse(x).tocsr()

        if mode == "sq_curr":
            r = z_base - z_est
            w = w_base.copy()
            if np.any(ac_i_mask):
                h_i = np.maximum(z_est[ac_i_mask], 0.0)
                z_i = np.maximum(z_base[ac_i_mask], 0.0)
                r[ac_i_mask] = z_i * z_i - h_i * h_i
                w[ac_i_mask] = w_base[ac_i_mask] / (4.0 * np.maximum(z_i * z_i, 1e-6))
                row_scale = np.ones(z_base.size, dtype=np.float64)
                row_scale[ac_i_mask] = 2.0 * h_i
                H = (diags(row_scale) @ H).tocsr()
        else:
            r = z_base - z_est
            w = w_base.copy()

        if mode == "huber_irls":
            real_m = w < 5e5
            u = np.abs(r) * np.sqrt(np.maximum(w / WEIGHT_SCALE_S0, 0.0))
            delta = 1.5
            hub = np.where(real_m & (u > delta), delta / np.maximum(u, 1e-12), 1.0)
            w = w * hub

        sqrt_w = np.sqrt(np.maximum(w, 0.0))
        A = (diags(sqrt_w) @ H).T.tocsc()
        rhs = np.asarray(H.T @ (w * r), dtype=np.float64).ravel()
        dg = np.asarray(A.multiply(A).sum(axis=1), dtype=np.float64).ravel()
        last_kkt = float(np.max(np.abs(rhs) / np.maximum(dg, 1.0))) if rhs.size else 0.0

        try:
            if mode == "std_lm":
                dx, _ = aat.solve(A, rhs, damping=lam, auto_scale=True)
            elif mode == "sq_curr":
                dx, _ = aat.solve(A, rhs, damping=1e-8, auto_scale=False)
            else:
                dx, _ = aat.solve(A, rhs, damping=1e-10, auto_scale=False)
            dx = np.asarray(dx, dtype=np.float64).ravel()
        except Exception:
            break
        if not np.all(np.isfinite(dx)):
            break

        obj0 = 0.5 * float(np.sum(w * r * r))
        if mode == "std_lm":
            x_try = x + dx
            r_try = z_base - est.evaluate(x_try)
            obj1 = 0.5 * float(np.sum(w * r_try * r_try))
            last_step_inf = float(np.max(np.abs(dx)))
            if np.isfinite(obj1) and obj1 < obj0:
                x = x_try
                lam = max(lam * 0.3, 1e-12)
                rel_drop = abs(obj0 - obj1) / max(abs(obj0), 1.0)
                if last_step_inf < tol or (last_step_inf <= stat_tol and last_kkt <= stat_tol and rel_drop <= 1e-7):
                    converged = True
                    break
            else:
                lam = min(lam * 5.0, 1e10)
        else:
            step = 1.0
            grad_dot_dx = float(np.dot(rhs, dx))
            accepted = False
            obj1 = obj0
            for _ in range(10):
                x_try = x + step * dx
                z_try = est.evaluate(x_try)
                if mode == "sq_curr":
                    r_try = z_base - z_try
                    if np.any(ac_i_mask):
                        r_try[ac_i_mask] = z_base[ac_i_mask] ** 2 - np.maximum(z_try[ac_i_mask], 0.0) ** 2
                else:
                    r_try = z_base - z_try
                obj1 = 0.5 * float(np.sum(w * r_try * r_try))
                if np.isfinite(obj1) and obj1 <= obj0 - 1e-4 * step * max(grad_dot_dx, 0.0) + 1e-12:
                    x = x_try
                    accepted = True
                    break
                step *= 0.5
            if not accepted:
                x = x + step * dx
            last_step_inf = float(np.max(np.abs(step * dx)))
            rel_drop = abs(obj0 - obj1) / max(abs(obj0), 1.0)
            if last_step_inf < tol or (accepted and last_step_inf <= stat_tol and last_kkt <= stat_tol and rel_drop <= 1e-7):
                converged = True
                break

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    conv_unified = _is_unified_converged(converged, last_step_inf)
    return conv_unified, iters, x, elapsed_ms, last_step_inf, last_kkt


def solve_proposed_ablation(
    ep: Path,
    mp: Path,
    *,
    disable_curvature: bool = False,
    params: StateEstimationParameters = SE_PARAMS_BASE,
    curv_floor_override: float | None = None,
) -> tuple[HybridStateEstimator, object, float]:
    """同 CHOLMOD 引擎单因素消融与参数敏感性入口。"""
    se = HybridStateEstimator(str(ep), str(mp), parameters=params, flat_start=True)
    se.prepare()
    import secore.hybrid_electric_se as hes
    import secore.ac_se as ac_mod

    if disable_curvature:
        ac_sub = se._ac_sub_estimator
        ac_sub._build_ac_current_curvature_matrix = lambda *a, **k: (None, False)
        orig_conv_curv = hes.build_converter_current_curvature_columns
        hes.build_converter_current_curvature_columns = lambda *a, **k: (None, False)
        try:
            t0 = time.perf_counter()
            res = se.estimate()
            ms = (time.perf_counter() - t0) * 1000.0
        finally:
            hes.build_converter_current_curvature_columns = orig_conv_curv
        return se, res, ms

    if curv_floor_override is not None:
        orig_br = ac_mod.build_ac_branch_current_curvature_columns
        orig_cv_ac = ac_mod.build_converter_current_curvature_columns
        orig_cv_he = hes.build_converter_current_curvature_columns
        ac_mod.build_ac_branch_current_curvature_columns = lambda *a, **k: orig_br(*a, **{**k, "curv_eps": curv_floor_override})
        ac_mod.build_converter_current_curvature_columns = lambda *a, **k: orig_cv_ac(*a, **{**k, "curv_eps": curv_floor_override})
        hes.build_converter_current_curvature_columns = lambda *a, **k: orig_cv_he(*a, **{**k, "curv_eps": curv_floor_override})
        try:
            t0 = time.perf_counter()
            res = se.estimate()
            ms = (time.perf_counter() - t0) * 1000.0
        finally:
            ac_mod.build_ac_branch_current_curvature_columns = orig_br
            ac_mod.build_converter_current_curvature_columns = orig_cv_ac
            hes.build_converter_current_curvature_columns = orig_cv_he
        return se, res, ms

    t0 = time.perf_counter()
    res = se.estimate()
    ms = (time.perf_counter() - t0) * 1000.0
    return se, res, ms


def agg_records(recs: list[dict]) -> dict:
    def ms_pair(key):
        arr = np.asarray([r[key] for r in recs], dtype=np.float64)
        return float(np.mean(arr)), float(np.std(arr))

    vac_m, vac_s = ms_pair("v_ac_rmse")
    ang_m, ang_s = ms_pair("ang_rmse_deg")
    vdc_m, vdc_s = ms_pair("v_dc_rmse")
    ibr_m, ibr_s = ms_pair("i_br_rmse")
    isw_m, isw_s = ms_pair("i_sw_rmse")
    il_m, il_s = ms_pair("i_light_max")
    it_m, it_s = ms_pair("iters")
    ms_arr = np.asarray([r["ms"] for r in recs], dtype=np.float64)
    step_arr = np.asarray([r.get("last_step", 0.0) for r in recs], dtype=np.float64)
    return {
        "conv_pct": float(100.0 * np.mean([r["conv"] for r in recs])),
        "raw_conv_pct": float(100.0 * np.mean([r.get("raw_conv", r["conv"]) for r in recs])),
        "avg_iter": it_m,
        "std_iter": it_s,
        "med_ms": float(np.median(ms_arr)),
        "iqr_ms": float(np.percentile(ms_arr, 75) - np.percentile(ms_arr, 25)),
        "p95_ms": float(np.percentile(ms_arr, 95)),
        "v_ac_rmse": vac_m,
        "v_ac_std": vac_s,
        "ang_rmse_deg": ang_m,
        "ang_std_deg": ang_s,
        "v_dc_rmse": vdc_m,
        "v_dc_std": vdc_s,
        "i_br_rmse": ibr_m,
        "i_br_std": ibr_s,
        "i_sw_rmse": isw_m,
        "i_sw_std": isw_s,
        "i_light_max": il_m,
        "i_light_max_std": il_s,
        "med_last_step": float(np.median(step_arr)),
        "p95_last_step": float(np.percentile(step_arr, 95)),
        "cond_g": float(np.median([r["cond"] for r in recs])),
    }


def run_exp1_scalability(tmp: Path, *, n_trials: int = 10) -> list[dict]:
    print(f"\n[Exp1] Scalability 26->312 buses ({n_trials} trials, strict w=1/sigma^2, same CHOLMOD)...")
    out = []
    for name, nz in (("MG-26", 1), ("MG-52", 2), ("MG-104", 4), ("MG-156", 6), ("MG-312", 12)):
        e_txt, meta = build_scalable_acdc_microgrid_e(n_zones=nz, light_standby=True)
        ep = tmp / f"{name}.e"
        ep.write_text(e_txt, encoding="utf-8")
        hc = solve_truth(ep, zero_th=5e-4)

        e_art_txt, _ = build_scalable_acdc_microgrid_e(n_zones=nz, light_standby=True, artificial_small_x=1e-5)
        ep_art = tmp / f"{name}_art.e"
        ep_art.write_text(e_art_txt, encoding="utf-8")
        hc_art = solve_truth(ep_art, zero_th=0.0)

        # Warm-up
        mw = write_meas(tmp / f"{name}_w.meas", generate_unbiased_mg_meas(hc, np.random.default_rng(1), scenario="S2_cone"))
        se_w, _, _ = solve_proposed_ablation(ep, mw, disable_curvature=False)
        n_state = int(se_w.n_state)
        n_meas = int(_get_active_table(se_w).value.size)
        cond_p = compute_cond(se_w)

        mw_a = write_meas(tmp / f"{name}_wa.meas", generate_unbiased_mg_meas(hc_art, np.random.default_rng(1), scenario="S2_cone", artificial_small_x=True))
        se_wa, _, _ = solve_proposed_ablation(ep_art, mw_a, disable_curvature=False, params=SE_PARAMS_BASE.with_overrides(zero_impedance_threshold=0.0))
        cond_a = compute_cond(se_wa)

        p_recs, nc_recs, a_recs, gn_recs, sq_recs, lm_recs = [], [], [], [], [], []
        for tr in range(n_trials):
            seed = 7000 + nz * 100 + tr * 17
            mp = write_meas(tmp / f"{name}_{tr}.meas", generate_unbiased_mg_meas(hc, np.random.default_rng(seed), scenario="S2_cone"))
            mp_art = write_meas(tmp / f"{name}_{tr}_art.meas", generate_unbiased_mg_meas(hc_art, np.random.default_rng(seed), scenario="S2_cone", artificial_small_x=True))

            se_p, rp, msp = solve_proposed_ablation(ep, mp, disable_curvature=False)
            ls_p = float(getattr(rp, "max_correction", 0.0))
            p_recs.append({"conv": _is_unified_converged(bool(rp.converged), ls_p), "raw_conv": bool(rp.converged), "iters": int(rp.iterations), "ms": msp, "last_step": ls_p, "cond": cond_p, **extract_errors_v2(se_p, rp.x, hc)})

            se_nc, rnc, msnc = solve_proposed_ablation(ep, mp, disable_curvature=True)
            ls_nc = float(getattr(rnc, "max_correction", 0.0))
            nc_recs.append({"conv": _is_unified_converged(bool(rnc.converged), ls_nc), "raw_conv": bool(rnc.converged), "iters": int(rnc.iterations), "ms": msnc, "last_step": ls_nc, "cond": cond_p, **extract_errors_v2(se_nc, rnc.x, hc)})

            se_a, ra, msa = solve_proposed_ablation(ep_art, mp_art, disable_curvature=False, params=SE_PARAMS_BASE.with_overrides(zero_impedance_threshold=0.0))
            ls_a = float(getattr(ra, "max_correction", 0.0))
            a_recs.append({"conv": _is_unified_converged(bool(ra.converged), ls_a), "raw_conv": bool(ra.converged), "iters": int(ra.iterations), "ms": msa, "last_step": ls_a, "cond": cond_a, **extract_errors_v2(se_a, ra.x, hc)})

            se_b = HybridStateEstimator(str(ep), str(mp), parameters=SE_PARAMS_BASE, flat_start=True)
            se_b.prepare()
            c_gn, it_gn, x_gn, ms_gn, ls_gn, _ = solve_fair_baseline(se_b, "gn_ls")
            gn_recs.append({"conv": c_gn, "iters": it_gn, "ms": ms_gn, "last_step": ls_gn, "cond": cond_p, **extract_errors_v2(se_b, x_gn, hc)})

            c_sq, it_sq, x_sq, ms_sq, ls_sq, _ = solve_fair_baseline(se_b, "sq_curr")
            sq_recs.append({"conv": c_sq, "iters": it_sq, "ms": ms_sq, "last_step": ls_sq, "cond": cond_p, **extract_errors_v2(se_b, x_sq, hc)})

            c_lm, it_lm, x_lm, ms_lm, ls_lm, _ = solve_fair_baseline(se_b, "std_lm")
            lm_recs.append({"conv": c_lm, "iters": it_lm, "ms": ms_lm, "last_step": ls_lm, "cond": cond_p, **extract_errors_v2(se_b, x_lm, hc)})

        ap, anc, aa, agn, asq, alm = (agg_records(x) for x in (p_recs, nc_recs, a_recs, gn_recs, sq_recs, lm_recs))
        rec = {
            "name": name,
            **meta,
            "n_state": n_state,
            "n_meas": n_meas,
            "n_trials": n_trials,
            "proposed": ap,
            "wo_curv": anc,
            "art_small_x": aa,
            "gn_ls": agn,
            "sq_curr": asq,
            "std_lm": alm,
        }
        out.append(rec)
        print(
            f"  {name:<7} n={n_state:3d} m={n_meas:4d} | "
            f"Prop: {ap['conv_pct']:5.1f}% {ap['med_ms']:5.1f}ms ({ap['avg_iter']:4.1f}±{ap['std_iter']:3.1f}it, dx={ap['med_last_step']:.1e}) | "
            f"woCurv: {anc['conv_pct']:5.1f}% {anc['med_ms']:5.1f}ms ({anc['avg_iter']:4.1f}it) | "
            f"ArtX: {aa['med_ms']:5.1f}ms (Vac={aa['v_ac_rmse']:.5f}) | "
            f"GN:{agn['conv_pct']:4.0f}% Sq:{asq['conv_pct']:4.0f}% LM:{alm['conv_pct']:4.0f}%"
        )
    return out


def run_exp2_mc_and_ablation(tmp: Path, *, n_trials: int = 30) -> dict:
    print(f"\n[Exp2] 9-Method MC Comparison ({n_trials} trials, strict w=1/sigma^2, same CHOLMOD + unified tol)...")
    methods = [
        "Proposed", "Proposed_wo_Curv", "ArtSmallX_1e-5", "DropZIBMeas", "DropACCurr",
        "GN_LS_WLS", "SqCurr_I2_WLS", "StdLM_WLS", "Huber_IRLS",
    ]
    scenarios = [
        ("MG26_S1_std", 1, "S1_std", False, False),
        ("MG26_S2_cone", 1, "S2_cone", True, False),
        ("MG26_S3_low_q", 1, "S3_low_q", False, True),
        ("MG52_S2_cone", 2, "S2_cone", True, False),
    ]
    results = {}
    for sc_key, nz, sc_code, light_f, heavy_q in scenarios:
        e_txt, _ = build_scalable_acdc_microgrid_e(n_zones=nz, light_standby=light_f, heavy_reactive=heavy_q)
        ep = tmp / f"{sc_key}.e"
        ep.write_text(e_txt, encoding="utf-8")
        hc = solve_truth(ep, zero_th=5e-4)

        e_art_txt, _ = build_scalable_acdc_microgrid_e(n_zones=nz, light_standby=light_f, heavy_reactive=heavy_q, artificial_small_x=1e-5)
        ep_art = tmp / f"{sc_key}_art.e"
        ep_art.write_text(e_art_txt, encoding="utf-8")
        hc_art = solve_truth(ep_art, zero_th=0.0)

        m_warm = write_meas(tmp / f"{sc_key}_warm.meas", generate_unbiased_mg_meas(hc, np.random.default_rng(1), scenario=sc_code))
        solve_proposed_ablation(ep, m_warm, disable_curvature=False)

        per_m = {m: [] for m in methods}
        cond_cache = {}
        for tr in range(n_trials):
            seed = 4000 + tr * 61 + (zlib.crc32(sc_key.encode("utf-8")) % 997)
            m_full = write_meas(tmp / f"{sc_key}_{tr}_full.meas", generate_unbiased_mg_meas(hc, np.random.default_rng(seed), scenario=sc_code))
            m_art = write_meas(tmp / f"{sc_key}_{tr}_art.meas", generate_unbiased_mg_meas(hc_art, np.random.default_rng(seed), scenario=sc_code, artificial_small_x=True))
            m_noz = write_meas(tmp / f"{sc_key}_{tr}_noz.meas", generate_unbiased_mg_meas(hc, np.random.default_rng(seed), scenario=sc_code, include_zib_meas=False))
            m_noc = write_meas(tmp / f"{sc_key}_{tr}_noc.meas", generate_unbiased_mg_meas(hc, np.random.default_rng(seed), scenario=sc_code, include_ac_curr=False))

            se_p, rp, msp = solve_proposed_ablation(ep, m_full, disable_curvature=False)
            if "Proposed" not in cond_cache:
                cond_cache["Proposed"] = compute_cond(se_p)
            ls_p = float(getattr(rp, "max_correction", 0.0))
            per_m["Proposed"].append({"conv": _is_unified_converged(bool(rp.converged), ls_p), "raw_conv": bool(rp.converged), "iters": int(rp.iterations), "ms": msp, "last_step": ls_p, "cond": cond_cache["Proposed"], **extract_errors_v2(se_p, rp.x, hc)})

            se_wc, rwc, mswc = solve_proposed_ablation(ep, m_full, disable_curvature=True)
            ls_wc = float(getattr(rwc, "max_correction", 0.0))
            per_m["Proposed_wo_Curv"].append({"conv": _is_unified_converged(bool(rwc.converged), ls_wc), "raw_conv": bool(rwc.converged), "iters": int(rwc.iterations), "ms": mswc, "last_step": ls_wc, "cond": cond_cache["Proposed"], **extract_errors_v2(se_wc, rwc.x, hc)})

            se_a, ra, msa = solve_proposed_ablation(ep_art, m_art, disable_curvature=False, params=SE_PARAMS_BASE.with_overrides(zero_impedance_threshold=0.0))
            if "ArtSmallX" not in cond_cache:
                cond_cache["ArtSmallX"] = compute_cond(se_a)
            ls_a = float(getattr(ra, "max_correction", 0.0))
            per_m["ArtSmallX_1e-5"].append({"conv": _is_unified_converged(bool(ra.converged), ls_a), "raw_conv": bool(ra.converged), "iters": int(ra.iterations), "ms": msa, "last_step": ls_a, "cond": cond_cache["ArtSmallX"], **extract_errors_v2(se_a, ra.x, hc)})

            se_z, rz, msz = solve_proposed_ablation(ep, m_noz, disable_curvature=False)
            ls_z = float(getattr(rz, "max_correction", 0.0))
            per_m["DropZIBMeas"].append({"conv": _is_unified_converged(bool(rz.converged), ls_z), "raw_conv": bool(rz.converged), "iters": int(rz.iterations), "ms": msz, "last_step": ls_z, "cond": cond_cache["Proposed"], **extract_errors_v2(se_z, rz.x, hc)})

            se_c, rc, msc = solve_proposed_ablation(ep, m_noc, disable_curvature=False)
            ls_c = float(getattr(rc, "max_correction", 0.0))
            per_m["DropACCurr"].append({"conv": _is_unified_converged(bool(rc.converged), ls_c), "raw_conv": bool(rc.converged), "iters": int(rc.iterations), "ms": msc, "last_step": ls_c, "cond": cond_cache["Proposed"], **extract_errors_v2(se_c, rc.x, hc)})

            for m_lbl, m_code in (("GN_LS_WLS", "gn_ls"), ("SqCurr_I2_WLS", "sq_curr"), ("StdLM_WLS", "std_lm"), ("Huber_IRLS", "huber_irls")):
                se_b = HybridStateEstimator(str(ep), str(m_full), parameters=SE_PARAMS_BASE, flat_start=True)
                se_b.prepare()
                cb, itb, xb, msb, lsb, _ = solve_fair_baseline(se_b, m_code)
                per_m[m_lbl].append({"conv": cb, "iters": itb, "ms": msb, "last_step": lsb, "cond": cond_cache["Proposed"], **extract_errors_v2(se_b, xb, hc)})

        results[sc_key] = {}
        print(f"  --- {sc_key} ---")
        for m in methods:
            ag = agg_records(per_m[m])
            results[sc_key][m] = ag
            print(
                f"    {m:<17} Conv={ag['conv_pct']:5.1f}% It={ag['avg_iter']:4.1f}±{ag['std_iter']:3.1f} "
                f"t={ag['med_ms']:5.1f}ms Vac={ag['v_ac_rmse']:.5f} Ibr={ag['i_br_rmse']:.5f} "
                f"IlightMax={ag['i_light_max']:.5f} dx={ag['med_last_step']:.1e}"
            )
    return results


def run_exp3_ieee33_69_unbiased(tmp: Path, *, n_trials: int = 30) -> dict:
    print(f"\n[Exp3] IEEE 33/69 Modified Real Feeders ({n_trials} trials, strict w=1/sigma^2, same CHOLMOD + unified tol)...")
    methods = [
        "Proposed", "Proposed_wo_Curv", "ArtSmallX_1e-5", "DropZIBMeas", "DropACCurr",
        "GN_LS_WLS", "SqCurr_I2_WLS", "StdLM_WLS", "Huber_IRLS",
    ]
    out = {"pure_ac_verification": verify_pure_ac_standards(tmp), "systems_meta": {}, "benchmarks": {}}
    for which in ("IEEE33", "IEEE69"):
        for sc_lbl, light_f in (("S1_std", False), ("S2_cone", True)):
            key = f"{which}_ACDC_{sc_lbl}"
            e_txt, meta = build_ieee_acdc_microgrid_e(which, light_standby=light_f)
            out["systems_meta"][f"{which}-ACDC"] = meta
            ep = tmp / f"{key}.e"
            ep.write_text(e_txt, encoding="utf-8")
            hc = solve_truth(ep, zero_th=5e-4)

            e_art_txt, _ = build_ieee_acdc_microgrid_e(which, light_standby=light_f, artificial_small_x=1e-5)
            ep_art = tmp / f"{key}_art.e"
            ep_art.write_text(e_art_txt, encoding="utf-8")
            hc_art = solve_truth(ep_art, zero_th=0.0)

            mw = write_meas(tmp / f"{key}_warm.meas", generate_unbiased_ieee_meas(hc, meta, np.random.default_rng(1)))
            solve_proposed_ablation(ep, mw, disable_curvature=False)

            per_m = {m: [] for m in methods}
            cond_cache = {}
            for tr in range(n_trials):
                seed = 8000 + tr * 67 + (zlib.crc32(key.encode("utf-8")) % 991)
                m_full = write_meas(tmp / f"{key}_{tr}_full.meas", generate_unbiased_ieee_meas(hc, meta, np.random.default_rng(seed)))
                m_art = write_meas(tmp / f"{key}_{tr}_art.meas", generate_unbiased_ieee_meas(hc_art, meta, np.random.default_rng(seed), artificial_small_x=True))
                m_noz = write_meas(tmp / f"{key}_{tr}_noz.meas", generate_unbiased_ieee_meas(hc, meta, np.random.default_rng(seed), include_zib_meas=False))
                m_noc = write_meas(tmp / f"{key}_{tr}_noc.meas", generate_unbiased_ieee_meas(hc, meta, np.random.default_rng(seed), include_ac_curr=False))

                se_p, rp, msp = solve_proposed_ablation(ep, m_full, disable_curvature=False)
                if "Proposed" not in cond_cache:
                    cond_cache["Proposed"] = compute_cond(se_p)
                    out["systems_meta"][f"{which}-ACDC"]["n_state"] = int(se_p.n_state)
                    out["systems_meta"][f"{which}-ACDC"]["n_meas"] = int(_get_active_table(se_p).value.size)
                ls_p = float(getattr(rp, "max_correction", 0.0))
                per_m["Proposed"].append({"conv": _is_unified_converged(bool(rp.converged), ls_p), "raw_conv": bool(rp.converged), "iters": int(rp.iterations), "ms": msp, "last_step": ls_p, "cond": cond_cache["Proposed"], **extract_errors_v2(se_p, rp.x, hc)})

                se_wc, rwc, mswc = solve_proposed_ablation(ep, m_full, disable_curvature=True)
                ls_wc = float(getattr(rwc, "max_correction", 0.0))
                per_m["Proposed_wo_Curv"].append({"conv": _is_unified_converged(bool(rwc.converged), ls_wc), "raw_conv": bool(rwc.converged), "iters": int(rwc.iterations), "ms": mswc, "last_step": ls_wc, "cond": cond_cache["Proposed"], **extract_errors_v2(se_wc, rwc.x, hc)})

                se_a, ra, msa = solve_proposed_ablation(ep_art, m_art, disable_curvature=False, params=SE_PARAMS_BASE.with_overrides(zero_impedance_threshold=0.0))
                if "ArtSmallX" not in cond_cache:
                    cond_cache["ArtSmallX"] = compute_cond(se_a)
                ls_a = float(getattr(ra, "max_correction", 0.0))
                per_m["ArtSmallX_1e-5"].append({"conv": _is_unified_converged(bool(ra.converged), ls_a), "raw_conv": bool(ra.converged), "iters": int(ra.iterations), "ms": msa, "last_step": ls_a, "cond": cond_cache["ArtSmallX"], **extract_errors_v2(se_a, ra.x, hc)})

                se_z, rz, msz = solve_proposed_ablation(ep, m_noz, disable_curvature=False)
                ls_z = float(getattr(rz, "max_correction", 0.0))
                per_m["DropZIBMeas"].append({"conv": _is_unified_converged(bool(rz.converged), ls_z), "raw_conv": bool(rz.converged), "iters": int(rz.iterations), "ms": msz, "last_step": ls_z, "cond": cond_cache["Proposed"], **extract_errors_v2(se_z, rz.x, hc)})

                se_c, rc, msc = solve_proposed_ablation(ep, m_noc, disable_curvature=False)
                ls_c = float(getattr(rc, "max_correction", 0.0))
                per_m["DropACCurr"].append({"conv": _is_unified_converged(bool(rc.converged), ls_c), "raw_conv": bool(rc.converged), "iters": int(rc.iterations), "ms": msc, "last_step": ls_c, "cond": cond_cache["Proposed"], **extract_errors_v2(se_c, rc.x, hc)})

                for m_lbl, m_code in (("GN_LS_WLS", "gn_ls"), ("SqCurr_I2_WLS", "sq_curr"), ("StdLM_WLS", "std_lm"), ("Huber_IRLS", "huber_irls")):
                    se_b = HybridStateEstimator(str(ep), str(m_full), parameters=SE_PARAMS_BASE, flat_start=True)
                    se_b.prepare()
                    cb, itb, xb, msb, lsb, _ = solve_fair_baseline(se_b, m_code)
                    per_m[m_lbl].append({"conv": cb, "iters": itb, "ms": msb, "last_step": lsb, "cond": cond_cache["Proposed"], **extract_errors_v2(se_b, xb, hc)})

            out["benchmarks"][key] = {}
            print(f"  --- {key} (n={out['systems_meta'][f'{which}-ACDC']['n_state']}, m={out['systems_meta'][f'{which}-ACDC']['n_meas']}, smallZ={meta['small_z_count']}) ---")
            for m in methods:
                ag = agg_records(per_m[m])
                out["benchmarks"][key][m] = ag
                print(
                    f"    {m:<17} Conv={ag['conv_pct']:5.1f}% It={ag['avg_iter']:4.1f}±{ag['std_iter']:3.1f} t={ag['med_ms']:5.1f}ms "
                    f"Vac={ag['v_ac_rmse']:.5f} Vdc={ag['v_dc_rmse']:.5f} Ibr={ag['i_br_rmse']:.5f} "
                    f"IlightMax={ag['i_light_max']:.5f} dx={ag['med_last_step']:.1e}"
                )
    return out


def run_exp4_24h_unbiased(tmp: Path) -> list[dict]:
    print("\n[Exp4] MG-52 24h Diurnal Cycle (strict w=1/sigma^2, same CHOLMOD + unified tol)...")
    pv_prof = [0.0, 0.0, 0.0, 0.0, 0.0, 0.02, 0.15, 0.42, 0.72, 0.95, 1.15, 1.30, 1.35, 1.28, 1.10, 0.85, 0.50, 0.18, 0.02, 0.0, 0.0, 0.0, 0.0, 0.0]
    ld_prof = [0.35, 0.30, 0.28, 0.28, 0.32, 0.45, 0.65, 0.82, 0.95, 1.02, 1.05, 1.00, 0.96, 0.98, 1.02, 1.06, 1.12, 1.22, 1.30, 1.25, 1.10, 0.85, 0.55, 0.40]
    out = []
    for hr in range(24):
        is_night = (hr <= 5 or hr >= 22)
        e_txt, _ = build_scalable_acdc_microgrid_e(
            n_zones=2, light_standby=is_night, pv_scale=pv_prof[hr], load_scale=ld_prof[hr],
            vsc_aux_scale=(0.005 if is_night else (0.15 + 0.85 * pv_prof[hr])),
        )
        ep = tmp / f"h{hr:02d}.e"
        ep.write_text(e_txt, encoding="utf-8")
        hc = solve_truth(ep, zero_th=5e-4)
        sc_code = "S2_cone" if is_night else "S1_std"
        mp = write_meas(tmp / f"h{hr:02d}.meas", generate_unbiased_mg_meas(hc, np.random.default_rng(5500 + hr), scenario=sc_code))
        mp_noc = write_meas(tmp / f"h{hr:02d}_noc.meas", generate_unbiased_mg_meas(hc, np.random.default_rng(5500 + hr), scenario=sc_code, include_ac_curr=False))

        se_p, rp, msp = solve_proposed_ablation(ep, mp, disable_curvature=False)
        ls_p = float(getattr(rp, "max_correction", 0.0))
        err_p = extract_errors_v2(se_p, rp.x, hc)
        se_wc, rwc, mswc = solve_proposed_ablation(ep, mp, disable_curvature=True)
        ls_wc = float(getattr(rwc, "max_correction", 0.0))
        se_nc, rnc, _ = solve_proposed_ablation(ep, mp_noc, disable_curvature=False)
        err_nc = extract_errors_v2(se_nc, rnc.x, hc)

        se_b = HybridStateEstimator(str(ep), str(mp), parameters=SE_PARAMS_BASE, flat_start=True)
        se_b.prepare()
        c_gn, it_gn, x_gn, ms_gn, ls_gn, _ = solve_fair_baseline(se_b, "gn_ls")
        err_gn = extract_errors_v2(se_b, x_gn, hc)
        c_sq, it_sq, _, ms_sq, ls_sq, _ = solve_fair_baseline(se_b, "sq_curr")
        c_lm, it_lm, _, ms_lm, ls_lm, _ = solve_fair_baseline(se_b, "std_lm")

        out.append({
            "hour": hr,
            "night_standby": is_night,
            "proposed": {"conv": _is_unified_converged(bool(rp.converged), ls_p), "iters": int(rp.iterations), "ms": msp, "last_step": ls_p, **err_p},
            "wo_curv": {"conv": _is_unified_converged(bool(rwc.converged), ls_wc), "iters": int(rwc.iterations), "ms": mswc, "last_step": ls_wc},
            "gn_ls": {"conv": c_gn, "iters": it_gn, "ms": ms_gn, "last_step": ls_gn, **err_gn},
            "sq_curr": {"conv": c_sq, "iters": it_sq, "ms": ms_sq, "last_step": ls_sq},
            "std_lm": {"conv": c_lm, "iters": it_lm, "ms": ms_lm, "last_step": ls_lm},
            "drop_ac_curr": {"conv": bool(rnc.converged), **err_nc},
        })
    print(
        f"  24h Conv: Prop={sum(r['proposed']['conv'] for r in out)}/24, "
        f"woCurv={sum(r['wo_curv']['conv'] for r in out)}/24, "
        f"GN-LS={sum(r['gn_ls']['conv'] for r in out)}/24, "
        f"SqI2={sum(r['sq_curr']['conv'] for r in out)}/24, "
        f"LM={sum(r['std_lm']['conv'] for r in out)}/24"
    )
    return out


def _run_power_gse_comparison() -> dict:
    """显式复电流开关模型 vs. 传统功率型 GSE (P_sw, Q_sw) 两级对比：
    (1) 3 节点低电压重载馈线（V3=0.831 p.u.）
    (2) 6 节点双母联微电网开关站（含重载主馈线断路器 + 轻载近零流备用馈线断路器 I_sw2~0.005 p.u. + 低电压跌落），
        直接对比解耦 1/V 与精确开关切向曲率 (9) 在近零流断路器上的收敛与迭代优势（30 轮无偏噪声）。
    """
    # --- Part 1: 3-bus low-voltage feeder ---
    r_ln, x_ln = 0.06, 0.08
    y_ln = 1.0 / complex(r_ln, x_ln)
    V1_t = 0.90 + 0j
    V3 = 0.85 - 0.05j
    for _ in range(30):
        I_ln = (V1_t - V3) * y_ln
        S3 = V3 * np.conj(I_ln)
        f = np.array([S3.real - 0.55, S3.imag - 0.30])
        if np.linalg.norm(f) < 1e-13:
            break
        eps = 1e-7
        J = np.zeros((2, 2))
        for j, d in enumerate((eps, 1j * eps)):
            Vn = V3 + d
            Sn = Vn * np.conj((V1_t - Vn) * y_ln)
            J[:, j] = (np.array([Sn.real - 0.55, Sn.imag - 0.30]) - f) / eps
        dv = np.linalg.solve(J, -f)
        V3 += dv[0] + 1j * dv[1]
    I_sw_t = (V1_t - V3) * y_ln
    I_mag_t = abs(I_sw_t)
    v3_mag = abs(V3)

    sig_v, sig_i, sig_ld = 0.004, 0.003, 0.030
    w_v, w_i, w_ld, w_eq = 1 / sig_v**2, 1 / sig_i**2, 1 / sig_ld**2, 1e6

    def solve_3bus(formulation: str, z_v1: float, z_v3: float, z_isw: float, z_p3: float, z_q3: float):
        x = np.array([0.0, 0.0, 1.0, 1.0, 1.0, 0.1, -0.05], dtype=np.float64)
        cond_init = None
        for it in range(1, 51):
            th2, th3, V1, V2, V3m, s1, s2 = x
            Vc2, Vc3 = V2 * np.exp(1j * th2), V3m * np.exp(1j * th3)
            I23 = (Vc2 - Vc3) * y_ln
            S_br2, S_ld3 = Vc2 * np.conj(I23), Vc3 * np.conj(I23)
            if formulation == "complex_I":
                S_sw2 = Vc2 * np.conj(s1 + 1j * s2)
                h_isw = math.hypot(s1, s2)
            else:
                S_sw2 = s1 + 1j * s2
                h_isw = math.hypot(s1, s2) / max(V2, 0.1)
            h = np.array([V1, V3m, h_isw, S_ld3.real, S_ld3.imag, th2, V1 - V2, S_sw2.real - S_br2.real, S_sw2.imag - S_br2.imag])
            z = np.array([z_v1, z_v3, z_isw, z_p3, z_q3, 0.0, 0.0, 0.0, 0.0])
            w = np.array([w_v, w_v, w_i, w_ld, w_ld, w_eq, w_eq, w_eq, w_eq])
            r = z - h
            H = np.zeros((9, 7))
            eps = 1e-7
            for j in range(7):
                xp, xm = x.copy(), x.copy(); xp[j] += eps; xm[j] -= eps
                def ev(xx):
                    t2, t3, v1, v2, v3, a1, a2 = xx
                    c2, c3 = v2 * np.exp(1j * t2), v3 * np.exp(1j * t3)
                    i23 = (c2 - c3) * y_ln
                    sb2, sl3 = c2 * np.conj(i23), c3 * np.conj(i23)
                    ss2 = c2 * np.conj(a1 + 1j * a2) if formulation == "complex_I" else (a1 + 1j * a2)
                    hi = math.hypot(a1, a2) if formulation == "complex_I" else math.hypot(a1, a2) / max(v2, 0.1)
                    return np.array([v1, v3, hi, sl3.real, sl3.imag, t2, v1 - v2, ss2.real - sb2.real, ss2.imag - sb2.imag])
                H[:, j] = (ev(xp) - ev(xm)) / (2 * eps)
            G = H.T @ (w[:, None] * H)
            if cond_init is None:
                sv = np.linalg.svd(G, compute_uv=False)
                cond_init = float(sv[0] / max(sv[-1], 1e-30))
            dx = np.linalg.solve(G + 1e-10 * np.eye(7), H.T @ (w * r))
            x += dx
            if np.max(np.abs(dx)) < 1e-9:
                i_est = math.hypot(x[5], x[6]) if formulation == "complex_I" else math.hypot(x[5], x[6]) / x[3]
                return True, it, cond_init, abs(x[4] - v3_mag), abs(i_est - I_mag_t)
        return False, 50, cond_init, abs(x[4] - v3_mag), 1.0

    rng = np.random.default_rng(2026)
    res_i, res_p = [], []
    for _ in range(30):
        zv1, zv3 = 0.90 + rng.normal(0, sig_v), v3_mag + rng.normal(0, sig_v)
        zisw = max(0.0, I_mag_t + rng.normal(0, sig_i))
        zp3, zq3 = 0.55 + rng.normal(0, sig_ld), 0.30 + rng.normal(0, sig_ld)
        res_i.append(solve_3bus("complex_I", zv1, zv3, zisw, zp3, zq3))
        res_p.append(solve_3bus("power_gse", zv1, zv3, zisw, zp3, zq3))

    # --- Part 2: 5-bus dual-breaker microgrid bay (1 heavy feeder breaker + 1 light standby breaker near I=0) ---
    # Bus 1 (slack V1=0.88) --[bk1]--> Bus 2 --[ln23 heavy S3=0.50+j0.25]--> Bus 3
    # Bus 1 (slack V1=0.88) --[bk2]--> Bus 4 --[ln45 light standby S5=0.002+j0.001]--> Bus 5
    # With high-accuracy breaker CTs |I_bk1|, |I_bk2| (sigma=0.004) + weak load PQ (sigma=0.03) + bus V (sigma=0.005)
    V1_s = 0.88 + 0j
    def solve_end(Vsrc, y, P, Q):
        Ve = Vsrc - 0.04 - 0.03j
        for _ in range(30):
            Se = Ve * np.conj((Vsrc - Ve) * y)
            f = np.array([Se.real - P, Se.imag - Q])
            if np.linalg.norm(f) < 1e-13:
                break
            eps = 1e-7
            J = np.zeros((2, 2))
            for j, d in enumerate((eps, 1j * eps)):
                Sn = (Ve + d) * np.conj((Vsrc - (Ve + d)) * y)
                J[:, j] = (np.array([Sn.real - P, Sn.imag - Q]) - f) / eps
            dv = np.linalg.solve(J, -f)
            Ve += dv[0] + 1j * dv[1]
        return Ve
    V3_t = solve_end(V1_s, y_ln, 0.50, 0.25)
    V5_t = solve_end(V1_s, y_ln, 0.002, 0.001)
    I1_t = (V1_s - V3_t) * y_ln
    I2_t = (V1_s - V5_t) * y_ln

    def solve_bay(formulation: str, use_curv: bool, z_obs: dict):
        # State: [th2, th3, th4, th5, V1, V2, V3, V4, V5, a1, b1, a2, b2] (13 states)
        x = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.01, 0.0, 0.01, 0.0], dtype=np.float64)
        w_vec = np.array([1/0.005**2]*3 + [1/0.004**2]*2 + [1/0.030**2]*4 + [1e6]*8, dtype=np.float64)
        z_vec = np.array([
            z_obs["v1"], z_obs["v3"], z_obs["v5"], z_obs["i1"], z_obs["i2"],
            z_obs["p3"], z_obs["q3"], z_obs["p5"], z_obs["q5"],
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ], dtype=np.float64)
        eps_i = 1e-10
        def eval_h(xx):
            t2, t3, t4, t5, v1, v2, v3, v4, v5, a1, b1, a2, b2 = xx
            c2, c3 = v2 * np.exp(1j * t2), v3 * np.exp(1j * t3)
            c4, c5 = v4 * np.exp(1j * t4), v5 * np.exp(1j * t5)
            i23, i45 = (c2 - c3) * y_ln, (c4 - c5) * y_ln
            sb2, sl3 = c2 * np.conj(i23), c3 * np.conj(i23)
            sb4, sl5 = c4 * np.conj(i45), c5 * np.conj(i45)
            if formulation == "complex_I":
                ss1 = c2 * np.conj(a1 + 1j * b1)
                ss2 = c4 * np.conj(a2 + 1j * b2)
                hi1 = math.sqrt(a1 * a1 + b1 * b1 + eps_i * eps_i)
                hi2 = math.sqrt(a2 * a2 + b2 * b2 + eps_i * eps_i)
            else:
                ss1 = a1 + 1j * b1
                ss2 = a2 + 1j * b2
                hi1 = math.sqrt(a1 * a1 + b1 * b1 + eps_i * eps_i) / max(v2, 0.1)
                hi2 = math.sqrt(a2 * a2 + b2 * b2 + eps_i * eps_i) / max(v4, 0.1)
            return np.array([
                v1, v3, v5, hi1, hi2, sl3.real, sl3.imag, sl5.real, sl5.imag,
                t2, v1 - v2, t4, v1 - v4,
                ss1.real - sb2.real, ss1.imag - sb2.imag,
                ss2.real - sb4.real, ss2.imag - sb4.imag,
            ], dtype=np.float64)

        for it in range(1, 81):
            h = eval_h(x)
            r = z_vec - h
            H = np.zeros((17, 13))
            eps = 1e-7
            for j in range(13):
                xp, xm = x.copy(), x.copy(); xp[j] += eps; xm[j] -= eps
                H[:, j] = (eval_h(xp) - eval_h(xm)) / (2 * eps)
            G = H.T @ (w_vec[:, None] * H)
            if formulation == "complex_I" and use_curv:
                # Exact switch rank-1 PSD tangential curvature Eq. (9)
                for m_idx, (c_re, c_im) in ((3, (9, 10)), (4, (11, 12))):
                    if r[m_idx] < 0.0:
                        imag = math.hypot(x[c_re], x[c_im])
                        if imag > 1e-12:
                            kap = w_vec[m_idx] * (-r[m_idx]) / max(imag, 1e-4)
                            gt = np.zeros(13)
                            gt[c_re] = -x[c_im] / imag
                            gt[c_im] = x[c_re] / imag
                            G += kap * np.outer(gt, gt)
            rhs = H.T @ (w_vec * r)
            dx = np.linalg.solve(G + 1e-10 * np.eye(13), rhs)
            obj0 = 0.5 * float(np.sum(w_vec * r * r))
            gdot = float(np.dot(rhs, dx))
            step = 1.0
            for _ in range(12):
                xn = x + step * dx
                rn = z_vec - eval_h(xn)
                obj1 = 0.5 * float(np.sum(w_vec * rn * rn))
                if np.isfinite(obj1) and obj1 <= obj0 - 1e-4 * step * max(gdot, 0.0) + 1e-12:
                    x = xn
                    break
                step *= 0.5
            else:
                x = x + step * dx
            if np.max(np.abs(step * dx)) < 1e-6:
                i2_est = math.hypot(x[11], x[12]) if formulation == "complex_I" else math.hypot(x[11], x[12]) / max(x[7], 0.1)
                return True, it, abs(x[6] - abs(V3_t)), abs(i2_est - abs(I2_t))
        i2_est = math.hypot(x[11], x[12]) if formulation == "complex_I" else math.hypot(x[11], x[12]) / max(x[7], 0.1)
        return False, 80, abs(x[6] - abs(V3_t)), abs(i2_est - abs(I2_t))

    rng2 = np.random.default_rng(2027)
    bay_ci_curv, bay_ci_nocurv, bay_pgse = [], [], []
    for _ in range(30):
        zo = {
            "v1": 0.88 + rng2.normal(0, 0.005),
            "v3": abs(V3_t) + rng2.normal(0, 0.005),
            "v5": abs(V5_t) + rng2.normal(0, 0.005),
            "i1": max(0.0, abs(I1_t) + rng2.normal(0, 0.004)),
            "i2": max(0.0, abs(I2_t) + rng2.normal(0, 0.004)),
            "p3": 0.50 + rng2.normal(0, 0.030),
            "q3": 0.25 + rng2.normal(0, 0.030),
            "p5": 0.002 + rng2.normal(0, 0.030),
            "q5": 0.001 + rng2.normal(0, 0.030),
        }
        bay_ci_curv.append(solve_bay("complex_I", True, zo))
        bay_ci_nocurv.append(solve_bay("complex_I", False, zo))
        bay_pgse.append(solve_bay("power_gse", False, zo))

    def _agg_bay(lst):
        return {
            "conv_pct": float(100.0 * np.mean([r[0] for r in lst])),
            "avg_iter": float(np.mean([r[1] for r in lst])),
            "v3_rmse": float(np.sqrt(np.mean([r[2] ** 2 for r in lst]))),
            "i2_light_rmse": float(np.sqrt(np.mean([r[3] ** 2 for r in lst]))),
        }

    return {
        "v_bus3_true_pu": float(v3_mag),
        "i_sw_true_pu": float(I_mag_t),
        "complex_current_zib": {
            "conv_pct": float(100.0 * np.mean([r[0] for r in res_i])),
            "avg_iter": float(np.mean([r[1] for r in res_i])),
            "cond_g_flat": float(np.median([r[2] for r in res_i])),
            "v3_rmse": float(np.sqrt(np.mean([r[3] ** 2 for r in res_i]))),
            "isw_rmse": float(np.sqrt(np.mean([r[4] ** 2 for r in res_i]))),
        },
        "power_gse": {
            "conv_pct": float(100.0 * np.mean([r[0] for r in res_p])),
            "avg_iter": float(np.mean([r[1] for r in res_p])),
            "cond_g_flat": float(np.median([r[2] for r in res_p])),
            "v3_rmse": float(np.sqrt(np.mean([r[3] ** 2 for r in res_p]))),
            "isw_rmse": float(np.sqrt(np.mean([r[4] ** 2 for r in res_p]))),
        },
        "dual_breaker_bay_light_standby": {
            "i_bk1_heavy_pu": float(abs(I1_t)),
            "i_bk2_standby_pu": float(abs(I2_t)),
            "complex_I_with_eq9_curv": _agg_bay(bay_ci_curv),
            "complex_I_no_curv": _agg_bay(bay_ci_nocurv),
            "power_gse_no_curv": _agg_bay(bay_pgse),
        },
    }


def run_exp5_microgrid_special_cases(tmp: Path) -> dict:
    print("\n[Exp5] Special Microgrid Scenarios (GFM, Full Bidirectional Topo-Error, Power-GSE, Sensitivity, Unbiased BDR, Z-Loop, Mirror)...")
    out = {}

    # (A) 孤岛主从构网模式 (Master-Slave GFM, MG-26 断开 PCC, 20 trials, w=1/sigma^2)
    e_isl_txt, _ = build_scalable_acdc_microgrid_e(n_zones=1, light_standby=True)
    e_isl_txt = e_isl_txt.replace("# 1 ac_bk_pcc 1 2 1 1", "# 1 ac_bk_pcc 1 2 0 1")
    e_isl_txt = e_isl_txt.replace(
        "# 1 ac_pcc 1 SLACK 0.0 0.0 10.2 1.0 -50.0 80.0 -50.0 50.0 1",
        "# 1 ac_pcc 1 SLACK 0.0 0.0 10.2 1.0 -50.0 80.0 -50.0 50.0 0\n# 3 vsc_gfm_ref 10 SLACK 0.0 0.0 10.1 1.0 -20.0 20.0 -20.0 20.0 1",
    )
    ep_isl = tmp / "mg26_islanded.e"
    ep_isl.write_text(e_isl_txt, encoding="utf-8")
    hc_isl = solve_truth(ep_isl, zero_th=5e-4)
    isl_recs = []
    for tr in range(20):
        mp_isl = write_meas(tmp / f"isl_{tr}.meas", generate_unbiased_mg_meas(hc_isl, np.random.default_rng(9100 + tr), scenario="S2_cone"))
        se_i, ri, msi = solve_proposed_ablation(ep_isl, mp_isl, disable_curvature=False)
        ls_i = float(getattr(ri, "max_correction", 0.0))
        isl_recs.append({"conv": _is_unified_converged(bool(ri.converged), ls_i), "iters": int(ri.iterations), "ms": msi, "last_step": ls_i, "cond": 1.0, **extract_errors_v2(se_i, ri.x, hc_isl, active_bus_only=True)})
    out["islanded_gfm_mode"] = agg_records(isl_recs)

    # (B) 双向无自身量测的断路器误遥信辨识（IEEE33-ACDC, 全候选开关排序 + 10 轮蒙特卡洛）
    e_closed_all, meta33 = build_ieee_acdc_microgrid_e("IEEE33", light_standby=False)
    e_open_12_22 = e_closed_all.replace("# 5 ac_bk_tie_12_22 12 22 1 1", "# 5 ac_bk_tie_12_22 12 22 0 1")
    ep_closed = tmp / "ieee33_all_closed.e"
    ep_open = tmp / "ieee33_open_12_22.e"
    ep_closed.write_text(e_closed_all, encoding="utf-8")
    ep_open.write_text(e_open_12_22, encoding="utf-8")
    hc_open = solve_truth(ep_open, zero_th=5e-4)
    hc_closed = solve_truth(ep_closed, zero_th=5e-4)

    # 备选试断开的闭合非放射主干开关（含全部环网/联络开关）
    cand_open_lines = {
        "ac_bk_tie_12_22": ("# 5 ac_bk_tie_12_22 12 22 1 1", "# 5 ac_bk_tie_12_22 12 22 0 1"),
        "ac_bk_tie_8_21": ("# 6 ac_bk_tie_8_21 8 21 1 1", "# 6 ac_bk_tie_8_21 8 21 0 1"),
        "ac_bk_tie1": ("# 2 ac_bk_tie1 2 3 1 1", "# 2 ac_bk_tie1 2 3 0 1"),
        "ac_bk_tie2": ("# 3 ac_bk_tie2 2 3 1 1", "# 3 ac_bk_tie2 2 3 0 1"),
    }
    cand_ep_open = {}
    for cname, (old_s, new_s) in cand_open_lines.items():
        p_c = tmp / f"ieee33_cand_open_{cname}.e"
        p_c.write_text(e_closed_all.replace(old_s, new_s), encoding="utf-8")
        cand_ep_open[cname] = p_c

    # 方向 1: 真实断开 ac_bk_tie_12_22，误报闭合（10 轮）
    f1_top1, f1_chi2_wrong, f1_chi2_corr, f1_vac_wrong, f1_vac_corr = 0, [], [], [], []
    f1_sample_ranking = {}
    for tr in range(10):
        m_rows = generate_unbiased_ieee_meas(hc_open, meta33, np.random.default_rng(9201 + tr), omit_breaker_names={"ac_bk_tie_12_22"})
        mp_te = write_meas(tmp / f"te_f1_{tr}.meas", m_rows)
        se_w = HybridStateEstimator(str(ep_closed), str(mp_te), parameters=SE_PARAMS_BASE, flat_start=True)
        se_w.prepare(); rw = se_w.estimate(); ew = extract_errors_v2(se_w, rw.x, hc_open)
        f1_chi2_wrong.append(ew["chi2"]); f1_vac_wrong.append(ew["v_ac_rmse"])
        c_scores = {}
        for cname, p_c in cand_ep_open.items():
            se_c = HybridStateEstimator(str(p_c), str(mp_te), parameters=SE_PARAMS_BASE, flat_start=True)
            se_c.prepare(); rc = se_c.estimate(); ec = extract_errors_v2(se_c, rc.x, hc_open)
            c_scores[cname] = ec["chi2"]
            if cname == "ac_bk_tie_12_22":
                f1_chi2_corr.append(ec["chi2"]); f1_vac_corr.append(ec["v_ac_rmse"])
        best_cand = min(c_scores, key=c_scores.get)
        if best_cand == "ac_bk_tie_12_22":
            f1_top1 += 1
        if tr == 0:
            f1_sample_ranking = c_scores
            dof_f1 = max(ew["n_real_meas"] - int(se_w.n_state), 1)

    # 方向 2: 真实闭合 ac_bk_tie_12_22，误报断开（10 轮）
    # 误报断开后，测试备选合闸：正确闭合 tie_12_22 vs 保持断开
    f2_alarm_and_fix, f2_chi2_wrong, f2_chi2_corr, f2_vac_wrong, f2_vac_corr = 0, [], [], [], []
    for tr in range(10):
        m_rows = generate_unbiased_ieee_meas(hc_closed, meta33, np.random.default_rng(9251 + tr), omit_breaker_names={"ac_bk_tie_12_22"})
        mp_te = write_meas(tmp / f"te_f2_{tr}.meas", m_rows)
        se_w = HybridStateEstimator(str(ep_open), str(mp_te), parameters=SE_PARAMS_BASE, flat_start=True)
        se_w.prepare(); rw = se_w.estimate(); ew = extract_errors_v2(se_w, rw.x, hc_closed)
        se_f = HybridStateEstimator(str(ep_closed), str(mp_te), parameters=SE_PARAMS_BASE, flat_start=True)
        se_f.prepare(); rf = se_f.estimate(); ef = extract_errors_v2(se_f, rf.x, hc_closed)
        f2_chi2_wrong.append(ew["chi2"]); f2_chi2_corr.append(ef["chi2"])
        f2_vac_wrong.append(ew["v_ac_rmse"]); f2_vac_corr.append(ef["v_ac_rmse"])
        if ew["chi2"] > ef["chi2"] + 20.0:
            f2_alarm_and_fix += 1

    out["topology_error_breaker"] = {
        "breaker_name": "ac_bk_tie_12_22",
        "self_metered": False,
        "dof": dof_f1,
        "n_trials": 10,
        "open_reported_closed": {
            "top1_accuracy_pct": float(100.0 * f1_top1 / 10.0),
            "mean_wrong_chi2": float(np.mean(f1_chi2_wrong)),
            "mean_corrected_chi2": float(np.mean(f1_chi2_corr)),
            "mean_wrong_vac_rmse": float(np.mean(f1_vac_wrong)),
            "mean_corrected_vac_rmse": float(np.mean(f1_vac_corr)),
            "sample_all_candidates_chi2": f1_sample_ranking,
        },
        "closed_reported_open": {
            "detect_accuracy_pct": float(100.0 * f2_alarm_and_fix / 10.0),
            "mean_wrong_chi2": float(np.mean(f2_chi2_wrong)),
            "mean_corrected_chi2": float(np.mean(f2_chi2_corr)),
            "mean_wrong_vac_rmse": float(np.mean(f2_vac_wrong)),
            "mean_corrected_vac_rmse": float(np.mean(f2_vac_corr)),
        },
    }

    # (C) 并联双母联均流机理验证（MG-26: 单侧有表 vs 双侧有表, 20 trials, w=1/sigma^2）
    e26_txt, _ = build_scalable_acdc_microgrid_e(n_zones=1, light_standby=False)
    ep26 = tmp / "mg26_tie.e"
    ep26.write_text(e26_txt, encoding="utf-8")
    hc26 = solve_truth(ep26, zero_th=5e-4)
    tie_single, tie_both = [], []
    for tr in range(20):
        m1 = write_meas(tmp / f"t1_{tr}.meas", generate_unbiased_mg_meas(hc26, np.random.default_rng(9300 + tr), meter_tie2=False))
        m2 = write_meas(tmp / f"t2_{tr}.meas", generate_unbiased_mg_meas(hc26, np.random.default_rng(9300 + tr), meter_tie2=True))
        s1, r1, ms1 = solve_proposed_ablation(ep26, m1)
        s2, r2, ms2 = solve_proposed_ablation(ep26, m2)
        tie_single.append({"conv": _is_unified_converged(bool(r1.converged), float(r1.max_correction)), "iters": int(r1.iterations), "ms": ms1, "last_step": float(r1.max_correction), "cond": 1.0, **extract_errors_v2(s1, r1.x, hc26)})
        tie_both.append({"conv": _is_unified_converged(bool(r2.converged), float(r2.max_correction)), "iters": int(r2.iterations), "ms": ms2, "last_step": float(r2.max_correction), "cond": 1.0, **extract_errors_v2(s2, r2.x, hc26)})
    out["parallel_tie_metering"] = {
        "single_metered_tie": agg_records(tie_single),
        "both_metered_ties": agg_records(tie_both),
    }

    # (D) 显式复电流模型 vs. 传统功率型 GSE 两级对比
    out["power_gse_comparison"] = _run_power_gse_comparison()

    # (E) 默认参数敏感性测试 (MG26-S2, 10 trials, w=1/sigma^2)
    e26_s2, _ = build_scalable_acdc_microgrid_e(n_zones=1, light_standby=True)
    ep26_s2 = tmp / "mg26_sens.e"
    ep26_s2.write_text(e26_s2, encoding="utf-8")
    hc26_s2 = solve_truth(ep26_s2, zero_th=5e-4)
    sens_meas = [write_meas(tmp / f"sens_{tr}.meas", generate_unbiased_mg_meas(hc26_s2, np.random.default_rng(9500 + tr), scenario="S2_cone")) for tr in range(10)]
    sens_out = {"z_th": {}, "eps_c": {}}
    for zth in (1e-4, 5e-4, 1e-3):
        recs = []
        for mp_s in sens_meas:
            se_s, rs, mss = solve_proposed_ablation(ep26_s2, mp_s, params=SE_PARAMS_BASE.with_overrides(zero_impedance_threshold=zth))
            ls_s = float(getattr(rs, "max_correction", 0.0))
            recs.append({"conv": _is_unified_converged(bool(rs.converged), ls_s), "iters": int(rs.iterations), "ms": mss, "last_step": ls_s, "cond": 1.0, **extract_errors_v2(se_s, rs.x, hc26_s2)})
        sens_out["z_th"][f"{zth:.0e}"] = agg_records(recs)
    for ec in (1e-5, 1e-4, 1e-3):
        recs = []
        for mp_s in sens_meas:
            se_s, rs, mss = solve_proposed_ablation(ep26_s2, mp_s, curv_floor_override=ec)
            ls_s = float(getattr(rs, "max_correction", 0.0))
            recs.append({"conv": _is_unified_converged(bool(rs.converged), ls_s), "iters": int(rs.iterations), "ms": mss, "last_step": ls_s, "cond": 1.0, **extract_errors_v2(se_s, rs.x, hc26_s2)})
        sens_out["eps_c"][f"{ec:.0e}"] = agg_records(recs)
    out["param_sensitivity"] = sens_out

    # (F) 统一无偏 w=1/sigma^2 口径下的并发坏数据辨识（20 轮蒙特卡洛）
    bdr_before, bdr_after = [], []
    exact_det, false_rem_total = 0, 0
    params_bdr = SE_PARAMS_BASE.with_overrides(max_remove=10, bad_threshold=3.5)
    for tr in range(20):
        mp_bd = write_meas(tmp / f"bdr_{tr}.meas", generate_unbiased_mg_meas(hc26, np.random.default_rng(9600 + tr), scenario="S1_std", inject_bad_data=True))
        se_no = HybridStateEstimator(str(ep26), str(mp_bd), parameters=SE_PARAMS_BASE, flat_start=True)
        se_no.prepare(); r_no = se_no.estimate()
        bdr_before.append({"conv": bool(r_no.converged), "iters": int(r_no.iterations), "ms": 0.0, "last_step": float(r_no.max_correction), "cond": 1.0, **extract_errors_v2(se_no, r_no.x, hc26)})

        se_bd = HybridStateEstimator(str(ep26), str(mp_bd), parameters=params_bdr, flat_start=True)
        se_bd.prepare()
        t0 = time.perf_counter()
        r_bd, bad_items = se_bd.estimate_with_bad_data_removal()
        ms_bd = (time.perf_counter() - t0) * 1000.0
        bdr_after.append({"conv": _is_unified_converged(bool(r_bd.converged), float(r_bd.max_correction)), "iters": int(r_bd.iterations), "ms": ms_bd, "last_step": float(r_bd.max_correction), "cond": 1.0, **extract_errors_v2(se_bd, r_bd.x, hc26)})
        rem_devs = {str(getattr(it.measurement, "device_name", "")) for it in bad_items}
        hit_bk = any("ac_bk_f1" in d for d in rem_devs)
        hit_ln = any("ac_ln_8_9" in d for d in rem_devs)
        if hit_bk and hit_ln:
            exact_det += 1
        false_rem_total += max(0, len(bad_items) - (int(hit_bk) + int(hit_ln)))

    out["bad_data_test_unbiased"] = {
        "n_trials": 20,
        "gross_detection_rate_pct": float(100.0 * exact_det / 20.0),
        "avg_false_removals": float(false_rem_total / 20.0),
        "before_bdr": agg_records(bdr_before),
        "after_bdr": agg_records(bdr_after),
    }

    # (G) 零阻抗环流秩与镜像伪根机理验证（明确标注镜像根采用扰动电压初值诱发）
    from run_mg_experiments import run_exp4_mechanisms_and_ablation
    prev_exp4 = run_exp4_mechanisms_and_ablation(tmp)
    out["zero_loop_rank"] = prev_exp4["zero_loop_rank"]
    out["mirror_homotopy_comparison"] = prev_exp4["mirror_homotopy_comparison"]
    out["mirror_init_note"] = "Perturbed high-voltage initialization [1.02, 1.15, 1.28] p.u. to stress-test mirror-root basin attraction across Q scales."

    print(f"  Islanded GFM: Conv={out['islanded_gfm_mode']['conv_pct']:.1f}%, t={out['islanded_gfm_mode']['med_ms']:.1f}ms, Vac={out['islanded_gfm_mode']['v_ac_rmse']:.5f}")
    te = out["topology_error_breaker"]
    print(
        f"  Topo Error (10 trials, unmetered tie_12_22): "
        f"Open->Closed Top1={te['open_reported_closed']['top1_accuracy_pct']:.0f}% (chi2 {te['open_reported_closed']['mean_wrong_chi2']:.1f}->{te['open_reported_closed']['mean_corrected_chi2']:.1f}) | "
        f"Closed->Open Det={te['closed_reported_open']['detect_accuracy_pct']:.0f}% (chi2 {te['closed_reported_open']['mean_wrong_chi2']:.1f}->{te['closed_reported_open']['mean_corrected_chi2']:.1f})"
    )
    pg = out["power_gse_comparison"]
    bay = pg["dual_breaker_bay_light_standby"]
    print(
        f"  Power-GSE Bay (I_standby={bay['i_bk2_standby_pu']:.4f}pu): "
        f"Complex-I+Eq9={bay['complex_I_with_eq9_curv']['conv_pct']:.0f}% ({bay['complex_I_with_eq9_curv']['avg_iter']:.1f}it) vs "
        f"Power-GSE={bay['power_gse_no_curv']['conv_pct']:.0f}% ({bay['power_gse_no_curv']['avg_iter']:.1f}it)"
    )
    bd = out["bad_data_test_unbiased"]
    print(
        f"  Unbiased BDR (20 trials): det={bd['gross_detection_rate_pct']:.1f}%, false_rem={bd['avg_false_removals']:.2f}, "
        f"Ang {bd['before_bdr']['ang_rmse_deg']:.4f}->{bd['after_bdr']['ang_rmse_deg']:.4f}deg, "
        f"Isw {bd['before_bdr']['i_sw_rmse']:.5f}->{bd['after_bdr']['i_sw_rmse']:.5f}"
    )
    return out


def main() -> None:
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        data = {
            "hardware": {
                "cpu": "Intel Core i9-13900H (14 cores / 20 threads, 2.60 GHz base)",
                "ram_gb": 64,
                "os": "Windows 11",
                "python": "3.11.6",
            },
            "weight_scale_s0": WEIGHT_SCALE_S0,
            "strict_tol": STRICT_TOL,
            "unified_stat_tol": UNIFIED_STAT_TOL,
            "exp1_scalability": run_exp1_scalability(tmp, n_trials=10),
            "exp2_mc_benchmark": run_exp2_mc_and_ablation(tmp, n_trials=30),
            "exp3_ieee33_69": run_exp3_ieee33_69_unbiased(tmp, n_trials=30),
            "exp4_24h_profile": run_exp4_24h_unbiased(tmp),
            "exp5_special": run_exp5_microgrid_special_cases(tmp),
            "exp6_pure_ac_dc": run_exp6_pure_ac_dc(tmp, n_trials=30),
        }
    out_p = DATA_DIR / "mg_revision_data.json"
    out_p.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Full fair unbiased experiments (s0=1.0, same CHOLMOD, unified tol) finished in {time.perf_counter() - t0:.1f}s -> {out_p}")


if __name__ == "__main__":
    main()
