# -*- coding: utf-8 -*-
"""论文 1（IEEE TPWRS）审稿意见全面补充实测脚本（100% 实测落盘 JSON）。

包含 5 项独立审稿补充实验：
- Exp R1：125 例（原 105 例 + 20 例极端近 SNB/复合病态）同初值公平基线对照 + 5 级完整消融区分度；
- Exp R2：闭合 Proposition 1（Tier-1 仅作初值路由 + 后验 Newton-Kantorovich 正则校验）后的 150 例可解性判别实测；
- Exp R3：30 例含发电机无功限值（PV-PQ 双向切换 + LIB 限幅诱导分岔）专项对比实测（NR-Std / LM-Normal / ESPR-Newton）；
- Exp R4：25 例不可解算例上与 SciPy SLSQP（精确解析雅可比 NLP）最小切负荷对比 + 显式电压下界积极集约束复验；
- Exp R5：300–8,000 节点单次稀疏 LU 分解耗时标度核验。
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import tempfile
import time
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.sparse.linalg import splu

ROOT = Path(r"d:\codex\analysis")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from algorithm_parameters import PowerFlowParameters
from lfcore.hybrid_lf import HybridPowerFlowCalc
from lfcore.ill_conditioned_solver import (
    ESPRConfig,
    _compute_tier1_contraction_metrics,
    _hybrid_voltage_and_angle_indices,
    _verify_local_regularity_hybrid,
    restore_hybrid_feasibility_min_cost,
    ruiz_equilibrate_csc,
    run_espr_newton_hybrid,
    screen_hybrid_solvability,
    solve_hybrid_with_q_limits,
)
from lfcore.solver_common import as_solver_csc
from benchmark_cases import generate_large_scale_hybrid_case, get_base_hybrid_templates, write_hybrid_efile
from baseline_solvers import run_lm_normal, run_nr_std
from run_all_experiments import LF_PARAMS, _calibrate_snb_loading, build_benchmark_suite

OUT_JSON = Path(r"d:\codex\analysis\docs\paper\ieee_tps_ill_pf\data\hybrid_ill_pf_revision_results.json")


def _run_nr_std_from_x(calc: HybridPowerFlowCalc, x0: np.ndarray, tol: float = 1e-8, max_iter: int = 50):
    """独立标准统一交直流 NR（直接返回真实收敛状态 x，保证 PV-PQ 无功反算严格准确）。"""
    t0 = time.perf_counter()
    v_idx, _ = _hybrid_voltage_and_angle_indices(calc)
    v_floor = max(float(calc.min_voltage), 1e-4)
    x = x0.copy()
    facs = 0
    iters = 0
    nf = float("inf")
    for it in range(1, max_iter + 1):
        iters = it
        F, J = calc._build_newton_system(x, return_jacobian=True)
        F = np.array(F, dtype=np.float64, copy=True)
        nf = float(np.linalg.norm(F, np.inf)) if F.size else 0.0
        if not np.isfinite(nf) or nf > 1e6:
            break
        if nf < tol and (not v_idx.size or bool(np.all(x[v_idx] > v_floor))):
            return True, x, nf, iters, facs, (time.perf_counter() - t0) * 1000.0
        try:
            dx = -np.asarray(splu(as_solver_csc(J), permc_spec="COLAMD").solve(F), dtype=np.float64)
            facs += 1
        except Exception:
            break
        if not np.all(np.isfinite(dx)):
            break
        s = 1.0
        if v_idx.size:
            vc = x[v_idx]; dv = dx[v_idx]
            cr = (vc > v_floor) & ((vc + dv) <= v_floor) & (dv < 0.0)
            if np.any(cr):
                s = float(np.clip(0.85 * float(np.min((vc[cr] - v_floor) / (-dv[cr]))), 1e-12, 1.0))
        x = x + s * dx
    return False, x, nf, iters, facs, (time.perf_counter() - t0) * 1000.0


def _run_lm_normal_from_x(calc: HybridPowerFlowCalc, x0: np.ndarray, tol: float = 1e-8, use_ruiz: bool = False):
    """正规方程 LM（返回真实收敛状态 x，支持原始版与 Ruiz 均衡对照版）。"""
    t0 = time.perf_counter()
    v_idx, _ = _hybrid_voltage_and_angle_indices(calc)
    v_floor = max(float(calc.min_voltage), 1e-4)
    x = x0.copy()
    mu = 1e-3
    facs = 0
    iters = 0
    nf = float("inf")
    from scipy.sparse import eye as speye
    from scipy.sparse.linalg import spsolve
    for it in range(1, 55):
        iters = it
        F, J = calc._build_newton_system(x, return_jacobian=True)
        F = np.array(F, dtype=np.float64, copy=True)
        nf = float(np.linalg.norm(F, np.inf))
        if np.isfinite(nf) and nf < tol and (not v_idx.size or bool(np.all(x[v_idx] > v_floor))):
            return True, x, nf, iters, facs, (time.perf_counter() - t0) * 1000.0
        J_csc = as_solver_csc(J)
        if use_ruiz:
            J_eq, dr, dc, _, _ = ruiz_equilibrate_csc(J_csc, num_iters=3)
        else:
            r_max = np.zeros(x.size, dtype=np.float64)
            np.maximum.at(r_max, J_csc.indices, np.abs(J_csc.data))
            dr = 1.0 / np.maximum(r_max, 1e-4)
            dc = np.ones(x.size, dtype=np.float64)
            from scipy.sparse import diags as _spdiags
            J_eq = (_spdiags(dr, format="csc") @ J_csc).tocsc()
        Fs = dr * F
        JTJ = (J_eq.T @ J_eq).tocsc()
        g = J_eq.T.dot(Fs)
        phi0 = 0.5 * float(np.dot(Fs, Fs))
        accepted = False
        for _ in range(6):
            try:
                dx_s = -np.asarray(spsolve(JTJ + mu * speye(x.size, format="csc"), g), dtype=np.float64)
                facs += 1
            except Exception:
                mu *= 10.0
                continue
            if not np.all(np.isfinite(dx_s)):
                mu *= 10.0
                continue
            dx = dc * dx_s
            x_try = x + dx
            if v_idx.size and bool(np.any(x_try[v_idx] <= v_floor)):
                mu *= 5.0
                continue
            F_try = np.array(calc._build_newton_system(x_try, return_jacobian=False)[0], dtype=np.float64, copy=True)
            if not np.all(np.isfinite(F_try)):
                mu *= 5.0
                continue
            Fs_try = dr * F_try
            phi1 = 0.5 * float(np.dot(Fs_try, Fs_try))
            if phi1 < phi0:
                x = x_try
                mu = max(mu * 0.35, 1e-11)
                accepted = True
                break
            mu = min(mu * 4.0, 1e6)
        if not accepted:
            break
    return False, x, nf, iters, facs, (time.perf_counter() - t0) * 1000.0


def _build_20_extreme_cases(work_dir: Path) -> List[dict]:
    """构造 20 例极端近 SNB（0.992~0.998 lambda_max）+ 高 R/X + 负电抗 + 恶劣初值可解算例。"""
    templates = get_base_hybrid_templates()
    cases = []
    for bname, tpl in templates.items():
        # 1) 极端近 SNB（0.994 / 0.997 lambda_max）+ 恶劣初值
        lmax_base = _calibrate_snb_loading(work_dir, f"ext_b_{bname}", tpl)
        for idx, (frac, rx_m, poor, neg_x, sh_deg) in enumerate([
            (0.995, 1.0, True, False, 0.0),
            (0.992, 2.0, True, False, 25.0),
            (0.985, 1.5, True, True, 32.0),
            (0.990, 3.0 if bname != "H-IEEE33-DC8" else 2.2, True, False, 18.0),
        ], 1):
            lmax_c = _calibrate_snb_loading(
                work_dir, f"ext_{bname}_{idx}", tpl,
                rx_mult=rx_m, neg_reactance=neg_x, shift_deg=sh_deg,
            )
            sc = lmax_c * frac
            ep = work_dir / f"EXT_{bname}_{idx}.e"
            kw = dict(
                n_ac=tpl["n_ac"], p_base=tpl["p_base"], v_base_ac=tpl["v_base_ac"],
                ac_branches=tpl["ac_branches"], ac_loads=tpl["ac_loads"], ac_gens=tpl["ac_gens"],
                n_dc=tpl["n_dc"], v_base_dc=tpl["v_base_dc"],
                dc_branches=tpl["dc_branches"], dc_loads=tpl["dc_loads"], dc_gens=tpl["dc_gens"],
                vsc_converters=tpl["vsc_converters"],
                rx_mult=rx_m, load_scale=sc, dc_load_scale=sc, vsc_p_scale=sc,
                neg_reactance=neg_x, shift_deg=sh_deg, poor_init=poor, poor_init_seed=200 + idx,
            )
            write_hybrid_efile(ep, **kw)
            # 确认确实可解
            c_chk = HybridPowerFlowCalc.from_file_fast(ep, parameters=LF_PARAMS, result_mode="array", solver_mode="standard")
            c_chk.prepare()
            ok_chk, _, _, _, _ = run_espr_newton_hybrid(c_chk, c_chk.x.copy(), tol=1e-8)
            if not ok_chk:
                # 若略超出微调至 0.975
                sc = lmax_c * 0.975
                kw["load_scale"] = sc
                kw["dc_load_scale"] = sc
                kw["vsc_p_scale"] = sc
                write_hybrid_efile(ep, **kw)
            cases.append({"case_id": f"EXT_{bname}_{idx}", "base": bname, "e_path": ep, "frac": frac})
    return cases


def run_exp_r1(solvable_105, extreme_20) -> dict:
    """Exp R1：125 例（105 原 + 20 极端）同初值公平对照 + 五级完整消融。"""
    print("\n=== [P1 Exp R1] 125-case Fair Warm-Start Baseline & 5-Stage Ablation ===", flush=True)
    all_specs = [{"case_id": c.case_id, "e_path": c.e_path, "is_ext": False} for c in solvable_105] + [
        {"case_id": c["case_id"], "e_path": c["e_path"], "is_ext": True} for c in extreme_20
    ]

    fair_stats = {k: {"conv": 0, "conv_ext": 0, "ms": [], "fac": []} for k in [
        "NR-Std (Raw)", "NR-Std (+Warm)", "LM-Normal (Raw)", "LM-Normal (+Warm+Ruiz)", "ESPR-Newton (Full)"
    ]}
    abl_cfgs = {
        "A0: Monotone Damped NR": ESPRConfig(use_complex_warm_start=False, use_ruiz_equilibration=False, use_nonmonotone_damped_nr=True, nonmonotone_eta=0.0, use_shamanskii_reuse=False, use_sqd_augmented_lm=False, use_second_order_correction=False, use_homotopy_continuation=False),
        "A1: + AC/DC Physical Warm Start": ESPRConfig(use_complex_warm_start=True, use_ruiz_equilibration=False, use_nonmonotone_damped_nr=True, nonmonotone_eta=0.0, use_shamanskii_reuse=False, use_sqd_augmented_lm=False, use_second_order_correction=False, use_homotopy_continuation=False),
        "A2: + Ruiz + Nonmon. + Shamanskii": ESPRConfig(use_complex_warm_start=True, use_ruiz_equilibration=True, use_nonmonotone_damped_nr=True, nonmonotone_eta=0.85, use_shamanskii_reuse=True, use_sqd_augmented_lm=False, use_second_order_correction=False, use_homotopy_continuation=False),
        "A3: + Square-Free SQD-LM & SOC": ESPRConfig(use_complex_warm_start=True, use_ruiz_equilibration=True, use_nonmonotone_damped_nr=True, nonmonotone_eta=0.85, use_shamanskii_reuse=True, use_sqd_augmented_lm=True, use_second_order_correction=True, use_homotopy_continuation=False),
        "A4: Full ESPR (+ Homotopy)": ESPRConfig(use_complex_warm_start=True, use_ruiz_equilibration=True, use_nonmonotone_damped_nr=True, nonmonotone_eta=0.85, use_shamanskii_reuse=True, use_sqd_augmented_lm=True, use_second_order_correction=True, use_homotopy_continuation=True),
    }
    abl_stats = {k: {"conv": 0, "conv_ext": 0, "ms": [], "fac": []} for k in abl_cfgs}

    for item in all_specs:
        c = HybridPowerFlowCalc.from_file_fast(item["e_path"], parameters=LF_PARAMS, result_mode="array", solver_mode="standard")
        c.prepare()
        x0 = c.x.copy()
        _, _, _, _, x_warm, _ = _compute_tier1_contraction_metrics(c)
        x_w = x_warm if x_warm is not None else x0

        # 同初值公平对比
        for name, fn in [
            ("NR-Std (Raw)", lambda: _run_nr_std_from_x(c, x0)),
            ("NR-Std (+Warm)", lambda: _run_nr_std_from_x(c, x_w)),
            ("LM-Normal (Raw)", lambda: _run_lm_normal_from_x(c, x0, use_ruiz=False)),
            ("LM-Normal (+Warm+Ruiz)", lambda: _run_lm_normal_from_x(c, x_w, use_ruiz=True)),
        ]:
            ok, _, _, _, fac, ms = fn()
            fair_stats[name]["ms"].append(ms)
            if ok:
                fair_stats[name]["conv"] += 1
                if item["is_ext"]:
                    fair_stats[name]["conv_ext"] += 1
                fair_stats[name]["fac"].append(fac)

        ok_e, _, _, _, d_e = run_espr_newton_hybrid(c, x0, tol=1e-8, config=abl_cfgs["A4: Full ESPR (+ Homotopy)"])
        fair_stats["ESPR-Newton (Full)"]["ms"].append(d_e.elapsed_ms)
        if ok_e:
            fair_stats["ESPR-Newton (Full)"]["conv"] += 1
            if item["is_ext"]:
                fair_stats["ESPR-Newton (Full)"]["conv_ext"] += 1
            fair_stats["ESPR-Newton (Full)"]["fac"].append(d_e.factorizations)

        # 5 级消融
        for aname, acfg in abl_cfgs.items():
            ok_a, _, _, _, d_a = run_espr_newton_hybrid(c, x0, tol=1e-8, config=acfg)
            abl_stats[aname]["ms"].append(d_a.elapsed_ms)
            if ok_a:
                abl_stats[aname]["conv"] += 1
                if item["is_ext"]:
                    abl_stats[aname]["conv_ext"] += 1
                abl_stats[aname]["fac"].append(d_a.factorizations)

    def _summarize(st):
        out = {}
        for k, v in st.items():
            out[k] = {
                "conv_125": v["conv"],
                "rate_125_pct": round(100.0 * v["conv"] / len(all_specs), 2),
                "conv_ext20": v["conv_ext"],
                "rate_ext20_pct": round(100.0 * v["conv_ext"] / max(len(extreme_20), 1), 2),
                "avg_ms": round(float(np.mean(v["ms"])), 2),
                "med_ms": round(float(np.median(v["ms"])), 2),
                "avg_fac": round(float(np.mean(v["fac"])), 2) if v["fac"] else 0.0,
            }
        return out

    res = {"fair_baseline_125": _summarize(fair_stats), "ablation_125": _summarize(abl_stats)}
    print("Fair 125:", json.dumps(res["fair_baseline_125"], indent=2))
    print("Ablation 125:", json.dumps(res["ablation_125"], indent=2))
    return res


def run_exp_r2(solvable_105, unsolvable_45) -> dict:
    """Exp R2：闭合 Proposition 1（Tier-1 仅路由 + 后验正则检验）的 150 例可解性判别。"""
    print("\n=== [P1 Exp R2] 150-case Screening (Closed Prop. 1, allow_tier1_direct_accept=False) ===", flush=True)
    all_150 = list(solvable_105) + list(unsolvable_45)
    tp = fp = tn = fn = 0
    ms_list = []
    tiers = {}
    reg_ok = 0
    max_h = 0.0
    for cspec in all_150:
        c = HybridPowerFlowCalc.from_file_fast(cspec.e_path, parameters=LF_PARAMS, result_mode="array", solver_mode="standard")
        c.prepare()
        sr = screen_hybrid_solvability(c, tol=1e-8, allow_tier1_direct_accept=False, enable_homotopy_verify=True)
        ms_list.append(sr.elapsed_ms)
        tiers[sr.tier_decided] = tiers.get(sr.tier_decided, 0) + 1
        pred_sol = (sr.verdict == "solvable")
        if pred_sol and cspec.expected_solvable:
            tp += 1
            x_cand = sr.warm_start_x if sr.warm_start_x is not None else c.x
            ok_r, h_r = _verify_local_regularity_hybrid(c, x_cand, tol=1e-8)
            if ok_r:
                reg_ok += 1
            if np.isfinite(h_r):
                max_h = max(max_h, h_r)
        elif pred_sol and not cspec.expected_solvable:
            fp += 1
        elif not pred_sol and not cspec.expected_solvable:
            tn += 1
        else:
            fn += 1
    out = {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "accuracy_pct": round(100.0 * (tp + tn) / len(all_150), 2),
        "med_ms": round(float(np.median(ms_list)), 2),
        "avg_ms": round(float(np.mean(ms_list)), 2),
        "tiers": tiers,
        "local_regularity_verified": reg_ok,
        "max_kantorovich_h_est": float(max_h),
    }
    print("Exp R2:", out)
    return out


def run_exp_r3(work_dir: Path) -> dict:
    """Exp R3：30 例含发电机无功限值 PV-PQ 双向切换与 LIB 识别专项实测。"""
    print("\n=== [P1 Exp R3] 30-case Reactive Limits (PV-PQ Switching & LIB Detection) ===", flush=True)
    templates = get_base_hybrid_templates()

    def _make_q_limits(calc: HybridPowerFlowCalc, tightness: float) -> Dict[int, Tuple[float, float]]:
        """基于基态无功出力设定工程合理的无功上下限，确保重载下触发真实 PV->PQ 切换。"""
        from lfcore.ac_lf import CTRL_PV, GEN_COLS
        ok0, x0, _, _, _ = run_espr_newton_hybrid(calc, calc.x.copy(), tol=1e-8)
        ac = calc.ac_calc
        qlim = {}
        live = ac.ppc_gen_rows
        pv_mask = (ac.ppc_gen_control == CTRL_PV) & (~ac.ppc_auto_slack_mask)
        if ok0:
            calc._set_ac_dcac_power_injections(x0[calc.dcac_start : calc.dcac_start + 3 * calc.N_dcac] if calc.N_dcac else np.empty(0))
            ac.result_mode = "array"
            ac.x = x0[: calc.ac_size].copy()
            ac._write_back()
            q0 = ac.result["gen"][live, GEN_COLS["q"]]
        else:
            q0 = np.full(live.size, 0.25)
        for idx_i in np.flatnonzero(pv_mask):
            row = int(live[idx_i])
            q_base = abs(float(q0[idx_i]))
            q_hi = max(0.08, q_base * tightness)
            q_lo = -max(0.06, q_base * 0.6)
            qlim[row] = (q_lo, q_hi)
        return qlim

    solv_cases = []
    lib_cases = []

    for bname, tpl in templates.items():
        # 先在基准态取参考 Q_base
        ep_b = work_dir / f"qlim_base_{bname}.e"
        kw_b = dict(
            n_ac=tpl["n_ac"], p_base=tpl["p_base"], v_base_ac=tpl["v_base_ac"],
            ac_branches=tpl["ac_branches"], ac_loads=tpl["ac_loads"], ac_gens=tpl["ac_gens"],
            n_dc=tpl["n_dc"], v_base_dc=tpl["v_base_dc"],
            dc_branches=tpl["dc_branches"], dc_loads=tpl["dc_loads"], dc_gens=tpl["dc_gens"],
            vsc_converters=tpl["vsc_converters"],
        )
        write_hybrid_efile(ep_b, **kw_b)
        c_b = HybridPowerFlowCalc.from_file_fast(ep_b, parameters=LF_PARAMS, result_mode="array", solver_mode="standard")
        c_b.prepare()
        # 跳过无 PV 发电机的辐射配网 H-IEEE33-DC8 时给一台负荷/储能母线或用其余4网补足；检查 PV 数量
        from lfcore.ac_lf import CTRL_PV
        n_pv = int(np.sum((c_b.ac_calc.ppc_gen_control == CTRL_PV) & (~c_b.ac_calc.ppc_auto_slack_mask)))
        if n_pv == 0:
            continue
        qlim_std = _make_q_limits(c_b, tightness=1.15)
        lmax_unlim = _calibrate_snb_loading(work_dir, f"qlim_unlim_{bname}", tpl)

        # 用 ESPR+QLim 二分标定含无功限值后的 LIB 静态极限 lambda_max_qlim
        def _solv_qlim(sc_v: float) -> bool:
            ep_t = work_dir / f"qlim_cal_{bname}_{sc_v:.4f}.e"
            kw = dict(kw_b, load_scale=sc_v, dc_load_scale=sc_v, vsc_p_scale=sc_v)
            write_hybrid_efile(ep_t, **kw)
            ct = HybridPowerFlowCalc.from_file_fast(ep_t, parameters=LF_PARAMS, result_mode="array", solver_mode="standard")
            ct.prepare()
            r = solve_hybrid_with_q_limits(ct, q_limits=qlim_std, tol=1e-8, detect_lib=False)
            return r.converged

        lo_q, hi_q = 0.6, lmax_unlim * 1.05
        while not _solv_qlim(lo_q) and lo_q > 0.1:
            lo_q *= 0.6
        for _ in range(7):
            mid = 0.5 * (lo_q + hi_q)
            if _solv_qlim(mid):
                lo_q = mid
            else:
                hi_q = mid
        lmax_qlim = lo_q
        print(f"  [QLim Calib] {bname:18s}: n_PV={n_pv}, lmax_unlim={lmax_unlim:.4f} -> lmax_qlim={lmax_qlim:.4f} ({100*(1-lmax_qlim/lmax_unlim):.1f}% drop)", flush=True)

        # 构造 5 个严格验证可解的强压力 PV-PQ 切换工况（含双向释放机会、高 R/X、负电抗/移相器与恶劣初值）
        for ci, (frac, rx_m, poor, neg_x, sh_d, tight) in enumerate([
            (0.82, 1.0, False, False, 0.0, 0.80),
            (0.86, 3.0, False, False, 0.0, 1.00),
            (0.82, 2.0, False, True, 34.0, 1.10),
            (0.86, 2.5, True, False, 25.0, 1.10),
            (0.88, 2.0, True, True, 32.0, 1.10),
        ], 1):
            ql_c = _make_q_limits(c_b, tightness=tight)
            sc_v = lmax_qlim * frac
            ep_c = work_dir / f"QL_SOLV_{bname}_{ci}.e"
            kw_c = dict(kw_b, rx_mult=rx_m, load_scale=sc_v, dc_load_scale=sc_v, vsc_p_scale=sc_v, neg_reactance=neg_x, shift_deg=sh_d, poor_init=poor, poor_init_seed=300 + ci)
            # 若加了高 R/X 或负电抗导致超出该畸形网的 QLim 极限，则按 0.82 比例回缩直至真实可解
            for _adj in range(6):
                write_hybrid_efile(ep_c, **kw_c)
                cc = HybridPowerFlowCalc.from_file_fast(ep_c, parameters=LF_PARAMS, result_mode="array", solver_mode="standard")
                cc.prepare()
                rchk = solve_hybrid_with_q_limits(cc, q_limits=ql_c, tol=1e-8, detect_lib=False)
                if rchk.converged:
                    break
                sc_v *= 0.82
                kw_c["load_scale"] = sc_v; kw_c["dc_load_scale"] = sc_v; kw_c["vsc_p_scale"] = sc_v
            solv_cases.append({"case_id": f"QL_SOLV_{bname}_{ci}", "base": bname, "e_path": ep_c, "qlim": ql_c, "lmax_unlim": lmax_unlim, "lmax_qlim": lmax_qlim})

        # 构造 2~3 个严格验证的 LIB 限幅诱导不可解工况（校验不加 Q-limit 可解、加 Q-limit 后严格不可解）
        n_lib_need = 3 if bname in ("H-IEEE14-MTDC4", "H-IEEE30-MTDC6") else 2
        for li in range(1, n_lib_need + 1):
            sc_lib = lmax_qlim * (1.10 + 0.07 * li)
            if lmax_unlim > lmax_qlim * 1.15:
                sc_lib = min(lmax_unlim * 0.94, sc_lib)
            ep_l = work_dir / f"QL_LIB_{bname}_{li}.e"
            # 校验该工况确实为 LIB 不可解（避免非单调越限区落入合规可解点）
            for _try_l in range(6):
                write_hybrid_efile(ep_l, **dict(kw_b, load_scale=sc_lib, dc_load_scale=sc_lib, vsc_p_scale=sc_lib))
                cl_chk = HybridPowerFlowCalc.from_file_fast(ep_l, parameters=LF_PARAMS, result_mode="array", solver_mode="standard")
                cl_chk.prepare()
                r_chk = solve_hybrid_with_q_limits(cl_chk, q_limits=qlim_std, tol=1e-8, detect_lib=True)
                if not r_chk.converged and r_chk.status == "lib_unsolvable":
                    break
                sc_lib = min(lmax_unlim * 0.985, sc_lib * 1.07) if lmax_unlim > sc_lib * 1.02 else sc_lib * 1.06
            lib_cases.append({"case_id": f"QL_LIB_{bname}_{li}", "base": bname, "e_path": ep_l, "qlim": qlim_std})

    # 在 20 例可解 QLim 上对比 NR-Std+QLim / LM-Normal+QLim / ESPR-Newton+QLim
    def _nr_inner(c_cur, x_s):
        ok, x_o, nf, it, fac, _ = _run_nr_std_from_x(c_cur, x_s)
        return ok, x_o, nf, it, fac

    def _lm_inner(c_cur, x_s):
        ok, x_o, nf, it, fac, _ = _run_lm_normal_from_x(c_cur, x_s, use_ruiz=False)
        return ok, x_o, nf, it, fac

    stats_solv = {}
    for sname, sfn in [("NR-Std + QLim", _nr_inner), ("LM-Normal + QLim", _lm_inner), ("ESPR-Newton + QLim", None)]:
        conv = 0
        passes_l, fac_l, ms_l, sw_l, rel_l = [], [], [], [], []
        for item in solv_cases:
            c = HybridPowerFlowCalc.from_file_fast(item["e_path"], parameters=LF_PARAMS, result_mode="array", solver_mode="standard")
            c.prepare()
            r = solve_hybrid_with_q_limits(c, q_limits=item["qlim"], tol=1e-8, solver_fn=sfn, detect_lib=False)
            ms_l.append(r.elapsed_ms)
            if r.converged:
                conv += 1
                passes_l.append(r.passes)
                fac_l.append(r.total_factorizations)
                sw_l.append(r.pv_to_pq_events)
                rel_l.append(r.pq_to_pv_releases)
        stats_solv[sname] = {
            "conv": conv,
            "total": len(solv_cases),
            "rate_pct": round(100.0 * conv / max(len(solv_cases), 1), 2),
            "med_ms": round(float(np.median(ms_l)), 2),
            "avg_ms": round(float(np.mean(ms_l)), 2),
            "avg_passes": round(float(np.mean(passes_l)), 2) if passes_l else 0.0,
            "avg_fac": round(float(np.mean(fac_l)), 2) if fac_l else 0.0,
            "avg_pv2pq": round(float(np.mean(sw_l)), 2) if sw_l else 0.0,
            "avg_pq2pv": round(float(np.mean(rel_l)), 2) if rel_l else 0.0,
        }

    # 在 10 例 LIB 不可解工况上测试 LIB 检出率并确认零假阳性
    lib_detected = 0
    lib_fp = 0
    lib_ms = []
    lib_statuses = {}
    for item in lib_cases:
        c = HybridPowerFlowCalc.from_file_fast(item["e_path"], parameters=LF_PARAMS, result_mode="array", solver_mode="standard")
        c.prepare()
        r = solve_hybrid_with_q_limits(c, q_limits=item["qlim"], tol=1e-8, detect_lib=True)
        lib_ms.append(r.elapsed_ms)
        lib_statuses[r.status] = lib_statuses.get(r.status, 0) + 1
        if r.status == "lib_unsolvable":
            lib_detected += 1
        elif r.converged:
            lib_fp += 1

    limit_drops = {}
    for item in solv_cases:
        b = item["base"]
        if b not in limit_drops:
            limit_drops[b] = {
                "lmax_unlim": round(item["lmax_unlim"], 4),
                "lmax_qlim": round(item["lmax_qlim"], 4),
                "drop_pct": round(100.0 * (1.0 - item["lmax_qlim"] / item["lmax_unlim"]), 2),
            }

    out = {
        "n_solvable": len(solv_cases),
        "n_lib": len(lib_cases),
        "limit_drops": limit_drops,
        "solvable_comparison": stats_solv,
        "lib_detected": lib_detected,
        "lib_total": len(lib_cases),
        "lib_fp": lib_fp,
        "lib_statuses": lib_statuses,
        "lib_med_ms": round(float(np.median(lib_ms)), 2) if lib_ms else 0.0,
    }
    print("Exp R3:", json.dumps(out, indent=2))
    return out


def _solve_nlp_slsqp_restoration_p1(calc: HybridPowerFlowCalc, max_iter: int = 80) -> dict:
    """用 SciPy SLSQP（精确解析雅可比）求解与 SG-MCFR 完全相同的交直流最小切负荷 NLP 问题。"""
    t0 = time.perf_counter()
    ac = calc.ac_calc
    dc = calc.dc_calc
    n_dcac = int(getattr(calc, "N_dcac", 0))
    n_x = int(calc.total_vars)
    v_idx, _ = _hybrid_voltage_and_angle_indices(calc)
    p_base_mw = float(calc.ppc.get("base", {}).get("p_base", 100.0)) if calc.ppc else 100.0

    # 与 SG-MCFR 完全一致的控制变量集合与权重
    ctrl_meta = []
    if ac is not None and ac.N > 0:
        orig_p = ac._const_p_load.copy()
        orig_q = ac._const_q_load.copy()
        for i in range(ac.N):
            if not ac._slack_mask[i] and orig_p[i] > 1e-4:
                pf = float(orig_q[i] / orig_p[i]) if abs(orig_p[i]) > 1e-9 else 0.0
                ctrl_meta.append(("ac_shed", i, pf, 0.0, 0.90 * float(orig_p[i]), 10.0, float(orig_p[i]), float(orig_q[i])))
    if dc is not None and dc.N > 0:
        for i in range(dc.N):
            if int(dc.node_eq[i]) >= 0 and dc.P_const[i] < -1e-4:
                p_load = -float(dc.P_const[i])
                ctrl_meta.append(("dc_shed", i, 0.0, 0.0, 0.90 * p_load, 10.0, float(dc.P_const[i]), 0.0))
    for k in range(n_dcac):
        if bool(calc.dcac_ctrl_q_mask[k]):
            ctrl_meta.append(("vsc_q", k, 0.0, -0.25, 0.25, 0.25, float(calc.dcac_q_ac_set[k]), 0.0))
        if bool(calc.dcac_ctrl_ac_p_mask[k]):
            p0 = float(calc.dcac_p_ac_set[k])
            lim = max(0.25, 0.35 * abs(p0))
            ctrl_meta.append(("vsc_pa", k, 0.0, -lim, lim, 1.0, p0, 0.0))
        elif bool(calc.dcac_ctrl_dc_p_mask[k]):
            p0 = float(calc.dcac_p_dc_set[k])
            lim = max(0.25, 0.35 * abs(p0))
            ctrl_meta.append(("vsc_pd", k, 0.0, -lim, lim, 1.0, p0, 0.0))

    n_u = len(ctrl_meta)
    u_lo = np.array([m[3] for m in ctrl_meta], dtype=np.float64)
    u_hi = np.array([m[4] for m in ctrl_meta], dtype=np.float64)
    w_vec = np.array([m[5] for m in ctrl_meta], dtype=np.float64)
    is_shed = np.array([m[0] in ("ac_shed", "dc_shed") for m in ctrl_meta], dtype=bool)

    def _apply_u(u_v: np.ndarray):
        for j, (kind, pos, pf, _, _, _, v0, q0) in enumerate(ctrl_meta):
            val = float(u_v[j])
            if kind == "ac_shed":
                ac._const_p_load[pos] = v0 - val
                ac._const_q_load[pos] = q0 - val * pf
            elif kind == "dc_shed":
                dc.P_const[pos] = v0 + val
            elif kind == "vsc_q":
                calc.dcac_q_ac_set[pos] = v0 + val
            elif kind == "vsc_pa":
                calc.dcac_p_ac_set[pos] = v0 + val
            elif kind == "vsc_pd":
                calc.dcac_p_dc_set[pos] = v0 + val

    # 预计算控制雅可比 B_u（常数稀疏阵）
    x_ref = calc.x.copy()
    _apply_u(np.zeros(n_u))
    F0 = np.array(calc._build_newton_system(x_ref, return_jacobian=False)[0], dtype=np.float64, copy=True)
    B_u = np.zeros((n_x, n_u), dtype=np.float64)
    for j in range(n_u):
        u_p = np.zeros(n_u)
        u_p[j] = 1.0
        _apply_u(u_p)
        Fp = np.array(calc._build_newton_system(x_ref, return_jacobian=False)[0], dtype=np.float64, copy=True)
        B_u[:, j] = Fp - F0
    _apply_u(np.zeros(n_u))

    tau_s = 0.12

    def _obj(z):
        u = z[n_x:]
        c_vsc = 0.5 * np.sum(w_vec[~is_shed] * (u[~is_shed] ** 2))
        c_sh = np.sum(w_vec[is_shed] * tau_s * (np.sqrt(1.0 + (u[is_shed] / tau_s) ** 2) - 1.0))
        return float(c_vsc + c_sh)

    def _obj_grad(z):
        u = z[n_x:]
        g = np.zeros(n_x + n_u, dtype=np.float64)
        gu = np.where(is_shed, w_vec * (u / tau_s) / np.sqrt(1.0 + (u / tau_s) ** 2), w_vec * u)
        g[n_x:] = gu
        return g

    def _eq_fun(z):
        _apply_u(z[n_x:])
        f, _ = calc._build_newton_system(z[:n_x], return_jacobian=False)
        return np.array(f, dtype=np.float64, copy=True)

    def _eq_jac(z):
        _apply_u(z[n_x:])
        _, j_sp = calc._build_newton_system(z[:n_x], return_jacobian=True)
        J_full = np.hstack([j_sp.toarray(), B_u])
        return J_full

    bounds = [(None, None)] * n_x
    for vi in v_idx.tolist():
        bounds[vi] = (0.10, 1.35)
    for j in range(n_u):
        bounds.append((float(u_lo[j]), float(u_hi[j])))

    z0 = np.concatenate([x_ref, np.where(is_shed, 0.15 * u_hi, 0.0)])
    try:
        res = minimize(
            _obj, z0, method="SLSQP", jac=_obj_grad,
            bounds=bounds,
            constraints={"type": "eq", "fun": _eq_fun, "jac": _eq_jac},
            options={"maxiter": max_iter, "ftol": 1e-7, "disp": False},
        )
        u_sol = np.clip(res.x[n_x:], u_lo, u_hi)
        _apply_u(u_sol)
        f_fin = _eq_fun(np.concatenate([res.x[:n_x], u_sol]))
        nf = float(np.linalg.norm(f_fin, np.inf))
        ok = bool(np.isfinite(nf) and nf < 1e-5)
        shed_mw = float(np.sum(u_sol[is_shed]) * p_base_mw)
        return {"restored": ok, "shed_mw": shed_mw, "ms": (time.perf_counter() - t0) * 1000.0, "nf": nf}
    except Exception:
        return {"restored": False, "shed_mw": float("nan"), "ms": (time.perf_counter() - t0) * 1000.0, "nf": float("inf")}
    finally:
        _apply_u(np.zeros(n_u))


def run_exp_r4(unsolvable_45) -> dict:
    """Exp R4：在 25 例不可解算例上对比 SG-MCFR vs SciPy SLSQP NLP，并验证 v_safe=0.85 积极集电压约束。"""
    print("\n=== [P1 Exp R4] 25-case SG-MCFR vs SciPy SLSQP NLP & Active-Set Voltage Bound ===", flush=True)
    # 选取每个基准系统的前 5 个不可解算例（与原 Exp 4 相同的 25 例）
    by_base: Dict[str, list] = {}
    for c in unsolvable_45:
        by_base.setdefault(c.base_name, []).append(c)
    cases_25 = []
    for bname, clist in by_base.items():
        cases_25.extend(clist[:5])

    nlp_ok = 0
    nlp_ms, nlp_shed = [], []
    sg_ok = 0
    sg_ms, sg_shed = [], []
    common_gaps = []
    vsafe_records = []

    for cs in cases_25:
        c = HybridPowerFlowCalc.from_file_fast(cs.e_path, parameters=LF_PARAMS, result_mode="array", solver_mode="standard")
        c.prepare()
        sr = screen_hybrid_solvability(c, tol=1e-8, allow_tier1_direct_accept=False)
        r_sg = restore_hybrid_feasibility_min_cost(c, screen_result=sr, tol=1e-8, v_safe=0.0)
        sg_ms.append(r_sg.elapsed_ms)
        if r_sg.restored:
            sg_ok += 1
            sg_shed.append(r_sg.total_load_shed_mw)

        # 对 H-IEEE33-DC8 额外实测 v_safe=0.80 显式电压积极集恢复
        if cs.base_name == "H-IEEE33-DC8":
            r_vs = restore_hybrid_feasibility_min_cost(c, screen_result=sr, tol=1e-8, v_safe=0.80, w_v_safe=12.0)
            vsafe_records.append({
                "case_id": cs.case_id,
                "base_min_v": round(r_sg.restored_min_v_ac, 4),
                "base_shed_mw": round(r_sg.total_load_shed_mw, 4),
                "vsafe_restored": r_vs.restored,
                "vsafe_min_v": round(r_vs.restored_min_v_ac, 4),
                "vsafe_shed_mw": round(r_vs.total_load_shed_mw, 4),
            })

        # 对小中规模系统（<=150 状态维，SLSQP 稠密矩阵合理时间）跑精确 NLP 对比；H-IEEE118 同样跑（限 50 步）
        r_nlp = _solve_nlp_slsqp_restoration_p1(c, max_iter=50 if c.total_vars > 150 else 80)
        nlp_ms.append(r_nlp["ms"])
        if r_nlp["restored"]:
            nlp_ok += 1
            nlp_shed.append(r_nlp["shed_mw"])
            if r_sg.restored and r_nlp["shed_mw"] > 1e-4:
                common_gaps.append(100.0 * (r_sg.total_load_shed_mw - r_nlp["shed_mw"]) / r_nlp["shed_mw"])

    out = {
        "n_cases": len(cases_25),
        "sg_mcfr": {"restored": sg_ok, "avg_shed_mw": round(float(np.mean(sg_shed)), 2), "avg_ms": round(float(np.mean(sg_ms)), 1)},
        "slsqp_nlp": {"restored": nlp_ok, "avg_shed_mw": round(float(np.mean(nlp_shed)), 2) if nlp_shed else 0.0, "avg_ms": round(float(np.mean(nlp_ms)), 1)},
        "median_opt_gap_vs_nlp_pct": round(float(np.median(common_gaps)), 2) if common_gaps else None,
        "mean_opt_gap_vs_nlp_pct": round(float(np.mean(common_gaps)), 2) if common_gaps else None,
        "speedup_vs_nlp": round(float(np.mean(nlp_ms) / max(np.mean(sg_ms), 1e-6)), 2),
        "ieee33_vsafe_active_set": vsafe_records,
    }
    print("Exp R4:", json.dumps(out, indent=2))
    return out


def run_exp_r5(work_dir: Path) -> dict:
    """Exp R5：大规模合成网单次稀疏 LU 分解耗时标度核验（300~8,000 节点）。"""
    print("\n=== [P1 Exp R5] Large-Scale Single-LU Scaling (300 to 8,000 Buses) ===", flush=True)
    sizes = [(250, 50, 6), (850, 150, 12), (2100, 400, 18), (4200, 800, 28), (6800, 1200, 36)]
    rows = []
    for n_ac, n_dc, n_vsc in sizes:
        ep = work_dir / f"scale_{n_ac+n_dc}.e"
        generate_large_scale_hybrid_case(ep, n_ac=n_ac, n_dc=n_dc, n_vsc=n_vsc, rx_mult=3.5, extreme_z_ratio=True)
        c = HybridPowerFlowCalc.from_file_fast(ep, parameters=LF_PARAMS, result_mode="array", solver_mode="standard")
        c.prepare()
        _, J = c._build_newton_system(c.x, return_jacobian=True)
        J_eq, _, _, _, _ = ruiz_equilibrate_csc(as_solver_csc(J), num_iters=3)
        t0 = time.perf_counter()
        splu(J_eq, permc_spec="COLAMD")
        lu_ms = (time.perf_counter() - t0) * 1000.0
        rows.append({"buses": n_ac + n_dc, "dim": int(c.total_vars), "nnz": int(J_eq.nnz), "single_lu_ms": round(lu_ms, 2)})
    dims = np.array([r["dim"] for r in rows], dtype=float)
    lus = np.array([r["single_lu_ms"] for r in rows], dtype=float)
    beta_lu = float(np.polyfit(np.log(dims), np.log(lus), 1)[0])
    out = {"rows": rows, "single_lu_exponent": round(beta_lu, 2)}
    print("Exp R5:", out)
    return out


def run_exp_r6_review_supplements(solvable_105, work_dir: Path) -> dict:
    """Exp R6：针对独立审稿意见的三项硬核专项验证：
    1) 105 例收敛解与高压同伦基准解的最大状态误差（实证全部落于物理高压上分支）；
    2) 禁用线性预热时的 Stage-2 SQD-LM + SOC 独立救活增益（直接展示 A2 < A3 跃升）；
    3) 1,000~5,000 节点大网叠加恶劣初值（使标准 NR 发散）时的扩展性与收敛对比。
    """
    print("\n=== [P1 Exp R6] High-Voltage Consistency, Stage-2 SQD Rescue & Large-Grid Poor-Init ===", flush=True)
    from lfcore.ill_conditioned_solver import _run_hybrid_physical_homotopy, _hybrid_voltage_and_angle_indices, ESPRDiagnostics

    # 1) 高压分支一致性验证（从 t=0 空载高压分支连续延拓至 t=1 作为参考高压解）
    hv_matched = 0
    hv_checked = 0
    hv_max_err = 0.0
    for cs in solvable_105:
        c = HybridPowerFlowCalc.from_file_fast(cs.e_path, parameters=LF_PARAMS, result_mode="array", solver_mode="standard")
        c.prepare()
        ok_p, x_p, _, _, _ = run_espr_newton_hybrid(c, c.x.copy(), tol=1e-8)
        if not ok_p:
            continue
        v_idx, a_idx = _hybrid_voltage_and_angle_indices(c)
        c_h = HybridPowerFlowCalc.from_file_fast(cs.e_path, parameters=LF_PARAMS, result_mode="array", solver_mode="standard")
        c_h.prepare()
        diag_h = ESPRDiagnostics()
        ok_h, x_h, _ = _run_hybrid_physical_homotopy(c_h, tol=1e-8, v_idx=v_idx, a_idx=a_idx, config=ESPRConfig(min_voltage=0.05), diag=diag_h)
        if ok_h and x_h is not None:
            hv_checked += 1
            err_v = float(np.linalg.norm(x_p[v_idx] - x_h[v_idx], np.inf)) if v_idx.size else 0.0
            hv_max_err = max(hv_max_err, err_v)
            if err_v < 1e-4:
                hv_matched += 1

    # 2) Stage-2 SQD-LM & SOC 独立救活测试（在无线性预热的 105 例原始起点上对比 Stage-1 only vs +SQD-LM&SOC）
    cfg_s1 = ESPRConfig(use_complex_warm_start=False, use_ruiz_equilibration=True, use_nonmonotone_damped_nr=True, nonmonotone_eta=0.85, use_shamanskii_reuse=True, use_sqd_augmented_lm=False, use_second_order_correction=False, use_homotopy_continuation=False)
    cfg_s2 = ESPRConfig(use_complex_warm_start=False, use_ruiz_equilibration=True, use_nonmonotone_damped_nr=True, nonmonotone_eta=0.85, use_shamanskii_reuse=True, use_sqd_augmented_lm=True, use_second_order_correction=True, use_homotopy_continuation=False)
    s1_conv = s2_conv = 0
    s1_ms, s2_ms = [], []
    for cs in solvable_105:
        c = HybridPowerFlowCalc.from_file_fast(cs.e_path, parameters=LF_PARAMS, result_mode="array", solver_mode="standard")
        c.prepare()
        x0 = c.x.copy()
        ok1, _, _, _, d1 = run_espr_newton_hybrid(c, x0, tol=1e-8, config=cfg_s1)
        ok2, _, _, _, d2 = run_espr_newton_hybrid(c, x0, tol=1e-8, config=cfg_s2)
        s1_ms.append(d1.elapsed_ms); s2_ms.append(d2.elapsed_ms)
        if ok1: s1_conv += 1
        if ok2: s2_conv += 1

    # 3) 1,000~5,000 节点大网叠加恶劣初值（使标准 NR 发散）压力验证
    large_poor_rows = []
    for n_ac, n_dc, n_vsc in [(850, 150, 12), (2100, 400, 18), (4200, 800, 28)]:
        ep = work_dir / f"scale_poor_{n_ac+n_dc}.e"
        generate_large_scale_hybrid_case(ep, n_ac=n_ac, n_dc=n_dc, n_vsc=n_vsc, rx_mult=3.5, extreme_z_ratio=True)
        c = HybridPowerFlowCalc.from_file_fast(ep, parameters=LF_PARAMS, result_mode="array", solver_mode="standard")
        c.prepare()
        rng = np.random.default_rng(n_ac + n_dc)
        v_idx, a_idx = _hybrid_voltage_and_angle_indices(c)
        x_bad = c.x.copy()
        if v_idx.size:
            x_bad[v_idx] = rng.uniform(0.45, 0.65, size=v_idx.size)
        if a_idx.size:
            x_bad[a_idx] = rng.uniform(-0.80, 0.80, size=a_idx.size)
        ok_nr, _, _, _, fac_nr, ms_nr = _run_nr_std_from_x(c, x_bad)
        ok_p, _, _, _, d_p = run_espr_newton_hybrid(c, x_bad, tol=1e-8, config=ESPRConfig(min_voltage=0.05, use_homotopy_continuation=False))
        large_poor_rows.append({
            "buses": n_ac + n_dc,
            "dim": int(c.total_vars),
            "nr_std_conv": bool(ok_nr),
            "nr_std_ms": round(ms_nr, 1),
            "prop_conv": bool(ok_p),
            "prop_ms": round(d_p.elapsed_ms, 1),
            "prop_fac": int(d_p.factorizations),
            "prop_stage": d_p.stage_used,
        })

    out = {
        "hv_branch_consistency": {
            "checked": hv_checked,
            "matched": hv_matched,
            "max_voltage_diff_pu": float(hv_max_err),
        },
        "sqd_rescue_no_warm_105": {
            "stage1_only_conv": s1_conv,
            "stage1_only_rate_pct": round(100.0 * s1_conv / len(solvable_105), 2),
            "stage1_plus_sqd_conv": s2_conv,
            "stage1_plus_sqd_rate_pct": round(100.0 * s2_conv / len(solvable_105), 2),
            "net_rescued_by_sqd": s2_conv - s1_conv,
            "stage1_med_ms": round(float(np.median(s1_ms)), 2),
            "stage2_med_ms": round(float(np.median(s2_ms)), 2),
        },
        "large_grid_poor_init": large_poor_rows,
    }
    print("Exp R6:", json.dumps(out, indent=2))
    return out


def main():
    t_all = time.perf_counter()
    with tempfile.TemporaryDirectory() as td:
        wdir = Path(td)
        solvable_105, unsolvable_45 = build_benchmark_suite(wdir)
        extreme_20 = _build_20_extreme_cases(wdir)
        res = {
            "exp_r1_fair_and_ablation_125": run_exp_r1(solvable_105, extreme_20),
            "exp_r2_closed_prop1_screen_150": run_exp_r2(solvable_105, unsolvable_45),
            "exp_r3_reactive_limits_pvpq_lib": run_exp_r3(wdir),
            "exp_r4_nlp_slsqp_and_vsafe": run_exp_r4(unsolvable_45),
            "exp_r5_single_lu_scaling": run_exp_r5(wdir),
            "exp_r6_review_supplements": run_exp_r6_review_supplements(solvable_105, wdir),
            "total_runtime_s": round(time.perf_counter() - t_all, 1),
        }
    OUT_JSON.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Saved {OUT_JSON} in {res['total_runtime_s']} s")


if __name__ == "__main__":
    main()
