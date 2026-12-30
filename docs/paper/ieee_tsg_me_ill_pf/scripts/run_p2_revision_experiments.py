# -*- coding: utf-8 -*-
"""论文 2（IEEE TSG）审稿意见全面补充实测脚本（100% 实测落盘 JSON）。

包含 5 项独立审稿补充实验：
- Exp M-R1：114 例上公平基线对照（NR-Unified/NR-Damped/LM-Normal 叠加相同物理初值与 Ruiz 均衡）；
- Exp M-R2：细粒度独立子消融（拆解锚定非单调 vs 非锚定非单调、热力 VP、Shamanskii 复用）与 114 例耗时分位数；
- Exp M-R3：24 例六域多能流含发电机无功限值（PV-PQ 双向切换 + 跨能域 LIB 限幅诱导分岔）专项对比；
- Exp M-R4：恢复后全物理边界统计（电压/流体势比/温度/耗时）+ SciPy SLSQP NLP 最小切负荷对比；
- Exp M-R5：10 套公开大网（44~2,013 节点）单次稀疏 LU 与 SQD 分解耗时幂律标度测算。
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csc_matrix, eye as speye
from scipy.sparse.linalg import splu, spsolve

ROOT = Path(r"d:\codex\analysis")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from lfcore.hybrid_lf import HybridPowerFlowCalc
from lfcore.ill_conditioned_solver import SquareFreeAugmentedSolver, ruiz_equilibrate_csc
from lfcore.multi_energy_ill_solver import (
    MEESPRConfig,
    MultiEnergyLoadScaler,
    _collect_me_controls,
    _apply_me_controls,
    _build_masks,
    compute_multi_energy_physical_warm_start,
    _compute_row_scaling_and_fp_floor,
    _get_kw_to_pu_scale,
    _is_me_converged,
    _check_multi_energy_physical_valid,
    restore_multi_energy_feasibility_min_cost,
    run_me_espr_newton,
    screen_multi_energy_solvability,
    solve_me_with_q_limits,
)
from me_baselines import solve_cpf_me, solve_nr_damped, solve_nr_unified
from run_me_experiments import (
    BASE_SYSTEMS,
    BENCH_ROOT,
    PARAMS,
    _apply_pathology,
    _load_calc,
    _restore_base_snapshot,
)

OUT_JSON = Path(r"d:\codex\analysis\docs\paper\ieee_tsg_me_ill_pf\data\me_ill_pf_revision_results.json")
LIMITS_CACHE = Path(r"d:\codex\analysis\docs\paper\ieee_tsg_me_ill_pf\data\base_limits_cache.json")


def _build_114_specs(limits: Dict[str, dict]) -> List[dict]:
    specs: List[dict] = []
    seed_counter = 1000
    for sys_name, ep, doms in BASE_SYSTEMS:
        lam_all = limits[sys_name]["lambda_all"]
        specs.append(dict(case_id=f"M0_{sys_name}_base", category="M0_Normal", base=sys_name, ep=ep, param={}, seed=seed_counter))
        seed_counter += 1
        for k, (rxm, pst) in enumerate([(2.2, 15.0), (3.2, 40.0), (4.0, 80.0)], 1):
            specs.append(dict(case_id=f"M1_{sys_name}_stiff{k}", category="M1_HighRX_StiffPipe", base=sys_name, ep=ep, param={"rx_mult": rxm, "pipe_stiff": pst}, seed=seed_counter))
            seed_counter += 1
        for k, zf in enumerate([0.20, 0.15, 0.25], 1):
            specs.append(dict(case_id=f"M2_{sys_name}_zeroflow{k}", category="M2_NearZeroFlow_Rev", base=sys_name, ep=ep, param={"zero_flow_scale": zf, "elec_scale": 1.0 + 0.1 * k}, seed=seed_counter))
            seed_counter += 1
        for k, frac in enumerate([0.85, 0.91, 0.95], 1):
            specs.append(dict(case_id=f"M3_{sys_name}_near{k}", category="M3_NearCollapse", base=sys_name, ep=ep, param={"load_scale": max(1.02, lam_all * frac)}, seed=seed_counter))
            seed_counter += 1
        for k in range(1, 4):
            specs.append(dict(case_id=f"M4_{sys_name}_poorinit{k}", category="M4_PoorCrossInit", base=sys_name, ep=ep, param={"poor_init": True, "load_scale": min(1.0 + 0.08 * k, max(1.0, lam_all * 0.80))}, seed=seed_counter))
            seed_counter += 1
        for k, hlm in enumerate([2.5, 4.0, 6.0], 1):
            specs.append(dict(case_id=f"M5_{sys_name}_therm{k}", category="M5_ThermalBilinear", base=sys_name, ep=ep, param={"heat_loss_mult": hlm, "pipe_stiff": 10.0 * k, "poor_init": (k == 3)}, seed=seed_counter))
            seed_counter += 1
        for k, (rxm, frac) in enumerate([(2.0, 0.72), (2.8, 0.78), (3.2, 0.82)], 1):
            specs.append(dict(case_id=f"M6_{sys_name}_comp{k}", category="M6_CompoundStress", base=sys_name, ep=ep, param={"rx_mult": rxm, "pipe_stiff": 25.0, "heat_loss_mult": 2.5, "poor_init": True, "load_scale": max(1.0, lam_all * frac)}, seed=seed_counter))
            seed_counter += 1
        # 与 run_me_experiments.py 保持完全一致的种子步进（每套基准 8 例不可解算例）
        seed_counter += 8
    return specs


def _solve_lm_normal_ruiz(calc: HybridPowerFlowCalc, x0: np.ndarray, tol: float = 1e-8, max_iter: int = 45):
    t0 = time.perf_counter()
    ac_v, _, t_mask, h_mask = _build_masks(calc)
    kw_s = _get_kw_to_pu_scale(calc)
    x = x0.copy()
    mu = 1e-3
    facs = 0
    iters = 0
    for it in range(1, max_iter + 1):
        iters = it
        F, J = calc._build_newton_system(x, return_jacobian=True, jacobian_format="csc")
        F = np.asarray(F, dtype=np.float64)
        row_inv, fp_fl = _compute_row_scaling_and_fp_floor(J, x, h_mask, tol)
        if _check_multi_energy_physical_valid(calc, x, v_floor=0.05) and _is_me_converged(
            F, tol, row_inv_scale=row_inv, thermal_kw_mask=t_mask, fluid_hyd_mask=h_mask, kw_to_pu_scale=kw_s, row_fp_floor=fp_fl
        ):
            return True, iters, facs, (time.perf_counter() - t0) * 1000.0
        J_eq, dr, dc, _, _ = ruiz_equilibrate_csc(J, num_iters=3)
        Fs = dr * F
        JTJ = (J_eq.T @ J_eq).tocsc()
        g = J_eq.T.dot(Fs)
        phi0 = 0.5 * float(np.dot(Fs, Fs))
        acc = False
        for _ in range(5):
            try:
                dx_s = -np.asarray(spsolve(JTJ + mu * speye(x.size, format="csc"), g), dtype=np.float64)
                facs += 1
            except Exception:
                mu *= 10.0
                continue
            if not np.all(np.isfinite(dx_s)):
                mu *= 10.0
                continue
            x_try = x + dc * dx_s
            if not _check_multi_energy_physical_valid(calc, x_try, v_floor=0.05):
                mu *= 5.0
                continue
            F_try, _ = calc._build_newton_system(x_try, return_jacobian=False)
            F_try = np.asarray(F_try, dtype=np.float64)
            if not np.all(np.isfinite(F_try)):
                mu *= 5.0
                continue
            phi1 = 0.5 * float(np.dot(dr * F_try, dr * F_try))
            if phi1 < phi0:
                x = x_try
                mu = max(mu * 0.35, 1e-11)
                acc = True
                break
            mu = min(mu * 5.0, 1e6)
        if not acc:
            break
    return False, iters, facs, (time.perf_counter() - t0) * 1000.0


def run_exp_mr1(specs_114: List[dict]) -> dict:
    """Exp M-R1：114 例公平基线对照（同物理初值与 Ruiz 均衡，含 M0–M6 全 7 类分项收敛率）。"""
    print("\n=== [P2 Exp M-R1] 114-case Fair Baselines (+PhysWarm & +Ruiz, Full M0-M6) ===", flush=True)
    cats = sorted({sp["category"] for sp in specs_114})
    buckets = {
        k: {"conv": 0, "by_cat": {ct: [0, 0] for ct in cats}, "ms": [], "fac": []}
        for k in [
            "NR-Unified (+PhysWarm)", "NR-Damped (+PhysWarm)", "LM-Normal (+Ruiz)", "LM-Normal (+PhysWarm+Ruiz)"
        ]
    }
    from run_me_experiments import _CALC_CACHE
    for sp in specs_114:
        c = _load_calc(sp["ep"])
        snap = _CALC_CACHE[str(sp["ep"])][1]
        x0, scaler = _apply_pathology(c, sp["category"], sp["param"], sp["seed"])
        ct = sp["category"]
        try:
            x_warm = compute_multi_energy_physical_warm_start(c, x0)

            r1 = solve_nr_unified(c, x_warm, tol=1e-8)
            buckets["NR-Unified (+PhysWarm)"]["ms"].append(r1.elapsed_ms)
            buckets["NR-Unified (+PhysWarm)"]["by_cat"][ct][1] += 1
            if r1.converged:
                buckets["NR-Unified (+PhysWarm)"]["conv"] += 1
                buckets["NR-Unified (+PhysWarm)"]["by_cat"][ct][0] += 1
                buckets["NR-Unified (+PhysWarm)"]["fac"].append(r1.factorizations)

            r2 = solve_nr_damped(c, x_warm, tol=1e-8)
            buckets["NR-Damped (+PhysWarm)"]["ms"].append(r2.elapsed_ms)
            buckets["NR-Damped (+PhysWarm)"]["by_cat"][ct][1] += 1
            if r2.converged:
                buckets["NR-Damped (+PhysWarm)"]["conv"] += 1
                buckets["NR-Damped (+PhysWarm)"]["by_cat"][ct][0] += 1
                buckets["NR-Damped (+PhysWarm)"]["fac"].append(r2.factorizations)

            ok3, _, fac3, ms3 = _solve_lm_normal_ruiz(c, x0, tol=1e-8)
            buckets["LM-Normal (+Ruiz)"]["ms"].append(ms3)
            buckets["LM-Normal (+Ruiz)"]["by_cat"][ct][1] += 1
            if ok3:
                buckets["LM-Normal (+Ruiz)"]["conv"] += 1
                buckets["LM-Normal (+Ruiz)"]["by_cat"][ct][0] += 1
                buckets["LM-Normal (+Ruiz)"]["fac"].append(fac3)

            ok4, _, fac4, ms4 = _solve_lm_normal_ruiz(c, x_warm, tol=1e-8)
            buckets["LM-Normal (+PhysWarm+Ruiz)"]["ms"].append(ms4)
            buckets["LM-Normal (+PhysWarm+Ruiz)"]["by_cat"][ct][1] += 1
            if ok4:
                buckets["LM-Normal (+PhysWarm+Ruiz)"]["conv"] += 1
                buckets["LM-Normal (+PhysWarm+Ruiz)"]["by_cat"][ct][0] += 1
                buckets["LM-Normal (+PhysWarm+Ruiz)"]["fac"].append(fac4)
        finally:
            scaler.restore()
            _restore_base_snapshot(c, snap)

    out = {}
    for k, v in buckets.items():
        by_cat_pct = {ct: round(100.0 * ok_c / max(tot_c, 1), 1) for ct, (ok_c, tot_c) in v["by_cat"].items()}
        out[k] = {
            "conv_114": v["conv"],
            "rate_pct": round(100.0 * v["conv"] / len(specs_114), 2),
            "by_cat_pct": by_cat_pct,
            "med_ms": round(float(np.median(v["ms"])), 2),
            "avg_ms": round(float(np.mean(v["ms"])), 2),
            "avg_fac": round(float(np.mean(v["fac"])), 2) if v["fac"] else 0.0,
        }
    print("Exp M-R1:", json.dumps(out, indent=2))
    return out


def run_exp_mr2(specs_114: List[dict]) -> dict:
    """Exp M-R2：统一 8 级单调自洽消融链（A0->A5）与同批次耗时分位数（彻底消除口径冲突）。"""
    print("\n=== [P2 Exp M-R2] Unified 8-Stage Monotone Ablation Chain & Quantiles ===", flush=True)
    cfgs = {
        "A0: Base Damped NR": MEESPRConfig(use_warm_start=False, use_ruiz=False, use_nonmonotone=False, use_thermal_vp=False, use_shamanskii=False, use_sqd_lm=False, use_homotopy=False),
        "A1: +Multi-Domain Linear Start": MEESPRConfig(use_warm_start=True, use_ruiz=False, use_nonmonotone=False, use_thermal_vp=False, use_shamanskii=False, use_sqd_lm=False, use_homotopy=False),
        "A2: +3-Sweep Ruiz Scaling": MEESPRConfig(use_warm_start=True, use_ruiz=True, use_nonmonotone=False, use_thermal_vp=False, use_shamanskii=False, use_sqd_lm=False, use_homotopy=False),
        "A3a: +Bounded Nonmonotone Search": MEESPRConfig(use_warm_start=True, use_ruiz=True, use_nonmonotone=True, use_thermal_vp=False, use_shamanskii=False, use_sqd_lm=False, use_homotopy=False),
        "A3b: +Golub-Pereyra Thermal VP": MEESPRConfig(use_warm_start=True, use_ruiz=True, use_nonmonotone=True, use_thermal_vp=True, use_shamanskii=False, use_sqd_lm=False, use_homotopy=False),
        "A3c: +Shamanskii LU Reuse": MEESPRConfig(use_warm_start=True, use_ruiz=True, use_nonmonotone=True, use_thermal_vp=True, use_shamanskii=True, use_sqd_lm=False, use_homotopy=False),
        "A4: +Augmented SQD-LM & SOC": MEESPRConfig(use_warm_start=True, use_ruiz=True, use_nonmonotone=True, use_thermal_vp=True, use_shamanskii=True, use_sqd_lm=True, use_soc=True, use_homotopy=False),
        "A5: Full Proposed (+Homotopy)": MEESPRConfig(use_warm_start=True, use_ruiz=True, use_nonmonotone=True, use_thermal_vp=True, use_shamanskii=True, use_sqd_lm=True, use_soc=True, use_homotopy=True),
    }
    stats = {k: {"conv": 0, "m5_conv": 0, "ms": [], "fac": [], "m5_fac": []} for k in cfgs}
    full_recs = []

    from run_me_experiments import _CALC_CACHE
    for sp in specs_114:
        c = _load_calc(sp["ep"])
        snap = _CALC_CACHE[str(sp["ep"])][1]
        x0, scaler = _apply_pathology(c, sp["category"], sp["param"], sp["seed"])
        is_m5 = (sp["category"] == "M5_ThermalBilinear")
        try:
            for k, cfg in cfgs.items():
                ok, _, _, _, diag = run_me_espr_newton(c, x0, tol=1e-8, config=cfg)
                stats[k]["ms"].append(diag.elapsed_ms)
                if ok:
                    stats[k]["conv"] += 1
                    stats[k]["fac"].append(diag.factorizations)
                    if is_m5:
                        stats[k]["m5_conv"] += 1
                        stats[k]["m5_fac"].append(diag.factorizations)
                if k.startswith("A5"):
                    full_recs.append((diag.elapsed_ms, sp["case_id"], sp["base"], sp["category"], diag.factorizations, diag.stage_used))
        finally:
            scaler.restore()
            _restore_base_snapshot(c, snap)

    sub_out = {}
    for k, v in stats.items():
        sub_out[k] = {
            "conv_114": v["conv"],
            "rate_pct": round(100.0 * v["conv"] / len(specs_114), 2),
            "m5_conv_18": v["m5_conv"],
            "avg_fac": round(float(np.mean(v["fac"])), 2) if v["fac"] else 0.0,
            "m5_avg_fac": round(float(np.mean(v["m5_fac"])), 2) if v["m5_fac"] else 0.0,
            "med_ms": round(float(np.median(v["ms"])), 2),
            "avg_ms": round(float(np.mean(v["ms"])), 2),
        }
    full_ms = np.array([r[0] for r in full_recs], dtype=float)
    full_recs.sort(reverse=True)
    quantiles = {
        "p50_ms": round(float(np.percentile(full_ms, 50)), 2),
        "p75_ms": round(float(np.percentile(full_ms, 75)), 2),
        "p90_ms": round(float(np.percentile(full_ms, 90)), 2),
        "p95_ms": round(float(np.percentile(full_ms, 95)), 2),
        "max_ms": round(float(np.max(full_ms)), 2),
        "mean_ms": round(float(np.mean(full_ms)), 2),
        "top5_slowest": [
            {"case_id": r[1], "base": r[2], "cat": r[3], "ms": round(r[0], 1), "fac": r[4], "stage": r[5]}
            for r in full_recs[:5]
        ],
    }
    out = {"sub_ablation": sub_out, "full_runtime_quantiles": quantiles}
    print("Exp M-R2:", json.dumps(out, indent=2))
    return out


def run_exp_mr3(limits: Dict[str, dict]) -> dict:
    """Exp M-R3：24 例多能流含发电机无功限值 PV-PQ 双向切换与跨能域 LIB 专项实测。"""
    print("\n=== [P2 Exp M-R3] 24-case Multi-Energy Reactive Limits (PV-PQ Switching & Cross-Domain LIB) ===", flush=True)
    from lfcore.ac_lf import CTRL_PV, GEN_COLS
    from run_me_experiments import _CALC_CACHE

    # 选取含 PV 发电机的 4 套代表性多能基准：EG-34, EGH-56, IES6-168, EGH-476
    target_names = ["EG-34", "EGH-56", "IES6-168", "EGH-476"]
    base_map = {n: (ep, doms) for n, ep, doms in BASE_SYSTEMS}

    solv_cases = []
    lib_cases = []
    limit_drops = {}

    for bname in target_names:
        ep, doms = base_map[bname]
        c0 = _load_calc(ep)
        snap = _CALC_CACHE[str(ep)][1]
        ok0, x0, _, _, _ = run_me_espr_newton(c0, c0.x.copy(), tol=1e-8)
        ac = c0.ac_calc
        live = ac.ppc_gen_rows
        pv_mask = (ac.ppc_gen_control == CTRL_PV) & (~ac.ppc_auto_slack_mask)
        if not np.any(pv_mask):
            continue
        ac.result_mode = "array"
        ac.x = x0[: c0.ac_size].copy()
        ac._write_back()
        q0 = ac.result["gen"][live, GEN_COLS["q"]]
        qlim_std = {}
        for idx_i in np.flatnonzero(pv_mask):
            row = int(live[idx_i])
            qb = abs(float(q0[idx_i]))
            qlim_std[row] = (-max(0.06, qb * 0.6), max(0.10, qb * 1.15))

        lam_all = limits[bname]["lambda_all"]

        # 标定含 Q-limit 后的多能联合极限 lambda_all_qlim
        def _test_sc(sc_v: float) -> bool:
            c_t = _load_calc(ep)
            scaler = MultiEnergyLoadScaler(c_t)
            try:
                scaler.apply_scale(sc_v)
                r = solve_me_with_q_limits(c_t, q_limits=qlim_std, tol=1e-8, detect_lib=False)
                return r.converged
            finally:
                scaler.restore()
                _restore_base_snapshot(c_t, snap)

        lo_q, hi_q = 0.85, lam_all * 1.05
        while not _test_sc(lo_q) and lo_q > 0.2:
            lo_q *= 0.6
        for _ in range(6):
            mid = 0.5 * (lo_q + hi_q)
            if _test_sc(mid):
                lo_q = mid
            else:
                hi_q = mid
        lam_qlim = lo_q
        limit_drops[bname] = {
            "n_pv": int(np.sum(pv_mask)),
            "lam_unlim": round(lam_all, 4),
            "lam_qlim": round(lam_qlim, 4),
            "drop_pct": round(100.0 * (1.0 - lam_qlim / lam_all), 2),
        }
        print(f"  [ME-QLim] {bname:10s}: n_PV={int(np.sum(pv_mask))}, lam_unlim={lam_all:.4f} -> lam_qlim={lam_qlim:.4f} (-{limit_drops[bname]['drop_pct']}%)", flush=True)

        # 每网 4 个可解 QLim 工况（共 16 例）+ 2 个 LIB 不可解工况（共 8 例）= 24 例
        for ci, (frac, poor, rxm) in enumerate([
            (0.75, False, 1.0),
            (0.88, False, 1.8),
            (0.93, False, 1.0),
            (0.85, True, 1.5),
        ], 1):
            solv_cases.append({"case_id": f"MEQL_S_{bname}_{ci}", "base": bname, "ep": ep, "qlim": qlim_std, "param": {"load_scale": max(1.0, lam_qlim * frac), "poor_init": poor, "rx_mult": rxm}, "seed": 500 + ci})

        for li in (1, 2):
            sc_l = max(lam_qlim * (1.08 + 0.06 * li), min(lam_all * 0.96, lam_qlim * (1.10 + 0.05 * li)))
            lib_cases.append({"case_id": f"MEQL_LIB_{bname}_{li}", "base": bname, "ep": ep, "qlim": qlim_std, "param": {"load_scale": sc_l}, "seed": 600 + li})

    def _nrd_inner(c_cur, x_s):
        cfg_nrd = MEESPRConfig(tol=1e-8, use_warm_start=False, use_ruiz=False, use_nonmonotone=False, use_thermal_vp=False, use_shamanskii=False, use_sqd_lm=False, use_homotopy=False)
        ok, x_o, _, nf, d = run_me_espr_newton(c_cur, x_s, tol=1e-8, config=cfg_nrd)
        return ok, x_o, float(nf), int(d.iterations), int(d.factorizations)

    def _cpf_inner(c_cur, x_s):
        cfg_cpf = MEESPRConfig(tol=1e-8, max_iter_damped=0, use_warm_start=False, use_ruiz=False, use_nonmonotone=False, use_thermal_vp=False, use_shamanskii=False, use_sqd_lm=False, use_homotopy=True)
        ok, x_o, _, nf, d = run_me_espr_newton(c_cur, x_s, tol=1e-8, config=cfg_cpf)
        return ok, x_o, float(nf), int(d.iterations), int(d.factorizations)

    comp = {}
    for sname, sfn in [("NR-Damped + QLim", _nrd_inner), ("CPF-ME + QLim", _cpf_inner), ("ME-ESPR-Newton + QLim", None)]:
        conv = 0
        ms_l, pass_l, fac_l, sw_l = [], [], [], []
        for item in solv_cases:
            c = _load_calc(item["ep"])
            snap = _CALC_CACHE[str(item["ep"])][1]
            x0, scaler = _apply_pathology(c, "QLim", item["param"], item["seed"])
            c.x = x0.copy()
            try:
                r = solve_me_with_q_limits(c, q_limits=item["qlim"], tol=1e-8, solver_fn=sfn, detect_lib=False)
                ms_l.append(r.elapsed_ms)
                if r.converged:
                    conv += 1
                    pass_l.append(r.passes)
                    fac_l.append(r.total_factorizations)
                    sw_l.append(r.pv_to_pq_events)
            finally:
                scaler.restore()
                _restore_base_snapshot(c, snap)
        comp[sname] = {
            "conv": conv, "total": len(solv_cases),
            "rate_pct": round(100.0 * conv / max(len(solv_cases), 1), 2),
            "med_ms": round(float(np.median(ms_l)), 2),
            "avg_passes": round(float(np.mean(pass_l)), 2) if pass_l else 0.0,
            "avg_fac": round(float(np.mean(fac_l)), 2) if fac_l else 0.0,
            "avg_pv2pq": round(float(np.mean(sw_l)), 2) if sw_l else 0.0,
        }

    lib_det = 0
    lib_ms = []
    for item in lib_cases:
        c = _load_calc(item["ep"])
        snap = _CALC_CACHE[str(item["ep"])][1]
        x0, scaler = _apply_pathology(c, "QLim_LIB", item["param"], item["seed"])
        c.x = x0.copy()
        try:
            r = solve_me_with_q_limits(c, q_limits=item["qlim"], tol=1e-8, detect_lib=True)
            lib_ms.append(r.elapsed_ms)
            if r.status == "lib_unsolvable":
                lib_det += 1
        finally:
            scaler.restore()
            _restore_base_snapshot(c, snap)

    out = {
        "limit_drops": limit_drops,
        "solvable_16_comparison": comp,
        "lib_8_detected": lib_det,
        "lib_8_total": len(lib_cases),
        "lib_med_ms": round(float(np.median(lib_ms)), 2) if lib_ms else 0.0,
    }
    print("Exp M-R3:", json.dumps(out, indent=2))
    return out


def _solve_nlp_slsqp_me(calc: HybridPowerFlowCalc, max_iter: int = 50) -> dict:
    """用 SciPy SLSQP 求解小中规模多能流最小切负荷 NLP 问题（精确解析雅可比）。"""
    t0 = time.perf_counter()
    ctrls, snapshot = _collect_me_controls(calc)
    m = len(ctrls)
    n_x = int(calc.total_vars)
    u_lo = np.array([c.u_lo for c in ctrls], dtype=np.float64)
    u_hi = np.array([c.u_hi for c in ctrls], dtype=np.float64)
    w_vec = np.array([c.weight for c in ctrls], dtype=np.float64)
    mw_fac = np.array([c.mw_equiv_factor for c in ctrls], dtype=np.float64)
    is_shed = np.array([c.is_shed for c in ctrls], dtype=bool)

    x_ref = calc.x.copy()
    _apply_me_controls(calc, ctrls, snapshot, np.zeros(m))
    F0 = np.asarray(calc._build_newton_system(x_ref, return_jacobian=False)[0], dtype=np.float64)
    B_u = np.zeros((n_x, m), dtype=np.float64)
    for j in range(m):
        u_p = np.zeros(m)
        step = max(1e-3, 1e-2 * max(abs(u_hi[j]), abs(u_lo[j]), 1.0))
        u_p[j] = step
        _apply_me_controls(calc, ctrls, snapshot, u_p)
        Fp = np.asarray(calc._build_newton_system(x_ref, return_jacobian=False)[0], dtype=np.float64)
        B_u[:, j] = (Fp - F0) / step
    _apply_me_controls(calc, ctrls, snapshot, np.zeros(m))

    eps_l1 = 1e-3
    def _obj(z):
        u = z[n_x:]
        umw = u * mw_fac
        c_fl = 0.5 * np.sum(w_vec[~is_shed] * (umw[~is_shed] ** 2))
        c_sh = np.sum(w_vec[is_shed] * np.sqrt(umw[is_shed] ** 2 + eps_l1 ** 2))
        return float(c_fl + c_sh)

    def _obj_grad(z):
        u = z[n_x:]
        umw = u * mw_fac
        g = np.zeros(n_x + m, dtype=np.float64)
        gu = np.where(is_shed, w_vec * umw / np.sqrt(umw ** 2 + eps_l1 ** 2) * mw_fac, w_vec * umw * mw_fac)
        g[n_x:] = gu
        return g

    # 行归一化等式约束（防止 10^8 跨量纲导致 SLSQP 数值奇异）
    _, J_init = calc._build_newton_system(x_ref, return_jacobian=True, jacobian_format="csc")
    _, dr_eq, _, _, _ = ruiz_equilibrate_csc(J_init, num_iters=3)

    def _eq_fun(z):
        _apply_me_controls(calc, ctrls, snapshot, z[n_x:])
        f, _ = calc._build_newton_system(z[:n_x], return_jacobian=False)
        return dr_eq * np.asarray(f, dtype=np.float64)

    def _eq_jac(z):
        _apply_me_controls(calc, ctrls, snapshot, z[n_x:])
        _, j_sp = calc._build_newton_system(z[:n_x], return_jacobian=True, jacobian_format="csc")
        J_full = np.hstack([j_sp.toarray(), B_u])
        return dr_eq[:, None] * J_full

    bounds = [(None, None)] * n_x + [(float(u_lo[j]), float(u_hi[j])) for j in range(m)]
    z0 = np.concatenate([x_ref, np.where(is_shed, 0.15 * u_hi, 0.0)])
    try:
        res = minimize(
            _obj, z0, method="SLSQP", jac=_obj_grad,
            bounds=bounds,
            constraints={"type": "eq", "fun": _eq_fun, "jac": _eq_jac},
            options={"maxiter": max_iter, "ftol": 1e-6, "disp": False},
        )
        u_sol = np.clip(res.x[n_x:], u_lo, u_hi)
        _apply_me_controls(calc, ctrls, snapshot, u_sol)
        nf_s = float(np.linalg.norm(_eq_fun(np.concatenate([res.x[:n_x], u_sol])), np.inf))
        ok = bool(np.isfinite(nf_s) and nf_s < 1e-4 and _check_multi_energy_physical_valid(calc, res.x[:n_x], v_floor=0.05))
        eq_shed = float(np.sum(np.abs(u_sol[is_shed]) * mw_fac[is_shed]))
        return {"restored": ok, "eq_shed_mw": eq_shed, "ms": (time.perf_counter() - t0) * 1000.0}
    except Exception:
        return {"restored": False, "eq_shed_mw": float("nan"), "ms": (time.perf_counter() - t0) * 1000.0}
    finally:
        _apply_me_controls(calc, ctrls, snapshot, np.zeros(m))


def run_exp_mr4(limits: Dict[str, dict]) -> dict:
    """Exp M-R4：小中规模 12 例（EG-34 / EGH-56 / EW-65）NLP SLSQP 对比 + 恢复后物理边界统计。"""
    print("\n=== [P2 Exp M-R4] ME-SG-MCFR vs SciPy SLSQP NLP & Post-Restoration Physical Bounds ===", flush=True)
    from run_me_experiments import _CALC_CACHE
    base_map = {n: ep for n, ep, _ in BASE_SYSTEMS}
    records = []
    for bname in ("EG-34", "EGH-56", "EW-65"):
        ep = base_map[bname]
        lim = limits[bname]
        lam_all = lim["lambda_all"]
        lam_e = lim["lambda_elec"]
        prim_fl = sorted(lim["lambda_fluids"].items(), key=lambda kv: kv[1])[0][0]
        lam_f = lim["lambda_fluids"][prim_fl]
        case_cfgs = [
            ("ALL_1", {"load_scale": lam_all * 1.12}),
            ("ALL_2", {"load_scale": lam_all * 1.24}),
            ("ELEC_1", {"domain_scales": {"electric": lam_e * 1.15, prim_fl: 1.0, "coupling": 1.0}}),
            ("FLUID_1", {"domain_scales": {"electric": 1.0, prim_fl: lam_f * 1.15, "coupling": 1.0}}),
        ]
        for tag, param in case_cfgs:
            c = _load_calc(ep)
            snap = _CALC_CACHE[str(ep)][1]
            x0, scaler = _apply_pathology(c, "Rest", param, 700)
            try:
                scr = screen_multi_energy_solvability(c, tol=1e-8)
                r_mc = restore_multi_energy_feasibility_min_cost(c, screen_result=scr, tol=1e-8)
                r_nlp = _solve_nlp_slsqp_me(c, max_iter=50)
                rec_item = {
                    "case_id": f"{bname}_{tag}",
                    "mcfr_restored": r_mc.restored,
                    "mcfr_shed_mw": round(r_mc.total_equivalent_shed_mw, 3),
                    "mcfr_ms": round(r_mc.elapsed_ms, 1),
                    "mcfr_min_v": round(r_mc.restored_min_v_ac, 4) if np.isfinite(r_mc.restored_min_v_ac) else None,
                    "mcfr_min_pot_ratio": round(r_mc.restored_min_fluid_pot_ratio, 4) if np.isfinite(r_mc.restored_min_fluid_pot_ratio) else None,
                    "nlp_restored": r_nlp["restored"],
                    "nlp_shed_mw": round(r_nlp["eq_shed_mw"], 3) if np.isfinite(r_nlp["eq_shed_mw"]) else None,
                    "nlp_ms": round(r_nlp["ms"], 1),
                }
                # 对无约束最低电压低于 0.85 p.u. 的算例，实测启用运行级积极集电压安全下界 v_safe=0.85 p.u.
                if r_mc.restored and np.isfinite(r_mc.restored_min_v_ac) and r_mc.restored_min_v_ac < 0.85:
                    r_vs = restore_multi_energy_feasibility_min_cost(c, screen_result=scr, tol=1e-8, v_safe=0.85, w_v_safe=14.0)
                    rec_item["vsafe_085"] = {
                        "restored": r_vs.restored,
                        "min_v": round(r_vs.restored_min_v_ac, 4) if np.isfinite(r_vs.restored_min_v_ac) else None,
                        "shed_mw": round(r_vs.total_equivalent_shed_mw, 3),
                        "post_nr": r_vs.post_nr_converged,
                    }
                records.append(rec_item)
            finally:
                scaler.restore()
                _restore_base_snapshot(c, snap)

    mc_ok = sum(1 for r in records if r["mcfr_restored"])
    nlp_ok = sum(1 for r in records if r["nlp_restored"])
    out = {
        "n_cases": len(records),
        "mcfr_restored": mc_ok,
        "nlp_restored": nlp_ok,
        "mcfr_avg_ms": round(float(np.mean([r["mcfr_ms"] for r in records])), 1),
        "nlp_avg_ms": round(float(np.mean([r["nlp_ms"] for r in records])), 1),
        "mcfr_min_v_overall": min([r["mcfr_min_v"] for r in records if r["mcfr_min_v"] is not None], default=None),
        "mcfr_min_pot_ratio_overall": min([r["mcfr_min_pot_ratio"] for r in records if r["mcfr_min_pot_ratio"] is not None], default=None),
        "records": records,
    }
    print("Exp M-R4:", json.dumps({k: v for k, v in out.items() if k != "records"}, indent=2))
    return out


def run_exp_mr5() -> dict:
    """Exp M-R5：10 套公开大网（44~2,013 节点）单次稀疏 LU 与 SQD 分解耗时真实标度。"""
    print("\n=== [P2 Exp M-R5] 10 Public IMES Single-Factorization Scaling (LU & SQD) ===", flush=True)
    scale_grids = [
        ("EG-34", BENCH_ROOT / "ies_egh" / "eg_ieee14_belgian20_34" / "model.e"),
        ("EGH-89", BENCH_ROOT / "ies_egh" / "egh_ieee39_g40_h10_89" / "model.e"),
        ("IES6-168", BENCH_ROOT / "ies_eh_ehh" / "ies6_ieee30_all_six_domains" / "model.e"),
        ("EW-390", BENCH_ROOT / "ies_water" / "ew_ieee118_modena_390" / "model.e"),
        ("EGH-476", BENCH_ROOT / "ies_egh" / "egh_seu_ies_476" / "model.e"),
        ("IES5-627", BENCH_ROOT / "ies_eh_ehh" / "ies5_ieee118_g134_h224_hydro_steam_627" / "model.e"),
        ("EGH-660", BENCH_ROOT / "ies_egh" / "egh_ieee300_g134_h224_660" / "model.e"),
        ("IES5-1066", BENCH_ROOT / "ies_eh_ehh" / "ies5_ieee300_g582_h126_hydro_steam_1066" / "model.e"),
        ("EW-1464", BENCH_ROOT / "ies_water" / "ew_ieee500_ky4_1464" / "model.e"),
        ("EGH-2013", BENCH_ROOT / "ies_egh" / "egh_ieee500_g582_h931_2013" / "model.e"),
    ]
    rows = []
    for name, ep in scale_grids:
        if not ep.is_file():
            continue
        c = _load_calc(ep)
        _, J = c._build_newton_system(c.x, return_jacobian=True, jacobian_format="csc")
        J_eq, _, _, _, _ = ruiz_equilibrate_csc(J, num_iters=3)
        # 5 次重复取中位测单次 LU 耗时
        lu_t = []
        for _ in range(5):
            t0 = time.perf_counter()
            splu(J_eq, permc_spec="COLAMD")
            lu_t.append((time.perf_counter() - t0) * 1000.0)
        # 测单次 SQD 数值分解耗时（排除首次符号分析）
        sqd = SquareFreeAugmentedSolver(use_mkl=True)
        sqd.update_jacobian(J_eq)
        rhs_d = np.ones(J_eq.shape[0], dtype=np.float64)
        sqd.factor_and_solve(1e-2, rhs_d)  # warmup symbolic
        sqd_t = []
        for _ in range(3):
            t0 = time.perf_counter()
            sqd.factor_and_solve(1e-2, rhs_d)
            sqd_t.append((time.perf_counter() - t0) * 1000.0)
        sqd.close()
        rows.append({
            "name": name, "dim": int(c.total_vars), "nnz": int(J_eq.nnz),
            "single_lu_ms": round(float(np.median(lu_t)), 3),
            "single_sqd_ms": round(float(np.median(sqd_t)), 3),
        })
    dims = np.array([r["dim"] for r in rows], dtype=float)
    b_lu = float(np.polyfit(np.log(dims), np.log([r["single_lu_ms"] for r in rows]), 1)[0])
    b_sqd = float(np.polyfit(np.log(dims), np.log([r["single_sqd_ms"] for r in rows]), 1)[0])
    out = {"rows": rows, "single_lu_exponent": round(b_lu, 2), "single_sqd_exponent": round(b_sqd, 2)}
    print("Exp M-R5:", out)
    return out


def run_exp_mr6_kantorovich_114(specs_114: List[dict]) -> dict:
    """Exp M-R6：统计 114 例可解算例在线局部 Kantorovich 正则校验通过数与 max h_est。"""
    print("\n=== [P2 Exp M-R6] 114-case Online Local Regularity Check (max h_est) ===", flush=True)
    from run_me_experiments import _CALC_CACHE
    verified = 0
    h_vals = []
    for sp in specs_114:
        c = _load_calc(sp["ep"])
        snap = _CALC_CACHE[str(sp["ep"])][1]
        x0, scaler = _apply_pathology(c, sp["category"], sp["param"], sp["seed"])
        try:
            sr = screen_multi_energy_solvability(c, x0, tol=1e-8, enable_homotopy_verify=True)
            if sr.verdict == "solvable" and sr.local_regularity_ok:
                verified += 1
                if np.isfinite(sr.kantorovich_h_est):
                    h_vals.append(float(sr.kantorovich_h_est))
        finally:
            scaler.restore()
            _restore_base_snapshot(c, snap)
    out = {
        "total_solvable": len(specs_114),
        "regularity_verified": verified,
        "max_kantorovich_h_est": float(max(h_vals)) if h_vals else float("nan"),
        "median_kantorovich_h_est": float(np.median(h_vals)) if h_vals else float("nan"),
    }
    print("Exp M-R6:", out)
    return out


def main():
    t0 = time.perf_counter()
    limits = json.loads(LIMITS_CACHE.read_text(encoding="utf-8"))
    specs_114 = _build_114_specs(limits)
    res = {
        "exp_mr1_fair_baselines_114": run_exp_mr1(specs_114),
        "exp_mr2_sub_ablation_and_quantiles": run_exp_mr2(specs_114),
        "exp_mr4_nlp_slsqp_and_bounds": run_exp_mr4(limits),
        "exp_mr5_single_factor_scaling": run_exp_mr5(),
        "exp_mr6_kantorovich_114": run_exp_mr6_kantorovich_114(specs_114),
        "total_runtime_s": round(time.perf_counter() - t0, 1),
    }
    OUT_JSON.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Saved {OUT_JSON} in {res['total_runtime_s']} s")


if __name__ == "__main__":
    main()
