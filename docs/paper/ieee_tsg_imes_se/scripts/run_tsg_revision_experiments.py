#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""IEEE TSG 论文整改专用实证补测脚本（100% 独立于 TPS 论文、零污染主仓、增量落盘 JSON）：
1. 231 个非电与多能耦合公开模型（8 大类 / 5,082 严格平启动工况）完整统计提取；
2. 10 个跨全部 8 大类代表性算例的外部与机理横向对比（M1 纯势能+3σ LNR、M2 IRLS-Huber、M3 混合+全局3σ LNR、M4 Proposed）；
3. 4 级多能逐模块增量消融（A0 -> A1 混合流形回拉 -> A2 刚度均衡SPD-ALM投影 -> A3 2D多能FWER-BDR）；
4. 关键多能物理参数敏感性扫描（PIPE_LAW_FLOW_SMOOTH_RATIO 与 TBAL_EPS_Q）；
5. 8 个大型流体与多能耦合系统的稀疏矩阵非零元 nnz(H) / nnz(G_up) 与初始化/求解耗时拆解。
"""
from __future__ import annotations

import collections
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.sparse import issparse

ANALYSIS_DIR = Path(r"d:\codex\analysis")
BENCH_ROOT = Path(r"D:\model\se_benchmarks")
SCRATCH_DIR = Path(r"C:\Users\ems\.gemini\antigravity\brain\864319bc-4f43-41ea-a79d-67f58e1a2607\scratch")
RAW_JSONL = SCRATCH_DIR / "results_model_441_serial_r118_final.jsonl"
OUT_JSON = Path(r"d:\codex\analysis\docs\paper\ieee_tsg_imes_se\data\tsg_revision_experiments.json")

for p in (str(ANALYSIS_DIR), str(BENCH_ROOT), str(SCRATCH_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

# 保持单进程 PARDISO/OpenMP 默认线程策略
_pre_env = {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "SE_MKL_NUM_THREADS")}
import eval_se_benchmarks as ev
for _k, _v in _pre_env.items():
    if _v is None:
        os.environ.pop(_k, None)
    else:
        os.environ[_k] = _v
ev.BENCH_ROOT = BENCH_ROOT

from algorithm_parameters import StateEstimationParameters
from secore.hybrid_se import HybridStateEstimator
import secore.fluid_se as fluid_se_mod
import secore.multi_energy_se as me_se_mod
import secore.se_math as se_math
import secore.se_bdr_engine as se_bdr_engine

NON_ELEC_CATS = (
    "gas_net",
    "heat_net",
    "hydrogen_net",
    "steam_net",
    "water_net",
    "ies_egh",
    "ies_eh_ehh",
    "ies_water",
)

# 10 个跨全部 8 大非电与多能耦合类别的代表性压力算例
CROSS_CARRIER_CASES: List[Tuple[str, str, str, str, str]] = [
    ("gas_net", "gaslib_4197", "sc1_heavy_load", "ext_meas_4", "gas_p_mae_bar"),
    ("heat_net", "dhn_3g_ml_931", "sc1_heavy_load", "ext_meas_4", "heat_ts_mae_c"),
    ("heat_net", "dhn_5g_mm_221", "sc3_n1_contingency", "ext_meas_4", "heat_ts_mae_c"),
    ("hydrogen_net", "h2_gaslib4197_4197", "sc1_heavy_load", "ext_meas_4", "h2_p_mae_bar"),
    ("steam_net", "steam_dhn_931", "sc1_heavy_load", "ext_meas_4", "steam_h_mae_kjkg"),
    ("steam_net", "steam_gaslib582", "sc1_heavy_load", "ext_meas_4", "steam_h_mae_kjkg"),
    ("water_net", "w_57460", "sc1_heavy_load", "ext_meas_4", "water_p_mae_bar"),
    ("ies_egh", "egh_e500_g582_h931_2013", "sc1_heavy_load", "ext_meas_4", "heat_ts_mae_c"),
    ("ies_eh_ehh", "ies_ieee118_g134_h2kernnetz_dhs300", "sc1_heavy_load", "ext_meas_4", "heat_ts_mae_c"),
    ("ies_water", "ew_activsg500_ky4_1464", "sc1_heavy_load", "ext_meas_4", "water_p_mae_bar"),
]


def save_json(payload: Dict[str, Any]) -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def make_params(bdr_enabled: bool, max_remove_per_round: Optional[int] = None, prefilter: bool = True) -> StateEstimationParameters:
    return StateEstimationParameters(
        tol=1e-6,
        max_iter=500,
        diff_step=1e-6,
        flat_start=True,
        bad_threshold=3.0,
        max_remove=(None if bdr_enabled else 0),
        max_remove_per_round=max_remove_per_round,
        pseudo_measurement_weight_v=1e-4,
        pseudo_measurement_weight_pq=1e-4,
        targeted_pseudo_measurement_max=200000,
        targeted_pseudo_measurement_redundancy_ratio=0.0,
        targeted_pseudo_measurement_step=10,
        voltage_floor=0.1,
        min_current_voltage=1e-3,
        power_flow_tol=1e-8,
        power_flow_max_iter=60,
        power_flow_min_voltage=0.1,
        enable_measurement_prefilter=prefilter,
    )


def resolve_case_paths(cat: str, cid: str, sc: str, cfg: str) -> Tuple[Path, Path, Path, Optional[Path], bool]:
    cdir = BENCH_ROOT / cat / cid
    bdr = cfg in ("base_meas_5", "base_meas_6", "ext_meas_4")
    if sc == "base":
        mfn = "model." + cfg.replace("base_", "")
        e_p, m_p, lf_p = cdir / "model.e", cdir / mfn, cdir / "model.lf"
        b1 = cdir / "model.meas_1" if (cdir / "model.meas_1").exists() else None
    else:
        sdir = cdir / "scenarios" / sc
        mfn = "model." + cfg.replace("ext_", "")
        e_p, m_p, lf_p = sdir / "model.e", sdir / mfn, sdir / "model.lf"
        b1 = None
    return e_p, m_p, lf_p, b1, bdr


def eval_run_result(
    se: HybridStateEstimator,
    res: Any,
    e_p: Path,
    m_p: Path,
    lf_p: Path,
    cfg: str,
    b1: Optional[Path],
    init_ms: float,
    solve_ms: float,
    eq_pre: Optional[float] = None,
    eq_post: Optional[float] = None,
) -> Dict[str, Any]:
    bad_set, inv_set, m_tot = ev.identify_true_injected_bad_indices(
        e_p, m_p, cfg, base_meas1_path=b1, lf_path=lf_p
    )
    stats = getattr(res, "statistics", None)
    obs_info = ev._extract_observability_summary(se, res)
    pf_inv, pf_oob, bdr_idx = ev._collect_prefilter_and_bdr_indices(se, res, inv_set)
    bdr_tp = len(bdr_idx & bad_set)
    bdr_fp = len(bdr_idx - bad_set)
    pre_tp = len(pf_oob & bad_set)
    pre_fp = len(pf_oob - bad_set)
    gt = len(bad_set)
    truth_data = ev.parse_lf_node_truth(lf_p)
    est_state = ev.extract_estimated_node_states(se)
    acc = ev.compute_accuracy_metrics(truth_data, est_state)
    prec = 100.0 * bdr_tp / max(1, bdr_tp + bdr_fp) if (bdr_tp + bdr_fp) > 0 else 100.0
    rec = 100.0 * bdr_tp / max(1, gt) if gt > 0 else 100.0
    f1 = 2.0 * prec * rec / max(1e-9, prec + rec) if (prec + rec) > 0 else 0.0
    return {
        "converged": bool(getattr(stats, "converged", getattr(se, "converged", False))),
        "mode": str(getattr(stats, "convergence_mode", "") or ""),
        "observable": bool(obs_info.get("observable", False)),
        "deficiency": int(obs_info.get("deficiency", 0) or 0),
        "state_count": int(obs_info.get("state_count", 0) or 0),
        "meas_total": int(m_tot),
        "iterations": int(getattr(stats, "iterations", 0) or 0),
        "total_iterations": int(getattr(stats, "total_iterations", getattr(stats, "iterations", 0)) or 0),
        "bdr_rounds": int(getattr(stats, "bdr_rounds", 0) or 0),
        "init_ms": round(init_ms, 2),
        "solve_ms": round(solve_ms, 2),
        "gt_bad": gt,
        "bdr_tp": bdr_tp,
        "bdr_fp": bdr_fp,
        "pre_tp": pre_tp,
        "pre_fp": pre_fp,
        "prec_pct": round(prec, 2),
        "recall_pct": round(rec, 2),
        "f1_pct": round(f1, 2),
        "eq_err_pre": (round(eq_pre, 8) if eq_pre is not None and math.isfinite(eq_pre) else None),
        "eq_err_post": (round(eq_post, 8) if eq_post is not None and math.isfinite(eq_post) else None),
        "accuracy": {k: (round(float(v), 6) if v is not None and math.isfinite(float(v)) else None) for k, v in acc.items()},
    }


def run_configured_case(
    cat: str,
    cid: str,
    sc: str,
    cfg: str,
    *,
    mixed_flow: bool = True,
    enable_alm: bool = True,
    use_2d_bdr: bool = True,
    pipe_smooth_ratio: Optional[float] = None,
    tbal_eps_q: Optional[float] = None,
) -> Dict[str, Any]:
    """按精确控制变量运行单次多能/流体状态估计（零污染主仓）。"""
    e_p, m_p, lf_p, b1, bdr = resolve_case_paths(cat, cid, sc, cfg)
    params = make_params(bdr, prefilter=True)

    # 保存原始类属性与模块函数引用
    orig_mixed = fluid_se_mod.FluidStateEstimator.MIXED_FLOW_FORMULATION
    orig_smooth = fluid_se_mod.FluidStateEstimator.PIPE_LAW_FLOW_SMOOTH_RATIO
    orig_tbal = fluid_se_mod.FluidStateEstimator.TBAL_EPS_Q
    orig_alm_math = se_math.run_equilibrated_alm_manifold_projection
    orig_alm_fl = fluid_se_mod.run_equilibrated_alm_manifold_projection
    orig_alm_me = me_se_mod.run_equilibrated_alm_manifold_projection
    orig_alm_bdr = se_bdr_engine.run_equilibrated_alm_manifold_projection
    orig_adapt_math = se_math.compute_adaptive_bad_threshold
    orig_adapt_bdr = se_bdr_engine.compute_adaptive_bad_threshold
    orig_adapt_fl = getattr(fluid_se_mod, "compute_adaptive_bad_threshold", None)
    orig_adapt_me = getattr(me_se_mod, "compute_adaptive_bad_threshold", None)
    orig_warm_bdr = se_bdr_engine.run_initial_robust_warmup_stage
    orig_warm_fl = getattr(fluid_se_mod, "run_initial_robust_warmup_stage", None)
    orig_warm_me = getattr(me_se_mod, "run_initial_robust_warmup_stage", None)
    orig_gnc_bdr = se_bdr_engine.run_general_hetero_dominance_gnc_screen
    orig_gnc_fl = getattr(fluid_se_mod, "run_general_hetero_dominance_gnc_screen", None)
    orig_gnc_me = getattr(me_se_mod, "run_general_hetero_dominance_gnc_screen", None)

    alm_pre_errs: List[float] = []
    alm_post_errs: List[float] = []

    def _wrapped_alm(x0, z_est0, residual0, base_weights, eq_rows, *args, **kwargs):
        eq_idx = np.asarray(eq_rows, dtype=np.intp).ravel()
        eq_sc = kwargs.get("eq_scales")
        if eq_idx.size > 0:
            if eq_sc is not None and np.asarray(eq_sc).size == eq_idx.size:
                s_eq = np.maximum(np.abs(np.asarray(eq_sc, dtype=np.float64).ravel()), 1e-12)
            else:
                s_eq = np.ones(eq_idx.size, dtype=np.float64)
            pre_e = float(np.max(np.abs(np.asarray(residual0, dtype=np.float64)[eq_idx]) / s_eq))
            if math.isfinite(pre_e):
                alm_pre_errs.append(pre_e)
        else:
            pre_e = 0.0
        if not enable_alm:
            if math.isfinite(pre_e):
                alm_post_errs.append(pre_e)
            return np.asarray(x0, dtype=np.float64).copy(), np.asarray(z_est0, dtype=np.float64).copy(), np.asarray(residual0, dtype=np.float64).copy(), False, pre_e
        out = orig_alm_math(x0, z_est0, residual0, base_weights, eq_rows, *args, **kwargs)
        post_e = float(out[4])
        if math.isfinite(post_e):
            alm_post_errs.append(post_e)
        return out

    def _fixed_3sigma_thr(base_threshold, n_eff, *args, **kwargs):
        norm = kwargs.get("normalized")
        n_len = int(np.asarray(norm).size) if norm is not None else max(1, int(n_eff))
        thr_val = float(base_threshold)
        return thr_val, np.full(n_len, thr_val, dtype=np.float64)

    def _no_warmup(result, x0, *args, **kwargs):
        return result, x0, None

    def _no_gnc(*args, **kwargs):
        return None

    fluid_se_mod.FluidStateEstimator.MIXED_FLOW_FORMULATION = bool(mixed_flow)
    if pipe_smooth_ratio is not None:
        fluid_se_mod.FluidStateEstimator.PIPE_LAW_FLOW_SMOOTH_RATIO = float(pipe_smooth_ratio)
    if tbal_eps_q is not None:
        fluid_se_mod.FluidStateEstimator.TBAL_EPS_Q = float(tbal_eps_q)

    se_math.run_equilibrated_alm_manifold_projection = _wrapped_alm
    fluid_se_mod.run_equilibrated_alm_manifold_projection = _wrapped_alm
    me_se_mod.run_equilibrated_alm_manifold_projection = _wrapped_alm
    se_bdr_engine.run_equilibrated_alm_manifold_projection = _wrapped_alm

    if not use_2d_bdr:
        se_math.compute_adaptive_bad_threshold = _fixed_3sigma_thr
        se_bdr_engine.compute_adaptive_bad_threshold = _fixed_3sigma_thr
        if orig_adapt_fl is not None:
            fluid_se_mod.compute_adaptive_bad_threshold = _fixed_3sigma_thr
        if orig_adapt_me is not None:
            me_se_mod.compute_adaptive_bad_threshold = _fixed_3sigma_thr
        se_bdr_engine.run_initial_robust_warmup_stage = _no_warmup
        if orig_warm_fl is not None:
            fluid_se_mod.run_initial_robust_warmup_stage = _no_warmup
        if orig_warm_me is not None:
            me_se_mod.run_initial_robust_warmup_stage = _no_warmup
        se_bdr_engine.run_general_hetero_dominance_gnc_screen = _no_gnc
        if orig_gnc_fl is not None:
            fluid_se_mod.run_general_hetero_dominance_gnc_screen = _no_gnc
        if orig_gnc_me is not None:
            me_se_mod.run_general_hetero_dominance_gnc_screen = _no_gnc

    try:
        t0 = time.perf_counter()
        se = HybridStateEstimator(e_file=e_p, meas_file=m_p, parameters=params)
        t1 = time.perf_counter()
        res = se.run(remove_bad_data=bdr, verbose=False)
        t2 = time.perf_counter()
        eq_pre = max(alm_pre_errs) if alm_pre_errs else None
        eq_post = alm_post_errs[-1] if alm_post_errs else None
        return eval_run_result(se, res, e_p, m_p, lf_p, cfg, b1, (t1 - t0) * 1000.0, (t2 - t1) * 1000.0, eq_pre=eq_pre, eq_post=eq_post)
    except Exception as exc:
        return {"converged": False, "observable": False, "error": f"{type(exc).__name__}: {exc}", "solve_ms": 0.0, "bdr_tp": 0, "bdr_fp": 0, "accuracy": {}}
    finally:
        fluid_se_mod.FluidStateEstimator.MIXED_FLOW_FORMULATION = orig_mixed
        fluid_se_mod.FluidStateEstimator.PIPE_LAW_FLOW_SMOOTH_RATIO = orig_smooth
        fluid_se_mod.FluidStateEstimator.TBAL_EPS_Q = orig_tbal
        se_math.run_equilibrated_alm_manifold_projection = orig_alm_math
        fluid_se_mod.run_equilibrated_alm_manifold_projection = orig_alm_fl
        me_se_mod.run_equilibrated_alm_manifold_projection = orig_alm_me
        se_bdr_engine.run_equilibrated_alm_manifold_projection = orig_alm_bdr
        se_math.compute_adaptive_bad_threshold = orig_adapt_math
        se_bdr_engine.compute_adaptive_bad_threshold = orig_adapt_bdr
        if orig_adapt_fl is not None:
            fluid_se_mod.compute_adaptive_bad_threshold = orig_adapt_fl
        if orig_adapt_me is not None:
            me_se_mod.compute_adaptive_bad_threshold = orig_adapt_me
        se_bdr_engine.run_initial_robust_warmup_stage = orig_warm_bdr
        if orig_warm_fl is not None:
            fluid_se_mod.run_initial_robust_warmup_stage = orig_warm_fl
        if orig_warm_me is not None:
            me_se_mod.run_initial_robust_warmup_stage = orig_warm_me
        se_bdr_engine.run_general_hetero_dominance_gnc_screen = orig_gnc_bdr
        if orig_gnc_fl is not None:
            fluid_se_mod.run_general_hetero_dominance_gnc_screen = orig_gnc_fl
        if orig_gnc_me is not None:
            me_se_mod.run_general_hetero_dominance_gnc_screen = orig_gnc_me


def run_irls_huber_multi_energy(cat: str, cid: str, sc: str, cfg: str, huber_c: float = 1.345, rounds: int = 4) -> Dict[str, Any]:
    """外部抗差基线 M2：4 阶段迭代重加权最小二乘 Huber M-估计器（c=1.345，同平滑多能模型无硬删除）。"""
    e_p, m_p, lf_p, b1, bdr = resolve_case_paths(cat, cid, sc, cfg)
    params = make_params(bdr_enabled=False, prefilter=True)
    t0 = time.perf_counter()
    se = HybridStateEstimator(e_file=e_p, meas_file=m_p, parameters=params)
    t1 = time.perf_counter()
    res = se.run(remove_bad_data=False, verbose=False)
    if bdr and res is not None:
        raw_lines = m_p.read_text(encoding="utf-8").splitlines()
        orig_rows: List[Tuple[int, List[str], float, int]] = []
        for li, ln in enumerate(raw_lines):
            if ln.startswith("# "):
                ps = ln.split()
                if len(ps) >= 9:
                    orig_rows.append((li, ps, float(ps[6]), int(ps[7])))
        cur_se, cur_res = se, res
        tmp_m = SCRATCH_DIR / f"_tmp_tsg_huber_{cid}_{sc}.meas"
        try:
            for _ir in range(rounds - 1):
                r_by_idx: Dict[int, float] = {}
                m_items = getattr(cur_res, "measurements", None) or getattr(cur_res, "measurement_results", None) or []
                for it_m in m_items:
                    midx = getattr(it_m, "idx", None)
                    rval = getattr(it_m, "residual", None)
                    if midx is not None and rval is not None and math.isfinite(float(rval)):
                        r_by_idx[int(midx)] = float(rval)
                if not r_by_idx:
                    # 从多能/流体底层求解器回退提取残差
                    for attr in ("_fluid_estimator", "_multi_energy_estimator"):
                        sub = getattr(cur_se, attr, None)
                        if sub is None:
                            continue
                        r_vec = getattr(cur_res, "residual", None)
                        m_objs = getattr(sub, "measurements", None)
                        if r_vec is not None and m_objs is not None:
                            r_arr = np.asarray(r_vec, dtype=np.float64).ravel()
                            for k_m, mo in enumerate(m_objs):
                                if k_m < r_arr.size and math.isfinite(float(r_arr[k_m])):
                                    midx = getattr(mo, "idx", None)
                                    if midx is not None:
                                        r_by_idx[int(midx)] = float(r_arr[k_m])
                if not r_by_idx:
                    break
                new_lines = list(raw_lines)
                changed = False
                for li, ps, w0, vld in orig_rows:
                    if vld == 0 or w0 <= 1e-3 or w0 > 1e5:
                        continue
                    midx = int(ps[1])
                    if midx not in r_by_idx:
                        continue
                    u = abs(r_by_idx[midx]) * math.sqrt(w0)
                    if u > huber_c:
                        w_new = max(w0 * (huber_c / u), w0 * 1e-6)
                        ps2 = list(ps)
                        ps2[6] = f"{w_new:.8g}"
                        new_lines[li] = " ".join(ps2)
                        changed = True
                if not changed:
                    break
                tmp_m.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
                cur_se = HybridStateEstimator(e_file=e_p, meas_file=tmp_m, parameters=params)
                cur_res = cur_se.run(remove_bad_data=False, verbose=False)
            se, res = cur_se, cur_res
        finally:
            if tmp_m.exists():
                try:
                    tmp_m.unlink()
                except Exception:
                    pass
    t2 = time.perf_counter()
    return eval_run_result(se, res, e_p, m_p, lf_p, cfg, b1, (t1 - t0) * 1000.0, (t2 - t1) * 1000.0)


def summarize_231_non_elec() -> Dict[str, Any]:
    """Part 1: 从全量串行 JSONL 提取纯 8 大非电与多能耦合类别（231 模型 / 5,082 严格平启动工况）的完整统计。"""
    rows = [json.loads(l) for l in RAW_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
    ne = [r for r in rows if r.get("category") in NON_ELEC_CATS]

    def _agg(sub: List[Dict[str, Any]]) -> Dict[str, Any]:
        ms = [float(r["solve_ms"]) for r in sub if r.get("solve_ms") is not None]
        conv = sum(1 for r in sub if r.get("converged"))
        obs = sum(1 for r in sub if r.get("observable"))
        jd2 = sum(1 for r in sub if (r.get("jdof") or 0.0) > 2.0)
        gt = sum(int(r.get("true_bad_count") or 0) for r in sub if r.get("bdr_enabled"))
        tp = sum(int(r.get("bdr_tp") or 0) for r in sub if r.get("bdr_enabled"))
        fp = sum(int(r.get("bdr_fp") or 0) for r in sub if r.get("bdr_enabled"))
        ptp = sum(int(r.get("prefilter_tp") or 0) for r in sub if r.get("bdr_enabled"))
        inv = sum(int(r.get("prefilter_invalid_flag") or 0) for r in sub if r.get("bdr_enabled"))
        tot_it = sum(int(r.get("total_iterations") or r.get("iterations") or 0) for r in sub)
        fp20 = sum(1 for r in sub if int(r.get("bdr_fp") or 0) >= 20)
        prec = 100.0 * tp / max(1, tp + fp) if (tp + fp) > 0 else 0.0
        rec = 100.0 * tp / max(1, gt) if gt > 0 else 0.0
        f1 = 2.0 * prec * rec / max(1e-9, prec + rec) if (prec + rec) > 0 else 0.0
        return {
            "models": len(set((r["category"], r["case_id"]) for r in sub)),
            "runs": len(sub),
            "conv": conv,
            "obs": obs,
            "jdof_gt2": jd2,
            "total_iter": tot_it,
            "sum_solve_s": round(sum(ms) / 1000.0, 2),
            "med_ms": round(float(np.median(ms)), 1) if ms else 0.0,
            "p95_ms": round(float(np.percentile(ms, 95)), 1) if ms else 0.0,
            "gt_bad": gt,
            "prefilter_tp": ptp,
            "invalid_screened": inv,
            "bdr_tp": tp,
            "bdr_fp": fp,
            "prec_pct": round(prec, 2),
            "recall_pct": round(rec, 2),
            "f1_pct": round(f1, 2),
            "fp_ge20": fp20,
        }

    # 按 8 大类
    by_cat = {}
    for cat in NON_ELEC_CATS:
        sub = [r for r in ne if r["category"] == cat]
        agg = _agg(sub)
        nodes = [int(r.get("total_nodes") or 0) for r in sub if r.get("total_nodes")]
        states = [int(r.get("state_count") or 0) for r in sub if r.get("state_count")]
        agg["min_nodes"] = min(nodes) if nodes else 0
        agg["max_nodes"] = max(nodes) if nodes else 0
        agg["max_states"] = max(states) if states else 0
        by_cat[cat] = agg

    # 按 10 配置
    cfg_order = [
        "base_meas_1", "base_meas_2", "base_meas_3", "base_meas_4", "base_meas_5", "base_meas_6",
        "ext_meas_1", "ext_meas_2", "ext_meas_3", "ext_meas_4",
    ]
    by_cfg = {}
    for c in cfg_order:
        sub = [r for r in ne if r.get("config") == c]
        agg = _agg(sub)
        # 收集压力 MAE 中位数（跨全部流体载体归一化气压/水压/热压/氢压）
        p_maes = []
        t_maes = []
        for r in sub:
            acc = r.get("accuracy") or {}
            for k in ("gas_p_mae_bar", "water_p_mae_bar", "heat_p_mae_bar", "h2_p_mae_bar"):
                if acc.get(k) is not None:
                    p_maes.append(float(acc[k]))
            if acc.get("heat_ts_mae_c") is not None:
                t_maes.append(float(acc["heat_ts_mae_c"]))
        agg["med_p_mae_bar"] = round(float(np.median(p_maes)), 5) if p_maes else None
        agg["med_ts_mae_c"] = round(float(np.median(t_maes)), 4) if t_maes else None
        by_cfg[c] = agg

    # 按 5 场景
    sc_order = ["base", "sc1_heavy_load", "sc2_light_reverse", "sc3_n1_contingency", "sc4_boundary_shift"]
    by_sc = {sc: _agg([r for r in ne if r.get("scenario") == sc]) for sc in sc_order}

    # 按物理载体精准 MAE 分布（仅在 231 个非电/多能模型内统计）
    acc_keys = [
        "gas_p_mae_bar", "heat_p_mae_bar", "heat_ts_mae_c", "heat_tr_mae_c",
        "h2_p_mae_bar", "steam_p_mae_mpa", "steam_h_mae_kjkg", "water_p_mae_bar",
        "ac_v_mae_pu", "ac_ang_mae_deg",
    ]
    carrier_acc = {}
    for k in acc_keys:
        vals = [float(r["accuracy"][k]) for r in ne if (r.get("accuracy") or {}).get(k) is not None and math.isfinite(float(r["accuracy"][k]))]
        if vals:
            carrier_acc[k] = {
                "n": len(vals),
                "med": round(float(np.median(vals)), 6),
                "p95": round(float(np.percentile(vals, 95)), 6),
            }

    return {
        "overall": _agg(ne),
        "by_category": by_cat,
        "by_config": by_cfg,
        "by_scenario": by_sc,
        "carrier_accuracy": carrier_acc,
    }


def profile_large_multi_energy_systems() -> List[Dict[str, Any]]:
    """Part 5: 抓取 8 个代表性大型流体与多能耦合系统的真实稀疏矩阵非零元 nnz(H), nnz(G_up) 与耗时拆解。"""
    targets = [
        ("water_net", "w_57460", "sc1_heavy_load", "ext_meas_4"),
        ("water_net", "bwsn_net2_12527", "sc1_heavy_load", "ext_meas_4"),
        ("gas_net", "scigrid_gas_eu_full", "sc1_heavy_load", "ext_meas_4"),
        ("hydrogen_net", "h2_scigrid_eu_ehb", "sc1_heavy_load", "ext_meas_4"),
        ("ies_egh", "egh_e500_g582_h931_2013", "sc1_heavy_load", "ext_meas_4"),
        ("ies_eh_ehh", "ies_ieee118_g134_h2kernnetz_dhs300", "sc1_heavy_load", "ext_meas_4"),
        ("ies_water", "ew_activsg500_ky4_1464", "sc1_heavy_load", "ext_meas_4"),
        ("steam_net", "steam_dhn_931", "sc1_heavy_load", "ext_meas_4"),
    ]
    out_list: List[Dict[str, Any]] = []
    for cat, cid, sc, cfg in targets:
        e_p, m_p, lf_p, b1, bdr = resolve_case_paths(cat, cid, sc, cfg)
        params = make_params(bdr, prefilter=True)
        t0 = time.perf_counter()
        se = HybridStateEstimator(e_file=e_p, meas_file=m_p, parameters=params)
        t1 = time.perf_counter()
        res = se.run(remove_bad_data=bdr, verbose=False)
        t2 = time.perf_counter()

        nnz_h = 0
        nnz_g_up = 0
        n_states = 0
        n_meas = 0
        sub = getattr(se, "_multi_energy_estimator", None) or getattr(se, "_fluid_estimator", None)
        H = None
        for obj in (res, sub, se):
            if obj is None:
                continue
            for attr in ("jacobian", "H", "_last_H", "_last_jacobian"):
                cand = getattr(obj, attr, None)
                if cand is not None and issparse(cand) and cand.shape[1] > 0:
                    H = cand
                    break
            if H is not None:
                break
        if H is None and sub is not None and hasattr(sub, "_evaluate_jacobian"):
            x_est = getattr(res, "state", None)
            if x_est is None:
                x_est = getattr(sub, "_last_state", None)
            if x_est is not None:
                try:
                    H = sub._evaluate_jacobian(np.asarray(x_est, dtype=np.float64))
                except Exception:
                    H = None
        if H is not None and issparse(H):
            H_csc = H.tocsc()
            n_meas, n_states = int(H_csc.shape[0]), int(H_csc.shape[1])
            nnz_h = int(H_csc.nnz)
            # 计算上三角正规方程非零元数 nnz(triu(H^T H))
            G = (H_csc.T @ H_csc).tocsc()
            nnz_g_up = int((G.nnz + n_states) // 2)
        else:
            obs = ev._extract_observability_summary(se, res)
            n_states = int(obs.get("state_count", 0) or 0)
            n_meas = len(getattr(sub, "measurements", []) or [])

        rec = {
            "category": cat,
            "case_id": cid,
            "scenario": sc,
            "config": cfg,
            "states": n_states,
            "meas": n_meas,
            "nnz_H": nnz_h,
            "nnz_G_up": nnz_g_up,
            "nnz_per_state": round(nnz_g_up / max(1, n_states), 2),
            "init_s": round(t1 - t0, 3),
            "solve_s": round(t2 - t1, 3),
        }
        out_list.append(rec)
        print(f"  [Profile] {cid}: n={n_states}, m={n_meas}, nnz(H)={nnz_h}, nnz(G_up)={nnz_g_up}, init={rec['init_s']}s, solve={rec['solve_s']}s", flush=True)
    return out_list


def main() -> None:
    payload: Dict[str, Any] = {}
    t_start = time.perf_counter()

    print("=== [Part 1] Extracting 231 Non-Electric & Multi-Energy Models (5,082 runs) ===", flush=True)
    payload["part1_231_summary"] = summarize_231_non_elec()
    ov = payload["part1_231_summary"]["overall"]
    print(f"  Overall 8 classes: models={ov['models']}, runs={ov['runs']}, conv={ov['conv']}/{ov['runs']}, obs={ov['obs']}/{ov['runs']}, TP:FP={ov['bdr_tp']}:{ov['bdr_fp']} (Prec={ov['prec_pct']}%, Rec={ov['recall_pct']}%, F1={ov['f1_pct']}%)", flush=True)
    save_json(payload)

    print("\n=== [Part 2 & 3] External Baselines (M1-M4) & 4-Stage Ablation (A0-A3) on 10 Cross-Carrier Systems ===", flush=True)
    baselines: List[Dict[str, Any]] = []
    ablation_stages = {
        "A0_Nodal_3Sigma_NoALM": {"mixed_flow": False, "enable_alm": False, "use_2d_bdr": False},
        "A1_Plus_MixedManifold": {"mixed_flow": True, "enable_alm": False, "use_2d_bdr": False},
        "A2_Plus_EquilSPD_ALM": {"mixed_flow": True, "enable_alm": True, "use_2d_bdr": False},
        "A3_Plus_2D_FWER_Full": {"mixed_flow": True, "enable_alm": True, "use_2d_bdr": True},
    }
    ablation_rows: Dict[str, List[Dict[str, Any]]] = {k: [] for k in ablation_stages}

    for cat, cid, sc, cfg, pkey in CROSS_CARRIER_CASES:
        print(f"  -- Case: {cat}/{cid} [{sc}/{cfg}] --", flush=True)
        # A0 / M1_noALM
        r_a0 = run_configured_case(cat, cid, sc, cfg, mixed_flow=False, enable_alm=False, use_2d_bdr=False)
        # M1: Pure-Potential Nodal WLS + Global 3σ LNR (ALM on, Mixed off, 2D off)
        r_m1 = run_configured_case(cat, cid, sc, cfg, mixed_flow=False, enable_alm=True, use_2d_bdr=False)
        # M2: IRLS-Huber (4-stage)
        r_m2 = run_irls_huber_multi_energy(cat, cid, sc, cfg, huber_c=1.345, rounds=4)
        # A1: +MixedManifold (ALM off, 2D off)
        r_a1 = run_configured_case(cat, cid, sc, cfg, mixed_flow=True, enable_alm=False, use_2d_bdr=False)
        # A2 / M3: +EquilSPD_ALM (Mixed on, ALM on, 2D off -> Single-Scale 3σ LNR on Mixed Smooth Model)
        r_m3 = run_configured_case(cat, cid, sc, cfg, mixed_flow=True, enable_alm=True, use_2d_bdr=False)
        # A3 / M4: Proposed Full
        r_m4 = run_configured_case(cat, cid, sc, cfg, mixed_flow=True, enable_alm=True, use_2d_bdr=True)

        ablation_rows["A0_Nodal_3Sigma_NoALM"].append({"case_id": cid, "category": cat, "primary_key": pkey, **r_a0})
        ablation_rows["A1_Plus_MixedManifold"].append({"case_id": cid, "category": cat, "primary_key": pkey, **r_a1})
        ablation_rows["A2_Plus_EquilSPD_ALM"].append({"case_id": cid, "category": cat, "primary_key": pkey, **r_m3})
        ablation_rows["A3_Plus_2D_FWER_Full"].append({"case_id": cid, "category": cat, "primary_key": pkey, **r_m4})

        baselines.append({
            "category": cat,
            "case_id": cid,
            "scenario": sc,
            "config": cfg,
            "primary_key": pkey,
            "M1_Nodal_3Sigma": r_m1,
            "M2_IRLS_Huber": r_m2,
            "M3_Mixed_3Sigma": r_m3,
            "M4_Proposed": r_m4,
        })
        def _fmt(r):
            mae = (r.get("accuracy") or {}).get(pkey)
            return f"conv={int(r.get('converged', False))} tp:fp={r.get('bdr_tp',0)}:{r.get('bdr_fp',0)} eq={r.get('eq_err_post')} mae={mae} t={round((r.get('solve_ms') or 0)/1000,2)}s"
        print(f"     A0={_fmt(r_a0)}", flush=True)
        print(f"     M1={_fmt(r_m1)}", flush=True)
        print(f"     M2={_fmt(r_m2)}", flush=True)
        print(f"     M3={_fmt(r_m3)}", flush=True)
        print(f"     M4={_fmt(r_m4)}", flush=True)
        payload["part2_external_baselines"] = baselines
        payload["part3_ablation_4stage"] = ablation_rows
        save_json(payload)

    print("\n=== [Part 4] Physical Parameter Sensitivity Sweeps ===", flush=True)
    smooth_cases = [
        ("gas_net", "gaslib_4197", "sc1_heavy_load", "ext_meas_4", "gas_p_mae_bar"),
        ("heat_net", "dhn_3g_ml_931", "sc1_heavy_load", "ext_meas_4", "heat_ts_mae_c"),
        ("steam_net", "steam_dhn_931", "sc1_heavy_load", "ext_meas_4", "steam_h_mae_kjkg"),
        ("ies_egh", "egh_e500_g582_h931_2013", "sc1_heavy_load", "ext_meas_4", "heat_ts_mae_c"),
    ]
    smooth_sweep = []
    for ratio in (1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3):
        recs = []
        for cat, cid, sc, cfg, pkey in smooth_cases:
            r = run_configured_case(cat, cid, sc, cfg, pipe_smooth_ratio=ratio)
            recs.append({
                "case_id": cid, "converged": r["converged"], "total_iter": r.get("total_iterations", 0),
                "tp": r.get("bdr_tp", 0), "fp": r.get("bdr_fp", 0),
                "primary_mae": (r.get("accuracy") or {}).get(pkey), "solve_s": round((r.get("solve_ms") or 0)/1000.0, 3),
            })
        smooth_sweep.append({"pipe_smooth_ratio": ratio, "cases": recs})
        print(f"  [Sens-PipeRatio={ratio:.0e}] conv={sum(x['converged'] for x in recs)}/4, sum_tp={sum(x['tp'] for x in recs)}, sum_fp={sum(x['fp'] for x in recs)}, sum_it={sum(x['total_iter'] for x in recs)}", flush=True)

    tbal_cases = [
        ("heat_net", "dhn_3g_ml_931", "sc1_heavy_load", "ext_meas_4", "heat_ts_mae_c"),
        ("heat_net", "dhn_5g_mm_221", "sc3_n1_contingency", "ext_meas_4", "heat_ts_mae_c"),
        ("steam_net", "steam_dhn_931", "sc1_heavy_load", "ext_meas_4", "steam_h_mae_kjkg"),
    ]
    tbal_sweep = []
    for eps_q in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2):
        recs = []
        for cat, cid, sc, cfg, pkey in tbal_cases:
            r = run_configured_case(cat, cid, sc, cfg, tbal_eps_q=eps_q)
            recs.append({
                "case_id": cid, "converged": r["converged"], "total_iter": r.get("total_iterations", 0),
                "tp": r.get("bdr_tp", 0), "fp": r.get("bdr_fp", 0),
                "primary_mae": (r.get("accuracy") or {}).get(pkey), "solve_s": round((r.get("solve_ms") or 0)/1000.0, 3),
            })
        tbal_sweep.append({"tbal_eps_q": eps_q, "cases": recs})
        print(f"  [Sens-TbalEpsQ={eps_q:.0e}] conv={sum(x['converged'] for x in recs)}/3, sum_tp={sum(x['tp'] for x in recs)}, sum_fp={sum(x['fp'] for x in recs)}, sum_it={sum(x['total_iter'] for x in recs)}", flush=True)

    payload["part4_sensitivity"] = {"pipe_smooth_ratio_sweep": smooth_sweep, "tbal_eps_q_sweep": tbal_sweep}
    save_json(payload)

    print("\n=== [Part 5] Large Multi-Energy Sparse Matrix Profile ===", flush=True)
    payload["part5_sparse_profile"] = profile_large_multi_energy_systems()
    save_json(payload)
    print(f"\nALL TSG REVISION EXPERIMENTS DONE in {time.perf_counter() - t_start:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
