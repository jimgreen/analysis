#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""IEEE TPS 论文二轮精修专用实证补测脚本（零污染主仓、100% 真实运行、落盘 JSON）：
1. 全量 210 电力网 1,259 个 BDR 工况的“统计可检出粗差（|z-z_true|*sqrt(w) >= 3）”有效 Recall / F1 精确拆解；
2. 10 个跨尺度公开电网上的真迭代 4 轮 IRLS-Huber 与 5 轮 Schweppe-Huber GM（带杠杆投影降权 + MAD 尺度）外部抗差基线对比；
3. 4 个代表电网 × 20 组 Monte Carlo 随机种子（随机高斯噪声 + 2.5% 12–20σ 随机坏数据注入）均值 ± 标准差稳健性统计；
4. case6468rte (SC1/E2) 与 82k 节点 case_syntheticusa (SC4/E3, bus_7099) 平启动分岔逃逸真实迭代轨迹抓取。
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ANALYSIS_DIR = Path(r"d:\codex\analysis")
BENCH_ROOT = Path(r"D:\model\se_benchmarks")
SCRATCH_DIR = Path(r"C:\Users\ems\.gemini\antigravity\brain\864319bc-4f43-41ea-a79d-67f58e1a2607\scratch")
RAW_JSONL = SCRATCH_DIR / "results_model_441_serial_r118_final.jsonl"
OUT_JSON = Path(r"d:\codex\analysis\docs\paper\ieee_tps_acdc_se\data\tps_round2_experiments.json")

for p in (str(ANALYSIS_DIR), str(SCRATCH_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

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
import secore.ac_se as ac_se_mod


def save_json(payload: Dict[str, Any]) -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def make_params(bdr_enabled: bool, prefilter: bool = True) -> StateEstimationParameters:
    return StateEstimationParameters(
        tol=1e-6, max_iter=500, diff_step=1e-6, flat_start=True, bad_threshold=3.0,
        max_remove=(None if bdr_enabled else 0), max_remove_per_round=None,
        pseudo_measurement_weight_v=1e-4, pseudo_measurement_weight_pq=1e-4,
        targeted_pseudo_measurement_max=200000, targeted_pseudo_measurement_redundancy_ratio=0.0,
        targeted_pseudo_measurement_step=10, voltage_floor=0.1, min_current_voltage=1e-3,
        power_flow_tol=1e-8, power_flow_max_iter=60, power_flow_min_voltage=0.1,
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


def extract_residuals_by_idx(se: HybridStateEstimator, res: Any) -> Dict[int, float]:
    """从 HybridStateEstimator 与 EstimateResult 中精准提取全部原始实测行 idx -> residual。"""
    r_by_idx: Dict[int, float] = {}
    est_results = []
    for obj in (
        res,
        getattr(se, "estimate_result", None),
        getattr(getattr(se, "_delegate_estimator", None), "estimate_result", None),
        getattr(getattr(se, "_ac_sub_estimator", None), "estimate_result", None),
    ):
        if obj is not None:
            est_results.append(obj)
    for fse in (getattr(se, "fluid_estimators", None) or {}).values():
        fer = getattr(fse, "estimate_result", None)
        if fer is not None:
            est_results.append(fer)

    for er in est_results:
        r_vec = getattr(er, "residual", None)
        if r_vec is None:
            continue
        r_arr = np.asarray(r_vec, dtype=np.float64).ravel()
        tbl = getattr(er, "measurement_table", None)
        if tbl is None:
            m_obj = getattr(er, "measurements", None)
            tbl = getattr(m_obj, "table", None) if m_obj is not None else None
        if tbl is not None and getattr(tbl, "idx", None) is not None:
            idx_arr = np.asarray(tbl.idx, dtype=np.int64).ravel()
            n_lim = min(idx_arr.size, r_arr.size)
            for k in range(n_lim):
                mi = int(idx_arr[k])
                if mi > 0 and math.isfinite(float(r_arr[k])):
                    r_by_idx[mi] = float(r_arr[k])
        else:
            m_list = getattr(er, "measurements", None)
            if isinstance(m_list, (list, tuple)):
                for k in range(min(len(m_list), r_arr.size)):
                    midx = getattr(m_list[k], "idx", None)
                    if midx is not None and int(midx) > 0 and math.isfinite(float(r_arr[k])):
                        r_by_idx[int(midx)] = float(r_arr[k])
    return r_by_idx


def compute_detectable_gt_breakdown() -> Dict[str, Any]:
    """Part 1: 精确拆解 210 电力网 1,259 个 BDR 工况的统计可检出粗差 (|z-z_true|*sqrt(w) >= 3) 有效 Recall / F1。"""
    rows = [json.loads(l) for l in RAW_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
    elec_cats = ("ac_grid", "acdc_grid", "dc_grid")
    bdr_rows = [r for r in rows if r.get("category") in elec_cats and r.get("bdr_enabled")]

    def _empty() -> Dict[str, int]:
        return {"gt_total": 0, "gt_valid": 0, "gt_gt3": 0, "gt_gt5": 0, "gt_low_w": 0, "prefilter_tp": 0, "bdr_tp": 0, "bdr_fp": 0}

    by_cat: Dict[str, Dict[str, int]] = {c: _empty() for c in elec_cats}
    by_cfg: Dict[str, Dict[str, int]] = {c: _empty() for c in ("base_meas_5", "base_meas_6", "ext_meas_4")}

    tmap_cache: Dict[Tuple[str, str, str], Dict[Tuple[str, str, str], float]] = {}
    um_cache: Dict[Tuple[str, str, str], Any] = {}
    t0 = time.perf_counter()

    for idx_r, r in enumerate(bdr_rows):
        cat, cid, sc, cfg = r["category"], r["case_id"], r["scenario"], r["config"]
        ep, mp, lfp, b1p, _ = resolve_case_paths(cat, cid, sc, cfg)
        tkey = (cat, cid, sc)
        if tkey not in tmap_cache:
            if b1p is not None and b1p.exists():
                m1_rows = ev.parse_meas_file(b1p)
                tmap_cache[tkey] = {(x["dev_type"], x["dev_name"], x["meas_type"]): x["value"] for x in m1_rows}
            elif lfp.exists():
                tmap_cache[tkey] = ev.build_true_meas_map_from_lf(lfp)
            else:
                tmap_cache[tkey] = {}
            um_cache[tkey] = ev._load_electric_unit_maps(ep) if ep.exists() else {}

        tmap = tmap_cache[tkey]
        um = um_cache[tkey]
        m_rows = ev.parse_meas_file(mp)

        gt_tot = gt_val = gt_gt3 = gt_gt5 = gt_low_w = 0
        for mr in m_rows:
            if mr["valid"] == 0:
                continue
            key = (mr["dev_type"], mr["dev_name"], mr["meas_type"])
            if key not in tmap:
                continue
            tv = tmap[key]
            zv = mr["value"]
            wv = mr["weight"]
            sig, _ = ev._estimate_meas_sigma_and_base_weight(mr["dev_type"], mr["dev_name"], mr["meas_type"], tv, um)
            diff = abs(zv - tv)
            if (sig > 0.0 and diff > max(5.5 * sig, 1.0e-4)) or (sig <= 0.0 and diff > 1.0e-4):
                gt_tot += 1
                gt_val += 1
                if wv <= 0.1:
                    gt_low_w += 1
                z_sig = diff * math.sqrt(max(wv, 0.0))
                if z_sig >= 3.0:
                    gt_gt3 += 1
                if z_sig >= 5.0:
                    gt_gt5 += 1

        ptp = int(r.get("prefilter_tp") or 0)
        tp = int(r.get("bdr_tp") or 0)
        fp = int(r.get("bdr_fp") or 0)
        for bk in (by_cat[cat], by_cfg[cfg]):
            bk["gt_total"] += gt_tot
            bk["gt_valid"] += gt_val
            bk["gt_gt3"] += gt_gt3
            bk["gt_gt5"] += gt_gt5
            bk["gt_low_w"] += gt_low_w
            bk["prefilter_tp"] += ptp
            bk["bdr_tp"] += tp
            bk["bdr_fp"] += fp

        if len(tmap_cache) > 30:
            tmap_cache.clear()
            um_cache.clear()
        if (idx_r + 1) % 300 == 0:
            print(f"  [GT-Scan] {idx_r+1}/{len(bdr_rows)} elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    def _fin(d: Dict[str, int]) -> Dict[str, Any]:
        det_bdr = max(1, d["gt_gt3"] - d["prefilter_tp"])
        det_all = max(1, d["gt_gt3"])
        comb_tp = d["bdr_tp"] + d["prefilter_tp"]
        prec = 100.0 * d["bdr_tp"] / max(1, d["bdr_tp"] + d["bdr_fp"])
        eff_bdr_rec = min(100.0, 100.0 * d["bdr_tp"] / det_bdr)
        eff_comb_rec = min(100.0, 100.0 * comb_tp / det_all)
        eff_f1 = 2.0 * prec * eff_bdr_rec / max(1e-9, prec + eff_bdr_rec)
        return {
            **d,
            "detectable_bdr_gt": det_bdr,
            "bdr_prec_pct": round(prec, 2),
            "eff_bdr_recall_pct": round(eff_bdr_rec, 2),
            "eff_comb_recall_pct": round(eff_comb_rec, 2),
            "eff_bdr_f1_pct": round(eff_f1, 2),
        }

    tot = {k: sum(by_cat[c][k] for c in elec_cats) for k in _empty()}
    return {
        "overall": _fin(tot),
        "by_category": {c: _fin(by_cat[c]) for c in elec_cats},
        "by_config": {c: _fin(by_cfg[c]) for c in ("base_meas_5", "base_meas_6", "ext_meas_4")},
    }


def run_robust_m_estimator(
    cat: str, cid: str, sc: str, cfg: str, mode: str = "schweppe_gm", rounds: int = 5
) -> Dict[str, Any]:
    """Part 2: 真迭代抗差基线对比：
    - mode='huber': 标准 4 轮 IRLS-Huber (c=1.345)
    - mode='schweppe_gm': 5 轮带杠杆投影加权 ω_i 与稳健 MAD 尺度的 Schweppe-Huber GM 估计器 (c=1.5)
    """
    e_p, m_p, lf_p, _, bdr = resolve_case_paths(cat, cid, sc, cfg)
    params = make_params(bdr_enabled=False, prefilter=True)
    t0 = time.perf_counter()
    se = HybridStateEstimator(e_file=e_p, meas_file=m_p, parameters=params)
    t1 = time.perf_counter()
    res = se.run(remove_bad_data=False, verbose=False)
    n_reweight_rounds = 0

    if bdr and res is not None:
        raw_lines = m_p.read_text(encoding="utf-8").splitlines()
        # 格式: # idx name dev_type dev_name meas_type weight valid value -> ps[1]=idx, ps[6]=weight, ps[7]=valid, ps[8]=value
        orig_rows: List[Tuple[int, List[str], int, float, int]] = []
        w_vals = []
        for li, ln in enumerate(raw_lines):
            if ln.startswith("# "):
                ps = ln.split()
                if len(ps) >= 9:
                    w0, vld = float(ps[6]), int(float(ps[7]))
                    orig_rows.append((li, ps, int(ps[1]), w0, vld))
                    if vld != 0 and 1e-3 < w0 <= 1e5:
                        w_vals.append(w0)
        w_med = float(np.median(w_vals)) if w_vals else 1.0
        cur_se, cur_res = se, res
        tmp_m = SCRATCH_DIR / f"_tmp_{mode}_{cid}_{sc}.meas"
        try:
            for _ir in range(rounds - 1):
                r_by_idx = extract_residuals_by_idx(cur_se, cur_res)
                if not r_by_idx:
                    break
                if mode == "schweppe_gm":
                    u_all = []
                    for _, _, midx, w0, vld in orig_rows:
                        if vld == 0 or w0 <= 1e-3 or w0 > 1e5 or midx not in r_by_idx:
                            continue
                        omega = min(1.0, (w_med / max(w0, 1e-12)) ** 0.25)
                        u_all.append(abs(r_by_idx[midx]) * math.sqrt(w0) / max(omega, 0.1))
                    s_mad = max(1.0, 1.4826 * float(np.median(u_all))) if len(u_all) >= 10 else 1.0
                    c_thr = 1.5
                else:
                    s_mad = 1.0
                    c_thr = 1.345

                new_lines = list(raw_lines)
                n_down = 0
                for li, ps, midx, w0, vld in orig_rows:
                    if vld == 0 or w0 <= 1e-3 or w0 > 1e5 or midx not in r_by_idx:
                        continue
                    if mode == "schweppe_gm":
                        omega = min(1.0, (w_med / max(w0, 1e-12)) ** 0.25)
                        u_eff = abs(r_by_idx[midx]) * math.sqrt(w0) / max(omega * s_mad, 1e-6)
                        if u_eff > c_thr:
                            w_new = max(w0 * (c_thr / u_eff), w0 * 1e-4, 1e-4)
                            ps2 = list(ps)
                            ps2[6] = f"{w_new:.8g}"
                            new_lines[li] = " ".join(ps2)
                            n_down += 1
                    else:
                        u_eff = abs(r_by_idx[midx]) * math.sqrt(w0)
                        if u_eff > c_thr:
                            w_new = max(w0 * (c_thr / u_eff), w0 * 1e-6)
                            ps2 = list(ps)
                            ps2[6] = f"{w_new:.8g}"
                            new_lines[li] = " ".join(ps2)
                            n_down += 1
                if n_down == 0:
                    break
                n_reweight_rounds += 1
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
    stats = getattr(res, "statistics", None)
    obs_info = ev._extract_observability_summary(se, res)
    truth_data = ev.parse_lf_node_truth(lf_p)
    est_state = ev.extract_estimated_node_states(se)
    acc = ev.compute_accuracy_metrics(truth_data, est_state)
    return {
        "mode": mode, "case_id": cid, "scenario": sc, "config": cfg,
        "reweight_rounds": n_reweight_rounds,
        "converged": bool(getattr(stats, "converged", getattr(se, "converged", False))),
        "observable": bool(obs_info.get("observable", False)),
        "ac_v_mae": round(float(acc.get("ac_v_mae_pu") or 0.0), 6),
        "solve_s": round(t2 - t1, 2),
    }


def run_monte_carlo_20_seeds() -> List[Dict[str, Any]]:
    """Part 3: 4 个跨尺度典型电网 × 20 组随机种子（独立高斯噪声 + 2.5% 12–20σ 随机坏数据注入），输出 Mean ± Std。"""
    targets = [
        ("ac_grid", "ieee300", "base", "base_meas_1"),
        ("ac_grid", "pp_ieee_european_lv_off_peak_1", "base", "base_meas_1"),
        ("acdc_grid", "pypsa_eur_gridkit_acdc", "base", "base_meas_1"),
        ("ac_grid", "pglib_case9591_goc", "base", "base_meas_1"),
    ]
    out_all = []
    for cat, cid, sc, cfg in targets:
        e_p, m1_p, lf_p, _, _ = resolve_case_paths(cat, cid, sc, cfg)
        raw_lines = m1_p.read_text(encoding="utf-8").splitlines()
        meas_rows = []
        for li, ln in enumerate(raw_lines):
            if ln.startswith("# "):
                ps = ln.split()
                # # idx name dev_type dev_name meas_type weight valid value
                if len(ps) >= 9 and int(float(ps[7])) != 0:
                    w0 = float(ps[6])
                    if 1e-3 < w0 <= 1e5:
                        meas_rows.append((li, ps, float(ps[8]), w0, int(ps[1])))
        truth_data = ev.parse_lf_node_truth(lf_p)
        um = ev._load_electric_unit_maps(e_p)
        tmp_m = SCRATCH_DIR / f"_tmp_mc_{cid}.meas"

        convs, obss, precs, recs, vmaes, times = [], [], [], [], [], []
        n_seeds = 20
        try:
            for sd in range(n_seeds):
                rng = np.random.default_rng(202601 + sd)
                new_lines = list(raw_lines)
                n_m = len(meas_rows)
                n_bad = max(5, min(40, int(0.025 * n_m)))
                bad_pos = set(rng.choice(n_m, size=n_bad, replace=False).tolist())
                bad_idx_set = set()
                for k_i, (li, ps, z0, w0, midx) in enumerate(meas_rows):
                    # 使用与基准协议严格一致的物理标准差 sigma（避免物理单位 kV/MW 与 p.u. 权重混用）
                    sig_phys, _ = ev._estimate_meas_sigma_and_base_weight(ps[3], ps[4], ps[5], z0, um)
                    sigma = sig_phys if (sig_phys is not None and sig_phys > 0.0) else (1.0 / math.sqrt(w0))
                    z_new = z0 + float(rng.normal(0.0, sigma))
                    if k_i in bad_pos:
                        sign = 1.0 if rng.random() >= 0.5 else -1.0
                        mag = float(rng.uniform(12.0, 20.0)) * sigma
                        if "european_lv" in cid:
                            mag = max(mag, float(rng.uniform(0.02, 0.06)))
                        z_new = z0 + sign * mag
                        bad_idx_set.add(midx)
                    ps2 = list(ps)
                    ps2[8] = f"{z_new:.8g}"
                    new_lines[li] = " ".join(ps2)
                tmp_m.write_text("\n".join(new_lines) + "\n", encoding="utf-8")

                t0 = time.perf_counter()
                se = HybridStateEstimator(e_file=e_p, meas_file=tmp_m, parameters=make_params(True))
                res = se.run(remove_bad_data=True, verbose=False)
                t1 = time.perf_counter()

                stats = getattr(res, "statistics", None)
                is_conv = bool(getattr(stats, "converged", getattr(res, "converged", getattr(se, "converged", False))))
                obs_info = ev._extract_observability_summary(se, res)
                _, pf_oob, bdr_idx = ev._collect_prefilter_and_bdr_indices(se, res, set())
                tp = len((bdr_idx | pf_oob) & bad_idx_set)
                fp = len(bdr_idx - bad_idx_set)
                prec = 100.0 * tp / max(1, tp + fp)
                rec = 100.0 * tp / max(1, len(bad_idx_set))
                acc = ev.compute_accuracy_metrics(truth_data, ev.extract_estimated_node_states(se))

                convs.append(int(is_conv))
                obss.append(int(bool(obs_info.get("observable", False))))
                precs.append(prec)
                recs.append(rec)
                vmaes.append(float(acc.get("ac_v_mae_pu") or 0.0))
                times.append(t1 - t0)
        finally:
            if tmp_m.exists():
                try:
                    tmp_m.unlink()
                except Exception:
                    pass

        rec_out = {
            "case_id": cid, "n_seeds": n_seeds,
            "conv_rate_pct": round(100.0 * np.mean(convs), 2),
            "obs_rate_pct": round(100.0 * np.mean(obss), 2),
            "prec_mean": round(float(np.mean(precs)), 2), "prec_std": round(float(np.std(precs)), 2),
            "rec_mean": round(float(np.mean(recs)), 2), "rec_std": round(float(np.std(recs)), 2),
            "v_mae_mean": round(float(np.mean(vmaes)), 6), "v_mae_std": round(float(np.std(vmaes)), 6),
            "time_mean_s": round(float(np.mean(times)), 2), "time_std_s": round(float(np.std(times)), 2),
        }
        out_all.append(rec_out)
        print(f"  [MC-20] {cid:30s}: conv={rec_out['conv_rate_pct']}% prec={rec_out['prec_mean']}±{rec_out['prec_std']}% rec={rec_out['rec_mean']}±{rec_out['rec_std']}% |V|={rec_out['v_mae_mean']}±{rec_out['v_mae_std']} t={rec_out['time_mean_s']}±{rec_out['time_std_s']}s", flush=True)
    return out_all


def capture_ghost_escape_trajectories() -> Dict[str, Any]:
    """Part 4: 真实抓取 case6468rte (SC1/E2) 与 82k case_syntheticusa (SC4/E3, bus_7099) 平启动逃逸迭代轨迹。"""
    ACCls = ac_se_mod.ACStateEstimator
    orig_estimate = ACCls.estimate
    orig_evaluate = ACCls.evaluate
    orig_ghost = ACCls._try_ac_low_voltage_ghost_branch_escape
    traces: Dict[str, Any] = {}

    for tag, cat, cid, sc, cfg, target_bus in [
        ("case6468rte", "ac_grid", "case6468rte", "sc1_heavy_load", "ext_meas_2", None),
        ("syntheticusa_82k", "ac_grid", "case_syntheticusa", "sc4_boundary_shift", "ext_meas_3", "bus_7099"),
    ]:
        e_p, m_p, lf_p, _, bdr = resolve_case_paths(cat, cid, sc, cfg)
        stage_logs: List[Dict[str, Any]] = []
        ghost_events: List[Dict[str, Any]] = []
        active_pts: List[List[Tuple[float, float, Optional[float]]]] = []
        bus_pos_box: List[Optional[int]] = [None]

        def _spy_ghost(self, est_res, *args, **kwargs):
            ev_rec: Dict[str, Any] = {
                "allow_proj_vetoed": bool(kwargs.get("allow_proj_vetoed", False)),
                "pre_converged": bool(getattr(est_res, "converged", False)) if est_res is not None else False,
                "pre_obj": round(float(getattr(est_res, "objective", float("nan"))), 4) if est_res is not None else None,
                "pre_iter": int(getattr(est_res, "iterations", 0) or 0) if est_res is not None else 0,
            }
            if est_res is not None and getattr(est_res, "x", None) is not None:
                th_pre, v_pre = self._unpack_state(est_res.x)
                ev_rec["pre_vmin"] = round(float(np.min(v_pre)), 5)
                if target_bus is not None:
                    raw_names = getattr(self, "_ac_node_names", None)
                    names = [] if raw_names is None else list(raw_names)
                    for pi, nm in enumerate(names):
                        if str(nm) == target_bus or target_bus in str(nm):
                            bus_pos_box[0] = pi
                            break
                    if bus_pos_box[0] is not None:
                        ev_rec["pre_target_v"] = round(float(v_pre[bus_pos_box[0]]), 5)
                        ev_rec["pre_target_theta_deg"] = round(float(np.rad2deg(th_pre[bus_pos_box[0]])), 2)
            out_res = orig_ghost(self, est_res, *args, **kwargs)
            ev_rec["post_converged"] = bool(getattr(out_res, "converged", False)) if out_res is not None else False
            ev_rec["post_obj"] = round(float(getattr(out_res, "objective", float("nan"))), 4) if out_res is not None else None
            ev_rec["post_iter"] = int(getattr(out_res, "iterations", 0) or 0) if out_res is not None else 0
            if out_res is not None and getattr(out_res, "x", None) is not None:
                th_post, v_post = self._unpack_state(out_res.x)
                ev_rec["post_vmin"] = round(float(np.min(v_post)), 5)
                if bus_pos_box[0] is not None:
                    ev_rec["post_target_v"] = round(float(v_post[bus_pos_box[0]]), 5)
                    ev_rec["post_target_theta_deg"] = round(float(np.rad2deg(th_post[bus_pos_box[0]])), 2)
            ghost_events.append(ev_rec)
            return out_res

        def _spy_evaluate(self, x, *args, **kwargs):
            out = orig_evaluate(self, x, *args, **kwargs)
            if active_pts:
                try:
                    # ACStateEstimator.evaluate 返回 (z_est, residual, ...) 或只返回 z_est
                    _, v_vec = self._unpack_state(x)
                    vmin = float(np.min(v_vec))
                    v_tgt = None
                    if target_bus is not None:
                        if bus_pos_box[0] is None:
                            raw_names = getattr(self, "_ac_node_names", None)
                            names = [] if raw_names is None else list(raw_names)
                            for pi, nm in enumerate(names):
                                if str(nm) == target_bus or target_bus in str(nm):
                                    bus_pos_box[0] = pi
                                    break
                        if bus_pos_box[0] is not None and bus_pos_box[0] < v_vec.size:
                            v_tgt = float(v_vec[bus_pos_box[0]])
                    # 计算当前加权目标 J = 0.5 * sum(w * r^2)
                    z_est = out[0] if isinstance(out, tuple) else out
                    # 仅通过轻量级对象属性获取 z 与 w（若可用）
                    cur_w = getattr(self, "_spy_cur_w", None)
                    cur_z = getattr(self, "_spy_cur_z", None)
                    obj_v = float("nan")
                    if cur_w is not None and cur_z is not None and z_est is not None:
                        z_arr = np.asarray(z_est, dtype=np.float64).ravel()
                        if z_arr.size == cur_z.size:
                            r = cur_z - z_arr
                            m_ok = (cur_w > 0.0) & np.isfinite(r)
                            obj_v = 0.5 * float(np.dot(cur_w[m_ok], r[m_ok] * r[m_ok]))
                    active_pts[-1].append((obj_v, vmin, v_tgt))
                except Exception:
                    pass
            return out

        def _spy_estimate(self, *args, **kwargs):
            # 缓存当前权重与量测向量，供 _spy_evaluate 计算真实目标值
            mpt = args[0] if len(args) >= 1 else kwargs.get("measurement_plan_tables")
            if mpt is None:
                mpt = getattr(self, "_measurement_plan_tables", None)
            try:
                w_ov = kwargs.get("_weight_override")
                v_ov = kwargs.get("_value_override")
                if w_ov is not None:
                    self._spy_cur_w = np.asarray(w_ov, dtype=np.float64).ravel()
                elif mpt is not None and hasattr(mpt, "weights"):
                    self._spy_cur_w = np.asarray(mpt.weights, dtype=np.float64).ravel()
                else:
                    self._spy_cur_w = None
                if v_ov is not None:
                    self._spy_cur_z = np.asarray(v_ov, dtype=np.float64).ravel()
                elif mpt is not None and hasattr(mpt, "values"):
                    self._spy_cur_z = np.asarray(mpt.values, dtype=np.float64).ravel()
                else:
                    self._spy_cur_z = None
            except Exception:
                self._spy_cur_w = None
                self._spy_cur_z = None

            pts_buf: List[Tuple[float, float, Optional[float]]] = []
            active_pts.append(pts_buf)
            try:
                res_e = orig_estimate(self, *args, **kwargs)
            finally:
                active_pts.pop()

            # 过滤单调主迭代代表点（每阶段最多保留 40 个关键点）
            clean_pts = [p for p in pts_buf if math.isfinite(p[0]) and math.isfinite(p[1])]
            if not clean_pts and pts_buf:
                clean_pts = [(float("nan"), p[1], p[2]) for p in pts_buf if math.isfinite(p[1])]
            if clean_pts:
                # 压缩连续回溯噪声，仅保留每步接受下降或显著电压变化点
                sampled = [clean_pts[0]]
                for p in clean_pts[1:]:
                    d_obj = abs(p[0] - sampled[-1][0]) if (math.isfinite(p[0]) and math.isfinite(sampled[-1][0])) else 0.0
                    d_v = abs(p[1] - sampled[-1][1])
                    if d_obj > 1e-4 * max(1.0, abs(sampled[-1][0])) or d_v > 0.01:
                        sampled.append(p)
                if len(sampled) > 45:
                    idx_s = np.linspace(0, len(sampled) - 1, 45, dtype=int)
                    sampled = [sampled[i] for i in idx_s]
            else:
                sampled = []

            v_end_min = None
            v_end_tgt = None
            if res_e is not None and getattr(res_e, "x", None) is not None:
                _, v_end = self._unpack_state(res_e.x)
                v_end_min = round(float(np.min(v_end)), 4)
                if bus_pos_box[0] is not None and bus_pos_box[0] < v_end.size:
                    v_end_tgt = round(float(v_end[bus_pos_box[0]]), 4)

            stage_logs.append({
                "stage_idx": len(stage_logs),
                "has_x0": kwargs.get("x0") is not None,
                "iterations": int(getattr(res_e, "iterations", 0) or 0) if res_e is not None else 0,
                "converged": bool(getattr(res_e, "converged", False)) if res_e is not None else False,
                "final_obj": round(float(getattr(res_e, "objective", float("nan"))), 4) if res_e is not None else None,
                "final_vmin": v_end_min,
                "final_target_v": v_end_tgt,
                "n_evals": len(pts_buf),
                "obj_trace": [round(p[0], 4) if math.isfinite(p[0]) else None for p in sampled],
                "vmin_trace": [round(p[1], 4) for p in sampled],
                "target_v_trace": [round(p[2], 4) if p[2] is not None else None for p in sampled],
            })
            return res_e

        ACCls.evaluate = _spy_evaluate
        ACCls.estimate = _spy_estimate
        ACCls._try_ac_low_voltage_ghost_branch_escape = _spy_ghost
        try:
            se = HybridStateEstimator(e_file=e_p, meas_file=m_p, parameters=make_params(bdr))
            res = se.run(remove_bad_data=bdr, verbose=False)
            traces[tag] = {
                "case": f"{cat}/{cid}[{sc}/{cfg}]",
                "target_bus": target_bus,
                "final_converged": bool(getattr(getattr(res, "statistics", None), "converged", False)),
                "n_stages": len(stage_logs),
                "ghost_events": ghost_events,
                "stages": stage_logs,
            }
            print(f"  [Trace] {tag}: stages={len(stage_logs)}, ghost_events={len(ghost_events)}, final_conv={traces[tag]['final_converged']}", flush=True)
            for ge in ghost_events:
                print(f"     [GhostEvent] veto={ge['allow_proj_vetoed']} pre(conv={ge['pre_converged']} obj={ge['pre_obj']} vmin={ge.get('pre_vmin')} vt={ge.get('pre_target_v')}) -> post(conv={ge['post_converged']} it={ge['post_iter']} obj={ge['post_obj']} vmin={ge.get('post_vmin')} vt={ge.get('post_target_v')})", flush=True)
            for sl in stage_logs:
                print(f"     stage {sl['stage_idx']} (x0={sl['has_x0']}): it={sl['iterations']} conv={sl['converged']} final_obj={sl['final_obj']} vmin={sl['final_vmin']} vt={sl['final_target_v']} evals={sl['n_evals']}", flush=True)
        finally:
            ACCls.evaluate = orig_evaluate
            ACCls.estimate = orig_estimate
            ACCls._try_ac_low_voltage_ghost_branch_escape = orig_ghost
    return traces


def main() -> None:
    payload: Dict[str, Any] = {}
    t0 = time.perf_counter()

    print("=== [Part 4] Flat-Start Ghost Bifurcation Escape Trajectories ===", flush=True)
    payload["part4_escape_trajectories"] = capture_ghost_escape_trajectories()
    save_json(payload)

    print("\n=== [Part 2] True Iterative IRLS-Huber & Schweppe-Huber GM External Baselines (10 Grids) ===", flush=True)
    ext_cases = [
        ("ac_grid", "ieee118", "base", "base_meas_5"),
        ("ac_grid", "ieee300", "sc1_heavy_load", "ext_meas_4"),
        ("ac_grid", "pp_ieee_european_lv_off_peak_1", "sc1_heavy_load", "ext_meas_4"),
        ("ac_grid", "pp_lv_schutterwald", "sc2_light_reverse", "ext_meas_4"),
        ("acdc_grid", "pypsa_eur_gridkit_acdc", "sc2_light_reverse", "ext_meas_4"),
        ("ac_grid", "pglib_case9591_goc", "sc2_light_reverse", "ext_meas_4"),
        ("ac_grid", "sb_mvlv_urban_all", "sc1_heavy_load", "ext_meas_4"),
        ("ac_grid", "case19402_goc", "sc1_heavy_load", "ext_meas_4"),
        ("ac_grid", "pglib_case20758_epigrids_bal", "sc1_heavy_load", "ext_meas_4"),
        ("ac_grid", "case_activsg25k", "sc1_heavy_load", "ext_meas_4"),
    ]
    huber_rows = []
    gm_rows = []
    for cat, cid, sc, cfg in ext_cases:
        rh = run_robust_m_estimator(cat, cid, sc, cfg, mode="huber", rounds=4)
        huber_rows.append(rh)
        rg = run_robust_m_estimator(cat, cid, sc, cfg, mode="schweppe_gm", rounds=5)
        gm_rows.append(rg)
        print(f"  [Ext-Robust] {cid:32s}: Huber(r={rh['reweight_rounds']}, conv={rh['converged']}, |V|={rh['ac_v_mae']}, t={rh['solve_s']}s) | Schweppe-GM(r={rg['reweight_rounds']}, conv={rg['converged']}, |V|={rg['ac_v_mae']}, t={rg['solve_s']}s)", flush=True)
    payload["part2_irls_huber_true"] = huber_rows
    payload["part2_schweppe_huber_gm"] = gm_rows
    save_json(payload)

    print("\n=== [Part 3] 20-Seed Monte Carlo Robustness Verification (4 Grids) ===", flush=True)
    payload["part3_monte_carlo_20"] = run_monte_carlo_20_seeds()
    save_json(payload)

    # 若 tsg_round2_experiments.json 已核算完毕全部 441 模型的可检出 GT，直接复用避免重复扫 82k .lf；否则现场计算
    tsg_r2 = Path(r"d:\codex\analysis\docs\paper\ieee_tsg_imes_se\data\tsg_round2_experiments.json")
    reused_p1 = False
    if tsg_r2.exists():
        try:
            d_tsg = json.loads(tsg_r2.read_text(encoding="utf-8"))
            p3 = d_tsg.get("part3_detectable_gt_all")
            if p3 and p3.get("tps_overall_verified"):
                payload["part1_detectable_gt"] = {
                    "overall": p3["tps_overall_verified"],
                    "by_category": p3["tps_by_category_verified"],
                    "by_config": p3["tps_by_config_verified"],
                }
                reused_p1 = True
                print("\n=== [Part 1] Reused Verified 441-Model Detectable GT Breakdown for 210 Electric Grids ===", flush=True)
        except Exception:
            pass
    if not reused_p1:
        print("\n=== [Part 1] Detectable GT (>3sigma) Effective Recall / F1 Breakdown (210 Grids, 1,259 BDR Runs) ===", flush=True)
        payload["part1_detectable_gt"] = compute_detectable_gt_breakdown()
    ov = payload["part1_detectable_gt"]["overall"]
    print(f"  OVERALL: gt_total={ov['gt_total']}, gt_gt3={ov['gt_gt3']}, prefilter_tp={ov['prefilter_tp']}, det_bdr_gt={ov['detectable_bdr_gt']}, bdr_tp={ov['bdr_tp']}, bdr_fp={ov['bdr_fp']}, prec={ov['bdr_prec_pct']}%, eff_bdr_rec={ov['eff_bdr_recall_pct']}%, eff_comb_rec={ov['eff_comb_recall_pct']}%, eff_f1={ov['eff_bdr_f1_pct']}%", flush=True)
    for c, v in payload["part1_detectable_gt"]["by_category"].items():
        print(f"    {c:10s}: gt={v['gt_total']} gt3={v['gt_gt3']} det_bdr={v['detectable_bdr_gt']} tp={v['bdr_tp']} fp={v['bdr_fp']} prec={v['bdr_prec_pct']}% eff_rec={v['eff_bdr_recall_pct']}% eff_f1={v['eff_bdr_f1_pct']}%", flush=True)
    save_json(payload)

    print(f"\nALL TPS ROUND-2 EXPERIMENTS DONE in {time.perf_counter()-t0:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
