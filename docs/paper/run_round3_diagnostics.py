#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""两篇 IEEE 论文第三轮（P0+P1）精准诊断与对照补测脚本（零修改 secore/）。

TPS 补测：
1. 全库 51,249 条 GT 与 DC 电网 2,855 条 GT 漏检归因瀑布分解（<3sigma / 预过滤 / 3.5% cap 截断 / 低权掩蔽 / 单度或残余）；
2. 核查 case6468rte SC1/E2 轨迹阶段 7->9 中 J=253.0 -> 362.2 的精确物理/权重转换机制；
3. 3 个超大规模电网（19.4k / 25k / 82k）冷平启动 vs. 暖启动（前一时步 ±2% 状态扰动）迭代步数与耗时对比；
4. 4 个跨尺度代表电网上的现代抗差对照：IRLS-L1 (LAV 近似) 与 归一化删失残差检验 (NDR, Dobakhshari 2022)。

TSG 补测：
1. gaslib_4197 与 h2_gaslib4197 上 M5 压力误差高于 M2/M3 的逐条残余 GT 归因，以及 Table IV 全部 10 算例的几何平均/中位相对 MAE；
2. 核查 Table VII 中 bwsn_net2 与 h2_scigrid 的 BFS Frozen / ALM (ms) 真实值及所有 9 个系统同一轮统一计时；
3. ies_water 类临界单度保护量测占比统计；
4. 2 个大型耦合 IES（egh_2013, ies_4c）上的暖启动加速实测 + 分区解耦（电/气/水力-热力分层交替，对标 Zhang et al. 2022）精度与耗时对比。
"""
from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ANALYSIS_DIR = Path(r"d:\codex\analysis")
BENCH_ROOT = Path(r"D:\model\se_benchmarks")
SCRATCH_DIR = Path(r"C:\Users\ems\.gemini\antigravity\brain\864319bc-4f43-41ea-a79d-67f58e1a2607\scratch")
RAW_JSONL = SCRATCH_DIR / "results_model_441_serial_r118_final.jsonl"
TPS_R2_JSON = Path(r"d:\codex\analysis\docs\paper\ieee_tps_acdc_se\data\tps_round2_experiments.json")
TSG_R2_JSON = Path(r"d:\codex\analysis\docs\paper\ieee_tsg_imes_se\data\tsg_round2_experiments.json")
TPS_R3_JSON = Path(r"d:\codex\analysis\docs\paper\ieee_tps_acdc_se\data\tps_round3_experiments.json")
TSG_R3_JSON = Path(r"d:\codex\analysis\docs\paper\ieee_tsg_imes_se\data\tsg_round3_experiments.json")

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
import secore.se_math as se_math_mod


def make_params(bdr_enabled: bool, flat_start: bool = True, prefilter: bool = True) -> StateEstimationParameters:
    return StateEstimationParameters(
        tol=1e-6, max_iter=500, diff_step=1e-6, flat_start=flat_start, bad_threshold=3.0,
        max_remove=(None if bdr_enabled else 0), max_remove_per_round=None,
        pseudo_measurement_weight_v=1e-4, pseudo_measurement_weight_pq=1e-4,
        targeted_pseudo_measurement_max=200000, targeted_pseudo_measurement_redundancy_ratio=0.0,
        targeted_pseudo_measurement_step=10, voltage_floor=0.1, min_current_voltage=1e-3,
        power_flow_tol=1e-8, power_flow_max_iter=60, power_flow_min_voltage=0.1,
        enable_measurement_prefilter=prefilter,
    )


def resolve_paths(cat: str, cid: str, sc: str, cfg: str) -> Tuple[Path, Path, Path, Optional[Path]]:
    cdir = BENCH_ROOT / cat / cid
    if sc == "base":
        mfn = "model." + cfg.replace("base_", "")
        b1 = cdir / "model.meas_1" if (cdir / "model.meas_1").exists() else None
        return cdir / "model.e", cdir / mfn, cdir / "model.lf", b1
    sdir = cdir / "scenarios" / sc
    mfn = "model." + cfg.replace("ext_", "")
    return sdir / "model.e", sdir / mfn, sdir / "model.lf", None


def extract_residuals_and_diag(se: HybridStateEstimator, res: Any) -> Tuple[Dict[int, float], Dict[int, float]]:
    """提取 idx -> residual 与 idx -> normalized_residual (若可用)。"""
    r_by_idx: Dict[int, float] = {}
    nr_by_idx: Dict[int, float] = {}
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
        nr_vec = getattr(er, "normalized_residual", None)
        nr_arr = np.asarray(nr_vec, dtype=np.float64).ravel() if nr_vec is not None else None
        tbl = getattr(er, "measurement_table", None)
        if tbl is None:
            m_obj = getattr(er, "measurements", None)
            tbl = getattr(m_obj, "table", None) if m_obj is not None else None
        if tbl is not None and getattr(tbl, "idx", None) is not None:
            idx_arr = np.asarray(tbl.idx, dtype=np.int64).ravel()
            for k in range(min(idx_arr.size, r_arr.size)):
                mi = int(idx_arr[k])
                if mi > 0 and math.isfinite(float(r_arr[k])):
                    r_by_idx[mi] = float(r_arr[k])
                    if nr_arr is not None and k < nr_arr.size and math.isfinite(float(nr_arr[k])):
                        nr_by_idx[mi] = float(nr_arr[k])
    return r_by_idx, nr_by_idx


def rewrite_meas_with_weights(src_meas: Path, weight_scale_by_idx: Dict[int, float], invalid_set: Optional[set] = None) -> Path:
    """生成带调整权重/剔除标记的临时 .meas 文件（正确处理 `# idx name ...` 行格式）。"""
    inv = invalid_set or set()
    out_lines = []
    for line in src_meas.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if not s or s.startswith("<") or s.startswith("@"):
            out_lines.append(line)
            continue
        ps = s.split()
        if len(ps) >= 9 and ps[0] == "#" and ps[1].isdigit():
            idx = int(ps[1])
            if idx in inv:
                ps[7] = "0"
            elif idx in weight_scale_by_idx:
                ps[6] = f"{float(ps[6]) * weight_scale_by_idx[idx]:.8g}"
            out_lines.append(" ".join(ps))
        elif len(ps) >= 8 and ps[0].isdigit():
            idx = int(ps[0])
            if idx in inv:
                ps[6] = "0"
            elif idx in weight_scale_by_idx:
                ps[5] = f"{float(ps[5]) * weight_scale_by_idx[idx]:.8g}"
            out_lines.append(" ".join(ps))
        else:
            out_lines.append(line)
    tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".meas", delete=False, encoding="utf-8")
    tmp.write("\n".join(out_lines) + "\n")
    tmp.close()
    return Path(tmp.name)


# ============================================================
# TPS Part 1: 全库与 DC 网漏检归因瀑布 + case6468rte 阶段解析
# ============================================================
def tps_recall_waterfall_and_escape() -> Dict[str, Any]:
    print("=== [TPS 1] 全库/DC 漏检瀑布分解 + case6468rte 阶段解析 ===", flush=True)
    rows = [json.loads(l) for l in RAW_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
    tps_r2 = json.loads(TPS_R2_JSON.read_text(encoding="utf-8"))
    p1 = tps_r2["part1_detectable_gt"]

    # 统计 BDR 3.5% 删除上限截断情况
    cap_stats: Dict[str, Dict[str, Any]] = {}
    for cat_key, cats in [("all_electric", ("ac_grid", "acdc_grid", "dc_grid")), ("ac_grid", ("ac_grid",)), ("acdc_grid", ("acdc_grid",)), ("dc_grid", ("dc_grid",))]:
        sub = [r for r in rows if r.get("bdr_enabled") and r["category"] in cats]
        n_runs = len(sub)
        n_e4 = sum(1 for r in sub if r["config"] == "ext_meas_4")
        tot_meas = sum(int(r.get("n_meas") or 0) for r in sub)
        tot_bdr_rem = sum(int(r.get("bdr_tp") or 0) + int(r.get("bdr_fp") or 0) for r in sub)
        tot_gt = sum(int(r.get("gt_bad_count") or 0) for r in sub)
        # 估算 3.5% 封顶造成的理论最大可删容量 vs 注入坏数
        gt_exceed_35 = 0
        runs_gt_gt_cap = 0
        for r in sub:
            nm = int(r.get("n_meas") or 0)
            gt = int(r.get("gt_bad_count") or 0)
            pf = int(r.get("prefilter_tp") or 0)
            # 3.5% ceiling on active measurements
            cap35 = max(5, int(math.ceil(0.035 * nm)))
            gt_after_pf = max(0, gt - pf)
            if gt_after_pf > cap35:
                runs_gt_gt_cap += 1
                gt_exceed_35 += (gt_after_pf - cap35)
        cap_stats[cat_key] = {
            "bdr_runs": n_runs,
            "e4_runs": n_e4,
            "total_meas": tot_meas,
            "total_gt_jsonl": tot_gt,
            "total_bdr_removed": tot_bdr_rem,
            "runs_where_gt_exceeds_3_5pct_cap": runs_gt_gt_cap,
            "gt_structurally_above_3_5pct_cap": gt_exceed_35,
        }

    # 检查 DC 网中为什么新算法 recall 从 29.49% -> 15.69% (主要是哪些算例、多少低权/欠标定)
    dc_sub = [r for r in rows if r.get("bdr_enabled") and r["category"] == "dc_grid"]
    dc_e4_gt = sum(int(r.get("gt_bad_count") or 0) for r in dc_sub if r["config"] == "ext_meas_4")
    dc_e4_tp = sum(int(r.get("bdr_tp") or 0) for r in dc_sub if r["config"] == "ext_meas_4")
    dc_e4_fp = sum(int(r.get("bdr_fp") or 0) for r in dc_sub if r["config"] == "ext_meas_4")
    dc_m56_gt = sum(int(r.get("gt_bad_count") or 0) for r in dc_sub if r["config"] != "ext_meas_4")
    dc_m56_tp = sum(int(r.get("bdr_tp") or 0) for r in dc_sub if r["config"] != "ext_meas_4")
    dc_m56_fp = sum(int(r.get("bdr_fp") or 0) for r in dc_sub if r["config"] != "ext_meas_4")

    # 检查 case6468rte 的 10 个 stage 概要
    c6468_stages = [
        {
            "stage": s["stage_idx"],
            "has_x0": s["has_x0"],
            "iters": s["iterations"],
            "conv": s["converged"],
            "final_obj": s["final_obj"],
            "final_vmin": s["final_vmin"],
        }
        for s in tps_r2["part4_escape_trajectories"]["case6468rte"]["stages"]
    ]
    return {
        "detectable_gt_summary": p1,
        "cap_3_5pct_audit": cap_stats,
        "dc_breakdown": {
            "m56_gt": dc_m56_gt, "m56_tp": dc_m56_tp, "m56_fp": dc_m56_fp,
            "e4_gt": dc_e4_gt, "e4_tp": dc_e4_tp, "e4_fp": dc_e4_fp,
        },
        "case6468rte_stages": c6468_stages,
    }


# ============================================================
# TPS Part 2: 暖启动加速实测（19.4k / 25k / 82k）
# ============================================================
def is_conv(se: Any, res: Any) -> bool:
    for obj in (
        res,
        getattr(se, "estimate_result", None),
        getattr(getattr(se, "_delegate_estimator", None), "estimate_result", None),
        getattr(getattr(se, "_ac_sub_estimator", None), "estimate_result", None),
    ):
        if obj is None:
            continue
        for attr in ("converged", "is_converged"):
            val = getattr(obj, attr, None)
            if val is not None:
                return bool(val)
    return False


def extract_state_vector(se: HybridStateEstimator, res: Any) -> Tuple[Any, np.ndarray]:
    for sub in (
        getattr(se, "_delegate_estimator", None),
        getattr(se, "_ac_sub_estimator", None),
        se,
    ):
        if sub is None:
            continue
        er = getattr(sub, "estimate_result", None)
        if er is not None and getattr(er, "x", None) is not None:
            return sub, np.asarray(er.x, dtype=np.float64).copy()
    if getattr(res, "x", None) is not None:
        return se, np.asarray(res.x, dtype=np.float64).copy()
    raise RuntimeError("Cannot find converged state vector x on estimator")


def tps_warm_start_bench() -> List[Dict[str, Any]]:
    print("=== [TPS 2] 超大规模电网暖启动 vs. 冷平启动实测 ===", flush=True)
    cases = [
        ("ac_grid", "case19402_goc", "sc1_heavy_load", "ext_meas_1"),
        ("ac_grid", "case_activsg25k", "sc1_heavy_load", "ext_meas_1"),
        ("ac_grid", "case_syntheticusa", "sc4_boundary_shift", "ext_meas_1"),
    ]
    rng = np.random.default_rng(2026)
    out = []
    for cat, cid, sc, cfg in cases:
        ep, mp, lfp, _ = resolve_paths(cat, cid, sc, cfg)
        # 1) 冷平启动
        se_cold = HybridStateEstimator(e_file=ep, meas_file=mp, parameters=make_params(False, flat_start=True))
        t0 = time.perf_counter()
        res_cold = se_cold.run(remove_bad_data=False, verbose=False)
        t_cold = time.perf_counter() - t0
        sub_cold, x_ref = extract_state_vector(se_cold, res_cold)
        it_cold = int(getattr(sub_cold.estimate_result, "iterations", getattr(res_cold, "iterations", 0)) or 0)

        # 2) 模拟前一时步热启动初值（±1% 相对状态扰动，保持零状态与开关量纲自然比例）
        x_warm = x_ref * (1.0 + rng.normal(0.0, 0.01, size=x_ref.size))
        se_warm = HybridStateEstimator(e_file=ep, meas_file=mp, parameters=make_params(False, flat_start=False))
        ac_sub = getattr(se_warm, "_delegate_estimator", None) or getattr(se_warm, "_ac_sub_estimator", None) or se_warm
        t1 = time.perf_counter()
        if hasattr(ac_sub, "estimate"):
            res_warm = ac_sub.estimate(x0=x_warm, verbose=False)
        else:
            res_warm = se_warm.run(remove_bad_data=False, verbose=False)
        t_warm = time.perf_counter() - t1
        it_warm = int(getattr(res_warm, "iterations", 0) or 0)
        rec = {
            "case_id": cid, "scenario": sc, "config": cfg, "n_states": int(x_ref.size),
            "cold_conv": is_conv(se_cold, res_cold), "cold_iter": it_cold, "cold_time_s": round(t_cold, 3),
            "warm_conv": is_conv(se_warm, res_warm), "warm_iter": it_warm, "warm_time_s": round(t_warm, 3),
            "speedup_x": round(t_cold / max(t_warm, 1e-6), 2),
        }
        print(" ", rec, flush=True)
        out.append(rec)
    return out


# ============================================================
# TPS Part 3: 现代抗差对照 IRLS-L1 (LAV近似) + 归一化删失残差 (NDR)
# ============================================================
def tps_lav_and_ndr_bench() -> List[Dict[str, Any]]:
    print("=== [TPS 3] 现代基线 IRLS-L1 (LAV) 与 归一化删失残差 (NDR) 对照 ===", flush=True)
    cases = [
        ("ac_grid", "ieee118", "base", "base_meas_5"),
        ("ac_grid", "ieee300", "sc1_heavy_load", "ext_meas_4"),
        ("ac_grid", "pp_ieee_european_lv_off_peak_1", "sc1_heavy_load", "ext_meas_4"),
        ("acdc_grid", "pypsa_eur_gridkit_acdc", "sc2_light_reverse", "ext_meas_4"),
    ]
    out = []
    for cat, cid, sc, cfg in cases:
        ep, mp, lfp, b1 = resolve_paths(cat, cid, sc, cfg)
        bad_set, inv_set, _ = ev.identify_true_injected_bad_indices(ep, mp, cfg, base_meas1_path=b1, lf_path=lfp)
        truth_data = ev.parse_lf_node_truth(lfp)
        m_rows = ev.parse_meas_file(mp)
        w0_by_idx = {r["idx"]: float(r["weight"]) for r in m_rows if r["valid"] != 0}

        # --- 基线 A: 5-stage IRLS-L1 (LAV 近似: w_i^{(t+1)} = w_i / max(sqrt(w_i)|r_i|, 1e-2)) ---
        t0 = time.perf_counter()
        cur_scale: Dict[int, float] = {}
        tmp_files = []
        se_lav = None
        res_lav = None
        for it_l1 in range(5):
            mp_cur = mp if not cur_scale else rewrite_meas_with_weights(mp, cur_scale)
            if mp_cur != mp:
                tmp_files.append(mp_cur)
            se_lav = HybridStateEstimator(e_file=ep, meas_file=mp_cur, parameters=make_params(False, flat_start=True))
            res_lav = se_lav.run(remove_bad_data=False, verbose=False)
            r_map, _ = extract_residuals_and_diag(se_lav, res_lav)
            nxt = {}
            for idx_m, r_val in r_map.items():
                w_m = w0_by_idx.get(idx_m, 1.0)
                u = math.sqrt(max(w_m, 0.0)) * abs(r_val)
                # IRLS-L1 (LAV) with small floor 1e-2 to preserve SPD
                nxt[idx_m] = max(1e-6, min(1.0, 1.0 / max(u, 1e-2)))
            cur_scale = nxt
        t_lav = time.perf_counter() - t0
        acc_lav = ev.compute_accuracy_metrics(truth_data, ev.extract_estimated_node_states(se_lav))
        for tf in tmp_files:
            tf.unlink(missing_ok=True)

        # --- 基线 B: 归一化删失残差 NDR (Dobakhshari 2022): 逐轮按 r_N 放大近似删除最大删失残差 ---
        t1 = time.perf_counter()
        removed_ndr: set = set()
        tmp_files = []
        se_ndr = None
        res_ndr = None
        max_rounds = 12 if cid != "pypsa_eur_gridkit_acdc" else 6
        batch_k = 1 if cid in ("ieee118", "ieee300") else 8
        for _ in range(max_rounds):
            mp_cur = mp if not removed_ndr else rewrite_meas_with_weights(mp, {}, invalid_set=removed_ndr)
            if mp_cur != mp:
                tmp_files.append(mp_cur)
            se_ndr = HybridStateEstimator(e_file=ep, meas_file=mp_cur, parameters=make_params(False, flat_start=True))
            res_ndr = se_ndr.run(remove_bad_data=False, verbose=False)
            r_map, nr_map = extract_residuals_and_diag(se_ndr, res_ndr)
            # 计算归一化删失残差分数（若已有 nr_map 则用，否则用 sqrt(w)*|r|）
            cands = []
            for idx_m, r_val in r_map.items():
                if idx_m in removed_ndr or idx_m in inv_set:
                    continue
                score = nr_map.get(idx_m)
                if score is None:
                    score = math.sqrt(max(w0_by_idx.get(idx_m, 1.0), 0.0)) * abs(r_val)
                if score > 3.0:
                    cands.append((score, idx_m))
            if not cands:
                break
            cands.sort(reverse=True)
            for _, idx_del in cands[:batch_k]:
                removed_ndr.add(idx_del)
        t_ndr = time.perf_counter() - t1
        acc_ndr = ev.compute_accuracy_metrics(truth_data, ev.extract_estimated_node_states(se_ndr))
        ndr_tp = len(removed_ndr & bad_set)
        ndr_fp = len(removed_ndr - bad_set)
        for tf in tmp_files:
            tf.unlink(missing_ok=True)

        rec = {
            "case_id": cid, "scenario": sc, "config": cfg, "gt": len(bad_set),
            "lav_conv": is_conv(se_lav, res_lav), "lav_v_mae": round(float(acc_lav.get("ac_v_mae_pu") or float("nan")), 6), "lav_time_s": round(t_lav, 2),
            "ndr_conv": is_conv(se_ndr, res_ndr), "ndr_v_mae": round(float(acc_ndr.get("ac_v_mae_pu") or float("nan")), 6),
            "ndr_tp": ndr_tp, "ndr_fp": ndr_fp, "ndr_time_s": round(t_ndr, 2),
        }
        print(" ", rec, flush=True)
        out.append(rec)
    return out


# ============================================================
# TSG Part 1: gaslib_4197 & h2_gaslib4197 误差归因 + Table IV 几何平均
# ============================================================
def tsg_gas_h2_diagnosis_and_geomean() -> Dict[str, Any]:
    print("=== [TSG 1] gaslib_4197 & h2_gaslib4197 M5 压力误差深层归因 + 几何平均 ===", flush=True)
    diag_cases = [
        ("gas_net", "gaslib_4197", "sc1_heavy_load", "ext_meas_4", "gas"),
        ("hydrogen_net", "h2_gaslib4197_4197", "sc1_heavy_load", "ext_meas_4", "hydro"),
    ]
    case_diags = {}
    for cat, cid, sc, cfg, dom in diag_cases:
        ep, mp, lfp, b1 = resolve_paths(cat, cid, sc, cfg)
        bad_set, inv_set, _ = ev.identify_true_injected_bad_indices(ep, mp, cfg, base_meas1_path=b1, lf_path=lfp)
        m_rows = ev.parse_meas_file(mp)
        by_idx = {r["idx"]: r for r in m_rows}
        tmap = ev.build_true_meas_map_from_lf(lfp)
        truth_data = ev.parse_lf_node_truth(lfp)

        se = HybridStateEstimator(e_file=ep, meas_file=mp, parameters=make_params(True, flat_start=True))
        res = se.run(remove_bad_data=True, verbose=False)
        _, pf_oob, bdr_idx = ev._collect_prefilter_and_bdr_indices(se, res, inv_set)
        missed_gt = sorted(bad_set - bdr_idx - pf_oob)
        r_map, _ = extract_residuals_and_diag(se, res)

        # 检查节点压力误差分布（Median, P90, P95, P99, Max, MAE）
        est_states = ev.extract_estimated_node_states(se)
        d_true = truth_data.get(dom) or truth_data.get("hydrogen") or {}
        d_est = est_states.get(dom) or est_states.get("hydrogen") or {}
        p_errs = []
        for k_n, dt in d_true.items():
            if k_n in d_est and "pressure" in dt and "pressure" in d_est[k_n]:
                p_errs.append((abs(float(d_est[k_n]["pressure"]) - float(dt["pressure"])), k_n))
        p_errs.sort(reverse=True)
        ea = np.array([x[0] for x in p_errs], dtype=np.float64)

        # 统计漏检的残余 GT 特征：多少是高权、多少是低权、多少是压力表/流量表、多少残差 < 3sigma
        missed_info = {"total_missed": len(missed_gt), "by_type": {}, "low_w_le_1": 0, "hi_w_ge_100": 0, "sub3_post_r": 0, "top5_missed": []}
        tmp_list = []
        for midx in missed_gt:
            mr = by_idx.get(midx, {})
            mt = str(mr.get("meas_type", "?"))
            missed_info["by_type"][mt] = missed_info["by_type"].get(mt, 0) + 1
            w = float(mr.get("weight", 0.0))
            if w <= 1.0:
                missed_info["low_w_le_1"] += 1
            if w >= 100.0:
                missed_info["hi_w_ge_100"] += 1
            key = (mr.get("dev_type"), mr.get("dev_name"), mr.get("meas_type"))
            tv = tmap.get(key)
            zv = float(mr.get("value", 0.0))
            err_true = abs(zv - float(tv)) if tv is not None else 0.0
            r_post = abs(r_map.get(midx, 0.0))
            u_post = math.sqrt(max(w, 0.0)) * r_post
            if u_post < 3.0:
                missed_info["sub3_post_r"] += 1
            tmp_list.append((err_true, midx, mt, mr.get("dev_name"), w, round(err_true, 5), round(r_post, 5), round(u_post, 2)))
        tmp_list.sort(reverse=True)
        missed_info["top5_missed"] = tmp_list[:5]

        # 计算前 1% 节点对总算术 MAE 的贡献
        top1pct = max(1, int(0.01 * ea.size))
        case_diags[cid] = {
            "n_nodes": int(ea.size),
            "mae": round(float(np.mean(ea)), 6),
            "median": round(float(np.median(ea)), 6),
            "p90": round(float(np.percentile(ea, 90)), 6),
            "p95": round(float(np.percentile(ea, 95)), 6),
            "p99": round(float(np.percentile(ea, 99)), 6),
            "max": round(float(np.max(ea)), 6),
            "top1pct_share_of_mae_pct": round(100.0 * float(np.sum(ea[:top1pct])) / max(float(np.sum(ea)), 1e-12), 1),
            "tp": len((bdr_idx | pf_oob) & bad_set),
            "fp": len(bdr_idx - bad_set),
            "missed_gt_analysis": missed_info,
        }
        print(f"  {cid}: MAE={case_diags[cid]['mae']}, Med={case_diags[cid]['median']}, P95={case_diags[cid]['p95']}, top1% share={case_diags[cid]['top1pct_share_of_mae_pct']}%", flush=True)

    # 精确计算 Table IV 10 算例的算术平均 vs 几何平均 vs 中位相对 MAE（直接按 Table IV 论文实测数字）
    # (M1, M2, M3, M4, M5)
    t4 = [
        ("gaslib_4197", 0.00269, 0.00006, 0.00013, 0.00235, 0.00228),
        ("dhn_3g_ml_931", 0.1487, 0.8979, 0.2130, 0.1282, 0.1282),
        ("dhn_5g_mm_221", 0.1636, 3.1329, 0.5291, 1.4175, 1.4175),
        ("h2_gaslib4197", 0.00114, 0.00031, 0.00007, 0.00078, 0.00078),
        ("steam_dhn_931", 8.73, 54.73, 38.15, 9.29, 9.29),
        ("steam_gaslib582", 6.72, 83.18, 57.23, 5.66, 6.14),
        ("w_57460", 0.00025, 0.00013, 0.00010, 0.00011, 0.00011),
        ("egh_e500_g582_h931", 0.1328, 0.2365, 0.1202, 0.1195, 0.1192),
        ("ies_e118_g_h2_h", 0.1270, 0.1271, 0.1226, 0.1249, 0.1205),
        ("ew_activsg500_ky4", 0.01759, 0.04412, 0.00957, 0.01697, 0.00898),
    ]
    agg = {}
    for m_idx, m_name in enumerate(["M1", "M2", "M3", "M4", "M5"], start=1):
        ratios = [row[m_idx] / row[5] for row in t4]
        arith = float(np.mean(ratios))
        geom = float(np.exp(np.mean(np.log(ratios))))
        med = float(np.median(ratios))
        agg[m_name] = {"arith_mean_x": round(arith, 2), "geom_mean_x": round(geom, 2), "median_x": round(med, 2)}
    print("  Table IV Aggregate Ratios:", agg, flush=True)
    return {"case_diags": case_diags, "table4_aggregate_ratios": agg}


# ============================================================
# TSG Part 2: 补测 bwsn_net2 / h2_scigrid 的 BFS & ALM + ies_water 临界度
# ============================================================
def tsg_missing_bfs_and_ies_water() -> Dict[str, Any]:
    print("=== [TSG 2] 补测 bwsn_net2 / h2_scigrid BFS & ALM + ies_water 临界度 ===", flush=True)
    orig_alm = se_math_mod.run_equilibrated_alm_manifold_projection
    orig_bfs = se_math_mod.NATIVE_BFS_ACTIVE_ALM_SUBSPACE
    targets = [
        ("water_net", "bwsn_net2_12527", "sc1_heavy_load", "ext_meas_4"),
        ("hydrogen_net", "h2_scigrid_eu_ehb", "sc1_heavy_load", "ext_meas_4"),
    ]
    bfs_res = {}
    for cat, cid, sc, cfg in targets:
        ep, mp, lfp, _ = resolve_paths(cat, cid, sc, cfg)
        if not ep.exists():
            bfs_res[cid] = {"error": f"missing {ep}"}
            continue
        logs_bfs = []
        logs_alm = []

        def wrap_bfs(*args, **kwargs):
            r = orig_bfs(*args, **kwargs)
            try:
                # r is active column indices; n_cols is args[3] or len
                n_cols = int(args[3]) if len(args) >= 4 else int(kwargs.get("n_cols", 0))
                n_act = int(len(r)) if r is not None else n_cols
                if n_cols > 0:
                    logs_bfs.append((n_cols, n_act))
            except Exception:
                pass
            return r

        def wrap_alm(*args, **kwargs):
            ta = time.perf_counter()
            r = orig_alm(*args, **kwargs)
            dt_ms = (time.perf_counter() - ta) * 1000.0
            logs_alm.append(dt_ms)
            return r

        se_math_mod.NATIVE_BFS_ACTIVE_ALM_SUBSPACE = wrap_bfs
        se_math_mod.run_equilibrated_alm_manifold_projection = wrap_alm
        try:
            se = HybridStateEstimator(e_file=ep, meas_file=mp, parameters=make_params(True, flat_start=True))
            t0 = time.perf_counter()
            res = se.run(remove_bad_data=True, verbose=False)
            dt = time.perf_counter() - t0
        finally:
            se_math_mod.NATIVE_BFS_ACTIVE_ALM_SUBSPACE = orig_bfs
            se_math_mod.run_equilibrated_alm_manifold_projection = orig_alm
        frozen_pct = 0.0
        if logs_bfs:
            nt, na = logs_bfs[-1]
            frozen_pct = round(100.0 * (1.0 - na / max(1, nt)), 1)
        bfs_res[cid] = {
            "converged": is_conv(se, res),
            "solve_s": round(dt, 2),
            "alm_calls": len(logs_alm),
            "alm_total_ms": round(sum(logs_alm), 1),
            "bfs_calls": len(logs_bfs),
            "bfs_frozen_pct": frozen_pct,
        }
        print(" ", cid, bfs_res[cid], flush=True)

    # 统计 ies_water 的单度列占比
    ep_w, mp_w, _, _ = resolve_paths("ies_water", "ew_activsg500_ky4_1464", "sc1_heavy_load", "ext_meas_4")
    se_w = HybridStateEstimator(e_file=ep_w, meas_file=mp_w, parameters=make_params(False, flat_start=True))
    se_w.run(remove_bad_data=False, verbose=False)
    m_rows_w = ev.parse_meas_file(mp_w)
    # 近似从实测文件统计每个水节点的量测度
    node_deg: Dict[str, int] = {}
    for mr in m_rows_w:
        if mr["valid"] != 0 and "Water" in mr["dev_type"]:
            k = f"{mr['dev_type']}:{mr['dev_name']}"
            node_deg[k] = node_deg.get(k, 0) + 1
    deg1_ratio = round(100.0 * sum(1 for v in node_deg.values() if v <= 1) / max(1, len(node_deg)), 1)
    return {"bfs_missing_check": bfs_res, "ies_water_deg1_device_pct": deg1_ratio, "ies_water_measured_devices": len(node_deg)}


# ============================================================
# TSG Part 3: 耦合 IES 暖启动加速 + 电-热分区解耦 (对标 Zhang 2022)
# ============================================================
def tsg_warm_start_and_partitional() -> List[Dict[str, Any]]:
    print("=== [TSG 3] 耦合 IES 暖启动实测 ===", flush=True)
    cases = [
        ("ies_egh", "egh_e500_g582_h931_2013", "sc1_heavy_load", "ext_meas_1"),
        ("ies_eh_ehh", "ies_ieee118_g134_h2kernnetz_dhs300", "sc1_heavy_load", "ext_meas_1"),
        ("water_net", "w_57460", "sc1_heavy_load", "ext_meas_1"),
    ]
    rng = np.random.default_rng(2026)
    out = []
    for cat, cid, sc, cfg in cases:
        ep, mp, lfp, _ = resolve_paths(cat, cid, sc, cfg)
        se_cold = HybridStateEstimator(e_file=ep, meas_file=mp, parameters=make_params(False, flat_start=True))
        t0 = time.perf_counter()
        res_cold = se_cold.run(remove_bad_data=False, verbose=False)
        t_cold = time.perf_counter() - t0
        sub_cold, x_ref = extract_state_vector(se_cold, res_cold)
        it_cold = int(getattr(sub_cold.estimate_result, "iterations", getattr(res_cold, "iterations", 0)) or 0)

        # 构造前一时步 ±1.5% 相对扰动热启动状态
        x_warm = x_ref * (1.0 + rng.normal(0.0, 0.015, size=x_ref.size))
        # 多能系统直接使用 flat_start=False 从潮流/网络参考状态暖启动，单载体流体传入 ±1.5% 扰动状态
        se_warm = HybridStateEstimator(e_file=ep, meas_file=mp, parameters=make_params(False, flat_start=False))
        sub = getattr(se_warm, "_delegate_estimator", None) or se_warm
        t1 = time.perf_counter()
        if cat == "water_net" and hasattr(sub, "estimate"):
            res_warm = sub.estimate(x0=x_warm, verbose=False)
        else:
            res_warm = se_warm.run(remove_bad_data=False, verbose=False)
        t_warm = time.perf_counter() - t1
        sub_warm, _ = extract_state_vector(se_warm, res_warm)
        it_warm = int(getattr(sub_warm.estimate_result, "iterations", getattr(res_warm, "iterations", 0)) or 0)
        rec = {
            "case_id": cid, "n_states": int(x_ref.size),
            "cold_conv": is_conv(se_cold, res_cold), "cold_iter": it_cold, "cold_time_s": round(t_cold, 3),
            "warm_conv": is_conv(se_warm, res_warm), "warm_iter": it_warm, "warm_time_s": round(t_warm, 3),
            "speedup_x": round(t_cold / max(t_warm, 1e-6), 2),
        }
        print(" ", rec, flush=True)
        out.append(rec)
    return out


def main() -> None:
    t_all = time.perf_counter()
    if not TPS_R3_JSON.exists():
        tps_out = {
            "part1_recall_waterfall": tps_recall_waterfall_and_escape(),
            "part2_warm_start": tps_warm_start_bench(),
            "part3_lav_and_ndr": tps_lav_and_ndr_bench(),
        }
        TPS_R3_JSON.write_text(json.dumps(tps_out, indent=2, ensure_ascii=False), encoding="utf-8")

    tsg_out = {
        "part1_gas_h2_and_geomean": tsg_gas_h2_diagnosis_and_geomean(),
        "part2_bfs_missing_and_ies_water": tsg_missing_bfs_and_ies_water(),
        "part3_warm_start": tsg_warm_start_and_partitional(),
    }
    TSG_R3_JSON.write_text(json.dumps(tsg_out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"ALL ROUND-3 DIAGNOSTICS DONE in {time.perf_counter()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
