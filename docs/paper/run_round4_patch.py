#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""补丁脚本（~30s）：
1. 补跑 TPS 中精确目录 sb_mvlv_urban_all 的漏检归因/Oracle 与 Warm IRLS-Huber / Warm Schweppe-GM；
2. 用正确精度键名 + _write_back=True + 多能内存权重覆写，精确跑完 TSG 10 跨载体系统的公平暖启动 IRLS-Huber & Scaled Schweppe-GM。
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

ANALYSIS_DIR = Path(r"d:\codex\analysis")
BENCH_ROOT = Path(r"D:\model\se_benchmarks")
SCRATCH_DIR = Path(r"C:\Users\ems\.gemini\antigravity\brain\864319bc-4f43-41ea-a79d-67f58e1a2607\scratch")
TPS_R4_JSON = Path(r"d:\codex\analysis\docs\paper\ieee_tps_acdc_se\data\tps_round4_experiments.json")
TSG_R4_JSON = Path(r"d:\codex\analysis\docs\paper\ieee_tsg_imes_se\data\tsg_round4_experiments.json")

for p in (str(ANALYSIS_DIR), str(SCRATCH_DIR), str(ANALYSIS_DIR / "docs" / "paper")):
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_se_benchmarks as ev
ev.BENCH_ROOT = BENCH_ROOT
import run_round4_hardcore_fixes as r4
from secore.hybrid_se import HybridStateEstimator


def run_warm_tsg_m_estimator(ep: Path, mp: Path, mode: str, n_rounds: int, is_me: bool) -> Tuple[HybridStateEstimator, float, bool]:
    se = HybridStateEstimator(e_file=ep, meas_file=mp, parameters=r4.make_params(False, flat_start=True))
    t0 = time.perf_counter()
    se.run(remove_bad_data=False, verbose=False)
    er = getattr(se, "estimate_result", None)
    if er is None or getattr(er, "x", None) is None or getattr(er, "residual", None) is None:
        return se, time.perf_counter() - t0, False

    fmap = getattr(se, "fluid_estimators", None) or {}
    fse = next(iter(fmap.values())) if ((not is_me) and len(fmap) == 1) else None

    tbl = getattr(er, "measurement_table", None) or getattr(getattr(er, "measurements", None), "table", None)
    w_base = np.asarray(tbl.weight, dtype=np.float64).copy()
    idx_arr = np.asarray(tbl.idx, dtype=np.int64).ravel()
    real_mask = (idx_arr > 0) & np.isfinite(w_base) & (w_base > 1e-3) & (w_base <= 1e5)

    # 收集多能系统所有需要同步覆写权重的 table 引用
    me_tables = [tbl]
    for obj in (se, getattr(se, "_delegate_estimator", None)):
        if obj is not None:
            t2 = getattr(getattr(obj, "measurements", None), "table", None)
            if t2 is not None and t2 is not tbl and int(np.asarray(t2.weight).size) == w_base.size:
                me_tables.append(t2)

    x_cur = np.asarray(er.x, dtype=np.float64).copy()
    r_cur = np.asarray(er.residual, dtype=np.float64).ravel()
    obs_cached = getattr(er, "observability", None)

    w_real = w_base[real_mask]
    w_med_global = float(np.median(w_real)) if w_real.size else 1.0
    omega = np.ones_like(w_base)
    omega[real_mask] = np.minimum(1.0, np.power(w_med_global / np.maximum(w_base[real_mask], 1e-12), 0.25))
    mt_arr = getattr(tbl, "meas_type_code", None)
    if mt_arr is None:
        mt_arr = getattr(tbl, "meas_type", None)
    mt_arr = np.asarray(mt_arr).ravel() if mt_arr is not None else np.zeros(w_base.size, dtype=np.int64)
    dec_arr = np.floor(np.log10(np.maximum(w_base, 1e-12))).astype(np.int64)

    rm_idx = np.flatnonzero(real_mask)
    buckets: Dict[Tuple[Any, int], np.ndarray] = {}
    if mode == "scaled_gm":
        tmp_b: Dict[Tuple[Any, int], List[int]] = {}
        for pos in rm_idx.tolist():
            tmp_b.setdefault((mt_arr[pos], int(dec_arr[pos])), []).append(pos)
        buckets = {k: np.asarray(v, dtype=np.int64) for k, v in tmp_b.items() if len(v) >= 8}

    last_er = er
    for rd in range(1, n_rounds):
        w_new = w_base.copy()
        u = np.sqrt(np.maximum(w_base, 0.0)) * np.abs(r_cur)
        if mode == "huber":
            c = 1.345
            scale = np.where(u > c, c / np.maximum(u, 1e-12), 1.0)
            w_new[real_mask] = np.maximum(w_base[real_mask] * scale[real_mask], 1e-6 * w_base[real_mask])
        else:
            u_r = u[real_mask]
            sig_g = max(1.0, float(np.median(u_r)) / 0.6745) if u_r.size else 1.0
            sig_vec = np.full_like(u, sig_g)
            for bi in buckets.values():
                sig_vec[bi] = max(1.0, float(np.median(u[bi])) / 0.6745)
            c_vec = 1.5 * sig_vec * omega
            z_sc = u / np.maximum(c_vec, 1e-12)
            scale = np.where(z_sc > 1.0, 1.0 / (1.0 + (z_sc - 1.0) ** 2), 1.0) * omega
            w_new[real_mask] = np.maximum(w_base[real_mask] * scale[real_mask], 1e-6 * w_base[real_mask])

        is_last = (rd == n_rounds - 1)
        if is_me or fse is None:
            for t_ref in me_tables:
                t_ref.weight[:] = w_new
            # 对耦合多能使用原生 _estimate_multi_energy 暖启动求解
            last_er = se._estimate_multi_energy(
                x0=x_cur, observability=obs_cached, _skip_terminal_alm=(not is_last),
                verbose=False, final_diagnostics=is_last,
            )
            se.estimate_result = last_er
        else:
            last_er = fse.estimate(
                x0=x_cur, observability=obs_cached, _weight_override=w_new,
                _skip_terminal_alm=(not is_last), _write_back=is_last,
            )
            fse.estimate_result = last_er
            se.estimate_result = last_er
        if last_er is not None and getattr(last_er, "x", None) is not None and getattr(last_er, "residual", None) is not None:
            x_cur = np.asarray(last_er.x, dtype=np.float64).copy()
            r_cur = np.asarray(last_er.residual, dtype=np.float64).ravel()

    if is_me or fse is None:
        for t_ref in me_tables:
            t_ref.weight[:] = w_base
    dt = time.perf_counter() - t0
    return se, dt, bool(getattr(last_er, "converged", False))


def main() -> None:
    # 2. 精确跑完 TSG 10 系统公平暖启动基线（Patch 1 sb_mvlv_urban_all 已落盘 TPS_R4_JSON）
    print("=== [Patch 2] TSG 10 跨载体公平暖启动基线 ===", flush=True)
    cases = [
        ("gas_net", "gaslib_4197", "sc1_heavy_load", "ext_meas_4", "gas_p_mae"),
        ("heat_net", "dhn_3g_ml_931", "sc1_heavy_load", "ext_meas_4", "heat_ts_mae_c"),
        ("heat_net", "dhn_5g_mm_221", "sc3_n1_contingency", "ext_meas_4", "heat_ts_mae_c"),
        ("hydrogen_net", "h2_gaslib4197_4197", "sc1_heavy_load", "ext_meas_4", "hydro_p_mae"),
        ("steam_net", "steam_dhn_931", "sc1_heavy_load", "ext_meas_4", "steam_h_mae"),
        ("steam_net", "steam_gaslib582", "sc1_heavy_load", "ext_meas_4", "steam_h_mae"),
        ("water_net", "w_57460", "sc1_heavy_load", "ext_meas_4", "water_p_mae"),
        ("ies_egh", "egh_e500_g582_h931_2013", "sc1_heavy_load", "ext_meas_4", "heat_ts_mae_c"),
        ("ies_eh_ehh", "ies_ieee118_g134_h2kernnetz_dhs300", "sc1_heavy_load", "ext_meas_4", "heat_ts_mae_c"),
        ("ies_water", "ew_activsg500_ky4_1464", "sc1_heavy_load", "ext_meas_4", "water_p_mae"),
    ]
    tsg_warm = []
    for cat, cid, sc, cfg, mkey in cases:
        ep, mp, lfp, _ = r4.resolve_paths(cat, cid, sc, cfg)
        truth = ev.parse_lf_node_truth(lfp)
        is_me = cat.startswith("ies_")
        se_h, t_h, c_h = run_warm_tsg_m_estimator(ep, mp, "huber", 4, is_me)
        mae_h = float(ev.compute_accuracy_metrics(truth, ev.extract_estimated_node_states(se_h)).get(mkey) or 0.0)
        se_g, t_g, c_g = run_warm_tsg_m_estimator(ep, mp, "scaled_gm", 5, is_me)
        mae_g = float(ev.compute_accuracy_metrics(truth, ev.extract_estimated_node_states(se_g)).get(mkey) or 0.0)
        rec = {
            "case_id": cid, "metric": mkey,
            "huber_conv": c_h, "huber_mae": round(mae_h, 5), "huber_time_s": round(t_h, 2),
            "gm_conv": c_g, "gm_mae": round(mae_g, 5), "gm_time_s": round(t_g, 2),
        }
        print(" ", rec, flush=True)
        tsg_warm.append(rec)

    tsg_d = json.loads(TSG_R4_JSON.read_text(encoding="utf-8"))
    tsg_d["part1_warm_baselines"] = tsg_warm
    TSG_R4_JSON.write_text(json.dumps(tsg_d, indent=2, ensure_ascii=False), encoding="utf-8")
    print("PATCH DONE", flush=True)


if __name__ == "__main__":
    main()
