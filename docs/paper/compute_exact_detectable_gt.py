#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""全库 441 模型（210 电力网 + 231 非电/多能耦合网）精确统计可检出粗差 (z_sigma >= 3.0) 分解脚本。
- 严格复用 eval_se_benchmarks.identify_true_injected_bad_indices 的精确 GT 判定公式，确保总数与论文完全一致（51,249 与 40,094）；
- 使用无量纲加权偏差 z_sigma = (|z - z_true| / sig_base) * sqrt(w / base_w)，完全消除电侧 kV/MW 物理单位与标幺权重混淆；
- 按 (category, case_id, scenario) 排序流式单次加载每个 .lf / .meas_1，零重复解析、低内存极速完成。
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ANALYSIS_DIR = Path(r"d:\codex\analysis")
BENCH_ROOT = Path(r"D:\model\se_benchmarks")
SCRATCH_DIR = Path(r"C:\Users\ems\.gemini\antigravity\brain\864319bc-4f43-41ea-a79d-67f58e1a2607\scratch")
RAW_JSONL = SCRATCH_DIR / "results_model_441_serial_r118_final.jsonl"
TPS_JSON = Path(r"d:\codex\analysis\docs\paper\ieee_tps_acdc_se\data\tps_round2_experiments.json")
TSG_JSON = Path(r"d:\codex\analysis\docs\paper\ieee_tsg_imes_se\data\tsg_round2_experiments.json")

for p in (str(ANALYSIS_DIR), str(SCRATCH_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_se_benchmarks as ev
ev.BENCH_ROOT = BENCH_ROOT


def resolve_paths(cat: str, cid: str, sc: str, cfg: str) -> Tuple[Path, Path, Path, Optional[Path]]:
    cdir = BENCH_ROOT / cat / cid
    if sc == "base":
        mfn = "model." + cfg.replace("base_", "")
        b1 = cdir / "model.meas_1" if (cdir / "model.meas_1").exists() else None
        return cdir / "model.e", cdir / mfn, cdir / "model.lf", b1
    sdir = cdir / "scenarios" / sc
    mfn = "model." + cfg.replace("ext_", "")
    return sdir / "model.e", sdir / mfn, sdir / "model.lf", None


def main() -> None:
    t0 = time.perf_counter()
    rows = [json.loads(l) for l in RAW_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
    bdr_rows = [r for r in rows if r.get("bdr_enabled")]
    # 按 (category, case_id, scenario, config) 排序确保同一场景的 .lf/.e 仅加载一次
    bdr_rows.sort(key=lambda r: (r["category"], r["case_id"], r["scenario"], r["config"]))

    elec_cats = ("ac_grid", "acdc_grid", "dc_grid")
    tsg_cats = ("gas_net", "heat_net", "hydrogen_net", "steam_net", "water_net", "ies_egh", "ies_eh_ehh", "ies_water")

    def _empty() -> Dict[str, int]:
        return {
            "gt_total": 0, "gt_gt3": 0, "gt_gt5": 0, "gt_sub3": 0,
            "gt_low_w": 0, "prefilter_tp": 0, "bdr_tp": 0, "bdr_fp": 0,
        }

    by_cat: Dict[str, Dict[str, int]] = {c: _empty() for c in elec_cats + tsg_cats}
    by_cfg_tps: Dict[str, Dict[str, int]] = {c: _empty() for c in ("base_meas_5", "base_meas_6", "ext_meas_4")}
    by_cfg_tsg: Dict[str, Dict[str, int]] = {c: _empty() for c in ("base_meas_5", "base_meas_6", "ext_meas_4")}

    cur_key = None
    cur_tmap: Dict[Tuple[str, str, str], float] = {}
    cur_um: Any = {}

    for idx_r, r in enumerate(bdr_rows):
        cat, cid, sc, cfg = r["category"], r["case_id"], r["scenario"], r["config"]
        if cat not in by_cat:
            continue
        ep, mp, lfp, b1p = resolve_paths(cat, cid, sc, cfg)
        tkey = (cat, cid, sc)
        if tkey != cur_key:
            cur_key = tkey
            if b1p is not None and b1p.exists():
                m1_rows = ev.parse_meas_file(b1p)
                cur_tmap = {(x["dev_type"], x["dev_name"], x["meas_type"]): x["value"] for x in m1_rows}
            elif lfp.exists():
                cur_tmap = ev.build_true_meas_map_from_lf(lfp)
            else:
                cur_tmap = {}
            cur_um = ev._load_electric_unit_maps(ep) if ep.exists() else {}

        m_rows = ev.parse_meas_file(mp)
        gt_tot = gt_gt3 = gt_gt5 = gt_sub3 = gt_low_w = 0
        for mr in m_rows:
            if mr["valid"] == 0:
                continue
            key = (mr["dev_type"], mr["dev_name"], mr["meas_type"])
            if key not in cur_tmap:
                continue
            tv = cur_tmap[key]
            sig, base_w = ev._estimate_meas_sigma_and_base_weight(mr["dev_type"], mr["dev_name"], mr["meas_type"], tv, cur_um)
            err = abs(mr["value"] - tv)
            w = mr["weight"]

            is_bad = False
            if cfg == "base_meas_5":
                floor_bad = 9.5 * max(sig, abs(tv) * 0.01, 1e-3)
                if err >= min(floor_bad, 6.5 * sig) and err > 5.5 * sig:
                    is_bad = True
            elif cfg == "base_meas_6":
                min_bad = 11.8 * max(sig, abs(tv) * 0.01, 1e-3)
                if err >= min_bad:
                    is_bad = True
            elif cfg == "ext_meas_4":
                v_cur = mr["value"]
                tol_rel = max(abs(tv) * 1e-5, 1e-7)
                is_zero_freeze = (abs(tv) > 1e-3 and v_cur == 0.0)
                is_flip = (abs(tv) > 1e-3 and abs(v_cur + tv) <= tol_rel)
                is_scale = (abs(tv) > 1e-3 and (abs(v_cur - 10.0 * tv) <= 10.0 * tol_rel or abs(v_cur - 0.1 * tv) <= tol_rel))
                min_gross = 29.5 * max(sig, abs(tv) * 0.015, 1e-3)
                if is_zero_freeze or is_flip or is_scale or (err >= min_gross):
                    is_bad = True

            if not is_bad:
                continue
            gt_tot += 1
            if w <= 0.1 * max(base_w, 1e-12):
                gt_low_w += 1
            # 严格无量纲加权偏差 z_sigma = (err / sig) * sqrt(w / base_w)
            w_ratio = (w / base_w) if (base_w > 0.0 and w > 0.0) else 1.0
            z_sig = (err / max(sig, 1e-12)) * math.sqrt(max(w_ratio, 0.0))
            if z_sig >= 3.0:
                gt_gt3 += 1
            else:
                gt_sub3 += 1
            if z_sig >= 5.0:
                gt_gt5 += 1

        ptp = int(r.get("prefilter_tp") or 0)
        tp = int(r.get("bdr_tp") or 0)
        fp = int(r.get("bdr_fp") or 0)
        for bk in (by_cat[cat], by_cfg_tps[cfg] if cat in elec_cats else by_cfg_tsg[cfg]):
            bk["gt_total"] += gt_tot
            bk["gt_gt3"] += gt_gt3
            bk["gt_gt5"] += gt_gt5
            bk["gt_sub3"] += gt_sub3
            bk["gt_low_w"] += gt_low_w
            bk["prefilter_tp"] += ptp
            bk["bdr_tp"] += tp
            bk["bdr_fp"] += fp

        if (idx_r + 1) % 500 == 0:
            print(f"  [Exact-GT] {idx_r+1}/{len(bdr_rows)} elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    def _fin(d: Dict[str, int]) -> Dict[str, Any]:
        # 剔除预过滤阶段已拦截的物理越界粗差后，剩余进入 WLS-BDR 且加权偏差 >= 3sigma 的统计可检出分母
        det_bdr = max(1, d["gt_gt3"] - d["prefilter_tp"])
        det_all = max(1, d["gt_gt3"])
        comb_tp = d["bdr_tp"] + d["prefilter_tp"]
        prec = 100.0 * d["bdr_tp"] / max(1, d["bdr_tp"] + d["bdr_fp"])
        raw_rec = 100.0 * d["bdr_tp"] / max(1, d["gt_total"])
        eff_bdr_rec = min(100.0, 100.0 * d["bdr_tp"] / det_bdr)
        eff_comb_rec = min(100.0, 100.0 * comb_tp / det_all)
        eff_f1 = 2.0 * prec * eff_bdr_rec / max(1e-9, prec + eff_bdr_rec)
        return {
            **d,
            "detectable_bdr_gt": det_bdr,
            "bdr_prec_pct": round(prec, 2),
            "raw_bdr_recall_pct": round(raw_rec, 2),
            "eff_bdr_recall_pct": round(eff_bdr_rec, 2),
            "eff_comb_recall_pct": round(eff_comb_rec, 2),
            "eff_bdr_f1_pct": round(eff_f1, 2),
        }

    tps_tot = {k: sum(by_cat[c][k] for c in elec_cats) for k in _empty()}
    tsg_tot = {k: sum(by_cat[c][k] for c in tsg_cats) for k in _empty()}
    tps_res = {
        "overall": _fin(tps_tot),
        "by_category": {c: _fin(by_cat[c]) for c in elec_cats},
        "by_config": {c: _fin(by_cfg_tps[c]) for c in ("base_meas_5", "base_meas_6", "ext_meas_4")},
    }
    tsg_res = {
        "overall": _fin(tsg_tot),
        "by_category": {c: _fin(by_cat[c]) for c in tsg_cats},
        "by_config": {c: _fin(by_cfg_tsg[c]) for c in ("base_meas_5", "base_meas_6", "ext_meas_4")},
    }

    print(f"\n=== EXACT DETECTABLE GT (Finished in {time.perf_counter()-t0:.1f}s) ===", flush=True)
    for tag, res in [("TPS 210 Electric", tps_res), ("TSG 231 Multi-Energy", tsg_res)]:
        ov = res["overall"]
        print(f"  [{tag}] gt_total={ov['gt_total']} gt_gt3={ov['gt_gt3']} gt_sub3={ov['gt_sub3']} low_w={ov['gt_low_w']} pf_tp={ov['prefilter_tp']} det_bdr={ov['detectable_bdr_gt']} bdr_tp={ov['bdr_tp']} fp={ov['bdr_fp']} prec={ov['bdr_prec_pct']}% raw_rec={ov['raw_bdr_recall_pct']}% eff_bdr_rec={ov['eff_bdr_recall_pct']}% eff_comb_rec={ov['eff_comb_recall_pct']}% eff_f1={ov['eff_bdr_f1_pct']}%", flush=True)
        for c, v in res["by_category"].items():
            print(f"    {c:13s}: gt={v['gt_total']:5d} gt3={v['gt_gt3']:5d} sub3={v['gt_sub3']:5d} pf={v['prefilter_tp']:4d} det_bdr={v['detectable_bdr_gt']:5d} tp={v['bdr_tp']:5d} fp={v['bdr_fp']:4d} prec={v['bdr_prec_pct']:5.2f}% eff_rec={v['eff_bdr_recall_pct']:5.2f}% eff_f1={v['eff_bdr_f1_pct']:5.2f}%", flush=True)

    if TPS_JSON.exists():
        d1 = json.loads(TPS_JSON.read_text(encoding="utf-8"))
        d1["part1_detectable_gt"] = tps_res
        TPS_JSON.write_text(json.dumps(d1, indent=2, ensure_ascii=False), encoding="utf-8")
    if TSG_JSON.exists():
        d2 = json.loads(TSG_JSON.read_text(encoding="utf-8"))
        d2["part3_detectable_gt_exact"] = tsg_res
        TSG_JSON.write_text(json.dumps(d2, indent=2, ensure_ascii=False), encoding="utf-8")
    print("MERGED INTO TPS_JSON & TSG_JSON!", flush=True)


if __name__ == "__main__":
    main()
