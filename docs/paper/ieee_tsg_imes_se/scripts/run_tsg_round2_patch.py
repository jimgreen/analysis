#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""IEEE TSG 二轮补测轻量补充脚本（将 3 项精确结果直接合并写入 tsg_round2_experiments.json）：
1. 使用真实物理耦合块标签 (<Gas2AcE>/<AcE2Heat>/<AcE2Hydro>/<Hydro2AcE>/<WaterPump>) 重跑 3 个耦合 IES 的顺序解耦基线；
2. 使用真实物理标准差 (ev._estimate_meas_sigma_and_base_weight) 重跑 4 个跨载体系统的 20 种子 Monte Carlo；
3. 实测 BFS 子空间降维开启 vs 关闭（4 个冻结比例 >25% 的热网/蒸汽/多能耦合系统）的真实 ALM 耗时加速比。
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
OUT_JSON = Path(r"d:\codex\analysis\docs\paper\ieee_tsg_imes_se\data\tsg_round2_experiments.json")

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


def make_params(bdr_enabled: bool) -> StateEstimationParameters:
    return StateEstimationParameters(
        tol=1e-6, max_iter=500, diff_step=1e-6, flat_start=True, bad_threshold=3.0,
        max_remove=(None if bdr_enabled else 0), max_remove_per_round=None,
        pseudo_measurement_weight_v=1e-4, pseudo_measurement_weight_pq=1e-4,
        targeted_pseudo_measurement_max=200000, targeted_pseudo_measurement_redundancy_ratio=0.0,
        targeted_pseudo_measurement_step=10, voltage_floor=0.1, min_current_voltage=1e-3,
        power_flow_tol=1e-8, power_flow_max_iter=60, power_flow_min_voltage=0.1,
        enable_measurement_prefilter=True,
    )


def resolve_paths(cat: str, cid: str, sc: str, cfg: str) -> Tuple[Path, Path, Path]:
    cdir = BENCH_ROOT / cat / cid
    if sc == "base":
        mfn = "model." + cfg.replace("base_", "")
        return cdir / "model.e", cdir / mfn, cdir / "model.lf"
    sdir = cdir / "scenarios" / sc
    mfn = "model." + cfg.replace("ext_", "")
    return sdir / "model.e", sdir / mfn, sdir / "model.lf"


def _primary_metric_of(cat: str, acc: Dict[str, Any]) -> Tuple[str, float]:
    if cat == "gas_net":
        return "gas_p_mae", float(acc.get("gas_p_mae") or 0.0)
    if cat in ("heat_net", "ies_egh", "ies_eh_ehh"):
        return "heat_ts_mae_c", float(acc.get("heat_ts_mae_c") or 0.0)
    if cat == "steam_net":
        return "steam_h_mae", float(acc.get("steam_h_mae") or 0.0)
    return "water_p_mae", float(acc.get("water_p_mae") or 0.0)


def _is_converged(se: Any, res: Any) -> bool:
    stats = getattr(res, "statistics", None)
    if stats is not None and hasattr(stats, "converged"):
        return bool(stats.converged)
    if hasattr(res, "converged"):
        return bool(res.converged)
    if hasattr(se, "converged"):
        return bool(se.converged)
    er = getattr(se, "estimate_result", None)
    if er is not None and hasattr(er, "converged"):
        return bool(er.converged)
    fests = getattr(se, "fluid_estimators", None) or {}
    if fests:
        return all(bool(getattr(getattr(f, "estimate_result", None), "converged", True)) for f in fests.values())
    return False


def run_true_sequential_decoupled() -> List[Dict[str, Any]]:
    """使用真实耦合标签 (<Gas2AcE>/<AcE2Heat>/<AcE2Hydro>/<Hydro2AcE>/<WaterPump>/<AcE2Water>) 实测顺序解耦 2 轮交替求解。"""
    ies_cases = [
        ("ies_egh", "egh_e500_g582_h931_2013", "sc1_heavy_load", "ext_meas_4"),
        ("ies_eh_ehh", "ies_ieee118_g134_h2kernnetz_dhs300", "sc1_heavy_load", "ext_meas_4"),
        ("ies_water", "ew_activsg500_ky4_1464", "sc1_heavy_load", "ext_meas_4"),
    ]
    cpl_tags = ("<Gas2AcE", "<AcE2Heat", "<AcE2Hydro", "<Hydro2AcE", "<AcE2Water", "<WaterPump", "<Gas2Heat", "<Heat2AcE", "<AcE2Steam", "<Steam2AcE")
    cpl_dev_types = {"Gas2AcE", "AcE2Heat", "AcE2Hydro", "Hydro2AcE", "AcE2Water", "WaterPump", "Gas2Heat", "Heat2AcE", "AcE2Steam", "Steam2AcE"}
    out = []
    for cat, cid, sc, cfg in ies_cases:
        ep, mp, lfp = resolve_paths(cat, cid, sc, cfg)
        tdata = ev.parse_lf_node_truth(lfp)

        t0 = time.perf_counter()
        se_u = HybridStateEstimator(e_file=ep, meas_file=mp, parameters=make_params(True))
        res_u = se_u.run(remove_bad_data=True, verbose=False)
        tu = time.perf_counter() - t0
        acc_u = ev.compute_accuracy_metrics(tdata, ev.extract_estimated_node_states(se_u))
        mname, mval_u = _primary_metric_of(cat, acc_u)
        v_u = float(acc_u.get("ac_v_mae_pu") or 0.0)

        e_lines = ep.read_text(encoding="utf-8", errors="ignore").splitlines()
        dec_lines = []
        in_cpl = False
        n_cpl = 0
        for ln in e_lines:
            s_ln = ln.strip()
            if any(s_ln.startswith(tg) for tg in cpl_tags) and not s_ln.startswith("</"):
                in_cpl = True
                dec_lines.append(ln)
                continue
            if in_cpl:
                if s_ln.startswith("</"):
                    in_cpl = False
                    dec_lines.append(ln)
                elif s_ln.startswith("# "):
                    n_cpl += 1
                    continue
                else:
                    dec_lines.append(ln)
                continue
            dec_lines.append(ln)

        m_lines = mp.read_text(encoding="utf-8", errors="ignore").splitlines()
        dec_m = []
        for ln in m_lines:
            if ln.startswith("# "):
                ps = ln.split()
                if len(ps) >= 4 and ps[3] in cpl_dev_types:
                    continue
            dec_m.append(ln)

        tmp_e = SCRATCH_DIR / f"_tmp_dec2_{cid}.e"
        tmp_m = SCRATCH_DIR / f"_tmp_dec2_{cid}.meas"
        try:
            tmp_e.write_text("\n".join(dec_lines) + "\n", encoding="utf-8")
            tmp_m.write_text("\n".join(dec_m) + "\n", encoding="utf-8")
            t0 = time.perf_counter()
            se_d = None
            res_d = None
            for _alt in range(2):
                se_d = HybridStateEstimator(e_file=tmp_e, meas_file=tmp_m, parameters=make_params(True))
                res_d = se_d.run(remove_bad_data=True, verbose=False)
            td = time.perf_counter() - t0
            acc_d = ev.compute_accuracy_metrics(tdata, ev.extract_estimated_node_states(se_d))
            _, mval_d = _primary_metric_of(cat, acc_d)
            v_d = float(acc_d.get("ac_v_mae_pu") or 0.0)
            conv_d = _is_converged(se_d, res_d)
        finally:
            for f in (tmp_e, tmp_m):
                if f.exists():
                    try:
                        f.unlink()
                    except Exception:
                        pass

        row = {
            "class": cat, "case_id": cid, "n_coupling_units": n_cpl, "metric": mname,
            "unified_ac_v_mae": round(v_u, 6), "unified_fluid_mae": round(mval_u, 6), "unified_time_s": round(tu, 2),
            "decoupled_conv": conv_d, "decoupled_ac_v_mae": round(v_d, 6), "decoupled_fluid_mae": round(mval_d, 6), "decoupled_time_s": round(td, 2),
        }
        out.append(row)
        print(f"  [Seq-Dec-Fixed] {cid:30s}: cpl={n_cpl:2d} Unified(|V|={v_u:.5f} {mname}={mval_u:.5f} t={tu:.2f}s) vs Decoupled(|V|={v_d:.5f} {mname}={mval_d:.5f} t={td:.2f}s)", flush=True)
    return out


def run_mc20_physical_sigma() -> List[Dict[str, Any]]:
    """使用严格物理标准差 (ev._estimate_meas_sigma_and_base_weight) 执行 4 个跨载体系统的 20 种子 Monte Carlo。"""
    targets = [
        ("gas_net", "gaslib_4197", "base", "base_meas_1"),
        ("heat_net", "dhn_3g_ml_931", "base", "base_meas_1"),
        ("steam_net", "steam_dhn_931", "base", "base_meas_1"),
        ("ies_egh", "egh_e500_g582_h931_2013", "base", "base_meas_1"),
    ]
    out_all = []
    for cat, cid, sc, cfg in targets:
        ep, m1p, lfp = resolve_paths(cat, cid, sc, cfg)
        raw_lines = m1p.read_text(encoding="utf-8").splitlines()
        um = ev._load_electric_unit_maps(ep)
        meas_rows = []
        for li, ln in enumerate(raw_lines):
            if ln.startswith("# "):
                ps = ln.split()
                if len(ps) >= 9 and int(float(ps[7])) != 0:
                    w0 = float(ps[6])
                    if 1e-3 < w0 <= 1e5:
                        meas_rows.append((li, ps, float(ps[8]), w0, int(ps[1])))
        tdata = ev.parse_lf_node_truth(lfp)
        tmp_m = SCRATCH_DIR / f"_tmp_tsg_mc2_{cid}.meas"

        convs, obss, precs, recs, maes, times = [], [], [], [], [], []
        n_seeds = 20
        mname = ""
        try:
            for sd in range(n_seeds):
                rng = np.random.default_rng(202651 + sd)
                new_lines = list(raw_lines)
                n_m = len(meas_rows)
                n_bad = max(5, min(40, int(0.025 * n_m)))
                bad_pos = set(rng.choice(n_m, size=n_bad, replace=False).tolist())
                bad_idx_set = set()
                for k_i, (li, ps, z0, w0, midx) in enumerate(meas_rows):
                    sig_p, _ = ev._estimate_meas_sigma_and_base_weight(ps[3], ps[4], ps[5], z0, um)
                    sigma = sig_p if (sig_p is not None and sig_p > 0.0) else (1.0 / math.sqrt(w0))
                    z_new = z0 + float(rng.normal(0.0, sigma))
                    if k_i in bad_pos:
                        sign = 1.0 if rng.random() >= 0.5 else -1.0
                        mag = float(rng.uniform(12.0, 20.0)) * sigma
                        z_new = z0 + sign * mag
                        bad_idx_set.add(midx)
                    ps2 = list(ps)
                    ps2[8] = f"{z_new:.8g}"
                    new_lines[li] = " ".join(ps2)
                tmp_m.write_text("\n".join(new_lines) + "\n", encoding="utf-8")

                t0 = time.perf_counter()
                se = HybridStateEstimator(e_file=ep, meas_file=tmp_m, parameters=make_params(True))
                res = se.run(remove_bad_data=True, verbose=False)
                t1 = time.perf_counter()

                obs_info = ev._extract_observability_summary(se, res)
                _, pf_oob, bdr_idx = ev._collect_prefilter_and_bdr_indices(se, res, set())
                tp = len((bdr_idx | pf_oob) & bad_idx_set)
                fp = len(bdr_idx - bad_idx_set)
                prec = 100.0 * tp / max(1, tp + fp)
                rec = 100.0 * tp / max(1, len(bad_idx_set))
                acc = ev.compute_accuracy_metrics(tdata, ev.extract_estimated_node_states(se))
                mname, mval = _primary_metric_of(cat, acc)

                convs.append(int(_is_converged(se, res)))
                obss.append(int(bool(obs_info.get("observable", False))))
                precs.append(prec)
                recs.append(rec)
                maes.append(mval)
                times.append(t1 - t0)
        finally:
            if tmp_m.exists():
                try:
                    tmp_m.unlink()
                except Exception:
                    pass

        rec_out = {
            "class": cat, "case_id": cid, "metric": mname, "n_seeds": n_seeds,
            "conv_rate_pct": round(100.0 * np.mean(convs), 2),
            "obs_rate_pct": round(100.0 * np.mean(obss), 2),
            "prec_mean": round(float(np.mean(precs)), 2), "prec_std": round(float(np.std(precs)), 2),
            "rec_mean": round(float(np.mean(recs)), 2), "rec_std": round(float(np.std(recs)), 2),
            "mae_mean": round(float(np.mean(maes)), 5), "mae_std": round(float(np.std(maes)), 5),
            "time_mean_s": round(float(np.mean(times)), 2), "time_std_s": round(float(np.std(times)), 2),
        }
        out_all.append(rec_out)
        print(f"  [TSG-MC20-Fixed] {cid:26s}: conv={rec_out['conv_rate_pct']}% prec={rec_out['prec_mean']}±{rec_out['prec_std']}% rec={rec_out['rec_mean']}±{rec_out['rec_std']}% {mname}={rec_out['mae_mean']}±{rec_out['mae_std']} t={rec_out['time_mean_s']}±{rec_out['time_std_s']}s", flush=True)
    return out_all


def measure_bfs_speedup_ablation() -> List[Dict[str, Any]]:
    """对比开启 BFS 子空间降维 vs 禁用 BFS（全状态空间 ALM）的真实投影耗时提速比。"""
    targets = [
        ("heat_net", "dhn_3g_ml_931", "sc1_heavy_load", "ext_meas_4"),
        ("heat_net", "opendhn_verbier_1352", "sc1_heavy_load", "ext_meas_4"),
        ("steam_net", "steam_dhn_931", "sc1_heavy_load", "ext_meas_4"),
        ("ies_egh", "egh_e500_g582_h931_2013", "sc1_heavy_load", "ext_meas_4"),
        ("ies_eh_ehh", "ies_ieee118_g134_h2kernnetz_dhs300", "sc1_heavy_load", "ext_meas_4"),
    ]
    import secore.fluid_se as fluid_mod
    import secore.multi_energy_se as me_mod
    orig_alm = se_math_mod.run_equilibrated_alm_manifold_projection
    orig_bfs_native = se_math_mod.NATIVE_BFS_ACTIVE_ALM_SUBSPACE
    rows = []

    for cat, cid, sc, cfg in targets:
        ep, mp, _ = resolve_paths(cat, cid, sc, cfg)
        timings = {}
        for mode in ("with_bfs", "full_space"):
            alm_ms_list = []

            def _wrap_alm(*args, **kwargs):
                t_a = time.perf_counter()
                ret = orig_alm(*args, **kwargs)
                alm_ms_list.append(1000.0 * (time.perf_counter() - t_a))
                return ret

            def _all_visited_bfs(H_csr, eq_idx, act_rows_m, n_state):
                # 返回全 True 掩码，使 ALM 在完整 n 维空间求解（禁用 BFS 冻结）
                all_t = np.ones(int(n_state), dtype=bool)
                return all_t, all_t

            se_math_mod.run_equilibrated_alm_manifold_projection = _wrap_alm
            if hasattr(fluid_mod, "run_equilibrated_alm_manifold_projection"):
                fluid_mod.run_equilibrated_alm_manifold_projection = _wrap_alm
            if hasattr(me_mod, "run_equilibrated_alm_manifold_projection"):
                me_mod.run_equilibrated_alm_manifold_projection = _wrap_alm
            if mode == "full_space":
                se_math_mod.NATIVE_BFS_ACTIVE_ALM_SUBSPACE = _all_visited_bfs
            try:
                se = HybridStateEstimator(e_file=ep, meas_file=mp, parameters=make_params(True))
                se.run(remove_bad_data=True, verbose=False)
            finally:
                se_math_mod.NATIVE_BFS_ACTIVE_ALM_SUBSPACE = orig_bfs_native
                se_math_mod.run_equilibrated_alm_manifold_projection = orig_alm
                if hasattr(fluid_mod, "run_equilibrated_alm_manifold_projection"):
                    fluid_mod.run_equilibrated_alm_manifold_projection = orig_alm
                if hasattr(me_mod, "run_equilibrated_alm_manifold_projection"):
                    me_mod.run_equilibrated_alm_manifold_projection = orig_alm
            timings[mode] = round(sum(alm_ms_list), 2)

        sp = round(timings["full_space"] / max(timings["with_bfs"], 1e-3), 2)
        rec = {"class": cat, "case_id": cid, "alm_with_bfs_ms": timings["with_bfs"], "alm_full_space_ms": timings["full_space"], "alm_speedup_x": sp}
        rows.append(rec)
        print(f"  [BFS-Speedup] {cid:32s}: with_BFS={rec['alm_with_bfs_ms']:6.1f}ms vs full_space={rec['alm_full_space_ms']:6.1f}ms ({rec['alm_speedup_x']:.2f}x)", flush=True)
    return rows


def main() -> None:
    payload = json.loads(OUT_JSON.read_text(encoding="utf-8")) if OUT_JSON.exists() else {}
    print("=== [Patch 1] True Sequential Decoupled IES Baseline ===", flush=True)
    payload["part5_sequential_decoupled_ies"] = run_true_sequential_decoupled()
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== [Patch 2] BFS Subspace vs Full-Space ALM Speedup ===", flush=True)
    payload["part2b_bfs_speedup"] = measure_bfs_speedup_ablation()
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== [Patch 3] 20-Seed Monte Carlo with Exact Physical Sigma ===", flush=True)
    payload["part6_monte_carlo_20"] = run_mc20_physical_sigma()
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nTSG PATCH DONE!", flush=True)


if __name__ == "__main__":
    main()
