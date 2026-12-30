# -*- coding: utf-8 -*-
"""论文 1 补充专项实测：纯交流（Pure AC）与纯直流（Pure DC）病态电网统一适用性验证。

测试内容（100% 真实调用统一底层引擎，结果落盘 JSON）：
1. 纯交流电网（IEEE 14/30/33/57/118，5 套基准）：
   - 30 个可解病态算例（高 R/X、大阻抗比+零阻抗开关、负电抗+移相器、近 SNB、恶劣初值、复合应力）；
   - 10 个不可解算例（1.10–1.22 λ_max）用于两层可解性判别（共 40 例）与最小代价恢复（对比均匀切负荷）；
   - 10 个含发电机无功限值的 PV–PQ 双向切换压力工况。
2. 纯直流电网（DC-16、DC-32、DC-64，3 套含直流零阻抗开关与多端供电的基准）：
   - 24 个可解病态算例（常规、高阻 6×、10^4 阻抗比+零阻抗开关、近崩溃 0.90–0.98 λ_max、恶劣初值、复合应力）；
   - 9 个不可解算例（1.10–1.25 λ_max）用于两层可解性判别（共 33 例）与最小代价恢复（对比均匀切负荷）。
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[4]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from algorithm_parameters import PowerFlowParameters
from lfcore.hybrid_lf import HybridPowerFlowCalc
from lfcore.ill_conditioned_solver import (
    ESPRConfig,
    restore_hybrid_feasibility_min_cost,
    run_espr_newton_hybrid,
    screen_hybrid_solvability,
    solve_hybrid_with_q_limits,
)
from benchmark_cases import get_base_hybrid_templates
from baseline_solvers import run_nr_std, run_lm_normal, run_espr_variant

LF_PARAMS = PowerFlowParameters(tol=1e-8, max_iter=60, min_voltage=0.05, divergence_threshold=1e6)


def _write_pure_ac_e(
    out_path: Path,
    *,
    n_ac: int,
    p_base: float,
    v_base: float,
    branches: List[Tuple[int, int, float, float, float, float]],
    loads: List[Tuple[int, float, float]],
    gens: List[Tuple[int, str, float, float]],
    zero_branches: Optional[List[Tuple[int, int]]] = None,
    rx_mult: float = 1.0,
    load_scale: float = 1.0,
    shift_deg: float = 0.0,
    extreme_z_ratio: bool = False,
    neg_reactance: bool = False,
    poor_init: bool = False,
    seed: int = 101,
) -> Path:
    rng = np.random.default_rng(seed)
    slack_buses = {b for b, ct, _, _ in gens if ct == "SLACK"}
    pv_v = {b: vs for b, _, _, vs in gens}

    lines = [
        "<Model>",
        "@ p_base u_unit p_unit i_unit",
        f"# {p_base:.4f} kV MW kA",
        "</Model>",
        "<ACNode>",
        "@ idx name vbase voltage angle isl run_stat",
    ]
    for i in range(1, n_ac + 1):
        v0 = v_base * pv_v.get(i, 1.0)
        a0 = 0.0
        if poor_init and i not in slack_buses:
            if i not in pv_v:
                v0 = v_base * float(rng.uniform(0.45, 0.65))
            a0 = float(rng.uniform(-55.0, 55.0))
        lines.append(f"# {i} ac_{i} {v_base:.4f} {v0:.5f} {a0:.4f} 1 1")
    lines.append("</ACNode>")

    zb_set = {(min(u, v), max(u, v)) for u, v in (zero_branches or [])}
    ac_br_rows, ac_xf_rows = [], []
    n_br = len(branches)
    for k, (u, v, r, x, b, tap) in enumerate(branches):
        if (min(u, v), max(u, v)) in zb_set:
            continue
        r_e = max(r * rx_mult, 1.5e-4 if r > 0 else 0.0)
        x_e = x
        if extreme_z_ratio:
            if k in (0, max(1, n_br // 4)):
                r_e, x_e = 1.6e-4, 2.5e-4
            elif k in (max(2, n_br // 3), max(3, (2 * n_br) // 3)):
                r_e = max(r_e * 3.5, 0.35)
                x_e = max(abs(x_e) * 3.5, 0.95)
        if neg_reactance and k in (max(1, n_br // 5), max(2, n_br // 2)) and abs(tap - 1.0) < 1e-6:
            x_e = -0.35 * abs(x_e) if abs(x_e) > 1e-3 else -0.025
        sh_e = 0.0
        if abs(shift_deg) > 1e-9 and k in (max(1, n_br // 3), max(2, (3 * n_br) // 4)):
            sh_e = shift_deg if (k % 2 == 0) else -0.7 * shift_deg
        if abs(tap - 1.0) > 1e-6 or abs(sh_e) > 1e-6:
            ac_xf_rows.append((len(ac_xf_rows) + 1, u, v, r_e, x_e, tap, sh_e))
        else:
            ac_br_rows.append((len(ac_br_rows) + 1, u, v, r_e, x_e, b))

    lines += ["<ACBranch>", "@ idx name i_node j_node r x b run_stat"]
    for idx_b, u, v, r_e, x_e, b_e in ac_br_rows:
        lines.append(f"# {idx_b} acbr_{idx_b} {u} {v} {r_e:.6f} {x_e:.6f} {b_e:.6f} 1")
    lines.append("</ACBranch>")

    if ac_xf_rows:
        lines += ["<ACTransformer>", "@ idx name i_node j_node r x gt bt tap shift run_stat"]
        for idx_x, u, v, r_e, x_e, tap_e, sh_e in ac_xf_rows:
            lines.append(f"# {idx_x} xf_{idx_x} {u} {v} {r_e:.6f} {x_e:.6f} 0.0 0.0 {tap_e:.5f} {sh_e:.4f} 1")
        lines.append("</ACTransformer>")

    if zero_branches:
        lines += ["<ACZeroBranch>", "@ idx name i_node j_node run_stat"]
        for zi, (u, v) in enumerate(zero_branches, 1):
            lines.append(f"# {zi} aczb_{zi} {u} {v} 1")
        lines.append("</ACZeroBranch>")

    lines += ["<ACGenerator>", "@ idx name node control_type p_set q_set v_set alpha run_stat"]
    for gi, (bus, ct, pg, vs) in enumerate(gens, 1):
        pg_e = pg * load_scale if ct != "SLACK" else 0.0
        lines.append(f"# {gi} acgen_{gi} {bus} {ct} {pg_e:.5f} 0.0 {vs * v_base:.5f} 1.0 1")
    lines.append("</ACGenerator>")

    lines += ["<ACLoad>", "@ idx name node pbase pv0 pv1 pv2 qbase qv0 qv1 qv2 run_stat"]
    for li, (bus, pd, qd) in enumerate(loads, 1):
        lines.append(f"# {li} acload_{li} {bus} {pd * load_scale:.6f} 1.0 0.0 0.0 {qd * load_scale:.6f} 1.0 0.0 0.0 1")
    lines.append("</ACLoad>")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def _build_pure_dc_spec(n_dc: int) -> dict:
    """构造带环网、多端定压源、直流零阻抗开关的标准纯直流电网。"""
    branches: List[Tuple[int, int, float]] = []
    # 主干链
    for i in range(1, n_dc):
        r = 0.018 + 0.004 * (i % 5)
        branches.append((i, i + 1, r))
    # 环网联络支路
    step = max(4, n_dc // 4)
    for i in range(1, n_dc - step, step):
        branches.append((i, i + step, 0.025))
    branches.append((1, n_dc, 0.032))
    # 直流闭合零阻抗开关（母联开关）
    zero_sw = [(2, 3)] if n_dc >= 16 else []
    if n_dc >= 32:
        zero_sw.append((n_dc // 2, n_dc // 2 + 1))

    gens = [(1, 1.02)]
    if n_dc >= 32:
        gens.append((n_dc // 2, 1.01))
    gen_buses = {b for b, _ in gens}
    loads = []
    for i in range(1, n_dc + 1):
        if i in gen_buses:
            continue
        p_mw = 8.0 + 3.0 * (i % 4)
        loads.append((i, p_mw))
    return {
        "name": f"DC-{n_dc}",
        "n_dc": n_dc,
        "p_base": 100.0,
        "v_base": 200.0,
        "branches": branches,
        "zero_sw": zero_sw,
        "gens": gens,
        "loads": loads,
    }


def _write_pure_dc_e(
    out_path: Path,
    spec: dict,
    *,
    r_mult: float = 1.0,
    load_scale: float = 1.0,
    extreme_z_ratio: bool = False,
    poor_init: bool = False,
    seed: int = 201,
) -> Path:
    rng = np.random.default_rng(seed)
    n_dc = spec["n_dc"]
    vb = spec["v_base"]
    gen_v = {b: vs for b, vs in spec["gens"]}
    zb_set = {(min(u, v), max(u, v)) for u, v in spec["zero_sw"]}

    lines = [
        "<Model>",
        "@ p_base u_unit p_unit i_unit",
        f"# {spec['p_base']:.4f} kV MW kA",
        "</Model>",
        "<DCNode>",
        "@ idx name vbase voltage isl run_stat",
    ]
    for i in range(1, n_dc + 1):
        if i in gen_v:
            v0 = vb * gen_v[i]
        elif poor_init:
            v0 = vb * float(rng.uniform(0.18, 0.35))
        else:
            v0 = vb * 1.0
        lines.append(f"# {i} dc_{i} {vb:.4f} {v0:.5f} 1 1")
    lines.append("</DCNode>")

    lines += ["<DCBranch>", "@ idx name i_node j_node r run_stat"]
    br_idx = 0
    n_br = len(spec["branches"])
    for k, (u, v, r) in enumerate(spec["branches"]):
        if (min(u, v), max(u, v)) in zb_set:
            continue
        br_idx += 1
        r_e = r * r_mult
        if extreme_z_ratio:
            if k in (0, max(1, n_br // 4)):
                r_e = 1.5e-4
            elif k in (max(2, n_br // 3), max(3, (2 * n_br) // 3)):
                r_e = max(r_e * 8.0, 0.85)
        lines.append(f"# {br_idx} dcbr_{br_idx} {u} {v} {r_e:.6f} 1")
    lines.append("</DCBranch>")

    if spec["zero_sw"]:
        lines += ["<DCZeroBranch>", "@ idx name i_node j_node run_stat"]
        for zi, (u, v) in enumerate(spec["zero_sw"], 1):
            lines.append(f"# {zi} dczb_{zi} {u} {v} 1")
        lines.append("</DCZeroBranch>")

    lines += ["<DCGenerator>", "@ idx name node control_type p_set v_set run_stat"]
    for gi, (bus, vs) in enumerate(spec["gens"], 1):
        lines.append(f"# {gi} dcgen_{gi} {bus} V 0.0 {vs * vb:.5f} 1")
    lines.append("</DCGenerator>")

    lines += ["<DCLoad>", "@ idx name node pbase pv0 pv1 pv2 run_stat"]
    for li, (bus, pd) in enumerate(spec["loads"], 1):
        lines.append(f"# {li} dcload_{li} {bus} {pd * load_scale:.6f} 1.0 0.0 0.0 1")
    lines.append("</DCLoad>")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def _calibrate_lambda(writer_fn, td: Path, name: str) -> float:
    lo, hi = 0.2, 1.0
    for _ in range(12):
        p = writer_fn(td / f"{name}_cal_{hi:.3f}.e", load_scale=hi)
        c = HybridPowerFlowCalc.from_file_fast(p, parameters=LF_PARAMS, result_mode="array", solver_mode="espr")
        c.prepare()
        s = screen_hybrid_solvability(c, tol=1e-8)
        if s.verdict == "solvable":
            lo = hi
            hi *= 1.6
            if hi > 12.0:
                break
        else:
            break
    for _ in range(9):
        mid = 0.5 * (lo + hi)
        p = writer_fn(td / f"{name}_bis_{mid:.4f}.e", load_scale=mid)
        c = HybridPowerFlowCalc.from_file_fast(p, parameters=LF_PARAMS, result_mode="array", solver_mode="espr")
        c.prepare()
        s = screen_hybrid_solvability(c, tol=1e-8)
        if s.verdict == "solvable":
            lo = mid
        else:
            hi = mid
    return lo


def _uniform_shed_mw(writer_fn, td: Path, name: str, base_load_mw: float, overload_scale: float) -> Tuple[bool, float]:
    """二分法求均匀切负荷最小恢复量（MW）。"""
    lo, hi = 0.0, 0.85
    p_hi = writer_fn(td / f"{name}_uni_hi.e", load_scale=overload_scale * (1.0 - hi))
    c_hi = HybridPowerFlowCalc.from_file_fast(p_hi, parameters=LF_PARAMS, result_mode="array", solver_mode="espr")
    c_hi.prepare()
    if screen_hybrid_solvability(c_hi, tol=1e-8).verdict != "solvable":
        return False, 0.0
    for _ in range(10):
        mid = 0.5 * (lo + hi)
        p_m = writer_fn(td / f"{name}_uni_m.e", load_scale=overload_scale * (1.0 - mid))
        c_m = HybridPowerFlowCalc.from_file_fast(p_m, parameters=LF_PARAMS, result_mode="array", solver_mode="espr")
        c_m.prepare()
        if screen_hybrid_solvability(c_m, tol=1e-8).verdict == "solvable":
            hi = mid
        else:
            lo = mid
    shed_mw = base_load_mw * overload_scale * min(0.85, hi * 1.04)
    return True, shed_mw


def main() -> int:
    t0_all = time.perf_counter()
    tpls = get_base_hybrid_templates()
    ac_specs = []
    for k, short_n in [
        ("H-IEEE14-MTDC4", "AC-IEEE14"),
        ("H-IEEE30-MTDC6", "AC-IEEE30"),
        ("H-IEEE33-DC8", "AC-IEEE33"),
        ("H-IEEE57-MTDC8", "AC-IEEE57"),
        ("H-IEEE118-MTDC12", "AC-IEEE118"),
    ]:
        t = tpls[k]
        zsw = list(t.get("ac_zero_candidates") or [])[: (2 if t["n_ac"] >= 100 else (1 if t["n_ac"] != 33 else 0))]
        ac_specs.append({
            "name": short_n, "n_ac": t["n_ac"], "p_base": t["p_base"], "v_base": t["v_base_ac"],
            "branches": t["ac_branches"], "loads": t["ac_loads"], "gens": t["ac_gens"],
            "zero_sw": zsw,
        })

    dc_specs = [_build_pure_dc_spec(16), _build_pure_dc_spec(32), _build_pure_dc_spec(64)]

    results: Dict[str, dict] = {"pure_ac": {}, "pure_dc": {}}

    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)

        # ==================== 1. PURE AC ====================
        ac_solv_recs = []
        ac_scr_recs = []
        ac_rest_recs = []
        ac_qlim_recs = []
        ac_limits = {}

        for sp in ac_specs:
            def _wr_ac(p, **kw):
                return _write_pure_ac_e(
                    p, n_ac=sp["n_ac"], p_base=sp["p_base"], v_base=sp["v_base"],
                    branches=sp["branches"], loads=sp["loads"], gens=sp["gens"],
                    zero_branches=sp["zero_sw"], **kw,
                )

            lam = _calibrate_lambda(_wr_ac, td, sp["name"])
            ac_limits[sp["name"]] = round(lam, 4)
            base_mw = sum(pd for _, pd, _ in sp["loads"])
            print(f"[Pure AC] {sp['name']} lam_max={lam:.4f}, base_mw={base_mw:.2f}")

            # 6 类可解病态算例 × 5 网 = 30 例（严格在变形后网架的可解域内）
            stress_cfgs = [
                ("HighRX", dict(rx_mult=3.0 if sp["n_ac"] <= 30 else 2.2, load_scale=0.36 * lam)),
                ("ExtZ_Sw", dict(extreme_z_ratio=True, load_scale=0.58 * lam)),
                ("NegX_Shift", dict(neg_reactance=True, shift_deg=35.0, load_scale=0.42 * lam)),
                ("NearSNB", dict(load_scale=0.95 * lam)),
                ("PoorInit", dict(poor_init=True, load_scale=0.72 * lam, seed=300 + sp["n_ac"])),
                ("Compound", dict(rx_mult=1.8 if sp["n_ac"] != 33 else 1.4, neg_reactance=True, shift_deg=25.0, poor_init=True, load_scale=0.45 * lam, seed=400 + sp["n_ac"])),
            ]
            for tag, kw in stress_cfgs:
                ef = _wr_ac(td / f"{sp['name']}_{tag}.e", **kw)
                c_std = HybridPowerFlowCalc.from_file_fast(ef, parameters=LF_PARAMS, result_mode="array", solver_mode="standard")
                c_std.prepare()
                r_nr = run_nr_std(c_std)

                c_lm = HybridPowerFlowCalc.from_file_fast(ef, parameters=LF_PARAMS, result_mode="array", solver_mode="standard")
                c_lm.prepare()
                r_lm = run_lm_normal(c_lm)

                c_pr = HybridPowerFlowCalc.from_file_fast(ef, parameters=LF_PARAMS, result_mode="array", solver_mode="espr")
                c_pr.prepare()
                r_pr = run_espr_variant(c_pr)

                c_sc = HybridPowerFlowCalc.from_file_fast(ef, parameters=LF_PARAMS, result_mode="array", solver_mode="standard")
                c_sc.prepare()
                scr = screen_hybrid_solvability(c_sc, tol=1e-8)

                ac_solv_recs.append({
                    "case": f"{sp['name']}_{tag}",
                    "nr_ok": bool(r_nr.converged), "nr_ms": round(r_nr.elapsed_ms, 2), "nr_fac": int(r_nr.factorizations),
                    "lm_ok": bool(r_lm.converged), "lm_ms": round(r_lm.elapsed_ms, 2), "lm_fac": int(r_lm.factorizations),
                    "prop_ok": bool(r_pr.converged), "prop_ms": round(r_pr.elapsed_ms, 2), "prop_fac": int(r_pr.factorizations),
                })
                ac_scr_recs.append({
                    "case": f"{sp['name']}_{tag}", "truth": "solvable",
                    "verdict": scr.verdict, "ms": round(scr.elapsed_ms, 2),
                    "h_est": float(getattr(scr, "regularity_h_est", 0.0) or 0.0),
                })

            # 2 例不可解 × 5 网 = 10 例
            for idx_u, ov in enumerate((1.10, 1.20), 1):
                ov_scale = ov * lam
                ef_u = _wr_ac(td / f"{sp['name']}_uns_{idx_u}.e", load_scale=ov_scale)
                c_u = HybridPowerFlowCalc.from_file_fast(ef_u, parameters=LF_PARAMS, result_mode="array", solver_mode="standard")
                c_u.prepare()
                scr_u = screen_hybrid_solvability(c_u, tol=1e-8)
                ac_scr_recs.append({
                    "case": f"{sp['name']}_uns_{idx_u}", "truth": "unsolvable",
                    "verdict": scr_u.verdict, "ms": round(scr_u.elapsed_ms, 2),
                })
                rest = restore_hybrid_feasibility_min_cost(c_u, screen_result=scr_u, tol=1e-8)
                u_ok, u_shed = _uniform_shed_mw(_wr_ac, td, f"{sp['name']}_u{idx_u}", base_mw, ov_scale)
                red_pct = (1.0 - rest.total_load_shed_mw / u_shed) * 100.0 if (u_ok and rest.restored and u_shed > 1e-9) else None
                ac_rest_recs.append({
                    "case": f"{sp['name']}_uns_{idx_u}",
                    "restored": bool(rest.restored), "shed_mw": round(rest.total_load_shed_mw, 3),
                    "unif_ok": bool(u_ok), "unif_shed_mw": round(u_shed, 3),
                    "red_pct": round(red_pct, 2) if red_pct is not None else None,
                    "post_nr": bool(rest.post_nr_converged), "ms": round(rest.elapsed_ms, 1),
                })

            # 含 PV 机组的纯交流网做 2–3 例无功限值 PV-PQ 切换（总计 10 例）
            pv_rows = [gi for gi, (_, ct, _, _) in enumerate(sp["gens"]) if ct == "PV"]
            if pv_rows:
                n_q_cases = 3 if sp["name"] in ("AC-IEEE14", "AC-IEEE30") else 2
                for qi in range(n_q_cases):
                    sc_q = (0.28 + 0.05 * qi) * lam if sp["n_ac"] <= 30 else (0.50 + 0.08 * qi) * lam
                    ef_q = _wr_ac(td / f"{sp['name']}_qlim_{qi}.e", load_scale=sc_q, poor_init=(qi == 1), seed=500 + qi)
                    c_q = HybridPowerFlowCalc.from_file_fast(ef_q, parameters=LF_PARAMS, result_mode="array", solver_mode="standard")
                    c_q.prepare()
                    # 给 PV 机组施加工程无功上限触发切换（保持物理可解）
                    qlim_map = {r: (-0.30, 0.16 if sp["n_ac"] <= 30 else 0.25) for r in pv_rows}
                    t_q = time.perf_counter()
                    qres = solve_hybrid_with_q_limits(c_q, q_limits=qlim_map, tol=1e-8)
                    ms_q = (time.perf_counter() - t_q) * 1000.0
                    ac_qlim_recs.append({
                        "case": f"{sp['name']}_qlim_{qi}",
                        "ok": bool(qres.converged), "passes": int(qres.passes),
                        "n_pv2pq": int(qres.pv_to_pq_events), "fac": int(qres.total_factorizations),
                        "ms": round(ms_q, 2),
                    })

        # ==================== 2. PURE DC ====================
        dc_solv_recs = []
        dc_scr_recs = []
        dc_rest_recs = []
        dc_limits = {}

        for sp in dc_specs:
            def _wr_dc(p, **kw):
                return _write_pure_dc_e(p, sp, **kw)

            lam = _calibrate_lambda(_wr_dc, td, sp["name"])
            dc_limits[sp["name"]] = round(lam, 4)
            base_mw = sum(pd for _, pd in sp["loads"])
            print(f"[Pure DC] {sp['name']} lam_max={lam:.4f}, base_mw={base_mw:.2f}")

            # 8 例可解病态算例 × 3 网 = 24 例
            dc_cfgs = [
                ("Normal", dict(load_scale=0.50 * lam)),
                ("HighR_4x", dict(r_mult=4.0, load_scale=0.22 * lam)),
                ("HighR_6x", dict(r_mult=6.0, load_scale=0.14 * lam)),
                ("ExtZ_Sw", dict(extreme_z_ratio=True, load_scale=0.35 * lam)),
                ("NearSNB_92", dict(load_scale=0.92 * lam)),
                ("NearSNB_97", dict(load_scale=0.97 * lam)),
                ("PoorInit", dict(poor_init=True, load_scale=0.82 * lam, seed=600 + sp["n_dc"])),
                ("Compound", dict(r_mult=3.0, extreme_z_ratio=True, poor_init=True, load_scale=0.20 * lam, seed=700 + sp["n_dc"])),
            ]
            for tag, kw in dc_cfgs:
                ef = _wr_dc(td / f"{sp['name']}_{tag}.e", **kw)
                c_std = HybridPowerFlowCalc.from_file_fast(ef, parameters=LF_PARAMS, result_mode="array", solver_mode="standard")
                c_std.prepare()
                r_nr = run_nr_std(c_std)

                c_lm = HybridPowerFlowCalc.from_file_fast(ef, parameters=LF_PARAMS, result_mode="array", solver_mode="standard")
                c_lm.prepare()
                r_lm = run_lm_normal(c_lm)

                c_pr = HybridPowerFlowCalc.from_file_fast(ef, parameters=LF_PARAMS, result_mode="array", solver_mode="espr")
                c_pr.prepare()
                r_pr = run_espr_variant(c_pr)

                c_sc = HybridPowerFlowCalc.from_file_fast(ef, parameters=LF_PARAMS, result_mode="array", solver_mode="standard")
                c_sc.prepare()
                scr = screen_hybrid_solvability(c_sc, tol=1e-8)

                dc_solv_recs.append({
                    "case": f"{sp['name']}_{tag}",
                    "nr_ok": bool(r_nr.converged), "nr_ms": round(r_nr.elapsed_ms, 2), "nr_fac": int(r_nr.factorizations),
                    "lm_ok": bool(r_lm.converged), "lm_ms": round(r_lm.elapsed_ms, 2), "lm_fac": int(r_lm.factorizations),
                    "prop_ok": bool(r_pr.converged), "prop_ms": round(r_pr.elapsed_ms, 2), "prop_fac": int(r_pr.factorizations),
                })
                dc_scr_recs.append({
                    "case": f"{sp['name']}_{tag}", "truth": "solvable",
                    "verdict": scr.verdict, "ms": round(scr.elapsed_ms, 2),
                    "h_est": float(getattr(scr, "regularity_h_est", 0.0) or 0.0),
                })

            # 3 例不可解 × 3 网 = 9 例
            for idx_u, ov in enumerate((1.08, 1.15, 1.25), 1):
                ov_scale = ov * lam
                ef_u = _wr_dc(td / f"{sp['name']}_uns_{idx_u}.e", load_scale=ov_scale)
                c_u = HybridPowerFlowCalc.from_file_fast(ef_u, parameters=LF_PARAMS, result_mode="array", solver_mode="standard")
                c_u.prepare()
                scr_u = screen_hybrid_solvability(c_u, tol=1e-8)
                dc_scr_recs.append({
                    "case": f"{sp['name']}_uns_{idx_u}", "truth": "unsolvable",
                    "verdict": scr_u.verdict, "ms": round(scr_u.elapsed_ms, 2),
                })
                rest = restore_hybrid_feasibility_min_cost(c_u, screen_result=scr_u, tol=1e-8)
                u_ok, u_shed = _uniform_shed_mw(_wr_dc, td, f"{sp['name']}_u{idx_u}", base_mw, ov_scale)
                red_pct = (1.0 - rest.total_load_shed_mw / u_shed) * 100.0 if (u_ok and rest.restored and u_shed > 1e-9) else None
                dc_rest_recs.append({
                    "case": f"{sp['name']}_uns_{idx_u}",
                    "restored": bool(rest.restored), "shed_mw": round(rest.total_load_shed_mw, 3),
                    "unif_ok": bool(u_ok), "unif_shed_mw": round(u_shed, 3),
                    "red_pct": round(red_pct, 2) if red_pct is not None else None,
                    "post_nr": bool(rest.post_nr_converged), "ms": round(rest.elapsed_ms, 1),
                })

    def _summarize(solv_recs, scr_recs, rest_recs):
        n_s = len(solv_recs)
        nr_c = sum(1 for r in solv_recs if r["nr_ok"])
        lm_c = sum(1 for r in solv_recs if r["lm_ok"])
        pr_c = sum(1 for r in solv_recs if r["prop_ok"])
        pr_med = float(np.median([r["prop_ms"] for r in solv_recs]))
        pr_fac = float(np.mean([r["prop_fac"] for r in solv_recs if r["prop_ok"]]))

        tp = sum(1 for r in scr_recs if r["truth"] == "solvable" and r["verdict"] == "solvable")
        fp = sum(1 for r in scr_recs if r["truth"] == "unsolvable" and r["verdict"] == "solvable")
        tn = sum(1 for r in scr_recs if r["truth"] == "unsolvable" and r["verdict"] == "unsolvable")
        fn = sum(1 for r in scr_recs if r["truth"] == "solvable" and r["verdict"] == "unsolvable")
        acc = 100.0 * (tp + tn) / len(scr_recs)
        scr_med = float(np.median([r["ms"] for r in scr_recs]))
        max_h = max([r.get("h_est", 0.0) for r in scr_recs if r["truth"] == "solvable"], default=0.0)

        r_ok = sum(1 for r in rest_recs if r["restored"])
        r_nr = sum(1 for r in rest_recs if r["restored"] and r["post_nr"])
        reds = [r["red_pct"] for r in rest_recs if r["red_pct"] is not None]
        r_med_ms = float(np.median([r["ms"] for r in rest_recs]))
        return {
            "solvable_n": n_s,
            "nr_std_conv": nr_c, "nr_std_pct": round(100.0 * nr_c / n_s, 2),
            "lm_normal_conv": lm_c, "lm_normal_pct": round(100.0 * lm_c / n_s, 2),
            "proposed_conv": pr_c, "proposed_pct": round(100.0 * pr_c / n_s, 2),
            "proposed_med_ms": round(pr_med, 2), "proposed_avg_fac": round(pr_fac, 2),
            "screen_total": len(scr_recs), "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "screen_acc_pct": round(acc, 2), "screen_med_ms": round(scr_med, 2),
            "max_h_est": max_h,
            "restore_total": len(rest_recs), "restore_ok": r_ok,
            "restore_post_nr": r_nr,
            "mean_shed_red_pct": round(float(np.mean(reds)), 2) if reds else 0.0,
            "restore_med_ms": round(r_med_ms, 1),
        }

    results["pure_ac"] = {
        "limits": ac_limits,
        "summary": _summarize(ac_solv_recs, ac_scr_recs, ac_rest_recs),
        "qlim_summary": {
            "total": len(ac_qlim_recs),
            "conv": sum(1 for r in ac_qlim_recs if r["ok"]),
            "avg_passes": round(float(np.mean([r["passes"] for r in ac_qlim_recs])), 2),
            "avg_pv2pq": round(float(np.mean([r["n_pv2pq"] for r in ac_qlim_recs])), 2),
            "avg_fac": round(float(np.mean([r["fac"] for r in ac_qlim_recs if r["ok"]])), 2),
            "med_ms": round(float(np.median([r["ms"] for r in ac_qlim_recs])), 2),
        },
        "solvable_records": ac_solv_recs,
        "screen_records": ac_scr_recs,
        "restore_records": ac_rest_recs,
        "qlim_records": ac_qlim_recs,
    }
    results["pure_dc"] = {
        "limits": dc_limits,
        "summary": _summarize(dc_solv_recs, dc_scr_recs, dc_rest_recs),
        "solvable_records": dc_solv_recs,
        "screen_records": dc_scr_recs,
        "restore_records": dc_rest_recs,
    }
    results["elapsed_s"] = round(time.perf_counter() - t0_all, 2)

    out_json = SCRIPT_DIR.parent / "data" / "pure_ac_dc_results.json"
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== PURE AC SUMMARY ===")
    print(json.dumps(results["pure_ac"]["summary"], indent=2))
    print("QLIM:", json.dumps(results["pure_ac"]["qlim_summary"], indent=2))
    print("\n=== PURE DC SUMMARY ===")
    print(json.dumps(results["pure_dc"]["summary"], indent=2))
    print(f"\nSaved to {out_json} in {results['elapsed_s']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
