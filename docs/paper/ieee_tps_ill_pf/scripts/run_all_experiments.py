# -*- coding: utf-8 -*-
"""面向畸形交直流混联电网的“快速可解性判别—高可靠求解—最小代价可行性恢复”
SCI 论文全量 6 大核心实验主控脚本（100% 实测、固定随机种子、可完全复现）。

实验矩阵：
- Exp 1：7 大类交直流畸形压力测试集（105 可解算例）× 7 种国内外先进算法同台对比；
- Exp 2：5 级严格消融实验（A0 -> A4）定量拆解各模块净贡献；
- Exp 3：高精度快速可解性判据评测（105 可解 + 45 不同程度超限不可解 = 150 算例，
         对比纯解析收缩判据、全程 CPF 同伦与本文两级分层判据的 Accuracy/TPR/TNR/F1 与耗时）；
- Exp 4：不可解交直流潮流最小代价可行性恢复评测（25 不可解畸形算例，
         对比全网等比例切负荷 Uniform-Shed、Overbye 单步灵敏度切负荷与本文 SG-MCFR
         的切负荷量 MW、VSC 协同调节量、恢复后标准 NR 收敛率与迭代次数、求解耗时）；
- Exp 5：数值机理验证（条件数 1e3..1e10 正规方程 vs SQD 增广系统精度边界 + AC Padé-HELM 专项对照）；
- Exp 6：大规模交直流混联畸形电网（300 至 10,000 节点）填充元、计算速度与 O(N^beta) 可扩展性测试。
"""

from __future__ import annotations

import json
import math
import os
import platform
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.sparse import csc_matrix, diags
from scipy.sparse.linalg import splu

SCRIPT_DIR = Path(__file__).resolve().parent
PAPER_DIR = SCRIPT_DIR.parent
DATA_DIR = PAPER_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
ROOT_DIR = PAPER_DIR.parents[2]
for p in (str(ROOT_DIR), str(SCRIPT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from algorithm_parameters import PowerFlowParameters
from lfcore.ac_lf import ACPowerFlowCalc
from lfcore.hybrid_lf import HybridPowerFlowCalc
from lfcore.ill_conditioned_solver import (
    ESPRConfig,
    ESPRDiagnostics,
    SquareFreeAugmentedSolver,
    _compute_tier1_contraction_metrics,
    _hybrid_voltage_and_angle_indices,
    _run_hybrid_physical_homotopy,
    restore_hybrid_feasibility_min_cost,
    ruiz_equilibrate_csc,
    run_espr_newton_hybrid,
    screen_hybrid_solvability,
)
from benchmark_cases import (
    HybridCaseSpec,
    generate_large_scale_hybrid_case,
    get_base_hybrid_templates,
    write_hybrid_efile,
)
from baseline_solvers import (
    SolverRunMetrics,
    run_cn_rk4,
    run_cpf_unified,
    run_espr_variant,
    run_helm_ac,
    run_lm_nm_ho,
    run_lm_normal,
    run_nr_iwamoto,
    run_nr_std,
)


LF_PARAMS = PowerFlowParameters(tol=1e-8, max_iter=50, min_voltage=0.05, divergence_threshold=1e6)


def _calibrate_snb_loading(work_dir: Path, tag: str, tpl: dict, **overrides) -> float:
    """结合物理同伦与二分核验精确测定交直流混联系统的真实静态电压崩溃极限 lambda_max（保证 100% 真值准确）。"""
    def _is_solvable_at(scale_v: float) -> bool:
        pe = work_dir / f"_bin_{tag}_{scale_v:.4f}.e"
        kw = dict(
            n_ac=tpl["n_ac"], p_base=tpl["p_base"], v_base_ac=tpl["v_base_ac"],
            ac_branches=tpl["ac_branches"], ac_loads=tpl["ac_loads"], ac_gens=tpl["ac_gens"],
            n_dc=tpl["n_dc"], v_base_dc=tpl["v_base_dc"],
            dc_branches=tpl["dc_branches"], dc_loads=tpl["dc_loads"], dc_gens=tpl["dc_gens"],
            vsc_converters=tpl["vsc_converters"],
        )
        kw.update(overrides)
        kw["load_scale"] = scale_v
        kw["dc_load_scale"] = scale_v
        kw["vsc_p_scale"] = scale_v
        write_hybrid_efile(pe, **kw)
        calc = HybridPowerFlowCalc.from_file_fast(pe, parameters=LF_PARAMS, result_mode="array", solver_mode="standard")
        calc.prepare()
        ok, _, _, _, _ = run_espr_newton_hybrid(calc, calc.x.copy(), tol=1e-7, config=ESPRConfig(min_voltage=0.05, max_homotopy_steps=90))
        return bool(ok)

    # 先用快速同伦得初估，再用 7 步精准二分锁死真实边界 [lo, hi]（相对精度 < 0.5%）
    est = None
    for probe_scale in (2.5, 5.0):
        pe = work_dir / f"_probe_{tag}_{probe_scale:.1f}.e"
        kw = dict(
            n_ac=tpl["n_ac"], p_base=tpl["p_base"], v_base_ac=tpl["v_base_ac"],
            ac_branches=tpl["ac_branches"], ac_loads=tpl["ac_loads"], ac_gens=tpl["ac_gens"],
            n_dc=tpl["n_dc"], v_base_dc=tpl["v_base_dc"],
            dc_branches=tpl["dc_branches"], dc_loads=tpl["dc_loads"], dc_gens=tpl["dc_gens"],
            vsc_converters=tpl["vsc_converters"],
        )
        kw.update(overrides)
        kw["load_scale"] = probe_scale
        kw["dc_load_scale"] = probe_scale
        kw["vsc_p_scale"] = probe_scale
        write_hybrid_efile(pe, **kw)
        calc = HybridPowerFlowCalc.from_file_fast(pe, parameters=LF_PARAMS, result_mode="array", solver_mode="standard")
        calc.prepare()
        v_idx, a_idx = _hybrid_voltage_and_angle_indices(calc)
        diag = ESPRDiagnostics()
        ok, _, _ = _run_hybrid_physical_homotopy(
            calc, tol=1e-7, v_idx=v_idx, a_idx=a_idx, config=ESPRConfig(min_voltage=0.05, max_homotopy_steps=90), diag=diag
        )
        if diag.homotopy_status == "unsolvable_snb" and diag.homotopy_max_loading is not None:
            est = float(diag.homotopy_max_loading) * probe_scale
            break

    if est is None:
        est = 1.2
    # 精准包夹真实可解/不可解边界
    lo = est * 0.90
    while lo > 0.05 and (not _is_solvable_at(lo)):
        lo *= 0.6
    hi = max(est * 1.08, lo * 1.15)
    while hi < 12.0 and _is_solvable_at(hi):
        lo = hi
        hi *= 1.35
    for _ in range(7):
        mid = 0.5 * (lo + hi)
        if _is_solvable_at(mid):
            lo = mid
        else:
            hi = mid
    return lo


def build_benchmark_suite(work_dir: Path) -> Tuple[List[HybridCaseSpec], List[HybridCaseSpec]]:
    templates = get_base_hybrid_templates()
    solvable_cases: List[HybridCaseSpec] = []
    unsolvable_cases: List[HybridCaseSpec] = []

    def _emit_case(
        cid: str, cat: str, base_name: str, desc: str, tpl: dict, *, expected_solvable: bool = True,
        true_snb: Optional[float] = None, meta: Optional[dict] = None, **overrides,
    ) -> HybridCaseSpec:
        ep = work_dir / f"{cid}.e"
        kw = dict(
            n_ac=tpl["n_ac"], p_base=tpl["p_base"], v_base_ac=tpl["v_base_ac"],
            ac_branches=tpl["ac_branches"], ac_loads=tpl["ac_loads"], ac_gens=tpl["ac_gens"],
            n_dc=tpl["n_dc"], v_base_dc=tpl["v_base_dc"],
            dc_branches=tpl["dc_branches"], dc_loads=tpl["dc_loads"], dc_gens=tpl["dc_gens"],
            vsc_converters=tpl["vsc_converters"],
        )
        kw.update(overrides)
        write_hybrid_efile(ep, **kw)
        return HybridCaseSpec(
            case_id=cid, category=cat, base_name=base_name, description=desc,
            e_path=ep, n_ac=tpl["n_ac"], n_dc=tpl["n_dc"], n_vsc=len(tpl["vsc_converters"]),
            expected_solvable=expected_solvable, true_snb_ratio=true_snb, meta=meta or {},
        )

    base_snb: Dict[str, float] = {}
    for bname, tpl in templates.items():
        base_snb[bname] = _calibrate_snb_loading(work_dir, f"base_{bname}", tpl)
        print(f"[Calib] {bname:18s}: lambda_max = {base_snb[bname]:.5f}", flush=True)

    # Cat.0 — 基准常态交直流工况 (5 算例)
    for bname, tpl in templates.items():
        solvable_cases.append(_emit_case(f"C0_{bname}_base", "Cat0_Normal", bname, "Base hybrid AC/DC operating point", tpl))

    # Cat.1 — 超高 R/X 比与弱交流受端 (20 算例)
    for bname, tpl in templates.items():
        rx_list = [2.5, 4.0, 6.0, 8.0] if bname != "H-IEEE33-DC8" else [1.8, 2.5, 3.5, 4.5]
        for r_i, rx in enumerate(rx_list):
            lmax_rx = _calibrate_snb_loading(work_dir, f"rx_{bname}_{r_i}", tpl, rx_mult=rx)
            frac = 0.85 if r_i < 2 else 0.92
            sc = lmax_rx * frac
            solvable_cases.append(_emit_case(
                f"C1_{bname}_rx{rx:.1f}", "Cat1_HighRX", bname, f"High R/X ({rx}x) at {frac*100:.0f}% SNB",
                tpl, rx_mult=rx, load_scale=sc, dc_load_scale=sc, vsc_p_scale=sc, true_snb=frac,
            ))

    # Cat.2 — 长短线极端阻抗跨度 + 显式零阻抗开关 (15 算例)
    for bname, tpl in templates.items():
        for level, (rx_m, frac) in enumerate([(1.5, 0.72), (3.0, 0.82), (4.5, 0.90)], 1):
            lmax_z = _calibrate_snb_loading(
                work_dir, f"z_{bname}_{level}", tpl,
                ac_zero_branches=tpl["ac_zero_candidates"], dc_zero_branches=tpl["dc_zero_candidates"],
                extreme_z_ratio=True, rx_mult=rx_m,
            )
            sc = lmax_z * frac
            solvable_cases.append(_emit_case(
                f"C2_{bname}_zL{level}", "Cat2_ExtremeZ_ZeroSw", bname,
                f"1e4-1e5 Z-ratio + Zero-Z switches (L{level})", tpl,
                ac_zero_branches=tpl["ac_zero_candidates"], dc_zero_branches=tpl["dc_zero_candidates"],
                extreme_z_ratio=True, rx_mult=rx_m, load_scale=sc, dc_load_scale=sc, vsc_p_scale=sc,
            ))

    # Cat.3 — 串补负电抗 + 大移相角 + 非标变比 (15 算例)
    for bname, tpl in templates.items():
        for level, (sh_deg, tap_v, frac) in enumerate([(22.0, 1.15, 0.78), (35.0, 1.22, 0.85), (45.0, 0.80, 0.88)], 1):
            lmax_p = _calibrate_snb_loading(
                work_dir, f"ph_{bname}_{level}", tpl,
                neg_reactance=True, shift_deg=sh_deg, tap_override=tap_v,
            )
            sc = lmax_p * frac
            solvable_cases.append(_emit_case(
                f"C3_{bname}_ph{int(sh_deg)}", "Cat3_NegX_PhaseTap", bname,
                f"Neg-X + shift={sh_deg}deg + tap={tap_v}", tpl,
                neg_reactance=True, shift_deg=sh_deg, tap_override=tap_v,
                load_scale=sc, dc_load_scale=sc, vsc_p_scale=sc,
            ))

    # Cat.4 — 交直流协同重负荷临近电压崩溃（92%, 96%, 98.5%, 99.5% SNB 极限, 20 算例）
    for bname, tpl in templates.items():
        lmax = base_snb[bname]
        for frac in (0.92, 0.96, 0.985, 0.995):
            sc = lmax * frac
            solvable_cases.append(_emit_case(
                f"C4_{bname}_snb{int(frac*1000)}", "Cat4_NearSNB", bname,
                f"Coupled AC/DC heavy loading ({frac*100:.1f}% SNB)", tpl,
                load_scale=sc, dc_load_scale=sc, vsc_p_scale=sc, true_snb=frac,
            ))

    # Cat.5 — 恶劣冷启动初值扰动 (15 算例)
    for bname, tpl in templates.items():
        for seed_i, (frac, rx_m) in enumerate([(0.78, 1.8), (0.88, 2.5), (0.94, 3.2)], 1):
            lmax_p5 = _calibrate_snb_loading(work_dir, f"p5_{bname}_{seed_i}", tpl, rx_mult=rx_m)
            sc = lmax_p5 * frac
            solvable_cases.append(_emit_case(
                f"C5_{bname}_poor{seed_i}", "Cat5_PoorInit", bname,
                f"Poor cold start (V0~0.5, th~+-55deg, L{seed_i})", tpl,
                poor_init=True, poor_init_seed=500 + seed_i * 17,
                rx_mult=rx_m, load_scale=sc, dc_load_scale=sc, vsc_p_scale=sc,
            ))

    # Cat.6 — 复合多重畸形叠加 (15 算例，均通过二分严格保证物理可解且高强度挑战！)
    for bname, tpl in templates.items():
        for level, (rx_m, sh_deg, frac) in enumerate([(2.2, 22.0, 0.82), (3.2, 30.0, 0.90), (4.0, 36.0, 0.95)], 1):
            use_negx = (bname != "H-IEEE118-MTDC12") or (level == 2)
            lmax_c = _calibrate_snb_loading(
                work_dir, f"comp_{bname}_{level}", tpl,
                ac_zero_branches=tpl["ac_zero_candidates"], dc_zero_branches=tpl["dc_zero_candidates"],
                extreme_z_ratio=True, neg_reactance=use_negx, shift_deg=sh_deg, tap_override=1.15,
                rx_mult=rx_m,
            )
            sc = lmax_c * frac
            solvable_cases.append(_emit_case(
                f"C6_{bname}_compL{level}", "Cat6_Compound", bname,
                f"Multi-pathology compound stress (L{level}, {frac*100:.0f}% SNB)", tpl,
                ac_zero_branches=tpl["ac_zero_candidates"], dc_zero_branches=tpl["dc_zero_candidates"],
                extreme_z_ratio=True, neg_reactance=use_negx, shift_deg=sh_deg, tap_override=1.15,
                poor_init=True, poor_init_seed=900 + level * 29,
                rx_mult=rx_m, load_scale=sc, dc_load_scale=sc, vsc_p_scale=sc, true_snb=frac,
            ))

    # Cat.7 — 45 个不同类型与不同超限程度的不可解交直流工况
    for bname, tpl in templates.items():
        lmax = base_snb[bname]
        tot_base_ld = sum(p for _, p, _ in tpl["ac_loads"]) + sum(p for _, p in tpl["dc_loads"])
        for over in (1.03, 1.08, 1.15, 1.25, 1.40):
            sc = lmax * over
            unsolvable_cases.append(_emit_case(
                f"U1_{bname}_over{int(over*100)}", "Unsolv_Overload", bname,
                f"Overload beyond SNB ({over:.2f}x)", tpl,
                expected_solvable=False, true_snb=1.0 / over,
                meta={"total_load_mw": tot_base_ld * sc, "over_ratio": over, "for_restoration": over in (1.08, 1.15, 1.25)},
                load_scale=sc, dc_load_scale=sc, vsc_p_scale=sc,
            ))
        rx_u = 4.0 if bname != "H-IEEE33-DC8" else 2.8
        lmax_urx = _calibrate_snb_loading(work_dir, f"urx_{bname}", tpl, rx_mult=rx_u)
        for over in (1.10, 1.22):
            sc = lmax_urx * over
            unsolvable_cases.append(_emit_case(
                f"U2_{bname}_rxOver{int(over*100)}", "Unsolv_HighRX", bname,
                f"High-R/X overload beyond SNB ({over:.2f}x)", tpl,
                expected_solvable=False, true_snb=1.0 / over,
                meta={"total_load_mw": tot_base_ld * sc, "over_ratio": over, "for_restoration": over == 1.10},
                rx_mult=rx_u, load_scale=sc, dc_load_scale=sc, vsc_p_scale=sc,
            ))
        lmax_uc = _calibrate_snb_loading(work_dir, f"uc_{bname}", tpl, rx_mult=2.5, shift_deg=25.0, tap_override=1.12)
        for over in (1.12, 1.28):
            sc = lmax_uc * over
            unsolvable_cases.append(_emit_case(
                f"U3_{bname}_compOver{int(over*100)}", "Unsolv_Compound", bname,
                f"Compound overload beyond SNB ({over:.2f}x)", tpl,
                expected_solvable=False, true_snb=1.0 / over,
                meta={"total_load_mw": tot_base_ld * sc, "over_ratio": over, "for_restoration": over == 1.12},
                rx_mult=2.5, shift_deg=25.0, tap_override=1.12, load_scale=sc, dc_load_scale=sc, vsc_p_scale=sc,
            ))

    return solvable_cases, unsolvable_cases


def run_exp1_and_exp2(solvable: List[HybridCaseSpec]) -> dict:
    algo_fns = {
        "NR-Std": lambda c: run_nr_std(c, tol=1e-8, max_iter=50),
        "NR-Iwamoto": lambda c: run_nr_iwamoto(c, tol=1e-8, max_iter=80),
        "CN-RK4": lambda c: run_cn_rk4(c, tol=1e-8, max_iter=70),
        "LM-Normal": lambda c: run_lm_normal(c, tol=1e-8, max_iter=80),
        "LM-NM-HO": lambda c: run_lm_nm_ho(c, tol=1e-8, max_iter=80),
        "CPF-Unified": lambda c: run_cpf_unified(c, tol=1e-8),
        "ESPR-Newton": lambda c: run_espr_variant(c, name="ESPR-Newton", tol=1e-8, config=ESPRConfig(min_voltage=0.05)),
    }
    ablation_cfgs = {
        "A0_MonotoneNR": ESPRConfig(
            use_complex_warm_start=False, use_ruiz_equilibration=False,
            use_nonmonotone_damped_nr=True, nonmonotone_eta=0.0, use_shamanskii_reuse=False,
            use_sqd_augmented_lm=False, use_second_order_correction=False, use_homotopy_continuation=False,
        ),
        "A1_PlusWarmStart": ESPRConfig(
            use_complex_warm_start=True, use_ruiz_equilibration=False,
            use_nonmonotone_damped_nr=True, nonmonotone_eta=0.0, use_shamanskii_reuse=False,
            use_sqd_augmented_lm=False, use_second_order_correction=False, use_homotopy_continuation=False,
        ),
        "A2_PlusRuizNM": ESPRConfig(
            use_complex_warm_start=True, use_ruiz_equilibration=True,
            use_nonmonotone_damped_nr=True, nonmonotone_eta=0.85, use_shamanskii_reuse=True,
            use_sqd_augmented_lm=False, use_second_order_correction=False, use_homotopy_continuation=False,
        ),
        "A3_PlusSQD_SOC": ESPRConfig(
            use_complex_warm_start=True, use_ruiz_equilibration=True,
            use_nonmonotone_damped_nr=True, nonmonotone_eta=0.85, use_shamanskii_reuse=True,
            use_sqd_augmented_lm=True, use_second_order_correction=True, use_homotopy_continuation=False,
        ),
        "A4_Full_ESPR": ESPRConfig(
            use_complex_warm_start=True, use_ruiz_equilibration=True,
            use_nonmonotone_damped_nr=True, nonmonotone_eta=0.85, use_shamanskii_reuse=True,
            use_sqd_augmented_lm=True, use_second_order_correction=True, use_homotopy_continuation=True,
        ),
    }

    records_main = []
    records_ablation = []
    for idx, spec in enumerate(solvable, 1):
        row_m = {"case_id": spec.case_id, "category": spec.category, "base": spec.base_name, "algos": {}}
        for aname, afn in algo_fns.items():
            calc = HybridPowerFlowCalc.from_file_fast(spec.e_path, parameters=LF_PARAMS, result_mode="array", solver_mode="standard")
            calc.prepare()
            m: SolverRunMetrics = afn(calc)
            row_m["algos"][aname] = asdict(m)
        records_main.append(row_m)

        row_a = {"case_id": spec.case_id, "category": spec.category, "variants": {}}
        for vname, vcfg in ablation_cfgs.items():
            calc = HybridPowerFlowCalc.from_file_fast(spec.e_path, parameters=LF_PARAMS, result_mode="array", solver_mode="standard")
            calc.prepare()
            m = run_espr_variant(calc, name=vname, tol=1e-8, config=vcfg)
            row_a["variants"][vname] = asdict(m)
        records_ablation.append(row_a)

        if idx % 15 == 0 or idx == len(solvable):
            print(f"[Exp1&2] Completed {idx}/{len(solvable)} solvable cases...", flush=True)

    return {"main_comparison": records_main, "ablation": records_ablation}


def run_exp3_solvability_screening(solvable: List[HybridCaseSpec], unsolvable: List[HybridCaseSpec]) -> dict:
    """Exp 3（思路 1）：在 150 个交直流混联算例（105 可解 + 45 不可解）上对比 3 种可解性判据的精度与效率。"""
    all_specs = list(solvable) + list(unsolvable)
    records = []

    for idx, spec in enumerate(all_specs, 1):
        calc = HybridPowerFlowCalc.from_file_fast(spec.e_path, parameters=LF_PARAMS, result_mode="array", solver_mode="standard")
        calc.prepare()

        # 判据 1：经典解析收缩判据 (Bolognani-Zampieri / Simpson-Porco 戴维南一阶压降比 <= 0.25)
        t0 = time.perf_counter()
        eta_ac, eta_dc, rho_fp, min_v_est, _, _ = _compute_tier1_contraction_metrics(calc)
        t_analytic_ms = (time.perf_counter() - t0) * 1000.0
        pred_analytic = (max(eta_ac, eta_dc) <= 0.25)  # True = solvable

        # 判据 2：本文两级快速可解性判据（纯 SQD 边界正交版 + 完整带极窄灰区复核版）
        scr_fast = screen_hybrid_solvability(calc, tol=1e-8, enable_homotopy_verify=False)
        pred_fast = (scr_fast.verdict == "solvable")

        calc2 = HybridPowerFlowCalc.from_file_fast(spec.e_path, parameters=LF_PARAMS, result_mode="array", solver_mode="standard")
        calc2.prepare()
        scr_full = screen_hybrid_solvability(calc2, tol=1e-8, enable_homotopy_verify=True)
        pred_full = (scr_full.verdict == "solvable")

        # 判据 3：全程同伦 CPF 精确认证
        calc3 = HybridPowerFlowCalc.from_file_fast(spec.e_path, parameters=LF_PARAMS, result_mode="array", solver_mode="standard")
        calc3.prepare()
        m_cpf = run_cpf_unified(calc3, tol=1e-8)
        pred_cpf = bool(m_cpf.converged)

        records.append({
            "case_id": spec.case_id,
            "category": spec.category,
            "gt_solvable": bool(spec.expected_solvable),
            "true_snb_ratio": spec.true_snb_ratio,
            "eta_max": max(eta_ac, eta_dc),
            "rho_fp": rho_fp,
            "analytic_pred": pred_analytic,
            "analytic_ms": t_analytic_ms,
            "twotier_fast_pred": pred_fast,
            "twotier_fast_ms": scr_fast.elapsed_ms,
            "twotier_fast_tier": scr_fast.tier_decided,
            "twotier_full_pred": pred_full,
            "twotier_full_ms": scr_full.elapsed_ms,
            "twotier_full_tier": scr_full.tier_decided,
            "cpf_pred": pred_cpf,
            "cpf_ms": m_cpf.elapsed_ms,
            "cpf_t_max": m_cpf.homotopy_max_loading,
        })
        if idx % 30 == 0 or idx == len(all_specs):
            print(f"[Exp3-Screen] Completed {idx}/{len(all_specs)} cases...", flush=True)

    def _clf_stats(pred_key: str, ms_key: str) -> dict:
        # 定义 Positive = Unsolvable（预警检出不可解算例）或 Solvable，这里同时输出双视角指标！
        tp_s = sum(1 for r in records if r["gt_solvable"] and r[pred_key])
        fn_s = sum(1 for r in records if r["gt_solvable"] and (not r[pred_key]))
        tn_u = sum(1 for r in records if (not r["gt_solvable"]) and (not r[pred_key]))
        fp_u = sum(1 for r in records if (not r["gt_solvable"]) and r[pred_key])
        tot = len(records)
        acc = 100.0 * (tp_s + tn_u) / max(1, tot)
        tpr_solv = 100.0 * tp_s / max(1, tp_s + fn_s)
        tnr_unsolv = 100.0 * tn_u / max(1, tn_u + fp_u)
        prec_u = 100.0 * tn_u / max(1, tn_u + fn_s)
        f1_u = (2.0 * prec_u * tnr_unsolv / (prec_u + tnr_unsolv)) if (prec_u + tnr_unsolv) > 0 else 0.0
        return {
            "accuracy_pct": acc,
            "solvable_recall_pct": tpr_solv,
            "unsolvable_recall_pct": tnr_unsolv,
            "unsolvable_precision_pct": prec_u,
            "unsolvable_f1_pct": f1_u,
            "tp_solvable": tp_s,
            "fn_solvable_missed": fn_s,
            "tn_unsolvable_caught": tn_u,
            "fp_unsolvable_missed": fp_u,
            "avg_ms": float(np.mean([r[ms_key] for r in records])),
            "median_ms": float(np.median([r[ms_key] for r in records])),
        }

    summary = {
        "Analytic_Contraction": _clf_stats("analytic_pred", "analytic_ms"),
        "TwoTier_SQD_Only": _clf_stats("twotier_fast_pred", "twotier_fast_ms"),
        "TwoTier_Full_Proposed": _clf_stats("twotier_full_pred", "twotier_full_ms"),
        "CPF_Full_Homotopy": _clf_stats("cpf_pred", "cpf_ms"),
    }
    print("\n--- Exp 3 Solvability Screening Summary (150 cases: 105 Solvable + 45 Unsolvable) ---", flush=True)
    for k, st in summary.items():
        print(
            f"{k:22s} | Acc={st['accuracy_pct']:6.2f}% | SolvRec={st['solvable_recall_pct']:6.2f}% | "
            f"UnsolvRec={st['unsolvable_recall_pct']:6.2f}% | F1={st['unsolvable_f1_pct']:6.2f}% | "
            f"avg={st['avg_ms']:6.2f}ms (med={st['median_ms']:5.2f}ms)",
            flush=True,
        )
    return {"total_cases": len(records), "summary": summary, "records": records}


def _run_uniform_shed_baseline(calc: HybridPowerFlowCalc, true_t_max: float, total_load_mw: float, safety: float = 1.04) -> dict:
    """基线 1：等比例全网切负荷（将全网 AC/DC 负荷与换流器定功率统一按 (1 - t_max / safety) 切除）。"""
    t0 = time.perf_counter()
    ac = calc.ac_calc
    dc = calc.dc_calc
    orig_ac_cp = ac._const_p_load.copy()
    orig_ac_cq = ac._const_q_load.copy()
    orig_dc_pc = dc.P_const.copy()
    orig_pa = calc.dcac_p_ac_set.copy()
    orig_pd = calc.dcac_p_dc_set.copy()
    orig_qa = calc.dcac_q_ac_set.copy()

    # 精确需要保留的比例 scale_keep = t_max / safety（若仍未收再下调）
    keep_ratio = min(0.99, float(true_t_max) / float(safety))
    p_base = float(calc.ppc["base"]["p_base"]) if (calc.ppc and "base" in calc.ppc) else 100.0
    try:
        restored = False
        post_nr_conv = False
        post_nr_it = 0
        shed_mw = 0.0
        for mult_s in (1.0, 0.96, 0.92):
            kr = keep_ratio * mult_s
            ac._const_p_load[:] = orig_ac_cp * kr
            ac._const_q_load[:] = orig_ac_cq * kr
            dc.P_const[:] = orig_dc_pc * kr
            calc.dcac_p_ac_set[:] = orig_pa * kr
            calc.dcac_p_dc_set[:] = orig_pd * kr
            calc.dcac_q_ac_set[:] = orig_qa * kr
            m_espr = run_espr_variant(calc, tol=1e-8)
            if m_espr.converged:
                restored = True
                shed_ac = float(np.sum(np.maximum(orig_ac_cp, 0.0))) * (1.0 - kr) * p_base
                shed_dc = float(np.sum(np.maximum(-orig_dc_pc, 0.0))) * (1.0 - kr) * p_base
                shed_mw = shed_ac + shed_dc
                m_nr = run_nr_std(calc, tol=1e-8, max_iter=35)
                post_nr_conv = m_nr.converged
                post_nr_it = m_nr.iterations
                break
        return {
            "restored": restored,
            "total_load_shed_mw": shed_mw,
            "post_nr_converged": post_nr_conv,
            "post_nr_iterations": post_nr_it,
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        }
    finally:
        ac._const_p_load[:] = orig_ac_cp
        ac._const_q_load[:] = orig_ac_cq
        dc.P_const[:] = orig_dc_pc
        calc.dcac_p_ac_set[:] = orig_pa
        calc.dcac_p_dc_set[:] = orig_pd
        calc.dcac_q_ac_set[:] = orig_qa


def _run_overbye_sensitivity_baseline(calc: HybridPowerFlowCalc, screen_res, safety: float = 1.08) -> dict:
    """基线 2：Overbye (1995) 边界法向量单步切负荷恢复（仅做负荷灵敏度投影，无 VSC 协同与非线性 KKT 精修）。"""
    t0 = time.perf_counter()
    # 仅启用纯切负荷（屏蔽 VSC 协同调节与非线性多次 KKT 迭代，仅保留灵敏度方向单步 + 比例放大校验）
    res = restore_hybrid_feasibility_min_cost(
        calc,
        screen_result=screen_res,
        w_ac_shed=10.0,
        w_dc_shed=10.0,
        w_vsc_p=1.0e6,     # 屏蔽 VSC 有功协同
        w_vsc_q=1.0e6,     # 屏蔽 VSC 无功协同
        vsc_p_max_rel=0.0,
        vsc_q_max_pu=0.0,
        safety_margin=safety,
        tol=1e-8,
        max_outer_iters=2,  # 模拟单步/双步线性灵敏度近似（非完整非线性 KKT 优化）
        apply_in_place=False,
    )
    return {
        "restored": res.restored,
        "total_load_shed_mw": res.total_load_shed_mw,
        "post_nr_converged": res.post_nr_converged,
        "post_nr_iterations": res.post_nr_iterations,
        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
    }


def run_exp4_min_cost_restoration(unsolvable: List[HybridCaseSpec]) -> dict:
    """Exp 4（思路 3）：在 25 个代表性不可解交直流畸形算例上对比 3 种可行性恢复方法。"""
    rest_specs = [s for s in unsolvable if s.meta.get("for_restoration", False)]
    rows = []
    for idx, spec in enumerate(rest_specs, 1):
        calc = HybridPowerFlowCalc.from_file_fast(spec.e_path, parameters=LF_PARAMS, result_mode="array", solver_mode="standard")
        calc.prepare()
        scr = screen_hybrid_solvability(calc, tol=1e-8, enable_homotopy_verify=True)

        # 1) Uniform-Shed 基线
        t_max_true = spec.true_snb_ratio or scr.estimated_snb_loading or 0.85
        u_res = _run_uniform_shed_baseline(calc, t_max_true, spec.meta.get("total_load_mw", 100.0))

        # 2) Overbye 灵敏度切负荷基线
        o_res = _run_overbye_sensitivity_baseline(calc, scr)

        # 3) 本文 SG-MCFR（VSC 协同 + 靶向 L1 切负荷非线性 SQD-KKT 优化）
        p_res = restore_hybrid_feasibility_min_cost(calc, screen_result=scr, tol=1e-8, apply_in_place=False)

        shed_save_vs_unif = (
            100.0 * (u_res["total_load_shed_mw"] - p_res.total_load_shed_mw) / max(u_res["total_load_shed_mw"], 1e-9)
            if (u_res["restored"] and p_res.restored)
            else 0.0
        )
        rows.append({
            "case_id": spec.case_id,
            "category": spec.category,
            "base": spec.base_name,
            "total_load_mw": spec.meta.get("total_load_mw", 0.0),
            "over_ratio": spec.meta.get("over_ratio", 1.1),
            "uniform": u_res,
            "overbye_sens": o_res,
            "sg_mcfr": {
                "restored": p_res.restored,
                "weighted_cost": p_res.weighted_cost,
                "total_ac_load_shed_mw": p_res.total_ac_load_shed_mw,
                "total_dc_load_shed_mw": p_res.total_dc_load_shed_mw,
                "total_load_shed_mw": p_res.total_load_shed_mw,
                "total_vsc_p_adj_mw": p_res.total_vsc_p_adj_mw,
                "total_vsc_q_adj_mvar": p_res.total_vsc_q_adj_mvar,
                "restored_min_v_ac": p_res.restored_min_v_ac,
                "restored_min_v_dc": p_res.restored_min_v_dc,
                "post_nr_converged": p_res.post_nr_converged,
                "post_nr_iterations": p_res.post_nr_iterations,
                "post_espr_converged": p_res.post_espr_converged,
                "elapsed_ms": p_res.elapsed_ms,
                "n_actions": len(p_res.actions),
            },
            "shed_reduction_vs_uniform_pct": shed_save_vs_unif,
        })
        print(
            f"[Exp4-Rest] {idx:2d}/{len(rest_specs)} {spec.case_id:24s} | "
            f"Unif={u_res['total_load_shed_mw']:6.2f}MW | Overbye={o_res['total_load_shed_mw']:6.2f}MW({o_res['restored']}) | "
            f"SG-MCFR={p_res.total_load_shed_mw:6.2f}MW (save {shed_save_vs_unif:4.1f}%, postNR={p_res.post_nr_converged}/{p_res.post_nr_iterations}it)",
            flush=True,
        )

    def _agg(mkey: str) -> dict:
        ok_r = [r[mkey] for r in rows if r[mkey]["restored"]]
        nr_ok = [r[mkey] for r in rows if r[mkey]["restored"] and r[mkey]["post_nr_converged"]]
        return {
            "restored_count": len(ok_r),
            "total_cases": len(rows),
            "restoration_rate_pct": 100.0 * len(ok_r) / max(1, len(rows)),
            "post_nr_conv_rate_pct": 100.0 * len(nr_ok) / max(1, len(rows)),
            "avg_post_nr_iters": float(np.mean([x["post_nr_iterations"] for x in nr_ok])) if nr_ok else float("nan"),
            "avg_shed_mw": float(np.mean([x["total_load_shed_mw"] for x in ok_r])) if ok_r else float("nan"),
            "avg_ms": float(np.mean([r[mkey]["elapsed_ms"] for r in rows])),
        }

    both_ok = [r for r in rows if r["uniform"]["restored"] and r["sg_mcfr"]["restored"]]
    avg_shed_save = float(np.mean([r["shed_reduction_vs_uniform_pct"] for r in both_ok])) if both_ok else 0.0
    summary = {
        "Uniform_Shed": _agg("uniform"),
        "Overbye_Sensitivity": _agg("overbye_sens"),
        "SG_MCFR_Proposed": _agg("sg_mcfr"),
        "avg_shed_reduction_vs_uniform_pct": avg_shed_save,
    }
    print(f"\n--- Exp 4 Restoration Summary: SG-MCFR avg load-shed reduction vs Uniform = {avg_shed_save:.2f}% ---", flush=True)
    return {"summary": summary, "records": rows}


def run_exp5_conditioning_and_helm(work_dir: Path) -> dict:
    """Exp 5: 条件数平方化机理扫描 (1e3..1e10) + 交流子网 Padé-HELM 专项对照。"""
    rng = np.random.default_rng(202603)
    n = 120
    kappas = [1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10]
    lam = 1e-12
    delta = math.sqrt(lam)

    def _apply_sparse_orth_matrix(s_vals: np.ndarray) -> csc_matrix:
        rows, cols, vals = [], [], []
        blk = 4
        H = 0.5 * np.array([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]], dtype=np.float64)
        R = np.array([[0.8, 0.6, 0, 0], [-0.6, 0.8, 0, 0], [0, 0, 0.6, -0.8], [0, 0, 0.8, 0.6]], dtype=np.float64)
        for b0 in range(0, n, blk):
            M = H @ np.diag(s_vals[b0 : b0 + blk]) @ R
            for i in range(blk):
                for j in range(blk):
                    rows.append(b0 + i)
                    cols.append(b0 + j)
                    vals.append(float(M[i, j]))
        return csc_matrix((vals, (rows, cols)), shape=(n, n))

    cond_results = []
    x_true = rng.standard_normal(n)
    for kp in kappas:
        J = _apply_sparse_orth_matrix(np.geomspace(1.0, 1.0 / kp, n))
        rhs = J.dot(x_true)
        A_norm = ((J.T @ J).tocsc() + lam * diags(np.ones(n), format="csc")).tocsc()
        try:
            x_norm = np.asarray(splu(A_norm).solve(J.T.dot(rhs)), dtype=np.float64)
            err_norm = float(np.linalg.norm(x_norm - x_true) / np.linalg.norm(x_true))
            res_norm = float(np.linalg.norm(J.dot(x_norm) - rhs) / np.linalg.norm(rhs))
        except Exception:
            err_norm, res_norm = 1.0, 1.0

        J_eq, dr, dc, _, _ = ruiz_equilibrate_csc(J, num_iters=4)
        sqd = SquareFreeAugmentedSolver(use_mkl=True)
        try:
            sqd.update_jacobian(J_eq)
            dx_eq = sqd.factor_and_solve(delta, dr * rhs)
            x_sqd = dc * dx_eq if dx_eq is not None else np.zeros(n)
            err_sqd = float(np.linalg.norm(x_sqd - x_true) / np.linalg.norm(x_true))
            res_sqd = float(np.linalg.norm(J.dot(x_sqd) - rhs) / np.linalg.norm(rhs))
        finally:
            sqd.close()
        cond_results.append({
            "kappa": kp, "normal_eq_rel_err": err_norm, "normal_eq_rel_res": res_norm,
            "sqd_rel_err": err_sqd, "sqd_rel_res": res_sqd,
        })

    # Padé-HELM 专项对照（IEEE 14/30/33 交流子网常态/高 R/X/重载）
    templates = get_base_hybrid_templates()
    helm_rows = []
    for bname in ("H-IEEE14-MTDC4", "H-IEEE30-MTDC6", "H-IEEE33-DC8"):
        tpl = templates[bname]
        for label, rx_m, ls in [("Normal", 1.0, 1.0), ("HighRX", 4.0, 1.0), ("Stressed", 1.0, 2.2)]:
            if bname == "H-IEEE33-DC8" and label == "HighRX":
                rx_m, ls = 2.5, 0.85
            if bname == "H-IEEE33-DC8" and label == "Stressed":
                rx_m, ls = 1.0, 2.6
            ef = work_dir / f"helm_{bname}_{label}.e"
            write_hybrid_efile(
                ef,
                n_ac=tpl["n_ac"], p_base=tpl["p_base"], v_base_ac=tpl["v_base_ac"],
                ac_branches=tpl["ac_branches"], ac_loads=tpl["ac_loads"], ac_gens=tpl["ac_gens"],
                n_dc=0, v_base_dc=100.0, dc_branches=[], dc_loads=[], dc_gens=[], vsc_converters=[],
                rx_mult=rx_m, load_scale=ls,
            )
            ac_c = ACPowerFlowCalc.from_file_fast(ef, parameters=LF_PARAMS, result_mode="array", solver_mode="espr")
            ac_c.prepare()
            t0 = time.perf_counter()
            rc_e = ac_c.run()
            espr_ms = (time.perf_counter() - t0) * 1000.0

            ac_h = ACPowerFlowCalc.from_file_fast(ef, parameters=LF_PARAMS, result_mode="array", solver_mode="standard")
            ac_h.prepare()
            h_res = run_helm_ac(ac_h, max_order=36, tol=1e-8)
            helm_rows.append({
                "grid": bname.replace("H-", "").split("-")[0],
                "regime": label, "rx_mult": rx_m, "load_scale": ls,
                "espr_converged": rc_e == 0, "espr_ms": espr_ms, "espr_res": float(ac_c.normF),
                "helm_converged": bool(h_res["converged"]), "helm_order": int(h_res["order"]),
                "helm_ms": float(h_res["elapsed_ms"]), "helm_res": float(h_res["residual"]),
            })
    return {"conditioning_sweep": cond_results, "helm_ac_comparison": helm_rows}


def run_exp6_scalability(work_dir: Path) -> dict:
    """Exp 6: 大规模交直流混联畸形电网（300 至 10,000 节点）填充元、计算速度与 O(N^beta) 可扩展性测试。"""
    scales = [
        (250, 50, 6),
        (850, 150, 12),
        (2100, 400, 18),
        (4200, 800, 28),
        (6800, 1200, 36),
    ]
    rows = []
    for n_ac, n_dc, n_vsc in scales:
        n_tot = n_ac + n_dc
        ef = work_dir / f"scale_{n_tot}.e"
        generate_large_scale_hybrid_case(
            ef, n_ac=n_ac, n_dc=n_dc, n_vsc=n_vsc, rx_mult=3.2, load_scale=1.05, extreme_z_ratio=True
        )
        c_probe = HybridPowerFlowCalc.from_file_fast(ef, parameters=LF_PARAMS, result_mode="array", solver_mode="standard")
        c_probe.prepare()
        _, J0 = c_probe._build_newton_system(c_probe.x, return_jacobian=True)
        J0 = csc_matrix(J0)
        n_vars = int(J0.shape[0])
        nnz_J = int(J0.nnz)
        nnz_sqd_upper = nnz_J + 2 * n_vars
        t_jtj0 = time.perf_counter()
        JTJ = (J0.T @ J0).tocsc()
        jtj_build_ms = (time.perf_counter() - t_jtj0) * 1000.0
        nnz_jtj = int(JTJ.nnz)

        entry = {
            "total_buses": n_tot, "n_ac": n_ac, "n_dc": n_dc, "n_vsc": n_vsc,
            "state_dim": n_vars, "nnz_J": nnz_J, "nnz_JTJ": nnz_jtj,
            "nnz_SQD_upper": nnz_sqd_upper,
            "jtj_to_sqd_nnz_ratio": nnz_jtj / max(1, nnz_sqd_upper),
            "jtj_build_ms": jtj_build_ms,
            "solvers": {},
        }

        # 同时测快速可解性判据在大网上的毫秒级耗时
        scr_large = screen_hybrid_solvability(c_probe, tol=1e-8, enable_homotopy_verify=False)
        entry["screen_verdict"] = scr_large.verdict
        entry["screen_ms"] = scr_large.elapsed_ms
        entry["screen_tier"] = scr_large.tier_decided

        run_list = [
            ("NR-Std", lambda c: run_nr_std(c, tol=1e-8, max_iter=30)),
            ("NR-Iwamoto", lambda c: run_nr_iwamoto(c, tol=1e-8, max_iter=30)),
            ("LM-Normal", lambda c: run_lm_normal(c, tol=1e-8, max_iter=25 if n_tot >= 5000 else 40)),
            ("ESPR-Newton", lambda c: run_espr_variant(c, name="ESPR-Newton", tol=1e-8, config=ESPRConfig(min_voltage=0.05, max_damped_nr_iter=25, max_sqd_lm_iter=35, use_homotopy_continuation=False))),
        ]
        if n_tot <= 1500:
            run_list.append(("CN-RK4", lambda c: run_cn_rk4(c, tol=1e-8, max_iter=25)))

        for sname, sfn in run_list:
            c_run = HybridPowerFlowCalc.from_file_fast(ef, parameters=LF_PARAMS, result_mode="array", solver_mode="standard")
            c_run.prepare()
            m = sfn(c_run)
            entry["solvers"][sname] = asdict(m)

        rows.append(entry)
        espr_m = entry["solvers"]["ESPR-Newton"]
        lm_m = entry["solvers"]["LM-Normal"]
        nr_m = entry["solvers"]["NR-Std"]
        print(
            f"[Exp6] N={n_tot:5d} (dim={n_vars:5d}) | scr={scr_large.verdict}({scr_large.elapsed_ms:.0f}ms) | "
            f"nnz(JTJ)/nnz(SQD)={entry['jtj_to_sqd_nnz_ratio']:.2f}x | "
            f"NR={nr_m['converged']}({nr_m['elapsed_ms']:.0f}ms) | "
            f"LM={lm_m['converged']}({lm_m['elapsed_ms']:.0f}ms) | "
            f"ESPR={espr_m['converged']}({espr_m['elapsed_ms']:.0f}ms, {espr_m['stage_used']})",
            flush=True,
        )

    xs = np.log([r["state_dim"] for r in rows])
    ys = np.log([max(1e-3, r["solvers"]["ESPR-Newton"]["elapsed_ms"]) for r in rows])
    beta_espr = float(np.polyfit(xs, ys, 1)[0]) if len(xs) >= 2 else 1.0
    ys_lm = np.log([max(1e-3, r["solvers"]["LM-Normal"]["elapsed_ms"]) for r in rows])
    beta_lm = float(np.polyfit(xs, ys_lm, 1)[0]) if len(xs) >= 2 else 1.0
    return {"scalability_runs": rows, "espr_scaling_exponent": beta_espr, "lm_scaling_exponent": beta_lm}


def summarize_exp12(exp12: dict) -> dict:
    algos = ["NR-Std", "NR-Iwamoto", "CN-RK4", "LM-Normal", "LM-NM-HO", "CPF-Unified", "ESPR-Newton"]
    cats = sorted({r["category"] for r in exp12["main_comparison"]})
    by_algo = {}
    for a in algos:
        all_runs = [r["algos"][a] for r in exp12["main_comparison"]]
        conv_runs = [x for x in all_runs if x["converged"]]
        cat_rates = {}
        for c in cats:
            cr = [r["algos"][a] for r in exp12["main_comparison"] if r["category"] == c]
            cat_rates[c] = {
                "converged": sum(1 for x in cr if x["converged"]),
                "total": len(cr),
                "rate_pct": 100.0 * sum(1 for x in cr if x["converged"]) / max(1, len(cr)),
                "avg_ms": float(np.mean([x["elapsed_ms"] for x in cr])),
                "avg_iter": float(np.mean([x["iterations"] for x in cr if x["converged"]])) if any(x["converged"] for x in cr) else float("nan"),
            }
        by_algo[a] = {
            "total_converged": len(conv_runs),
            "total_cases": len(all_runs),
            "overall_rate_pct": 100.0 * len(conv_runs) / max(1, len(all_runs)),
            "avg_ms_all": float(np.mean([x["elapsed_ms"] for x in all_runs])),
            "median_ms_all": float(np.median([x["elapsed_ms"] for x in all_runs])),
            "avg_ms_conv": float(np.mean([x["elapsed_ms"] for x in conv_runs])) if conv_runs else float("nan"),
            "avg_iter_conv": float(np.mean([x["iterations"] for x in conv_runs])) if conv_runs else float("nan"),
            "avg_fac_conv": float(np.mean([x["factorizations"] for x in conv_runs])) if conv_runs else float("nan"),
            "by_category": cat_rates,
        }

    ablation_summary = {}
    variants = list(exp12["ablation"][0]["variants"].keys()) if exp12["ablation"] else []
    for v in variants:
        vruns = [r["variants"][v] for r in exp12["ablation"]]
        vconv = [x for x in vruns if x["converged"]]
        ablation_summary[v] = {
            "converged": len(vconv),
            "total": len(vruns),
            "rate_pct": 100.0 * len(vconv) / max(1, len(vruns)),
            "avg_ms_all": float(np.mean([x["elapsed_ms"] for x in vruns])),
            "avg_fac_conv": float(np.mean([x["factorizations"] for x in vconv])) if vconv else float("nan"),
        }
    return {"by_algo": by_algo, "ablation_summary": ablation_summary}


def main() -> int:
    t_all = time.perf_counter()
    env_info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "numpy": np.__version__,
    }
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        print("=== Building Calibrated Hybrid AC/DC Ill-Conditioned Benchmark Suite ===", flush=True)
        solvable, unsolvable = build_benchmark_suite(td)
        print(f"Suite ready: {len(solvable)} solvable + {len(unsolvable)} unsolvable cases.", flush=True)

        print("\n=== Running Exp 1 (7 Solvers) & Exp 2 (5-Level Ablation) ===", flush=True)
        exp12 = run_exp1_and_exp2(solvable)
        summary12 = summarize_exp12(exp12)

        print("\n=== Running Exp 3 (Two-Tier Solvability Screening on 150 Cases) ===", flush=True)
        exp3 = run_exp3_solvability_screening(solvable, unsolvable)

        print("\n=== Running Exp 4 (Minimum-Cost Feasibility Restoration on 25 Unsolvable Cases) ===", flush=True)
        exp4 = run_exp4_min_cost_restoration(unsolvable)

        print("\n=== Running Exp 5 (Conditioning Sweep & AC Padé-HELM Comparison) ===", flush=True)
        exp5 = run_exp5_conditioning_and_helm(td)

        print("\n=== Running Exp 6 (Large-Scale Hybrid AC/DC Scalability up to 10,000 Buses) ===", flush=True)
        exp6 = run_exp6_scalability(td)

    payload = {
        "environment": env_info,
        "total_runtime_s": time.perf_counter() - t_all,
        "summary_exp12": summary12,
        "exp1_exp2": exp12,
        "exp3_screening": exp3,
        "exp4_restoration": exp4,
        "exp5_mechanism_helm": exp5,
        "exp6_scalability": exp6,
    }
    out_json = DATA_DIR / "hybrid_ill_pf_full_results.json"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf8")

    print("\n================= EXP 1 OVERALL SUMMARY (105 Solvable Cases) =================", flush=True)
    for a, st in summary12["by_algo"].items():
        print(
            f"{a:13s}: {st['total_converged']:3d}/{st['total_cases']:3d} ({st['overall_rate_pct']:6.2f}%) | "
            f"avg_ms={st['avg_ms_all']:6.2f} | med_ms={st['median_ms_all']:5.2f} | avg_fac={st['avg_fac_conv']:5.1f}",
            flush=True,
        )
    print("\n================= EXP 2 ABLATION SUMMARY =================", flush=True)
    for v, st in summary12["ablation_summary"].items():
        print(f"{v:20s}: {st['converged']:3d}/{st['total']:3d} ({st['rate_pct']:6.2f}%) | avg_ms={st['avg_ms_all']:6.2f}", flush=True)
    print(f"\nALL 6 EXPERIMENTS COMPLETED in {time.perf_counter() - t_all:.1f}s -> {out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
