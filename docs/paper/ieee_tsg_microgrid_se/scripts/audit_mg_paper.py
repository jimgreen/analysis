#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第3篇 IEEE TSG 论文全量静态、去 AI 味与 JSON-正文自动对账审计脚本。
核查：
  1. 摘要词数控制（IEEE TSG 建议 <= 250 词）
  2. Bib 引用闭环（零缺失、零未引用冗余）
  3. 全部公式在正文显式引用
  4. 图定义顺序与首次引用顺序严格一致，且 Fig. 2 图题与图内容算例一致
  5. 表定义顺序与首次引用顺序严格一致
  6. 零内部工程词、零 AI 味造词/浮夸词（中英文严格黑名单扫描）
  7. 中英文严格逐节、逐式、逐表、逐图、逐文献数量对齐
  8. JSON-正文自动数值对账（基于 mg_revision_data.json 校验 Table I、IEEE 33/69 维度与全部核心实测值）
  9. 英文与中文 PDF 存在且文件大小健康
"""
from __future__ import annotations

import json
import re
from pathlib import Path

BASE = Path(r"d:\codex\analysis\docs\paper\ieee_tsg_microgrid_se")
TEX_P = BASE / "main_ieee_tsg_mg_en.tex"
MD_P = BASE / "main_ieee_tsg_mg_zh.md"
BIB_P = BASE / "references_mg.bib"
PDF_EN = BASE / "paper_ieee_tsg_mg_en.pdf"
PDF_ZH = BASE / "paper_ieee_tsg_mg_zh.pdf"
JSON_REV = BASE / "data" / "mg_revision_data.json"

FORBIDDEN_EN = (
    "r116", "r118", "secore", "eval_se_benchmarks", "companion paper", "sister paper",
    "groundbreaking", "revolutionary", "seamlessly", "seamless", "remarkably", "unprecedented",
    "holistic", "paradigm", "gated", "gating", "gate", "fingerprint", "certificate", "guard",
    "polish", "polishing", "unpolished", "crucially", "notably", "violently", "drastically",
    "massive", "deliver", "pathology", "pathologies", "machinery", "device-exclusive",
    "scale-adaptive", "scale-free",
)

FORBIDDEN_ZH = (
    "革命性突破", "显著超越", "全面彻底解决", "极大地赋能", "赋能", "secore",
    "门控", "闭环", "证书", "指印", "势阱", "刚度壁", "守门", "精修", "保秩",
    "无缝", "全面超越", "彻底消除", "尤为关键的是", "值得注意的是", "值得一提的是", "核心工程创新",
    "系统解决", "满贯", "核心机理", "同设备互斥", "尺度自适应", "标幺无关",
)


def _check_json_reconciliation(tex: str, md: str, rev: dict) -> list[str]:
    """自动核对正文关键数值与 mg_revision_data.json 是否 100% 一致。"""
    mismatches: list[str] = []

    for r in rev["exp1_scalability"]:
        name = r["name"]
        n_s = r["n_state"]
        n_m = r["n_meas"]
        pat_en = rf"{re.escape(name)}\s*&\s*{r['n_ac_bus']}\s*/\s*{r['n_dc_bus']}\s*&\s*{n_s}\s*&\s*{n_m}\b"
        pat_zh = rf"\|\s*{re.escape(name)}\s*\|\s*{r['n_ac_bus']}\s*/\s*{r['n_dc_bus']}\s*\|\s*{n_s}\s*\|\s*{n_m}\s*\|"
        if not re.search(pat_en, tex):
            mismatches.append(f"EN Table I mismatch for {name}: expected n={n_s}, m={n_m}")
        if not re.search(pat_zh, md):
            mismatches.append(f"ZH Table I mismatch for {name}: expected n={n_s}, m={n_m}")

    meta33 = rev["exp3_ieee33_69"]["systems_meta"]["IEEE33-ACDC"]
    meta69 = rev["exp3_ieee33_69"]["systems_meta"]["IEEE69-ACDC"]
    for label, meta in (("IEEE33-ACDC", meta33), ("IEEE69-ACDC", meta69)):
        for token in (f"n={meta['n_state']}", f"m={meta['n_meas']}"):
            if token not in tex:
                mismatches.append(f"EN missing exact {label} token '{token}'")
            if token not in md:
                mismatches.append(f"ZH missing exact {label} token '{token}'")
        sz = str(meta["small_z_count"])
        if f"{sz} small-$Z$" not in tex:
            mismatches.append(f"EN missing exact {label} small-Z count '{sz}'")
        if f"{sz} 条小阻抗支路" not in md and f"{sz} 条小阻抗段" not in md:
            mismatches.append(f"ZH missing exact {label} small-Z count '{sz}'")

    # Fig. 2 图题算例一致性
    m_fig2_en = re.search(r"fig2_mg_existing_handling.*?\n\\caption\{(.*?)\}\s*\n\\label\{fig:existing\}", tex, re.S)
    if not (m_fig2_en and "IEEE69-S1" in m_fig2_en.group(1) and "IEEE33-S2" in m_fig2_en.group(1)):
        mismatches.append("EN Fig. 2 caption must reference IEEE69-S1 and IEEE33-S2")
    m_fig2_zh = re.search(r"!\[图2：([^\]]+)\]\(figures/fig2_mg_existing_handling\.png\)", md)
    if not (m_fig2_zh and "IEEE69-S1" in m_fig2_zh.group(1) and "IEEE33-S2" in m_fig2_zh.group(1)):
        mismatches.append("ZH Fig. 2 caption must reference IEEE69-S1 and IEEE33-S2")

    exp1_312 = rev["exp1_scalability"][-1]
    exp2_52 = rev["exp2_mc_benchmark"]["MG52_S2_cone"]
    exp3_69s2 = rev["exp3_ieee33_69"]["benchmarks"]["IEEE69_ACDC_S2_cone"]
    gfm = rev["exp5_special"]["islanded_gfm_mode"]
    topo = rev["exp5_special"]["topology_error_breaker"]
    bay = rev["exp5_special"]["power_gse_comparison"]["dual_breaker_bay_light_standby"]
    bdr = rev["exp5_special"]["bad_data_test_unbiased"]

    required_tokens = [
        ("MG312 Proposed med_ms", f"{exp1_312['proposed']['med_ms']:.1f}"),
        ("MG312 wo_curv med_ms", f"{exp1_312['wo_curv']['med_ms']:.1f}"),
        ("MG52-S2 Proposed ms", f"{exp2_52['Proposed']['med_ms']:.1f}"),
        ("MG52-S2 wo_curv ms", f"{exp2_52['Proposed_wo_Curv']['med_ms']:.1f}"),
        ("IEEE69-S2 Proposed ms", f"{exp3_69s2['Proposed']['med_ms']:.1f}"),
        ("IEEE69-S2 wo_curv ms", f"{exp3_69s2['Proposed_wo_Curv']['med_ms']:.1f}"),
        ("IEEE69-S2 Proposed I_br", f"{exp3_69s2['Proposed']['i_br_rmse']:.5f}"),
        ("IEEE69-S2 DropACCurr I_br", f"{exp3_69s2['DropACCurr']['i_br_rmse']:.5f}"),
        ("GFM med_ms", f"{gfm['med_ms']:.1f}"),
        ("GFM Vac RMSE", f"{gfm['v_ac_rmse']:.5f}"),
        ("Topo open->closed chi2 wrong", f"{topo['open_reported_closed']['mean_wrong_chi2']:.1f}"),
        ("Topo open->closed chi2 corr", f"{topo['open_reported_closed']['mean_corrected_chi2']:.1f}"),
        ("Topo closed->open chi2 wrong", f"{topo['closed_reported_open']['mean_wrong_chi2']:.1f}"),
        ("Topo closed->open chi2 corr", f"{topo['closed_reported_open']['mean_corrected_chi2']:.1f}"),
        ("Power-GSE bay Complex-I iters", f"{bay['complex_I_with_eq9_curv']['avg_iter']:.1f}"),
        ("Power-GSE bay Power-GSE iters", f"{bay['power_gse_no_curv']['avg_iter']:.1f}"),
        ("Unbiased BDR Isw before", f"{bdr['before_bdr']['i_sw_rmse']:.5f}"),
        ("Unbiased BDR Isw after", f"{bdr['after_bdr']['i_sw_rmse']:.5f}"),
        ("Unbiased BDR false_rem", f"{bdr['avg_false_removals']:.2f}"),
    ]
    if "exp6_pure_ac_dc" in rev:
        pac33 = rev["exp6_pure_ac_dc"]["pure_ac"]["PureAC_IEEE33_S2"]["methods"]["Proposed"]
        pac69 = rev["exp6_pure_ac_dc"]["pure_ac"]["PureAC_IEEE69_S2"]["methods"]["Proposed"]
        pdc24 = rev["exp6_pure_ac_dc"]["pure_dc"]["PureDC_24bus"]["methods"]["Proposed"]
        pdc_bdr = rev["exp6_pure_ac_dc"]["pure_dc_bdr"]
        required_tokens.extend([
            ("PureAC-IEEE33 Proposed ms", f"{pac33['med_ms']:.1f}"),
            ("PureAC-IEEE69 Proposed ms", f"{pac69['med_ms']:.1f}"),
            ("PureDC-24bus Proposed ms", f"{pdc24['med_ms']:.1f}"),
            ("PureDC-24bus Proposed Vdc", f"{pdc24['v_dc_rmse']:.5f}"),
            ("PureDC BDR fp", f"{pdc_bdr['avg_false_removals']:.2f}"),
        ])
    for desc, tok in required_tokens:
        if tok not in tex:
            mismatches.append(f"EN missing JSON value {desc}={tok}")
        if tok not in md:
            mismatches.append(f"ZH missing JSON value {desc}={tok}")

    return mismatches


def _check_zh_bib_alignment(tex: str, md: str, bib_path: Path) -> list[str]:
    """强校验中文参考文献列表与 references_mg.bib（按英文正文 \\cite 顺序）逐条年份及首作者姓氏一致。"""
    import sys as _sys
    _sys.path.insert(0, str(BASE.parent))
    from export_ieee_papers_pdf import parse_bib

    bib = parse_bib(bib_path)
    order: list[str] = []
    for m in re.finditer(r"\\cite\{([^}]+)\}", tex):
        for k in m.group(1).split(","):
            kk = k.strip()
            if kk and kk not in order:
                order.append(kk)
    if "## 参考文献" not in md:
        return ["ZH missing ## 参考文献 section"]
    ref_sec = md.split("## 参考文献", 1)[1]
    zh_lines = re.findall(r"^(\d+)\.\s+(.+)$", ref_sec, re.M)
    errs: list[str] = []
    if len(zh_lines) != len(order):
        errs.append(f"ZH ref count {len(zh_lines)} != EN cited {len(order)}")
        return errs
    for (num_s, line_txt), key in zip(zh_lines, order):
        entry = bib.get(key)
        if not entry:
            errs.append(f"Bib key missing: {key}")
            continue
        yr = entry.get("year", "").strip()
        auth_first = entry.get("author", "").split(" and ")[0].strip()
        surname = auth_first.split(",")[0].strip() if "," in auth_first else auth_first.split()[-1].strip()
        if yr and yr not in line_txt:
            errs.append(f"Ref [{num_s}] ({key}) year mismatch: expected {yr}")
        if surname and surname not in line_txt:
            errs.append(f"Ref [{num_s}] ({key}) first-author mismatch: expected '{surname}'")
    return errs


def run_audit() -> dict:
    tex = TEX_P.read_text(encoding="utf-8")
    md = MD_P.read_text(encoding="utf-8")
    bib = BIB_P.read_text(encoding="utf-8")

    m_abs = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S)
    abs_words = (
        len(re.findall(r"[A-Za-z0-9\-]+", re.sub(r"\\[a-zA-Z]+|\$[^$]*\$", " X ", m_abs.group(1))))
        if m_abs else 0
    )

    cited_order = []
    for m in re.finditer(r"\\cite\{([^}]+)\}", tex):
        for k in m.group(1).split(","):
            kk = k.strip()
            if kk not in cited_order:
                cited_order.append(kk)
    cited_set = set(cited_order)
    defined_bib = set(re.findall(r"@\w+\{([^,\s]+),", bib))
    missing_bib = sorted(cited_set - defined_bib)
    unused_bib = sorted(defined_bib - cited_set)

    eq_labels = re.findall(r"\\label\{(eq:[^}]+)\}", tex)
    eq_refs = set(re.findall(r"\\(?:eq)?ref\{(eq:[^}]+)\}", tex))
    unref_eq = [e for e in eq_labels if e not in eq_refs]

    fig_defs = re.findall(r"\\label\{(fig:[^}]+)\}", tex)
    fig_first = []
    for m in re.finditer(r"Fig\.?~?\\ref\{(fig:[^}]+)\}", tex):
        lb = m.group(1)
        if lb not in fig_first:
            fig_first.append(lb)
    fig_order_ok = (fig_defs == fig_first)
    fig_files = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex)
    missing_figs = [f for f in fig_files if not (BASE / "figures" / f"{f}.pdf").exists()]

    tab_defs = re.findall(r"\\label\{(tab:[^}]+)\}", tex)
    tab_first = []
    for m in re.finditer(r"Table~?\\ref\{(tab:[^}]+)\}", tex):
        lb = m.group(1)
        if lb not in tab_first:
            tab_first.append(lb)
    tab_order_ok = (tab_defs == tab_first)

    leaks_en = [w for w in FORBIDDEN_EN if re.search(rf"\b{re.escape(w)}\b", tex, re.I)]
    leaks_zh = [w for w in FORBIDDEN_ZH if w in md]

    eq_tex = len(re.findall(r"\\begin\{equation\}", tex))
    eq_md = len(re.findall(r"\\tag\{\d+\}", md))
    tab_tex = len(re.findall(r"\\begin\{table\*?\}", tex))
    tab_md = len(re.findall(r"^#### 表 \d+：", md, re.M))
    fig_md = len(re.findall(r"^!\[图\d+：", md, re.M))
    sec_tex = len(re.findall(r"\\section\{", tex))
    sec_md = len(re.findall(r"^## [一二三四五六]、", md, re.M))
    ref_md = len(re.findall(r"^\d+\.\s+", md.split("## 参考文献")[1], re.M)) if "## 参考文献" in md else 0

    thm_envs = re.findall(r"\\begin\{(theorem|lemma|proposition|proof|corollary)\}", tex, re.I)

    pdf_en_kb = round(PDF_EN.stat().st_size / 1024.0, 1) if PDF_EN.exists() else 0.0
    pdf_zh_kb = round(PDF_ZH.stat().st_size / 1024.0, 1) if PDF_ZH.exists() else 0.0
    json_ok = JSON_REV.exists()
    json_mismatches = (
        _check_json_reconciliation(tex, md, json.loads(JSON_REV.read_text(encoding="utf-8")))
        if json_ok else ["mg_revision_data.json missing"]
    )
    zh_bib_mismatches = _check_zh_bib_alignment(tex, md, BIB_P)

    passed = (
        abs_words <= 250
        and not missing_bib
        and not unused_bib
        and not unref_eq
        and fig_order_ok
        and not missing_figs
        and tab_order_ok
        and not leaks_en
        and not leaks_zh
        and not thm_envs
        and eq_tex == eq_md
        and tab_tex == tab_md
        and len(fig_defs) == fig_md
        and sec_tex == sec_md
        and len(cited_order) == ref_md
        and pdf_en_kb > 50.0
        and pdf_zh_kb > 50.0
        and json_ok
        and not json_mismatches
        and not zh_bib_mismatches
    )

    report = {
        "passed": passed,
        "abstract_words": abs_words,
        "bib_defined": len(defined_bib),
        "bib_cited": len(cited_order),
        "missing_bib": missing_bib,
        "unused_bib": unused_bib,
        "eq_tex": eq_tex,
        "eq_md": eq_md,
        "unref_eq": unref_eq,
        "fig_defs": fig_defs,
        "fig_first": fig_first,
        "fig_order_ok": fig_order_ok,
        "missing_figs": missing_figs,
        "tab_defs": tab_defs,
        "tab_first": tab_first,
        "tab_order_ok": tab_order_ok,
        "sec_tex": sec_tex,
        "sec_md": sec_md,
        "tab_tex": tab_tex,
        "tab_md": tab_md,
        "fig_md": fig_md,
        "ref_md": ref_md,
        "leaks_en": leaks_en,
        "leaks_zh": leaks_zh,
        "thm_envs": thm_envs,
        "pdf_en_kb": pdf_en_kb,
        "pdf_zh_kb": pdf_zh_kb,
        "json_ok": json_ok,
        "json_mismatches": json_mismatches,
        "zh_bib_mismatches": zh_bib_mismatches,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


if __name__ == "__main__":
    r = run_audit()
    raise SystemExit(0 if r["passed"] else 1)
