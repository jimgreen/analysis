#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""两篇 IEEE 论文终版全量静态合规审计（摘要词数、引用闭环、公式全引、图号严递增、零互引、零内部词）。"""
import re
from pathlib import Path

PAPERS = [
    ("IEEE TPS", Path(r"d:\codex\analysis\docs\paper\ieee_tps_acdc_se\main_ieee_tps_en.tex"),
     Path(r"d:\codex\analysis\docs\paper\ieee_tps_acdc_se\references_tps.bib")),
    ("IEEE TSG", Path(r"d:\codex\analysis\docs\paper\ieee_tsg_imes_se\main_ieee_tsg_en.tex"),
     Path(r"d:\codex\analysis\docs\paper\ieee_tsg_imes_se\references_tsg.bib")),
]

FORBIDDEN = ("r116", "r118", "secore", "eval_se_benchmarks", "companion paper", "sister paper")

all_ok = True
for name, tex_p, bib_p in PAPERS:
    txt = tex_p.read_text(encoding="utf-8")
    bib = bib_p.read_text(encoding="utf-8")

    # 1. Abstract word count
    m_abs = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", txt, re.S)
    abs_words = len(re.findall(r"[A-Za-z0-9\-]+", re.sub(r"\\[a-zA-Z]+|\$[^$]*\$", " X ", m_abs.group(1)))) if m_abs else 0

    # 2. Citations vs Bib
    cited = set()
    for m in re.finditer(r"\\cite\{([^}]+)\}", txt):
        for k in m.group(1).split(","):
            cited.add(k.strip())
    defined_bib = set(re.findall(r"@\w+\{([^,]+),", bib))
    missing_bib = sorted(cited - defined_bib)
    unused_bib = sorted(defined_bib - cited)

    # 3. Equation labels vs references
    eq_labels = re.findall(r"\\label\{(eq:[^}]+)\}", txt)
    eq_refs = set(re.findall(r"\\(?:eq)?ref\{(eq:[^}]+)\}", txt))
    unref_eq = [e for e in eq_labels if e not in eq_refs]

    # 4. Figure definition order vs first-mention order
    fig_defs = re.findall(r"\\label\{(fig:[^}]+)\}", txt)
    fig_first = []
    for m in re.finditer(r"Fig\.?~?\\ref\{(fig:[^}]+)\}", txt):
        lb = m.group(1)
        if lb not in fig_first:
            fig_first.append(lb)
    fig_order_ok = (fig_defs == fig_first)

    # 5. Forbidden / leak words
    leaks = [w for w in FORBIDDEN if w.lower() in txt.lower()]

    print(f"=== {name} ===")
    print(f"  Abstract words : {abs_words}")
    print(f"  Bib entries    : defined={len(defined_bib)}, cited={len(cited)}, missing={missing_bib}, unused={unused_bib}")
    print(f"  Equations      : total={len(eq_labels)}, unreferenced={unref_eq}")
    print(f"  Figures        : defs={fig_defs}")
    print(f"  Fig first-refs : {fig_first} -> order_strict={fig_order_ok}")
    print(f"  Leaks/CrossRef : {leaks}")
    if missing_bib or unused_bib or unref_eq or (not fig_order_ok) or leaks:
        all_ok = False

print("\nALL_AUDIT_PASSED =", all_ok)
