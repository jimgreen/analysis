#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""导出第3篇 IEEE TSG 交直流微电网 SE 论文的中英文双版出版级 PDF。
复用 docs/paper/export_ieee_papers_pdf.py 的原生 MathML + IEEE 双栏 CSS + Edge Headless 渲染管线。
"""
from __future__ import annotations

import sys
from pathlib import Path

PAPER_ROOT = Path(r"d:\codex\analysis\docs\paper")
if str(PAPER_ROOT) not in sys.path:
    sys.path.insert(0, str(PAPER_ROOT))

import export_ieee_papers_pdf as exporter


def main() -> None:
    mg_dir = PAPER_ROOT / "ieee_tsg_microgrid_se"
    print("Exporting IEEE TSG Microgrid SE English & Chinese PDFs...")
    exporter.build_english_ieee_pdf(
        mg_dir,
        "main_ieee_tsg_mg_en.tex",
        "references_mg.bib",
        "paper_ieee_tsg_mg_en.pdf",
        "IEEE Transactions on Smart Grid",
    )
    exporter.build_chinese_pdf(
        mg_dir,
        "main_ieee_tsg_mg_zh.md",
        "paper_ieee_tsg_mg_zh.pdf",
        "IEEE Transactions on Smart Grid (拟投)",
        "main_ieee_tsg_mg_en.tex",
        "references_mg.bib",
        header_note="考虑零阻抗开关支路和交流电流有效值量测的交直流混联微电网稀疏状态估计",
    )
    print("Done.")


if __name__ == "__main__":
    main()
