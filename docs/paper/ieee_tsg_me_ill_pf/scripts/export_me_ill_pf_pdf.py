#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""将多能流系统高可靠潮流计算 SCI 论文的英文 LaTeX (.tex+.bib) 与中文 Markdown (.md)
100% 离线导出为正式出版级中英文双栏 PDF。

直接复用 docs/paper/export_ieee_papers_pdf.py 中的原生 MathML + IEEE CSS + Edge Headless 打印引擎。
"""
from __future__ import annotations

import sys
from pathlib import Path

PAPER_ROOT = Path(r"d:\codex\analysis\docs\paper")
ME_PF_DIR = PAPER_ROOT / "ieee_tsg_me_ill_pf"
SCRATCH_OUT = Path(
    r"C:\Users\ems\.gemini\antigravity\brain\b48a01d5-1d9e-4fcd-af11-675867e24046\scratch\pdf_build_me"
)
SCRATCH_OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(PAPER_ROOT))
import export_ieee_papers_pdf as exporter  # noqa: E402

# 重定向临时构建目录并补充 \ell 等常用数学符号映射
exporter.SCRATCH_DIR = SCRATCH_OUT
exporter.SYM_MAP[r"\ell"] = "ℓ"
exporter.SYM_MAP[r"\top"] = "⊤"


def main() -> None:
    print("正在离线导出多能流系统高可靠潮流计算中英文双栏 PDF...")
    exporter.build_english_ieee_pdf(
        ME_PF_DIR,
        "main_ieee_tsg_me_ill_pf_en.tex",
        "references_me_ill_pf.bib",
        "paper_me_ill_pf_en.pdf",
        "IEEE Transactions on Smart Grid",
    )
    exporter.build_chinese_pdf(
        ME_PF_DIR,
        "main_ieee_tsg_me_ill_pf_zh.md",
        "paper_me_ill_pf_zh.pdf",
        "IEEE Transactions on Smart Grid (拟投)",
        "main_ieee_tsg_me_ill_pf_en.tex",
        "references_me_ill_pf.bib",
        header_note="病态综合多能流计算：跨尺度可解性判别、热力变量投影与最小代价恢复",
    )
    print("多能流中英文双语 PDF 导出完成。")


if __name__ == "__main__":
    main()
