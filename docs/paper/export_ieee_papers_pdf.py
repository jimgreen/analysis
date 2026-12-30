#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""将两篇 IEEE SCI 论文（IEEE TPS 与 IEEE TSG）的英文 LaTeX (.tex+.bib) 与中文 Markdown (.md)
100% 离线导出为正式出版级中英文 PDF（采用原生 MathML + IEEE 双栏/学术排版 CSS + Edge Headless 打印）。"""
from __future__ import annotations

import html
import re
import subprocess
from pathlib import Path
from typing import Dict, List, Tuple

import markdown

EDGE_EXE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
if not EDGE_EXE.exists():
    EDGE_EXE = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")

SCRATCH_DIR = Path(r"C:\Users\ems\.gemini\antigravity\brain\864319bc-4f43-41ea-a79d-67f58e1a2607\scratch\pdf_build")
SCRATCH_DIR.mkdir(parents=True, exist_ok=True)


# ==============================================================================
# 1. 精工 LaTeX 数学表达式 -> 离线 HTML5 / MathML 渲染器
# ==============================================================================
GREEK_MAP = {
    r"\alpha": "α", r"\beta": "β", r"\gamma": "γ", r"\delta": "δ", r"\epsilon": "ϵ",
    r"\varepsilon": "ε", r"\zeta": "ζ", r"\eta": "η", r"\theta": "θ", r"\vartheta": "ϑ",
    r"\iota": "ι", r"\kappa": "κ", r"\lambda": "λ", r"\mu": "μ", r"\nu": "ν",
    r"\xi": "ξ", r"\pi": "π", r"\rho": "ρ", r"\sigma": "σ", r"\tau": "τ",
    r"\phi": "ϕ", r"\varphi": "φ", r"\chi": "χ", r"\psi": "ψ", r"\omega": "ω",
    r"\Gamma": "Γ", r"\Delta": "Δ", r"\Theta": "Θ", r"\Lambda": "Λ", r"\Xi": "Ξ",
    r"\Pi": "Π", r"\Sigma": "Σ", r"\Phi": "Φ", r"\Psi": "Ψ", r"\Omega": "Ω",
}
SYM_MAP = {
    r"\le": "≤", r"\leq": "≤", r"\ge": "≥", r"\geq": "≥", r"\ne": "≠", r"\neq": "≠",
    r"\ll": "≪", r"\gg": "≫", r"\lesssim": "≲", r"\gtrsim": "≳", r"\triangleq": "≜",
    r"\succeq": "⪰", r"\succ": "≻", r"\preceq": "⪯", r"\prec": "≺",
    r"\approx": "≈", r"\sim": "~", r"\equiv": "≡", r"\propto": "∝",
    r"\times": "×", r"\cdot": "·", r"\odot": "⊙", r"\oplus": "⊕", r"\otimes": "⊗",
    r"\pm": "±", r"\mp": "∓", r"\ell": "ℓ",
    r"\to": "→", r"\rightarrow": "→", r"\leftarrow": "←", r"\Rightarrow": "⇒",
    r"\iff": "⇔", r"\Leftrightarrow": "⇔", r"\mapsto": "↦",
    r"\in": "∈", r"\notin": "∉", r"\subseteq": "⊆", r"\subset": "⊂", r"\setminus": "∖",
    r"\cup": "∪", r"\cap": "∩", r"\emptyset": "∅", r"\varnothing": "∅",
    r"\wedge": "∧", r"\land": "∧", r"\vee": "∨", r"\lor": "∨", r"\neg": "¬", r"\forall": "∀", r"\exists": "∃",
    r"\infty": "∞", r"\partial": "∂", r"\nabla": "∇", r"\dots": "…", r"\ldots": "…",
    r"\cdots": "⋯", r"\top": "⊤", r"\perp": "⊥", r"\parallel": "∥", r"\angle": "∠",
    r"\dagger": "†", r"\ddagger": "‡", r"\star": "*", r"\circ": "°", r"\sum": "∑",
    r"\prod": "∏", r"\int": "∫", r"\lfloor": "⌊", r"\rfloor": "⌋",
    r"\lceil": "⌈", r"\rceil": "⌉", r"\|": "‖", r"\mid": "|", r"\langle": "⟨", r"\rangle": "⟩",
    r"\quad": "&emsp;", r"\qquad": "&emsp;&emsp;", r"\;": "&thinsp;", r"\,": "&thinsp;",
    r"\!": "", r"\:": "&thinsp;", r"\ ": " ", r"\{": "{", r"\}": "}", r"\%": "%",
}


def _extract_braced(s: str, pos: int) -> Tuple[str, int]:
    """从 pos (应指向 '{') 提取匹配花括号内文本，返回 (inner, next_pos)。"""
    if pos >= len(s) or s[pos] != "{":
        return "", pos
    depth = 0
    i = pos
    while i < len(s):
        if s[i] == "{" and (i == 0 or s[i - 1] != "\\"):
            depth += 1
        elif s[i] == "}" and (i == 0 or s[i - 1] != "\\"):
            depth -= 1
            if depth == 0:
                return s[pos + 1 : i], i + 1
        i += 1
    return s[pos + 1 :], len(s)


def _replace_cmd_1arg(s: str, cmd: str, fn) -> str:
    out = []
    i = 0
    pat = cmd + "{"
    n = len(s)
    while i < n:
        idx = s.find(pat, i)
        if idx < 0:
            out.append(s[i:])
            break
        out.append(s[i:idx])
        inner, nxt = _extract_braced(s, idx + len(cmd))
        out.append(fn(inner))
        i = nxt
    return "".join(out)


def _replace_cmd_2arg(s: str, cmd: str, fn) -> str:
    out = []
    i = 0
    pat = cmd + "{"
    n = len(s)
    while i < n:
        idx = s.find(pat, i)
        if idx < 0:
            out.append(s[i:])
            break
        out.append(s[i:idx])
        a1, p1 = _extract_braced(s, idx + len(cmd))
        while p1 < n and s[p1] in " \t\n":
            p1 += 1
        a2, p2 = _extract_braced(s, p1)
        out.append(fn(a1, a2))
        i = p2
    return "".join(out)


def _parse_3arg_cmd(s: str, cmd: str) -> Tuple[bool, str, str, str, int]:
    """解析形如 \\cmd{a1}{a2}{a3} 的三参数宏（支持嵌套花括号）。"""
    if not s.startswith(cmd):
        return False, "", "", "", 0
    pos = len(cmd)
    n = len(s)
    args = []
    for _ in range(3):
        while pos < n and s[pos] in " \t\r\n":
            pos += 1
        if pos >= n or s[pos] != "{":
            return False, "", "", "", 0
        val, pos = _extract_braced(s, pos)
        args.append(val)
    return True, args[0], args[1], args[2], pos


def render_inline_math(expr: str) -> str:
    """将 LaTeX 数学表达式转为清晰、纯矢量、零残余反斜杠的 HTML 数学排版。"""
    s = expr.strip()
    # 仅将非 HTML 标签的原始数学比较符 < > 转义为 &lt; &gt;（递归调用时可能已含 <span>/<strong>）
    if "<span" not in s and "<strong" not in s and "<sub" not in s and "<sup" not in s:
        s = s.replace("<", "&lt;").replace(">", "&gt;")
    # 先保护转义下划线 \_ 与集合花括号 \{ \} 防止后续被误判或剥离
    s = s.replace(r"\_", "@@US@@").replace(r"\{", "@@LBRACE@@").replace(r"\}", "@@RBRACE@@")
    # 数学模式内连字符 -- 转短破折号（例如 P--V、0.01--0.02）
    s = re.sub(r"(?<!-)--(?!-)", "–", s)
    # 清理 \left \right \middle \Big 等定界符修饰
    s = re.sub(r"\\(?:left|right|middle|big|Big|bigg|Bigg)(?![A-Za-z])", "", s)
    # 先处理 \text, \mathrm, \texttt, \mathbf, \bm, \mathcal, \mathbb, \hat, \bar, \tilde, \sqrt, \frac
    # 递归支持嵌套
    for _ in range(5):
        prev = s
        s = _replace_cmd_2arg(
            s, r"\frac",
            lambda a, b: f'<span class="mfrac"><span class="mnum">{render_inline_math(a)}</span><span class="mden">{render_inline_math(b)}</span></span>',
        )
        s = _replace_cmd_1arg(
            s, r"\sqrt",
            lambda a: f'<span class="msqrt">√<span class="mrad">{render_inline_math(a)}</span></span>',
        )
        s = _replace_cmd_1arg(s, r"\text", lambda a: f'<span class="mrm">{html.escape(a)}</span>')
        s = _replace_cmd_1arg(s, r"\mathrm", lambda a: f'<span class="mrm">{a}</span>')
        s = _replace_cmd_1arg(s, r"\operatorname", lambda a: f'<span class="mrm">{a}</span>')
        s = _replace_cmd_1arg(s, r"\texttt", lambda a: f'<code>{html.escape(a)}</code>')
        s = _replace_cmd_1arg(s, r"\bm", lambda a: f'<strong class="mbm">{render_inline_math(a)}</strong>')
        s = _replace_cmd_1arg(s, r"\mathbf", lambda a: f'<strong class="mrm">{render_inline_math(a)}</strong>')
        s = _replace_cmd_1arg(s, r"\mathcal", lambda a: f'<span class="mcal">{html.escape(a)}</span>')
        s = _replace_cmd_1arg(
            s, r"\mathbb",
            lambda a: {"R": "ℝ", "I": "𝕀", "N": "ℕ", "Z": "ℤ", "E": "𝔼"}.get(a.strip(), f"<strong>{a}</strong>"),
        )
        s = _replace_cmd_1arg(s, r"\hat", lambda a: f"{render_inline_math(a)}&#x0302;")
        s = _replace_cmd_1arg(s, r"\bar", lambda a: f"{render_inline_math(a)}&#x0304;")
        s = _replace_cmd_1arg(s, r"\tilde", lambda a: f"{render_inline_math(a)}&#x0303;")
        # 支持 \underbrace{expr}_{sub}
        while r"\underbrace{" in s:
            pos = s.find(r"\underbrace{")
            a1, nxt = _extract_braced(s, pos + len(r"\underbrace"))
            sub_txt = ""
            if nxt < len(s) and s[nxt] == "_":
                if nxt + 1 < len(s) and s[nxt + 1] == "{":
                    sub_txt, nxt = _extract_braced(s, nxt + 1)
                elif nxt + 1 < len(s):
                    sub_txt, nxt = s[nxt + 1], nxt + 2
            rep = (
                f'<span style="display:inline-flex;flex-direction:column;align-items:center;vertical-align:middle;margin:0 2pt;">'
                f'<span style="border-bottom:0.8pt solid #222;padding-bottom:1pt;">{render_inline_math(a1)}</span>'
                f'<span style="font-size:6.8pt;color:#333;margin-top:1pt;">{render_inline_math(sub_txt)}</span></span>'
            )
            s = s[:pos] + rep + s[nxt:]
        if s == prev:
            break

    # 常见正体算子（用 (?![A-Za-z]) 避免 \min_ / \log_ 失效）
    for op in ("max", "min", "exp", "log", "ln", "sin", "cos", "tan", "arg", "sup", "inf", "median", "sign", "diag", "floor", "ceil", "dim", "ker", "blkdiag", "clip", "rank", "tr", "span", "argmin", "argmax", "Re", "Im"):
        s = re.sub(rf"\\{op}(?![A-Za-z])", f'<span class="mrm">{op}</span>', s)

    # 希腊字母与数学符号（按长到短替换防前缀冲突）
    for k in sorted(GREEK_MAP.keys(), key=len, reverse=True):
        s = re.sub(re.escape(k) + r"(?![A-Za-z])", GREEK_MAP[k], s)
    for k in sorted(SYM_MAP.keys(), key=len, reverse=True):
        if k[-1].isalpha():
            s = re.sub(re.escape(k) + r"(?![A-Za-z])", SYM_MAP[k], s)
        else:
            s = s.replace(k, SYM_MAP[k])

    # 处理上下标 ^{...}, _{...}, ^x, _x
    def _parse_scripts(txt: str) -> str:
        res = []
        i = 0
        n = len(txt)
        while i < n:
            if txt[i] == "<":
                # 仅跳过合法的 HTML 标签，绝不吞掉数学比较符
                m_tag = re.match(r"</?[a-zA-Z][^>]*>", txt[i:])
                if m_tag:
                    res.append(m_tag.group(0))
                    i += len(m_tag.group(0))
                    continue
            if txt[i : i + 2] == "@@":
                end_p = txt.find("@@", i + 2)
                if end_p > i:
                    res.append(txt[i : end_p + 2])
                    i = end_p + 2
                    continue
            if txt[i] in ("^", "_"):
                kind = "sup" if txt[i] == "^" else "sub"
                if i + 1 < n and txt[i + 1] == "{":
                    inner, nxt = _extract_braced(txt, i + 1)
                    # 仅将 HTML 标签外部文本中的负号替换为不折行的数学减号，避免 10^{-6} 断行且不破坏 HTML 属性
                    parts_in = re.split(r"(<[^>]+>)", _parse_scripts(inner))
                    inner_parsed = "".join(p if p.startswith("<") else p.replace("-", "&#8722;") for p in parts_in)
                    res.append(f"<{kind}>{inner_parsed}</{kind}>")
                    i = nxt
                    continue
                elif i + 1 < n:
                    ch = "&#8722;" if txt[i + 1] == "-" else txt[i + 1]
                    res.append(f"<{kind}>{ch}</{kind}>")
                    i += 2
                    continue
            res.append(txt[i])
            i += 1
        return "".join(res)

    s = _parse_scripts(s)
    # 清理残余孤立花括号并还原转义花括号与下划线
    s = (
        s.replace("{", "")
        .replace("}", "")
        .replace("@@LBRACE@@", "{")
        .replace("@@RBRACE@@", "}")
        .replace("@@US@@", "_")
    )
    return f'<span class="math">{s}</span>'


def render_display_math(expr: str, eq_num: str = "") -> str:
    """渲染独立公式块（支持 equation / align / aligned / cases / bmatrix）。"""
    s = expr.strip()
    # 移除 \label{...}
    s = re.sub(r"\\label\{[^}]+\}", "", s).strip()

    # 1) 暂存并渲染 \begin{bmatrix} ... \end{bmatrix}，防止后续 replace("&", " ") 破坏 &nbsp;
    bmat_tokens: Dict[str, str] = {}

    def _repl_bmatrix(m: re.Match) -> str:
        inner = m.group(1).strip()
        rows = [r.strip() for r in re.split(r"\\\\", inner) if r.strip()]
        if len(rows) == 1:
            cells = [render_inline_math(c.strip()) for c in rows[0].split("&")]
            rendered_bm = '<span class="mrm">[</span>' + "&nbsp;&nbsp;".join(cells) + '<span class="mrm">]</span>'
        else:
            trs = []
            for r in rows:
                tds = "".join(f"<td>{render_inline_math(c.strip())}</td>" for c in r.split("&"))
                trs.append(f"<tr>{tds}</tr>")
            rendered_bm = (
                '<span class="mbmat">'
                '<span class="mbmat-l"></span>'
                '<table class="bmat-tbl">' + "".join(trs) + "</table>"
                '<span class="mbmat-r"></span>'
                "</span>"
            )
        tok = f"@@BMAT{len(bmat_tokens)}@@"
        bmat_tokens[tok] = rendered_bm
        return tok

    s = re.sub(r"\\begin\{bmatrix\}(.*?)\\end\{bmatrix\}", _repl_bmatrix, s, flags=re.S)

    def _restore_bmat(h: str) -> str:
        for tok, bm in bmat_tokens.items():
            h = h.replace(tok, bm)
        return h

    # 2) 处理 \begin{cases} ... \end{cases}
    def _repl_cases(m: re.Match) -> str:
        inner = m.group(1).strip()
        rows = [r.strip() for r in re.split(r"\\\\", inner) if r.strip()]
        tr_list = []
        for r in rows:
            parts = r.split("&")
            left = render_inline_math(parts[0])
            right = render_inline_math(parts[1]) if len(parts) > 1 else ""
            tr_list.append(f"<tr><td>{left}</td><td class='case-cond'>{right}</td></tr>")
        return '<span class="mcases"><span class="mbrace">{</span><table class="cases-tbl">' + "".join(tr_list) + "</table></span>"

    if r"\begin{cases}" in s:
        s_pre = re.sub(r"\\begin\{cases\}(.*?)\\end\{cases\}", lambda m: "___CASES_PLACEHOLDER___", s, flags=re.S)
        cases_html = _repl_cases(re.search(r"\\begin\{cases\}(.*?)\\end\{cases\}", s, flags=re.S))  # type: ignore[arg-type]
        parts = s_pre.split("___CASES_PLACEHOLDER___")
        rendered = (render_inline_math(parts[0]) if parts[0].strip() else "") + cases_html + (render_inline_math(parts[1]) if len(parts) > 1 and parts[1].strip() else "")
        rendered = _restore_bmat(rendered)
        num_html = f'<span class="eq-num">({eq_num})</span>' if eq_num else ""
        return f'<div class="eq-block"><div class="eq-body">{rendered}</div>{num_html}</div>'

    # 3) 处理 aligned / align 多行对齐
    s = re.sub(r"\\begin\{aligned\}|\\end\{aligned\}", "", s).strip()
    if r"\\" in s:
        lines = [ln.strip() for ln in re.split(r"\\\\", s) if ln.strip()]
        line_htmls = []
        for ln in lines:
            ln_clean = ln.replace("&", " ")
            line_htmls.append(f'<div class="eq-line">{_restore_bmat(render_inline_math(ln_clean))}</div>')
        num_html = f'<span class="eq-num">({eq_num})</span>' if eq_num else ""
        return f'<div class="eq-block"><div class="eq-body">{"".join(line_htmls)}</div>{num_html}</div>'

    rendered = _restore_bmat(render_inline_math(s.replace("&", " ")))
    num_html = f'<span class="eq-num">({eq_num})</span>' if eq_num else ""
    return f'<div class="eq-block"><div class="eq-body">{rendered}</div>{num_html}</div>'


# ==============================================================================
# 2. BibTeX 解析器 -> IEEE 文献格式
# ==============================================================================
def parse_bib(bib_path: Path) -> Dict[str, Dict[str, str]]:
    text = bib_path.read_text(encoding="utf-8")
    entries: Dict[str, Dict[str, str]] = {}
    for m in re.finditer(r"@(\w+)\s*\{\s*([^,\s]+)\s*,", text):
        etype = m.group(1).lower()
        key = m.group(2).strip()
        start = m.end()
        depth = 1
        i = start
        while i < len(text) and depth > 0:
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
            i += 1
        body = text[start : i - 1]
        fields: Dict[str, str] = {"_type": etype}
        for fm in re.finditer(r"(\w+)\s*=\s*(\{)", body):
            fk = fm.group(1).lower()
            fv, _ = _extract_braced(body, fm.start(2))
            fields[fk] = _clean_bib_val(fv)
        for fm in re.finditer(r"(\w+)\s*=\s*([a-zA-Z0-9]+)\s*(?:,|$)", body):
            fk = fm.group(1).lower()
            if fk not in fields:
                fields[fk] = fm.group(2).strip()
        entries[key] = fields
    return entries


def _clean_bib_val(v: str) -> str:
    s = re.sub(r"\s+", " ", v.strip())
    repls = {
        r"{\'e}": "é", r"\'e": "é", r"{\'a}": "á", r"\'a": "á",
        r"{\'i}": "í", r"\'i": "í", r"{\'o}": "ó", r"\'o": "ó",
        r"{\'u}": "ú", r"\'u": "ú", r"{\'c}": "ć", r"\'c": "ć",
        r"{\'n}": "ń", r"\'n": "ń", r"{\'s}": "ś", r"\'s": "ś",
        r"{\"o}": "ö", r"\"o": "ö", r"{\"a}": "ä", r"\"a": "ä",
        r"{\"u}": "ü", r"\"u": "ü", r"{\v{z}}": "ž", r"{\v{c}}": "č", r"{\v{C}}": "Č", r"\v{C}": "Č",
        r"{\'C}": "Ć", r"\'C": "Ć", r"{\c{s}}": "ş", r"{\c{c}}": "ç", r"{\~a}": "ã", r"\~a": "ã", r"{\~o}": "õ", r"\~o": "õ", r"{\~n}": "ñ", r"\~n": "ñ", r"{\ss}": "ß",
        r"---": "—", r"--": "–", r"\&": "&",
    }
    for k, r in repls.items():
        s = s.replace(k, r)
    s = s.replace("{", "").replace("}", "")
    return s


def format_ieee_ref(e: Dict[str, str]) -> str:
    authors_raw = e.get("author", "")
    parts = [a.strip() for a in authors_raw.split(" and ") if a.strip()]
    fmt_auths = []
    for a in parts:
        if "," in a:
            last, first = [x.strip() for x in a.split(",", 1)]
            inits = " ".join(f"{p[0]}." for p in re.split(r"[\s-]+", first) if p)
            fmt_auths.append(html.escape(f"{inits} {last}"))
        else:
            fmt_auths.append(html.escape(a))
    if len(fmt_auths) > 6:
        auth_html = ", ".join(fmt_auths[:3]) + ", <em>et al.</em>"
    elif len(fmt_auths) == 2:
        auth_html = fmt_auths[0] + " and " + fmt_auths[1]
    elif len(fmt_auths) > 2:
        auth_html = ", ".join(fmt_auths[:-1]) + ", and " + fmt_auths[-1]
    else:
        auth_html = fmt_auths[0] if fmt_auths else ""

    title = html.escape(e.get("title", ""))
    year = html.escape(e.get("year", ""))
    if e.get("_type") == "book":
        pub = html.escape(e.get("publisher", ""))
        addr = html.escape(e.get("address", ""))
        ed_raw = e.get("edition", "").strip()
        if ed_raw:
            ed_clean = ed_raw if ed_raw.lower().endswith("ed.") else f"{ed_raw} ed."
            ed = f", {html.escape(ed_clean)}"
            return f'{auth_html}, <em>{title}</em>{ed} {addr}: {pub}, {year}.'
        return f'{auth_html}, <em>{title}</em>. {addr}: {pub}, {year}.'
    elif e.get("_type") == "techreport":
        inst = html.escape(e.get("institution", ""))
        num = html.escape(e.get("number", ""))
        return f'{auth_html}, "{title}," {inst}, Tech. Rep. {num}, {year}.'
    else:
        j = html.escape(e.get("journal", e.get("booktitle", "")))
        vol = f", vol. {html.escape(e['volume'])}" if e.get("volume") else ""
        no = f", no. {html.escape(e['number'])}" if e.get("number") else ""
        pp = f", pp. {html.escape(e['pages'])}" if e.get("pages") else ""
        return f'{auth_html}, "{title}," <em>{j}</em>{vol}{no}{pp}, {year}.'


# ==============================================================================
# 3. LaTeX 文本 -> HTML 转换（专为 IEEEtran 英文正文打造）
# ==============================================================================
def tex_inline_to_html(text: str, cite_map: Dict[str, int], label_map: Dict[str, str]) -> str:
    s = text
    # 保护行内数学 $...$
    math_tokens: Dict[str, str] = {}

    def _stash_math(m: re.Match) -> str:
        tok = f"@@MATH{len(math_tokens)}@@"
        math_tokens[tok] = render_inline_math(m.group(1))
        return tok

    s = re.sub(r"(?<!\\)\$(.+?)(?<!\\)\$", _stash_math, s, flags=re.S)

    # 先处理 \cite, \eqref, \ref
    def _repl_cite(m: re.Match) -> str:
        ks = [k.strip() for k in m.group(1).split(",") if k.strip()]
        nums = sorted(cite_map[k] for k in ks if k in cite_map)
        if not nums:
            return "[?]"
        # 合并连续编号
        ranges = []
        i = 0
        while i < len(nums):
            j = i
            while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
                j += 1
            if j - i >= 2:
                ranges.append(f"[{nums[i]}]–[{nums[j]}]")
            elif j - i == 1:
                ranges.append(f"[{nums[i]}], [{nums[j]}]")
            else:
                ranges.append(f"[{nums[i]}]")
            i = j + 1
        return ", ".join(ranges)

    s = re.sub(r"\\cite\{([^}]+)\}", _repl_cite, s)
    s = re.sub(r"\\eqref\{([^}]+)\}", lambda m: f"({label_map.get(m.group(1), '?')})", s)
    s = re.sub(r"\\ref\{([^}]+)\}", lambda m: label_map.get(m.group(1), "?"), s)

    # 首字下沉 \IEEEPARstart{S}{tatic}
    s = re.sub(r"\\IEEEPARstart\{([^}]+)\}\{([^}]+)\}", r'<span class="dropcap">\1</span>\2', s)
    # 字体格式
    for _ in range(3):
        s = _replace_cmd_1arg(s, r"\textbf", lambda a: f"<strong>{a}</strong>")
        s = _replace_cmd_1arg(s, r"\emph", lambda a: f"<em>{a}</em>")
        s = _replace_cmd_1arg(s, r"\textit", lambda a: f"<em>{a}</em>")
        s = _replace_cmd_1arg(s, r"\texttt", lambda a: f"<code>{a}</code>")
        s = _replace_cmd_1arg(s, r"\url", lambda a: f'<a href="{a}" style="color:#1b4f72;text-decoration:none;font-family:monospace;font-size:0.92em;">{a}</a>')

    # 常见 LaTeX 标点、变音符与转义
    s = s.replace(r"\%", "%").replace(r"\_", "_").replace(r"\&", "&amp;")
    s = s.replace(r'\"o', "ö").replace(r'\"a', "ä").replace(r'\"u', "ü").replace(r"\'e", "é").replace(r"\'c", "ć").replace(r"\~a", "ã").replace(r"\~o", "õ").replace(r"\~n", "ñ")
    s = s.replace(r"\#", "#").replace("~", "&nbsp;")
    s = s.replace("---", "—").replace("--", "–").replace("``", "“").replace("''", "”")
    s = s.replace(r"\,", "&thinsp;").replace(r"\;", "&thinsp;")
    s = re.sub(r"\\textsuperscript\{([^}]+)\}", r"<sup>\1</sup>", s)
    s = s.replace("{", "").replace("}", "")

    # 还原行内数学
    for tok, mh in math_tokens.items():
        s = s.replace(tok, mh)
    return s


def parse_latex_table(tbl_tex: str, tbl_num: int, cite_map: Dict[str, int], label_map: Dict[str, str], wide: bool) -> str:
    cap_m = re.search(r"\\caption\{", tbl_tex)
    cap_txt = ""
    if cap_m:
        cap_txt, _ = _extract_braced(tbl_tex, cap_m.end() - 1)
    cap_html = tex_inline_to_html(cap_txt, cite_map, label_map)

    beg_m = re.search(r"\\begin\{tabular\}\s*", tbl_tex)
    end_idx = tbl_tex.rfind(r"\end{tabular}")
    if not beg_m or end_idx < 0:
        return ""
    # 用支持嵌套花括号的 _extract_braced 跳过列定义，例如 {@{}lccccccccccc@{}}
    _, body_start = _extract_braced(tbl_tex, beg_m.end())
    body = tbl_tex[body_start:end_idx]
    # 剥离 \toprule \bottomrule \cmidrule...
    body = re.sub(r"\\(?:toprule|bottomrule|cmidrule(?:\([^)]*\))?\{[^}]+\})", "", body)
    # 将 \midrule 替换为行分隔标记
    body = body.replace(r"\midrule", "@@MIDRULE@@")
    raw_rows = [r.strip() for r in re.split(r"\\\\", body) if r.strip()]

    html_rows = []
    in_header = True
    pending_mid = False
    active_rowspans: Dict[int, int] = {}
    for rr in raw_rows:
        if "@@MIDRULE@@" in rr:
            if in_header and html_rows:
                in_header = False
            else:
                pending_mid = True
            rr = rr.replace("@@MIDRULE@@", "").strip()
            if not rr:
                continue
        if rr.startswith(r"\multicolumn") and r"\footnotesize" in rr:
            ok, cspan, _al, content, _ = _parse_3arg_cmd(rr, r"\multicolumn")
            if ok:
                fn_txt = content.replace(r"\footnotesize", "").strip()
                html_rows.append(f'<tr class="tbl-note"><td colspan="{cspan}">{tex_inline_to_html(fn_txt, cite_map, label_map)}</td></tr>')
            continue

        cells = [c.strip() for c in re.split(r"(?<!\\)&", rr)]
        row_cls = ' class="mid-sep"' if pending_mid else ""
        pending_mid = False
        tds = []
        tag = "th" if in_header else "td"
        col_cursor = 0
        for c in cells:
            # LaTeX 中 \multirow 下方对应列以空单元格占位，HTML 必须跳过该占位避免后续列右移错位
            if active_rowspans.get(col_cursor, 0) > 0 and c == "":
                active_rowspans[col_cursor] -= 1
                col_cursor += 1
                continue
            colspan = 1
            rowspan = 1
            align = ""
            # 处理 \multicolumn{k}{align}{content}（支持 @{} 等嵌套花括号）
            if c.startswith(r"\multicolumn"):
                ok, cspan, al_s, content, _ = _parse_3arg_cmd(c, r"\multicolumn")
                if ok:
                    colspan = int(cspan)
                    if "l" in al_s:
                        align = ' style="text-align:left;"'
                    elif "r" in al_s:
                        align = ' style="text-align:right;"'
                    c = content.strip()
            # 处理 \multirow{k}{*}{content}
            if c.startswith(r"\multirow"):
                ok, rspan, _w, content, _ = _parse_3arg_cmd(c, r"\multirow")
                if ok:
                    rowspan = int(rspan)
                    c = content.strip()
            attrs = ""
            if colspan > 1:
                attrs += f' colspan="{colspan}"'
            if rowspan > 1:
                attrs += f' rowspan="{rowspan}"'
                for cc in range(col_cursor, col_cursor + colspan):
                    active_rowspans[cc] = rowspan - 1
            attrs += align
            tds.append(f"<{tag}{attrs}>{tex_inline_to_html(c, cite_map, label_map)}</{tag}>")
            col_cursor += colspan
        html_rows.append(f"<tr{row_cls}>" + "".join(tds) + "</tr>")

    # 切分 thead 与 tbody，并将表注 tr.tbl-note 抽离到 </table> 外，避免多栏印刷把注脚拆到下一栏并重复印出孤立表头
    thead_rows = [r for r in html_rows if "<th" in r]
    note_rows = [r for r in html_rows if 'class="tbl-note"' in r]
    tbody_rows = [r for r in html_rows if "<th" not in r and 'class="tbl-note"' not in r]
    note_html = ""
    if note_rows:
        note_txts = []
        for nr in note_rows:
            m_nt = re.search(r"<td[^>]*>(.*?)</td>", nr, flags=re.S)
            if m_nt:
                note_txts.append(m_nt.group(1))
        if note_txts:
            note_html = f'<div class="tbl-note-box">{" ".join(note_txts)}</div>'
    cls = "ieee-table span-all" if wide else "ieee-table"
    roman = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII", "XIV", "XV"][tbl_num - 1]
    return (
        f'<div class="{cls}">'
        f'<div class="tbl-cap"><span class="tbl-lbl">TABLE {roman}</span><br>{cap_html}</div>'
        f'<table><thead>{"".join(thead_rows)}</thead><tbody>{"".join(tbody_rows)}</tbody></table>'
        f'{note_html}'
        f"</div>"
    )


def parse_latex_algorithm(alg_tex: str, alg_num: int, cite_map: Dict[str, int], label_map: Dict[str, str]) -> str:
    cap_m = re.search(r"\\caption\{", alg_tex)
    cap_txt = ""
    if cap_m:
        cap_txt, _ = _extract_braced(alg_tex, cap_m.end() - 1)
    body_m = re.search(r"\\begin\{algorithmic\}(?:\[\d+\])?(.*?)\\end\{algorithmic\}", alg_tex, flags=re.S)
    body = body_m.group(1) if body_m else ""
    lines_out = []
    indent = 0
    step_no = 0
    for raw in body.splitlines():
        ln = raw.strip()
        if not ln:
            continue
        cmd_m = re.match(r"^\\([A-Za-z]+)\b(.*)$", ln)
        if not cmd_m:
            continue
        cmd = cmd_m.group(1).lower()
        rest = cmd_m.group(2).strip()
        if cmd == "require":
            lines_out.append(f'<div class="alg-req"><strong>Input:</strong> {tex_inline_to_html(rest, cite_map, label_map)}</div>')
        elif cmd == "ensure":
            lines_out.append(f'<div class="alg-req"><strong>Output:</strong> {tex_inline_to_html(rest, cite_map, label_map)}</div>')
        elif cmd == "for":
            step_no += 1
            c = _extract_braced(rest, 0)[0] if rest.startswith("{") else rest
            lines_out.append(f'<div class="alg-ln" style="padding-left:{indent*10}pt"><span class="alg-no">{step_no}:</span> <strong>for</strong> {tex_inline_to_html(c, cite_map, label_map)} <strong>do</strong></div>')
            indent += 1
        elif cmd == "endfor":
            indent = max(0, indent - 1)
            step_no += 1
            lines_out.append(f'<div class="alg-ln" style="padding-left:{indent*10}pt"><span class="alg-no">{step_no}:</span> <strong>end for</strong></div>')
        elif cmd == "if":
            step_no += 1
            c = _extract_braced(rest, 0)[0] if rest.startswith("{") else rest
            lines_out.append(f'<div class="alg-ln" style="padding-left:{indent*10}pt"><span class="alg-no">{step_no}:</span> <strong>if</strong> {tex_inline_to_html(c, cite_map, label_map)} <strong>then</strong></div>')
            indent += 1
        elif cmd == "elsif":
            indent = max(0, indent - 1)
            step_no += 1
            c = _extract_braced(rest, 0)[0] if rest.startswith("{") else rest
            lines_out.append(f'<div class="alg-ln" style="padding-left:{indent*10}pt"><span class="alg-no">{step_no}:</span> <strong>else if</strong> {tex_inline_to_html(c, cite_map, label_map)} <strong>then</strong></div>')
            indent += 1
        elif cmd == "else":
            indent = max(0, indent - 1)
            step_no += 1
            lines_out.append(f'<div class="alg-ln" style="padding-left:{indent*10}pt"><span class="alg-no">{step_no}:</span> <strong>else</strong></div>')
            indent += 1
        elif cmd == "endif":
            indent = max(0, indent - 1)
            step_no += 1
            lines_out.append(f'<div class="alg-ln" style="padding-left:{indent*10}pt"><span class="alg-no">{step_no}:</span> <strong>end if</strong></div>')
        elif cmd == "while":
            step_no += 1
            c = _extract_braced(rest, 0)[0] if rest.startswith("{") else rest
            lines_out.append(f'<div class="alg-ln" style="padding-left:{indent*10}pt"><span class="alg-no">{step_no}:</span> <strong>while</strong> {tex_inline_to_html(c, cite_map, label_map)} <strong>do</strong></div>')
            indent += 1
        elif cmd == "endwhile":
            indent = max(0, indent - 1)
            step_no += 1
            lines_out.append(f'<div class="alg-ln" style="padding-left:{indent*10}pt"><span class="alg-no">{step_no}:</span> <strong>end while</strong></div>')
        elif cmd == "return":
            step_no += 1
            lines_out.append(f'<div class="alg-ln" style="padding-left:{indent*10}pt"><span class="alg-no">{step_no}:</span> <strong>return</strong> {tex_inline_to_html(rest, cite_map, label_map)}</div>')
        elif cmd == "state":
            step_no += 1
            c = rest.replace(r"\Return", r"\textbf{return}").replace(r"\RETURN", r"\textbf{return}")
            lines_out.append(f'<div class="alg-ln" style="padding-left:{indent*10}pt"><span class="alg-no">{step_no}:</span> {tex_inline_to_html(c, cite_map, label_map)}</div>')
    return (
        f'<div class="alg-box">'
        f'<div class="alg-hdr"><strong>Algorithm {alg_num}</strong> &nbsp;{tex_inline_to_html(cap_txt, cite_map, label_map)}</div>'
        f'{"".join(lines_out)}'
        f"</div>"
    )


def build_english_ieee_pdf(paper_dir: Path, tex_name: str, bib_name: str, pdf_name: str, journal_name: str) -> None:
    tex = (paper_dir / tex_name).read_text(encoding="utf-8")
    bib = parse_bib(paper_dir / bib_name)
    fig_uri = (paper_dir / "figures").resolve().as_uri()

    # 去注释
    tex = re.sub(r"(?<!\\)%.*", "", tex)

    # 提取标题、摘要、关键词
    title_m = re.search(r"\\title\{", tex)
    title = _extract_braced(tex, title_m.end() - 1)[0] if title_m else ""
    abs_m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, flags=re.S)
    abs_tex = abs_m.group(1).strip() if abs_m else ""
    kw_m = re.search(r"\\begin\{IEEEkeywords\}(.*?)\\end\{IEEEkeywords\}", tex, flags=re.S)
    kw_tex = kw_m.group(1).strip() if kw_m else ""

    # 正文区域（\end{IEEEkeywords} 到 \bibliographystyle）
    b_start = kw_m.end() if kw_m else 0
    b_end = tex.find(r"\bibliographystyle")
    body = tex[b_start:b_end].strip()

    # 第一遍扫描：按出现顺序分配文献编号、公式/图/表/算法标签编号
    cite_order: List[str] = []
    cite_map: Dict[str, int] = {}
    for m in re.finditer(r"\\cite\{([^}]+)\}", abs_tex + "\n" + body):
        for k in m.group(1).split(","):
            k = k.strip()
            if k and k not in cite_map:
                cite_map[k] = len(cite_order) + 1
                cite_order.append(k)

    label_map: Dict[str, str] = {}
    eq_cnt = fig_cnt = tbl_cnt = alg_cnt = 0
    # 编号方程（equation 和 align 内每一行）
    for m in re.finditer(r"\\begin\{(equation|align)\}(.*?)\\end\{\1\}", body, flags=re.S):
        env_t, inner = m.group(1), m.group(2)
        if env_t == "equation":
            eq_cnt += 1
            lm = re.search(r"\\label\{([^}]+)\}", inner)
            if lm:
                label_map[lm.group(1)] = str(eq_cnt)
        else:
            for ln in re.split(r"\\\\", inner):
                if ln.strip():
                    eq_cnt += 1
                    lm = re.search(r"\\label\{([^}]+)\}", ln)
                    if lm:
                        label_map[lm.group(1)] = str(eq_cnt)

    for m in re.finditer(r"\\begin\{figure\*?\}(.*?)\\end\{figure\*?\}", body, flags=re.S):
        fig_cnt += 1
        lm = re.search(r"\\label\{([^}]+)\}", m.group(1))
        if lm:
            label_map[lm.group(1)] = str(fig_cnt)

    romans = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII", "XIV", "XV"]
    for m in re.finditer(r"\\begin\{table\*?\}(.*?)\\end\{table\*?\}", body, flags=re.S):
        tbl_cnt += 1
        lm = re.search(r"\\label\{([^}]+)\}", m.group(1))
        if lm:
            label_map[lm.group(1)] = romans[tbl_cnt - 1]

    for m in re.finditer(r"\\begin\{algorithm\}(.*?)\\end\{algorithm\}", body, flags=re.S):
        alg_cnt += 1
        lm = re.search(r"\\label\{([^}]+)\}", m.group(1))
        if lm:
            label_map[lm.group(1)] = str(alg_cnt)

    prop_cnt = 0
    for m in re.finditer(r"\\begin\{proposition\}(?:\[[^\]]*\])?(.*?)\\end\{proposition\}", body, flags=re.S):
        prop_cnt += 1
        lm = re.search(r"\\label\{([^}]+)\}", m.group(1))
        if lm:
            label_map[lm.group(1)] = str(prop_cnt)

    # 第二遍替换：将块级环境替换为占位符
    blocks: Dict[str, str] = {}

    def _stash_blk(h: str) -> str:
        tok = f"\n\n@@BLK{len(blocks)}@@\n\n"
        blocks[tok.strip()] = h
        return tok

    # Nomenclature
    def _repl_nom(m: re.Match) -> str:
        inner = m.group(1)
        items = re.findall(r"\\item\[([^\]]+)\]\s*(.+)", inner)
        rows = [f'<tr><td class="nom-sym">{tex_inline_to_html(sym, cite_map, label_map)}</td><td>{tex_inline_to_html(desc.strip(), cite_map, label_map)}</td></tr>' for sym, desc in items]
        return _stash_blk('<div class="nom-box"><table class="nom-tbl">' + "".join(rows) + "</table></div>")

    body = re.sub(r"\\begin\{IEEEdescription\}(?:\[[^\]]*\])?(.*?)\\end\{IEEEdescription\}", _repl_nom, body, flags=re.S)
    body = re.sub(r"\\addcontentsline\{[^}]+\}\{[^}]+\}\{[^}]+\}", "", body)

    # Figures
    f_idx = 0
    def _repl_fig(m: re.Match) -> str:
        nonlocal f_idx
        f_idx += 1
        wide = m.group(1) == "figure*"
        inner = m.group(2)
        im_m = re.search(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", inner)
        im_name = im_m.group(1) if im_m else ""
        # 优先使用 300 DPI PNG 保证 Edge 打印零矢量字体兼容性问题
        png_name = Path(im_name).with_suffix(".png").name
        cap_m = re.search(r"\\caption\{", inner)
        cap_txt = _extract_braced(inner, cap_m.end() - 1)[0] if cap_m else ""
        cls = "ieee-fig span-all" if wide else "ieee-fig"
        return _stash_blk(
            f'<figure class="{cls}">'
            f'<img src="{fig_uri}/{png_name}" alt="Fig. {f_idx}">'
            f'<figcaption><strong>Fig. {f_idx}.</strong> {tex_inline_to_html(cap_txt, cite_map, label_map)}</figcaption>'
            f"</figure>"
        )
    body = re.sub(r"\\begin\{(figure\*?)\}(?:\[[^\]]*\])?(.*?)\\end\{\1\}", _repl_fig, body, flags=re.S)

    # Tables
    t_idx = 0
    def _repl_tbl(m: re.Match) -> str:
        nonlocal t_idx
        t_idx += 1
        return _stash_blk(parse_latex_table(m.group(2), t_idx, cite_map, label_map, wide=(m.group(1) == "table*")))
    body = re.sub(r"\\begin\{(table\*?)\}(?:\[[^\]]*\])?(.*?)\\end\{\1\}", _repl_tbl, body, flags=re.S)

    # Algorithms
    a_idx = 0
    def _repl_alg(m: re.Match) -> str:
        nonlocal a_idx
        a_idx += 1
        return _stash_blk(parse_latex_algorithm(m.group(1), a_idx, cite_map, label_map))
    body = re.sub(r"\\begin\{algorithm\}(?:\[[^\]]*\])?(.*?)\\end\{algorithm\}", _repl_alg, body, flags=re.S)

    # Equations / Align
    e_idx = 0
    def _repl_eq(m: re.Match) -> str:
        nonlocal e_idx
        env_t, inner = m.group(1), m.group(2)
        if env_t == "equation":
            e_idx += 1
            return _stash_blk(render_display_math(inner, str(e_idx)))
        else:
            out_eqs = []
            for ln in re.split(r"\\\\", inner):
                if ln.strip():
                    e_idx += 1
                    out_eqs.append(render_display_math(ln, str(e_idx)))
            return _stash_blk("".join(out_eqs))
    body = re.sub(r"\\begin\{(equation|align)\}(.*?)\\end\{\1\}", _repl_eq, body, flags=re.S)

    # Itemize / Enumerate（内部可能嵌套公式占位符 @@BLK...@@，需要即时展开）
    def _expand_blk_tokens(h: str) -> str:
        for _ in range(4):
            changed = False
            for tok, blk_h in blocks.items():
                if tok in h:
                    h = h.replace(tok, blk_h)
                    changed = True
            if not changed:
                break
        return h

    def _repl_list(m: re.Match) -> str:
        tag = "ol" if m.group(1) == "enumerate" else "ul"
        parts = re.split(r"\\item\b", m.group(2))
        lis = [f"<li>{_expand_blk_tokens(tex_inline_to_html(p.strip(), cite_map, label_map))}</li>" for p in parts[1:] if p.strip()]
        return _stash_blk(f"<{tag}>" + "".join(lis) + f"</{tag}>")
    body = re.sub(r"\\begin\{(enumerate|itemize)\}(.*?)\\end\{\1\}", _repl_list, body, flags=re.S)

    # Proposition & IEEEproof（支持内部嵌套公式占位符）
    p_idx = 0
    def _repl_prop(m: re.Match) -> str:
        nonlocal p_idx
        p_idx += 1
        opt_title = (m.group(1) or "").strip()
        inner = re.sub(r"\\label\{[^}]+\}", "", m.group(2)).strip()
        hdr = f'<strong>Proposition {p_idx}</strong>' + (f' ({tex_inline_to_html(opt_title, cite_map, label_map)})' if opt_title else "") + ":"
        content_h = _expand_blk_tokens(tex_inline_to_html(inner, cite_map, label_map))
        return _stash_blk(f'<div style="margin:5pt 0 3pt 0;font-style:italic;text-align:justify;">{hdr} {content_h}</div>')
    body = re.sub(r"\\begin\{proposition\}(?:\[([^\]]*)\])?(.*?)\\end\{proposition\}", _repl_prop, body, flags=re.S)

    def _repl_proof(m: re.Match) -> str:
        inner = m.group(1).strip()
        content_h = _expand_blk_tokens(tex_inline_to_html(inner, cite_map, label_map))
        return _stash_blk(f'<div style="margin:2pt 0 6pt 0;text-align:justify;"><em>Proof:</em> {content_h} <span style="float:right;">&#9632;</span><div style="clear:both;"></div></div>')
    body = re.sub(r"\\begin\{IEEEproof\}(.*?)\\end\{IEEEproof\}", _repl_proof, body, flags=re.S)

    # Sections / Subsections / Subsubsections（单遍按出现顺序递增，遇到新 Section 自动清零子编号）
    sec_i = sub_i = subsub_i = 0

    def _repl_heading(m: re.Match) -> str:
        nonlocal sec_i, sub_i, subsub_i
        kind = m.group(1)
        t = tex_inline_to_html(m.group(2), cite_map, label_map)
        if kind == "section*":
            return _stash_blk(f'<h2 class="sec-hdr">{t.upper()}</h2>')
        elif kind == "section":
            sec_i += 1
            sub_i = subsub_i = 0
            rm = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX"][sec_i - 1]
            return _stash_blk(f'<h2 class="sec-hdr">{rm}. {t.upper()}</h2>')
        elif kind == "subsection":
            sub_i += 1
            subsub_i = 0
            ltr = chr(ord("A") + sub_i - 1)
            return _stash_blk(f'<h3 class="sub-hdr">{ltr}. {t}</h3>')
        else:
            subsub_i += 1
            return _stash_blk(f'<h4 class="subsub-hdr">{subsub_i}) {t}</h4>')

    body = re.sub(r"\\(section\*?|subsection|subsubsection)\{([^}]+)\}", _repl_heading, body)

    # 段落组装
    paras = []
    for chunk in re.split(r"\n\s*\n", body):
        c = chunk.strip()
        if not c:
            continue
        if c in blocks:
            paras.append(_expand_blk_tokens(blocks[c]))
        else:
            sub_parts = re.split(r"(@@BLK\d+@@)", c)
            for sp in sub_parts:
                sp = sp.strip()
                if not sp:
                    continue
                if sp in blocks:
                    paras.append(_expand_blk_tokens(blocks[sp]))
                else:
                    paras.append(f"<p>{_expand_blk_tokens(tex_inline_to_html(sp, cite_map, label_map))}</p>")

    # 参考文献列表
    ref_lis = []
    for idx_r, k in enumerate(cite_order, 1):
        entry = bib.get(k)
        ref_txt = format_ieee_ref(entry) if entry else html.escape(k)
        ref_lis.append(f'<li><span class="ref-no">[{idx_r}]</span><span class="ref-txt">{ref_txt}</span></li>')

    abs_html = tex_inline_to_html(abs_tex, cite_map, label_map)
    kw_html = tex_inline_to_html(kw_tex, cite_map, label_map)
    title_html = tex_inline_to_html(title, cite_map, label_map)

    full_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{html.escape(title)}</title>
<style>
@page {{
  size: letter;
  margin: 15mm 13mm 16mm 13mm;
}}
body {{
  font-family: "Times New Roman", Times, Georgia, serif;
  font-size: 9.2pt;
  line-height: 1.32;
  color: #111111;
  margin: 0;
  text-align: justify;
}}
.ieee-banner {{
  display: flex;
  justify-content: space-between;
  font-size: 7.4pt;
  color: #444444;
  border-bottom: 0.6pt solid #444444;
  padding-bottom: 2.5pt;
  margin-bottom: 8pt;
  letter-spacing: 0.2pt;
}}
.frontmatter {{
  text-align: center;
  margin-bottom: 10pt;
}}
.paper-title {{
  font-size: 16.5pt;
  line-height: 1.18;
  font-weight: 700;
  margin: 0 0 6pt 0;
  color: #000000;
}}
.authors {{
  font-size: 10pt;
  margin-bottom: 2pt;
}}
.affil {{
  font-size: 8pt;
  color: #444444;
  font-style: italic;
  margin-bottom: 8pt;
}}
.twocol {{
  column-count: 2;
  column-gap: 5.5mm;
  column-fill: balance;
}}
.abstract-p {{
  font-size: 8.5pt;
  line-height: 1.24;
  font-weight: 600;
  margin: 0 0 4pt 0;
}}
.kw-p {{
  font-size: 8.3pt;
  line-height: 1.24;
  margin: 0 0 5pt 0;
}}
.sec-hdr {{
  font-size: 9.8pt;
  font-weight: 700;
  text-align: center;
  margin: 10pt 0 4pt 0;
  letter-spacing: 0.3pt;
  break-after: avoid;
}}
.sub-hdr {{
  font-size: 9.2pt;
  font-weight: 700;
  font-style: italic;
  text-align: left;
  margin: 7pt 0 3pt 0;
  break-after: avoid;
}}
.subsub-hdr {{
  font-size: 8.9pt;
  font-weight: 700;
  font-style: italic;
  text-align: left;
  margin: 5pt 0 2pt 0;
  break-after: avoid;
}}
p {{
  margin: 0 0 4.5pt 0;
  text-indent: 1.1em;
  orphans: 3;
  widows: 3;
}}
.dropcap {{
  float: left;
  font-size: 24pt;
  line-height: 0.82;
  padding-right: 2.5pt;
  font-weight: 700;
}}
ul, ol {{
  margin: 3pt 0 6pt 14pt;
  padding: 0;
}}
li {{
  margin-bottom: 2.5pt;
}}
code {{
  font-family: "Consolas", "Courier New", monospace;
  font-size: 8.0pt;
}}
.span-all {{
  column-span: all;
  margin: 5pt 0 6pt 0;
  break-inside: avoid;
}}
.ieee-fig {{
  margin: 3.5pt 0 4.5pt 0;
  text-align: center;
  break-inside: avoid;
}}
.ieee-fig img {{
  max-width: 97%;
  max-height: 74mm;
  object-fit: contain;
  height: auto;
  display: block;
  margin: 0 auto 2.0pt auto;
}}
.ieee-fig figcaption {{
  font-size: 7.5pt;
  line-height: 1.18;
  text-align: justify;
  color: #222222;
}}
.ieee-table {{
  margin: 4pt 0 4.5pt 0;
  break-inside: avoid;
  page-break-inside: avoid;
}}
.ieee-table:not(.span-all) {{
  display: inline-block;
  width: 100%;
}}
.ieee-table:not(.span-all) table {{
  font-size: 6.8pt;
  line-height: 1.18;
}}
.ieee-table:not(.span-all) th, .ieee-table:not(.span-all) td {{
  padding: 1.8pt 1.8pt;
}}
.ieee-table:not(.span-all) thead {{
  display: table-row-group;
}}
.tbl-note-box {{
  margin-top: 2.5pt;
  text-align: left;
  font-size: 7.0pt;
  line-height: 1.24;
  color: #222222;
}}
.tbl-cap {{
  text-align: center;
  font-size: 8.0pt;
  margin-bottom: 3pt;
  line-height: 1.25;
}}
.tbl-lbl {{
  font-weight: 700;
  letter-spacing: 0.5pt;
}}
.ieee-table table {{
  width: 100%;
  border-collapse: collapse;
  border-top: 1.2pt solid #111111;
  border-bottom: 1.2pt solid #111111;
  font-size: 7.0pt;
  line-height: 1.18;
}}
.ieee-table th {{
  border-bottom: 0.7pt solid #222222;
  padding: 2.2pt 2.0pt;
  text-align: center;
  font-weight: 700;
  vertical-align: middle;
}}
.ieee-table td {{
  padding: 1.55pt 1.8pt;
  text-align: center;
  vertical-align: middle;
}}
.ieee-table.tbl-wide td:nth-child(n+3) {{
  white-space: nowrap;
}}
.ieee-table td:first-child, .ieee-table th:first-child {{
  text-align: left;
}}
.ieee-table tr.mid-sep td {{
  border-top: 0.5pt solid #555555;
}}
.ieee-table tr.tbl-note td {{
  border-top: 0.5pt solid #888888;
  text-align: left;
  font-size: 7.0pt;
  padding-top: 2.5pt;
  white-space: normal;
}}
.nom-tbl {{
  width: 100%;
  border-collapse: collapse;
  font-size: 7.3pt;
  line-height: 1.12;
  margin: 1pt 0 2pt 0;
}}
.nom-tbl td {{
  padding: 0.65pt 1.5pt;
  vertical-align: top;
}}
.nom-sym {{
  width: 23%;
  font-weight: 600;
  white-space: nowrap;
  padding-right: 4pt;
}}
.alg-box {{
  border-top: 1.1pt solid #111111;
  border-bottom: 1.1pt solid #111111;
  padding: 4pt 3pt;
  margin: 6pt 0 7pt 0;
  font-size: 7.8pt;
  line-height: 1.28;
  break-inside: avoid;
}}
.alg-hdr {{
  border-bottom: 0.6pt solid #333333;
  padding-bottom: 2.5pt;
  margin-bottom: 3pt;
}}
.alg-req {{
  margin-bottom: 2pt;
}}
.alg-no {{
  display: inline-block;
  width: 14pt;
  color: #555555;
  font-size: 7.2pt;
}}
/* 数学排版样式 */
.math {{
  font-family: "Times New Roman", "Cambria Math", serif;
  font-style: italic;
}}
.math .mrm {{
  font-style: normal;
}}
.math .mbm {{
  font-weight: 700;
  font-style: italic;
}}
.math .mcal {{
  font-family: "Cambria Math", "Segoe Script", Georgia, serif;
  font-style: italic;
}}
.mfrac {{
  display: inline-flex;
  flex-direction: column;
  vertical-align: middle;
  text-align: center;
  font-size: 0.86em;
  line-height: 1.05;
  margin: 0 1.5pt;
}}
.mnum {{
  border-bottom: 0.55pt solid #111111;
  padding: 0 2pt 0.8pt 2pt;
}}
.mden {{
  padding: 0.8pt 2pt 0 2pt;
}}
.msqrt {{
  white-space: nowrap;
}}
.mrad {{
  border-top: 0.55pt solid #111111;
  padding: 0 1.5pt;
}}
.mcases {{
  display: inline-flex;
  align-items: center;
  vertical-align: middle;
}}
.mbrace {{
  font-size: 2.1em;
  font-style: normal;
  font-weight: 300;
  line-height: 0.9;
  margin-right: 2pt;
}}
.cases-tbl {{
  display: inline-table !important;
  width: auto !important;
  margin: 0 !important;
  border: none !important;
  border-collapse: collapse;
  font-size: 0.92em;
}}
.cases-tbl td {{
  border: none !important;
  text-align: left !important;
  padding: 1pt 4pt 1pt 1pt !important;
}}
.mbmat {{
  display: inline-flex;
  align-items: stretch;
  vertical-align: middle;
  margin: 0 2pt;
}}
.mbmat-l {{
  width: 3.2pt;
  border-left: 0.85pt solid #111111;
  border-top: 0.85pt solid #111111;
  border-bottom: 0.85pt solid #111111;
  margin-right: 1pt;
}}
.mbmat-r {{
  width: 3.2pt;
  border-right: 0.85pt solid #111111;
  border-top: 0.85pt solid #111111;
  border-bottom: 0.85pt solid #111111;
  margin-left: 1pt;
}}
.bmat-tbl {{
  display: inline-table !important;
  width: auto !important;
  margin: 0 !important;
  border: none !important;
  border-collapse: collapse;
  font-size: 0.92em;
}}
.bmat-tbl td {{
  border: none !important;
  text-align: center !important;
  vertical-align: middle !important;
  padding: 1pt 4pt !important;
  white-space: nowrap;
}}
.math sup, .math sub {{
  white-space: nowrap;
}}
.case-cond {{
  font-style: normal;
  padding-left: 8pt !important;
}}
.eq-block {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin: 5pt 0;
  break-inside: avoid;
}}
.eq-body {{
  flex: 1;
  text-align: center;
  font-size: 8.8pt;
  overflow-wrap: break-word;
}}
.eq-line {{
  margin: 1.5pt 0;
}}
.eq-num {{
  font-size: 8.4pt;
  margin-left: 6pt;
  white-space: nowrap;
}}
.refs {{
  list-style: none;
  margin: 3pt 0 0 0;
  padding: 0;
  font-size: 7.3pt;
  line-height: 1.18;
}}
.refs li {{
  display: flex;
  align-items: baseline;
  gap: 3pt;
  margin-bottom: 1.5pt;
  break-inside: avoid;
}}
.ref-no {{
  flex: 0 0 17pt;
  text-align: right;
}}
.ref-txt {{
  flex: 1;
}}
</style>
</head>
<body>
  <div class="ieee-banner">
    <span><strong>{html.escape(journal_name)}</strong> &mdash; Manuscript Preprint</span>
    <span>IEEE Transactions Two-Column Format</span>
  </div>
  <div class="frontmatter">
    <h1 class="paper-title">{title_html}</h1>
    <div class="authors">Author One, <em>Member, IEEE</em>, Author Two, <em>Senior Member, IEEE</em>, and Author Three, <em>Fellow, IEEE</em></div>
    <div class="affil">Department of Electrical Engineering &nbsp;|&nbsp; Manuscript prepared for {html.escape(journal_name)}</div>
  </div>
  <div class="twocol">
    <p class="abstract-p" style="text-indent:0;"><em>Abstract</em>—{abs_html}</p>
    <p class="kw-p" style="text-indent:0;"><em>Index Terms</em>—{kw_html}</p>
    {"".join(paras)}
    <h2 class="sec-hdr">REFERENCES</h2>
    <ul class="refs">
      {"".join(ref_lis)}
    </ul>
  </div>
</body>
</html>
"""
    html_path = SCRATCH_DIR / f"{Path(pdf_name).stem}.html"
    html_path.write_text(full_html, encoding="utf-8")
    out_pdf = paper_dir / pdf_name
    _print_pdf(html_path, out_pdf)


# ==============================================================================
# 4. 中文 Markdown -> 精致学术排版 PDF
# ==============================================================================
def build_chinese_pdf(
    paper_dir: Path, md_name: str, pdf_name: str, journal_zh: str, tex_name: str, bib_name: str,
    header_note: str = "",
) -> None:
    md_text = (paper_dir / md_name).read_text(encoding="utf-8")
    fig_uri = (paper_dir / "figures").resolve().as_uri()

    # 先保护并渲染块级公式 $$...$$ 与行内公式 $...$
    tokens: Dict[str, str] = {}

    def _stash_disp(m: re.Match) -> str:
        tok = f"@@ZHBLK{len(tokens)}@@"
        raw = m.group(1)
        tag_m = re.search(r"\\tag\{([^}]+)\}", raw)
        eq_num = tag_m.group(1).strip() if tag_m else ""
        if tag_m:
            raw = re.sub(r"\\tag\{[^}]+\}", "", raw).strip()
        tokens[tok] = render_display_math(raw, eq_num)
        return f"\n\n{tok}\n\n"

    def _stash_inl(m: re.Match) -> str:
        tok = f"@@ZHMTH{len(tokens)}@@"
        tokens[tok] = render_inline_math(m.group(1))
        return tok

    md_proc = re.sub(r"\$\$(.*?)\$\$", _stash_disp, md_text, flags=re.S)
    md_proc = re.sub(r"(?<!\\)\$(.+?)(?<!\\)\$", _stash_inl, md_proc)
    # 必须先将非图片的 file:/// 本地源码链接转成纯文件名，再替换相对图片路径 figures/...！
    md_proc = re.sub(r"(?<!\!)\[([^\]]+)\]\(file:///[^)]+\)", r"`\1`", md_proc)
    md_proc = re.sub(r"\(figures/([^)]+)\)", lambda m: f"({fig_uri}/{m.group(1)})", md_proc)

    body_html = markdown.markdown(md_proc, extensions=["tables", "fenced_code", "sane_lists"])
    # 先把图片包成 figure+figcaption（此时占位符尚未展开，避免 alt 内引号冲突），再展开数学公式
    body_html = re.sub(
        r'<p><img alt="([^"]+)" src="([^"]+)"\s*/?></p>',
        r'<figure class="zh-fig"><img src="\2" alt=""><figcaption>\1</figcaption></figure>',
        body_html,
    )
    for tok, h in tokens.items():
        body_html = body_html.replace(f"<p>{tok}</p>", h).replace(tok, h)
    # 表题防跨页孤行（兼容 <p><strong>表X：...</strong></p> 与 <h4>表X：...</h4>）
    body_html = re.sub(
        r'<p>(<strong>表\s*\d+[：:].*?</strong>)</p>',
        r'<p class="zh-tbl-cap">\1</p>',
        body_html,
        flags=re.S,
    )
    body_html = re.sub(
        r'<h4>(表\s*\d+[：:].*?)</h4>',
        r'<p class="zh-tbl-cap"><strong>\1</strong></p>',
        body_html,
        flags=re.S,
    )

    # 拆出通栏题头（<h1> + 紧随的首个注记 <blockquote>），其余正文进入双栏容器
    front_parts: List[str] = []
    m_h1 = re.match(r"\s*(<h1>.*?</h1>)\s*(<blockquote>.*?</blockquote>)?\s*", body_html, flags=re.S)
    if m_h1:
        front_parts.append(m_h1.group(1))
        if m_h1.group(2):
            front_parts.append(m_h1.group(2).replace("<blockquote>", '<div class="zh-meta-note">', 1).replace("</blockquote>", "</div>", 1))
        body_html = body_html[m_h1.end():]
    front_html = "\n".join(front_parts)

    # 将每个中文数据表（表题 + table + 可选紧随的表注）整体打包防拆栏，宽表（>=4列）自动跨双栏
    def _wrap_zh_table(m: re.Match) -> str:
        cap_html = m.group(1)
        tbl_html = m.group(2)
        note_html = m.group(3) or ""
        m_head = re.search(r"<thead>(.*?)</thead>", tbl_html, flags=re.S)
        n_cols = len(re.findall(r"<th\b", m_head.group(1))) if m_head else 0
        n_rows = len(re.findall(r"<tr\b", tbl_html))
        span_cls = " zh-span-all" if n_cols >= 4 else ""
        if n_cols >= 9 or n_rows >= 18:
            span_cls += " zh-wide-tbl"
        note_wrapped = f'<div class="zh-tbl-note">{note_html}</div>' if note_html else ""
        return f'<div class="zh-tbl-wrap{span_cls}">{cap_html}{tbl_html}{note_wrapped}</div>'

    body_html = re.sub(
        r'(<p class="zh-tbl-cap">.*?</p>)\s*(<table>.*?</table>)(?:\s*<p>(<em>注[：:].*?</em>)</p>)?',
        _wrap_zh_table,
        body_html,
        flags=re.S,
    )
    # 符号说明表（独立 <table>，2 列）附加专用紧凑单栏类
    body_html = re.sub(
        r'(<h2>符号说明</h2>\s*)<table>',
        r'\1<table class="zh-nom-tbl">',
        body_html,
        count=1,
    )
    # 剩余 <blockquote>（算法 1 伪代码框）赋予学术三线算法框类
    body_html = body_html.replace("<blockquote>", '<div class="zh-alg-box">').replace("</blockquote>", "</div>")

    # 若正文尚未自带参考文献节，则附加与英文投稿版一一对应的完整参考文献列表；若已自带则直接套用紧凑文献样式
    if re.search(r"<h2>参考文献", body_html):
        body_html = re.sub(
            r'(<h2>参考文献.*?</h2>\s*)<ol>',
            r'\1<ol class="zh-refs-ol">',
            body_html,
            count=1,
            flags=re.S,
        )
        refs_section = ""
    else:
        tex_src = (paper_dir / tex_name).read_text(encoding="utf-8")
        bib = parse_bib(paper_dir / bib_name)
        cite_order: List[str] = []
        seen_c = set()
        for m in re.finditer(r"\\cite\{([^}]+)\}", tex_src):
            for k in m.group(1).split(","):
                k = k.strip()
                if k and k not in seen_c:
                    seen_c.add(k)
                    cite_order.append(k)
        ref_lis = []
        for idx_r, k in enumerate(cite_order, 1):
            entry = bib.get(k)
            ref_txt = format_ieee_ref(entry) if entry else html.escape(k)
            ref_lis.append(f'<li><span class="zh-ref-no">[{idx_r}]</span><span class="zh-ref-txt">{ref_txt}</span></li>')
        refs_section = (
            '<h2 class="zh-ref-hdr">参考文献（与英文投稿版一致）</h2>'
            f'<ul class="zh-refs">{"".join(ref_lis)}</ul>'
        )

    full_html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>{html.escape(pdf_name)}</title>
<style>
@page {{
  size: A4;
  margin: 15mm 13mm 15mm 13mm;
}}
body {{
  font-family: "Times New Roman", "SimSun", "Songti SC", "Microsoft YaHei", serif;
  font-size: 8.6pt;
  line-height: 1.44;
  color: #111827;
  margin: 0;
  text-align: justify;
  -webkit-print-color-adjust: exact;
  print-color-adjust: exact;
}}
.zh-banner {{
  display: flex;
  justify-content: space-between;
  font-family: "Microsoft YaHei", "SimHei", sans-serif;
  font-size: 7.4pt;
  color: #475569;
  border-bottom: 0.65pt solid #64748b;
  padding-bottom: 2.5pt;
  margin-bottom: 8pt;
}}
.zh-frontmatter {{
  margin-bottom: 8pt;
}}
.zh-frontmatter h1 {{
  font-family: "Times New Roman", "SimHei", "Microsoft YaHei", sans-serif;
  font-size: 15.2pt;
  line-height: 1.28;
  text-align: center;
  color: #0f172a;
  margin: 0 0 5pt 0;
  font-weight: 700;
}}
.zh-meta-note {{
  margin: 0 auto 2pt auto;
  padding: 4pt 8pt;
  background: #f8fafc;
  border-left: 2.2pt solid #1b4f72;
  font-size: 7.6pt;
  line-height: 1.38;
  color: #334155;
  text-align: left;
}}
.zh-meta-note p {{
  margin: 0;
  text-indent: 0;
}}
.zh-twocol {{
  column-count: 2;
  column-gap: 5.5mm;
  column-fill: balance;
}}
.zh-span-all {{
  column-span: all;
  break-inside: avoid;
}}
.zh-alg-box {{
  margin: 6pt 0 7pt 0;
  padding: 4.5pt 5pt;
  background: #f8fafc;
  border-top: 1.1pt solid #0f172a;
  border-bottom: 1.1pt solid #0f172a;
  font-size: 7.6pt;
  line-height: 1.34;
  color: #111827;
  break-inside: avoid;
}}
.zh-alg-box p {{
  margin: 0 0 2.5pt 0;
  text-indent: 0;
}}
.zh-alg-box p:first-child {{
  border-bottom: 0.6pt solid #475569;
  padding-bottom: 2.5pt;
  margin-bottom: 3pt;
}}
.zh-alg-box ol {{
  margin: 2pt 0 0 13pt;
  padding: 0;
}}
.zh-alg-box li {{
  margin-bottom: 1.4pt;
}}
h2 {{
  font-family: "Times New Roman", "SimHei", "Microsoft YaHei", sans-serif;
  font-size: 9.8pt;
  color: #0f172a;
  border-bottom: 0.65pt solid #94a3b8;
  padding-bottom: 1.5pt;
  margin: 9pt 0 4pt 0;
  break-after: avoid;
  page-break-after: avoid;
}}
.zh-twocol > h2:first-child {{
  margin-top: 0;
}}
h3 {{
  font-family: "Times New Roman", "SimHei", "Microsoft YaHei", sans-serif;
  font-size: 8.9pt;
  color: #1e293b;
  margin: 6.5pt 0 2.5pt 0;
  break-after: avoid;
  page-break-after: avoid;
}}
p {{
  margin: 0 0 4.5pt 0;
  text-indent: 1.75em;
  orphans: 3;
  widows: 3;
}}
ul, ol {{
  margin: 2pt 0 5pt 14pt;
  padding: 0;
}}
li {{
  margin-bottom: 2pt;
}}
hr {{
  display: none;
}}
code {{
  font-family: "Consolas", "Courier New", monospace;
  font-size: 7.5pt;
  background: #f1f5f9;
  padding: 0.3pt 2pt;
  border-radius: 1.5pt;
  overflow-wrap: anywhere;
}}
.zh-fig {{
  column-span: all;
  margin: 7pt auto 8pt auto;
  text-align: center;
  break-inside: avoid;
}}
.zh-fig img {{
  max-width: 97%;
  height: auto;
  display: block;
  margin: 0 auto 3.5pt auto;
}}
.zh-fig figcaption {{
  font-family: "Microsoft YaHei", "SimHei", sans-serif;
  font-size: 7.8pt;
  line-height: 1.32;
  color: #334155;
  text-align: center;
}}
.zh-tbl-wrap {{
  margin: 6pt 0 7.5pt 0;
  break-inside: avoid;
}}
.zh-tbl-cap {{
  margin: 0 0 2.5pt 0;
  text-indent: 0;
  text-align: center;
  font-family: "Times New Roman", "SimHei", "Microsoft YaHei", sans-serif;
  font-size: 8.0pt;
  line-height: 1.3;
  color: #0f172a;
  break-after: avoid;
  page-break-after: avoid;
}}
.zh-tbl-note {{
  margin-top: 2.5pt;
  font-size: 7.1pt;
  line-height: 1.32;
  color: #334155;
  text-align: justify;
}}
table {{
  width: 100%;
  border-collapse: collapse;
  border-top: 1.15pt solid #0f172a;
  border-bottom: 1.15pt solid #0f172a;
  margin: 0;
  font-size: 7.3pt;
  line-height: 1.26;
  break-inside: avoid;
}}
.zh-tbl-wrap:not(.zh-span-all) table {{
  font-size: 7.0pt;
  line-height: 1.24;
}}
.zh-wide-tbl {{
  break-inside: auto !important;
}}
.zh-wide-tbl table {{
  font-size: 6.4pt;
  line-height: 1.15;
  break-inside: auto;
}}
.zh-wide-tbl thead th {{
  padding: 2.0pt 1.8pt;
}}
.zh-wide-tbl tbody td {{
  padding: 1.4pt 1.8pt;
}}
.zh-wide-tbl tbody tr {{
  break-inside: avoid;
}}
.zh-refs-ol {{
  margin: 3pt 0 0 15pt;
  padding: 0;
  font-family: "Times New Roman", Times, serif;
  font-size: 7.2pt;
  line-height: 1.18;
}}
.zh-refs-ol li {{
  margin-bottom: 1.5pt;
  break-inside: avoid;
}}
.zh-nom-tbl {{
  margin: 2pt 0 6pt 0;
  font-size: 7.2pt;
  line-height: 1.26;
  break-inside: auto;
}}
.zh-nom-tbl tr {{
  break-inside: avoid;
}}
.zh-nom-tbl td:first-child, .zh-nom-tbl th:first-child {{
  width: 30%;
  white-space: nowrap;
  padding-right: 4pt;
}}
thead th {{
  border-bottom: 0.75pt solid #334155;
  background: #f8fafc;
  padding: 2.8pt 2.5pt;
  font-weight: 700;
  vertical-align: middle;
}}
tbody td {{
  padding: 2.2pt 2.5pt;
  border-bottom: 0.25pt solid #e2e8f0;
  vertical-align: middle;
}}
tbody tr:last-child td {{
  border-bottom: none;
}}
.math {{
  font-family: "Times New Roman", "Cambria Math", serif;
  font-style: italic;
}}
.math .mrm {{ font-style: normal; }}
.math .mbm {{ font-weight: 700; font-style: italic; }}
.math .mcal {{ font-family: "Cambria Math", Georgia, serif; font-style: italic; }}
.mfrac {{
  display: inline-flex; flex-direction: column; vertical-align: middle;
  text-align: center; font-size: 0.85em; line-height: 1.05; margin: 0 1.2pt;
}}
.mnum {{ border-bottom: 0.5pt solid #111; padding: 0 1.5pt 0.7pt 1.5pt; }}
.mden {{ padding: 0.7pt 1.5pt 0 1.5pt; }}
.msqrt {{ white-space: nowrap; }}
.mrad {{ border-top: 0.5pt solid #111; padding: 0 1.2pt; }}
.mcases {{ display: inline-flex; align-items: center; vertical-align: middle; }}
.mbrace {{ font-size: 2.0em; font-style: normal; font-weight: 300; line-height: 0.9; margin-right: 2pt; }}
.cases-tbl {{ display: inline-table !important; border: none !important; width: auto !important; margin: 0 !important; border-collapse: collapse; font-size: 0.90em; }}
.cases-tbl td {{ border: none !important; text-align: left !important; padding: 0.8pt 3.5pt 0.8pt 1pt !important; }}
.mbmat {{ display: inline-flex; align-items: stretch; vertical-align: middle; margin: 0 1.5pt; }}
.mbmat-l {{ width: 3pt; border-left: 0.8pt solid #111; border-top: 0.8pt solid #111; border-bottom: 0.8pt solid #111; margin-right: 1pt; }}
.mbmat-r {{ width: 3pt; border-right: 0.8pt solid #111; border-top: 0.8pt solid #111; border-bottom: 0.8pt solid #111; margin-left: 1pt; }}
.bmat-tbl {{ display: inline-table !important; width: auto !important; margin: 0 !important; border: none !important; border-collapse: collapse; font-size: 0.90em; }}
.bmat-tbl td {{ border: none !important; text-align: center !important; vertical-align: middle !important; padding: 0.8pt 3.5pt !important; white-space: nowrap; }}
.math sup, .math sub {{ white-space: nowrap; }}
.case-cond {{ font-style: normal; padding-left: 6pt !important; }}
.eq-block {{
  display: flex; align-items: center; justify-content: space-between;
  margin: 4.5pt 0; break-inside: avoid; max-width: 100%;
}}
.eq-body {{
  flex: 1; min-width: 0; text-align: center; font-size: 8.1pt; line-height: 1.28;
  overflow-wrap: break-word;
}}
.eq-num {{
  flex: 0 0 auto; margin-left: 5pt; text-align: right;
  font-family: "Times New Roman", serif; font-size: 8.0pt; color: #111827; white-space: nowrap;
}}
.eq-line {{ margin: 1.5pt 0; }}
.zh-refs {{
  list-style: none;
  margin: 3pt 0 0 0;
  padding: 0;
  font-family: "Times New Roman", Times, serif;
  font-size: 7.3pt;
  line-height: 1.24;
}}
.zh-refs li {{
  display: flex;
  align-items: baseline;
  gap: 3pt;
  margin-bottom: 1.8pt;
  break-inside: avoid;
}}
.zh-ref-no {{
  flex: 0 0 17pt;
  text-align: right;
  color: #334155;
}}
.zh-ref-txt {{
  flex: 1;
}}
</style>
</head>
<body>
  <div class="zh-banner">
    <span><strong>{html.escape(journal_zh)}</strong> — 中文双栏审校版</span>
    <span>{html.escape(header_note)}</span>
  </div>
  <div class="zh-frontmatter">
    {front_html}
  </div>
  <div class="zh-twocol">
    {body_html}
    {refs_section}
  </div>
</body>
</html>
"""
    html_path = SCRATCH_DIR / f"{Path(pdf_name).stem}.html"
    html_path.write_text(full_html, encoding="utf-8")
    out_pdf = paper_dir / pdf_name
    _print_pdf(html_path, out_pdf)


def _print_pdf(html_path: Path, out_pdf: Path) -> None:
    cmd = [
        str(EDGE_EXE),
        "--headless",
        "--disable-gpu",
        "--no-sandbox",
        "--no-pdf-header-footer",
        f"--print-to-pdf={out_pdf}",
        html_path.resolve().as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if res.returncode != 0 or not out_pdf.exists() or out_pdf.stat().st_size < 10_000:
        raise RuntimeError(f"PDF 导出失败: {out_pdf}\nstdout={res.stdout}\nstderr={res.stderr}")
    print(f"  [OK] {out_pdf} ({out_pdf.stat().st_size / 1024:.1f} KB)")


def main() -> None:
    tps_dir = Path(r"d:\codex\analysis\docs\paper\ieee_tps_acdc_se")
    tsg_dir = Path(r"d:\codex\analysis\docs\paper\ieee_tsg_imes_se")

    print("Exporting IEEE TPS English & Chinese PDFs...")
    build_english_ieee_pdf(
        tps_dir, "main_ieee_tps_en.tex", "references_tps.bib",
        "paper_ieee_tps_en.pdf", "IEEE Transactions on Power Systems",
    )
    build_chinese_pdf(
        tps_dir, "main_ieee_tps_zh.md", "paper_ieee_tps_zh.pdf",
        "IEEE Transactions on Power Systems (拟投)",
        "main_ieee_tps_en.tex", "references_tps.bib",
        header_note="大规模交直流混联电力系统等式约束稀疏状态估计与不良数据辨识",
    )

    print("Exporting IEEE TSG English & Chinese PDFs...")
    build_english_ieee_pdf(
        tsg_dir, "main_ieee_tsg_en.tex", "references_tsg.bib",
        "paper_ieee_tsg_en.pdf", "IEEE Transactions on Smart Grid",
    )
    build_chinese_pdf(
        tsg_dir, "main_ieee_tsg_zh.md", "paper_ieee_tsg_zh.pdf",
        "IEEE Transactions on Smart Grid (拟投)",
        "main_ieee_tsg_en.tex", "references_tsg.bib",
        header_note="大规模多能管网与电耦合系统统一稀疏状态估计与可观测性补齐",
    )
    print("All 4 PDFs exported successfully.")


if __name__ == "__main__":
    main()
