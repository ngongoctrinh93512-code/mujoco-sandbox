#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build consolidated PDF API & Data Reference Manual for ZhushanSlingEnv (zhushan_env v2.3).
Converts ../README.md + ./01_*.md .. ./10_*.md -> XeLaTeX -> Zhushan_Env_v23_API_Reference.pdf
Requires: xelatex, ctex, xeCJK, tcolorbox, longtable, booktabs, hyperref, Noto Sans CJK SC.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple

DOCS_DIR = Path(__file__).resolve().parent
ROOT_DIR = DOCS_DIR.parent
OUT_PDF = DOCS_DIR / "Zhushan_Env_v23_API_Reference.pdf"
BUILD_DIR = Path("/tmp/zhushan_pdf_build")

CHAPTERS: List[Tuple[str, Path]] = [
    ("总览与快速索引（README）", ROOT_DIR / "README.md"),
    ("01 · 快速上手（Quickstart）", DOCS_DIR / "01_quickstart.md"),
    ("02 · 任务卡片与场景注册表", DOCS_DIR / "02_tasks_and_scenes.md"),
    ("03 · 核心概念：观测、动作、奖励与终局规范", DOCS_DIR / "03_concepts_obs_action_reward.md"),
    ("04 · Wrappers 与并行向量化", DOCS_DIR / "04_wrappers_and_vectorization.md"),
    ("05 · 物理引擎、Meta 1 m 树高、信号/链路与 FPV", DOCS_DIR / "05_simulation_canopy_and_fpv.md"),
    ("06 · RL 基线、训练脚本与实飞榜单", DOCS_DIR / "06_rl_baselines_and_benchmarks.md"),
    ("07 · 自定义策略、场景扩展与专家数据", DOCS_DIR / "07_custom_tasks_and_data.md"),
    ("08 · 大疆 10 Hz 与增量 KML 统一数据库（含欧拉角审计）", DOCS_DIR / "08_unified_10hz_database_and_v21_plan.md"),
    ("09 · v2.2 升级、AeroLift 终版策略与全量数据地图", DOCS_DIR / "09_v22_aerolift_and_data_map.md"),
    ("10 · v2.3 世界模型双目视频、1:1 RC Plus 与在线 3D 游戏", DOCS_DIR / "10_photoreal_world_model_video.md"),
]

# Unicode symbol normalization to avoid ANY XeLaTeX Missing character warnings
SYM_MAP_TEXT = {
    "→": r"$\rightarrow$",
    "↔": r"$\leftrightarrow$",
    "←": r"$\leftarrow$",
    "×": r"$\times$",
    "±": r"$\pm$",
    "≈": r"$\approx$",
    "≤": r"$\le$",
    "≥": r"$\ge$",
    "∈": r"$\in$",
    "°": r"$^\circ$",
    "μ": r"$\mu$",
    "²": r"$^2$",
    "³": r"$^3$",
    "✓": r"$\checkmark$",
    "✔": r"$\checkmark$",
    "✗": r"$\times$",
    "•": r"$\bullet$",
    "·": r"$\cdot$",
    "–": r"--",
    "—": r"---",
    "⚠": r"\textbf{[!]}",
    "\ufe0f": "",
    "─": "-",
    "├": "|",
    "└": "`",
    "│": "|",
    "┌": "+",
    "┐": "+",
    "┘": "+",
}

SYM_MAP_CODE = {
    "→": "->",
    "↔": "<->",
    "←": "<-",
    "×": "x",
    "±": "+/-",
    "≈": "~",
    "≤": "<=",
    "≥": ">=",
    "∈": "in",
    "°": "deg",
    "μ": "u",
    "²": "^2",
    "³": "^3",
    "✓": "OK",
    "✔": "OK",
    "✗": "X",
    "•": "*",
    "·": ".",
    "–": "-",
    "—": "--",
    "⚠": "[!]",
    "\ufe0f": "",
    "─": "-",
    "├": "|",
    "└": "`",
    "│": "|",
    "┌": "+",
    "┐": "+",
    "┘": "+",
}


def vis_width(s: str) -> int:
    """Approximate display width (CJK=2, ASCII=1)."""
    return sum(2 if ord(ch) >= 0x2E80 else 1 for ch in s)


def escape_tex_text(s: str, allow_break_chars: bool = False) -> str:
    """Escape LaTeX special characters and map non-ASCII symbols safely."""
    out: List[str] = []
    for ch in s:
        if ch in SYM_MAP_TEXT:
            out.append(SYM_MAP_TEXT[ch])
        elif ch == "\\":
            out.append(r"\textbackslash{}")
        elif ch == "{":
            out.append(r"\{")
        elif ch == "}":
            out.append(r"\}")
        elif ch == "$":
            out.append(r"\$")
        elif ch == "&":
            out.append(r"\&")
        elif ch == "#":
            out.append(r"\#")
        elif ch == "%":
            out.append(r"\%")
        elif ch == "_":
            out.append(r"\_\allowbreak{}" if allow_break_chars else r"\_")
        elif ch == "^":
            out.append(r"\^{}")
        elif ch == "~":
            out.append(r"\textasciitilde{}")
        elif ch == "<":
            out.append(r"\textless{}")
        elif ch == ">":
            out.append(r"\textgreater{}")
        elif ch == "/":
            out.append(r"/\allowbreak{}" if allow_break_chars else "/")
        elif ch == "." and allow_break_chars:
            out.append(r".\allowbreak{}")
        elif ch == "-" and allow_break_chars:
            out.append(r"-\allowbreak{}")
        else:
            out.append(ch)
    return "".join(out)


def escape_tex_code_char(ch: str) -> str:
    mapping = {
        "\\": r"\textbackslash{}",
        "{": r"\{",
        "}": r"\}",
        "$": r"\$",
        "&": r"\&",
        "#": r"\#",
        "%": r"\%",
        "_": r"\_",
        "^": r"\textasciicircum{}",
        "~": r"\textasciitilde{}",
        "<": r"\textless{}",
        ">": r"\textgreater{}",
        "`": r"\textasciigrave{}",
        "'": r"\textquotesingle{}",
        '"': r"\textquotedbl{}",
        "-": r"{-}",
    }
    if ch == " ":
        return r"\ "
    return mapping.get(ch, ch)


def escape_tex_code(s: str) -> str:
    """Escape code text for tcolorbox monospace rendering (preserving CJK!)."""
    out: List[str] = []
    for ch in s:
        if ch in SYM_MAP_CODE:
            for rc in SYM_MAP_CODE[ch]:
                out.append(escape_tex_code_char(rc))
        else:
            out.append(escape_tex_code_char(ch))
    return "".join(out)


def wrap_code_line(line: str, max_w: int = 108) -> List[str]:
    """Soft-wrap a single code line at display width max_w (CJK=2)."""
    line = line.replace("\t", "    ")
    if vis_width(line) <= max_w:
        return [line]
    indent_len = len(line) - len(line.lstrip(" "))
    cont_indent = " " * min(indent_len + 2, 10)
    chunks: List[str] = []
    cur = ""
    cur_w = 0
    for ch in line:
        cw = 2 if ord(ch) >= 0x2E80 else 1
        if cur_w + cw > max_w and cur:
            break_pos = -1
            for bp in range(len(cur) - 1, max(0, len(cur) - 18), -1):
                if cur[bp] in (" ", ",", "/", "_", "=", ")"):
                    break_pos = bp + 1
                    break
            if break_pos > indent_len + 4:
                chunks.append(cur[:break_pos].rstrip())
                rem = cur[break_pos:].lstrip(" ")
                cur = cont_indent + rem + ch
                cur_w = vis_width(cur)
            else:
                chunks.append(cur)
                cur = cont_indent + ch
                cur_w = vis_width(cur)
        else:
            cur += ch
            cur_w += cw
    if cur:
        chunks.append(cur)
    return chunks


def render_inline(text: str) -> str:
    """Convert inline markdown (code, math, links, bold, italic, <br/>) to LaTeX."""
    BR_TOK = "\x00BR\x00"
    text = re.sub(r"<br\s*/?>", BR_TOK, text, flags=re.I)

    tokens: List[str] = []

    def stash(tex: str) -> str:
        idx = len(tokens)
        tokens.append(tex)
        return f"\x01TOK{idx}\x02"

    # 1. Inline code spans `...` (protect from everything else)
    def repl_code(m: re.Match) -> str:
        inner = m.group(1)
        return stash(
            r"\hspace{0.12em}{\ttfamily\color{codefg}\fontsize{0.90em}{1.0em}\selectfont "
            + escape_tex_text(inner, allow_break_chars=True)
            + r"}\hspace{0.12em}"
        )

    text = re.sub(r"`([^`]+)`", repl_code, text)

    # 2. Inline math $...$ (avoid $$ and currency)
    def repl_math(m: re.Match) -> str:
        inner = m.group(1).strip()
        if not inner or re.fullmatch(r"\d+(\.\d+)?", inner):
            return m.group(0)
        return stash("$" + inner + "$")

    text = re.sub(r"(?<!\\)\$([^\$\n]+?)\$", repl_math, text)

    # 3. Markdown links [label](url)
    def repl_link(m: re.Match) -> str:
        label_raw = m.group(1)
        url = m.group(2).strip()
        label_tex = render_inline_fragment(label_raw, tokens)
        if url.startswith(("http://", "https://")):
            url_esc = url.replace("%", r"\%").replace("#", r"\#").replace("&", r"\&")
            return stash(rf"\href{{{url_esc}}}{{{label_tex}}}")
        return stash(rf"\textcolor{{accent}}{{\textbf{{{label_tex}}}}}")

    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", repl_link, text)

    # 4. Bare URLs
    def repl_url(m: re.Match) -> str:
        url = m.group(0)
        url_esc = url.replace("%", r"\%").replace("#", r"\#").replace("&", r"\&")
        url_disp = escape_tex_text(url, allow_break_chars=True)
        return stash(rf"\href{{{url_esc}}}{{\color{{accent}}{{{url_disp}}}}}")

    text = re.sub(r"https?://[^\s\)\]>）》，。；]+", repl_url, text)

    # 5. Bold **...** and italic *...*
    def repl_bold(m: re.Match) -> str:
        return stash(r"\textbf{" + escape_with_tokens(m.group(1), tokens) + "}")

    text = re.sub(r"\*\*([^*]+?)\*\*", repl_bold, text)

    def repl_italic(m: re.Match) -> str:
        return stash(r"\emph{" + escape_with_tokens(m.group(1), tokens) + "}")

    text = re.sub(r"(?<!\*)\*([^*\n]+?)\*(?!\*)", repl_italic, text)

    res = escape_with_tokens(text, tokens)
    res = res.replace(BR_TOK, r"\newline ")
    return res


def render_inline_fragment(raw: str, tokens: List[str]) -> str:
    """Resolve stashed tokens and basic bold inside link labels."""
    parts = re.split(r"(\x01TOK\d+\x02)", raw)
    out: List[str] = []
    for p in parts:
        if not p:
            continue
        m = re.fullmatch(r"\x01TOK(\d+)\x02", p)
        if m:
            val = tokens[int(m.group(1))]
            while "\x01TOK" in val:
                val = re.sub(r"\x01TOK(\d+)\x02", lambda mm: tokens[int(mm.group(1))], val)
            out.append(val)
        else:
            has_path = ("_" in p) or ("/" in p) or p.endswith(".md")
            out.append(escape_tex_text(p, allow_break_chars=has_path))
    return "".join(out)


def escape_with_tokens(text: str, tokens: List[str]) -> str:
    """Escape plain text chunks while preserving stashed placeholders and BR_TOK."""
    BR_TOK = "\x00BR\x00"
    parts = re.split(r"(\x01TOK\d+\x02|\x00BR\x00)", text)
    out: List[str] = []
    for p in parts:
        if not p:
            continue
        if p == BR_TOK:
            out.append(BR_TOK)
        elif p.startswith("\x01TOK") and p.endswith("\x02"):
            val = tokens[int(p[4:-1])]
            while "\x01TOK" in val:
                val = re.sub(r"\x01TOK(\d+)\x02", lambda mm: tokens[int(mm.group(1))], val)
            out.append(val)
        else:
            has_path = ("_" in p) or ("/" in p) or p.endswith(".md")
            out.append(escape_tex_text(p, allow_break_chars=has_path))
    return "".join(out)


def split_table_row(line: str) -> List[str]:
    """Split a GFM table row respecting backticks."""
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    cells: List[str] = []
    buf: List[str] = []
    in_code = False
    for ch in s:
        if ch == "`":
            in_code = not in_code
            buf.append(ch)
        elif ch == "|" and not in_code:
            cells.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    cells.append("".join(buf).strip())
    return cells


def is_table_sep(line: str) -> bool:
    s = line.strip()
    if "|" not in s:
        return False
    cells = split_table_row(s)
    return bool(cells) and all(re.fullmatch(r":?-{2,}:?", c.strip()) for c in cells if c.strip() != "")


def render_table(header: List[str], sep: List[str], rows: List[List[str]]) -> str:
    ncols = len(header)
    if ncols == 0:
        return ""
    norm_rows = []
    for r in rows:
        if len(r) < ncols:
            r = r + [""] * (ncols - len(r))
        norm_rows.append(r[:ncols])

    aligns = []
    for i in range(ncols):
        sc = sep[i].strip() if i < len(sep) else "---"
        if sc.startswith(":") and sc.endswith(":"):
            aligns.append(r">{\centering\arraybackslash}")
        elif sc.endswith(":"):
            aligns.append(r">{\raggedleft\arraybackslash}")
        else:
            aligns.append(r">{\raggedright\arraybackslash}")

    def plain_max_line_w(s: str) -> int:
        s2 = re.sub(r"`([^`]+)`", r"\1", s)
        s2 = re.sub(r"\*\*([^*]+)\*\*", r"\1", s2)
        s2 = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s2)
        segs = re.split(r"<br\s*/?>", s2, flags=re.I)
        return max((vis_width(seg) for seg in segs), default=4)

    weights = []
    for c in range(ncols):
        hw = plain_max_line_w(header[c])
        col_ws = sorted([plain_max_line_w(r[c]) for r in norm_rows]) if norm_rows else [hw]
        p85 = col_ws[int(0.85 * (len(col_ws) - 1))]
        mx = col_ws[-1]
        raw_w = max(hw, min(mx, int(0.65 * p85 + 0.35 * mx)))
        weights.append(max(5.0, min(65.0, float(raw_w) ** 0.72 * 2.2)))

    total_w = sum(weights)
    tabsep_pt = 3.2 if ncols >= 7 else 4.5
    # Reserve inter-column padding: 2 * tabsep_pt * (ncols - 1) ~ 0.012-0.018 per col
    avail = 0.99 - (0.014 if ncols >= 7 else 0.018) * max(0, ncols - 1)
    widths = [max(0.052, avail * w / total_w) for w in weights]
    sw = sum(widths)
    widths = [w * (avail / sw) for w in widths]

    colspec = "".join(f"{aligns[i]}p{{{widths[i]:.4f}\\textwidth}}" for i in range(ncols))
    font_cmd = r"\fontsize{6.4}{8.8}\selectfont" if ncols >= 7 else (r"\footnotesize" if ncols >= 4 else r"\small")

    lines = [
        "{",
        font_cmd,
        rf"\setlength{{\tabcolsep}}{{{tabsep_pt}pt}}",
        r"\renewcommand{\arraystretch}{1.28}",
        rf"\begin{{longtable}}{{@{{}}{colspec}@{{}}}}",
        r"\toprule",
        r"\rowcolor{tblhead} " + " & ".join(r"\textbf{" + render_inline(h) + "}" for h in header) + r" \\",
        r"\midrule",
        r"\endfirsthead",
        r"\toprule",
        r"\rowcolor{tblhead} " + " & ".join(r"\textbf{" + render_inline(h) + "}" for h in header) + r" \\",
        r"\midrule",
        r"\endhead",
        r"\midrule",
        rf"\multicolumn{{{ncols}}}{{r}}{{\textit{{\scriptsize 续下页}}}} \\",
        r"\endfoot",
        r"\bottomrule",
        r"\endlastfoot",
    ]
    for idx, r in enumerate(norm_rows):
        prefix = r"\rowcolor{tblzebra} " if idx % 2 == 1 else ""
        lines.append(prefix + " & ".join(render_inline(c) for c in r) + r" \\")
    lines += [r"\end{longtable}", "}", ""]
    return "\n".join(lines)


def render_code_block(code_lines: List[str], lang: str) -> str:
    wrapped: List[str] = []
    for cl in code_lines:
        wrapped.extend(wrap_code_line(cl, max_w=108))
    escaped = [escape_tex_code(wl) if wl else r"\ " for wl in wrapped]
    body = "\\\\\n".join(escaped)
    title_opt = ""
    if lang.strip():
        lbl = escape_tex_text(lang.strip().upper())
        title_opt = (
            f", title={{\\tiny\\sffamily\\bfseries {lbl}}},"
            f" coltitle=white, colbacktitle=accent, toptitle=1pt, bottomtitle=1pt"
        )
    return (
        f"\\begin{{tcolorbox}}[breakable, enhanced, colback=codebg, colframe=codebg, "
        f"boxrule=0.3pt, borderline west={{2.5pt}}{{0pt}}{{accent}}, "
        f"arc=1.5pt, left=6pt, right=5pt, top=4pt, bottom=4pt, before skip=5pt, after skip=6pt{title_opt}]\n"
        f"{{\\ttfamily\\fontsize{{7.2}}{{9.6}}\\selectfont\\raggedright\n"
        f"{body}\n"
        f"}}\n"
        f"\\end{{tcolorbox}}\n"
    )


def convert_markdown_to_tex(md_text: str, chapter_title: str, is_first_doc: bool = False) -> str:
    lines = md_text.splitlines()
    out: List[str] = []
    if not is_first_doc:
        out.append(r"\clearpage")
    out.append(r"\section{" + escape_tex_text(chapter_title) + "}")

    i = 0
    n = len(lines)
    list_stack: List[Tuple[int, str]] = []

    def close_lists(target_indent: int = -1) -> None:
        while list_stack and list_stack[-1][0] >= target_indent:
            _, kind = list_stack.pop()
            out.append(f"\\end{{{kind}}}")

    skipped_h1 = False
    while i < n:
        ln = lines[i]
        stripped = ln.strip()

        # Fenced code block
        m_fence = re.match(r"^\s*```([A-Za-z0-9_+-]*)\s*$", ln)
        if m_fence:
            close_lists()
            lang = m_fence.group(1)
            i += 1
            code_buf: List[str] = []
            while i < n and not re.match(r"^\s*```\s*$", lines[i]):
                code_buf.append(lines[i])
                i += 1
            i += 1
            out.append(render_code_block(code_buf, lang))
            continue

        if not stripped:
            close_lists()
            out.append("")
            i += 1
            continue

        if re.fullmatch(r"[-*_]{3,}", stripped):
            close_lists()
            out.append(r"\vspace{4pt}\noindent\textcolor{rulegray}{\rule{\linewidth}{0.5pt}}\vspace{4pt}")
            i += 1
            continue

        m_h = re.match(r"^(#{1,4})\s+(.*)$", ln)
        if m_h:
            close_lists()
            lvl = len(m_h.group(1))
            htxt = m_h.group(2).strip()
            if lvl == 1 and not skipped_h1:
                skipped_h1 = True
                i += 1
                continue
            cmd = {1: "subsection", 2: "subsection", 3: "subsubsection", 4: "paragraph"}[lvl]
            out.append(f"\\{cmd}{{" + render_inline(htxt) + "}")
            i += 1
            continue

        if "|" in ln and i + 1 < n and is_table_sep(lines[i + 1]):
            close_lists()
            header = split_table_row(ln)
            sep = split_table_row(lines[i + 1])
            i += 2
            rows: List[List[str]] = []
            while i < n and lines[i].strip() and "|" in lines[i]:
                rows.append(split_table_row(lines[i]))
                i += 1
            out.append(render_table(header, sep, rows))
            continue

        if stripped.startswith(">"):
            close_lists()
            bq_lines: List[str] = []
            while i < n and lines[i].strip().startswith(">"):
                bq_lines.append(re.sub(r"^\s*>\s?", "", lines[i]))
                i += 1
            bq_rendered = r" \newline ".join(render_inline(b) for b in bq_lines if b.strip())
            out.append(
                r"\begin{tcolorbox}[breakable, enhanced, colback=quotebg, colframe=quotebg, "
                r"borderline west={3pt}{0pt}{navy}, arc=1pt, left=8pt, right=6pt, top=5pt, bottom=5pt, "
                r"before skip=5pt, after skip=6pt]\small " + bq_rendered + r"\end{tcolorbox}"
            )
            continue

        m_ul = re.match(r"^(\s*)[-*+]\s+(.*)$", ln)
        m_ol = re.match(r"^(\s*)\d+\.\s+(.*)$", ln)
        if m_ul or m_ol:
            m = m_ul or m_ol
            indent = len(m.group(1))
            kind = "itemize" if m_ul else "enumerate"
            item_text = m.group(2).strip()
            if not list_stack:
                out.append(f"\\begin{{{kind}}}[leftmargin=1.6em, itemsep=2pt, topsep=3pt, parsep=1pt]")
                list_stack.append((indent, kind))
            elif indent > list_stack[-1][0]:
                out.append(f"\\begin{{{kind}}}[leftmargin=1.5em, itemsep=1.5pt, topsep=2pt, parsep=0.5pt]")
                list_stack.append((indent, kind))
            else:
                while list_stack and indent < list_stack[-1][0]:
                    _, k = list_stack.pop()
                    out.append(f"\\end{{{k}}}")
                if list_stack and list_stack[-1][1] != kind:
                    _, k = list_stack.pop()
                    out.append(f"\\end{{{k}}}")
                    out.append(f"\\begin{{{kind}}}[leftmargin=1.6em, itemsep=2pt, topsep=3pt, parsep=1pt]")
                    list_stack.append((indent, kind))
                elif not list_stack:
                    out.append(f"\\begin{{{kind}}}[leftmargin=1.6em, itemsep=2pt, topsep=3pt, parsep=1pt]")
                    list_stack.append((indent, kind))
            out.append(r"\item " + render_inline(item_text))
            i += 1
            continue

        close_lists()
        para = [stripped]
        i += 1
        while i < n:
            nxt = lines[i]
            ns = nxt.strip()
            if (
                not ns
                or ns.startswith(("#", ">", "```"))
                or re.fullmatch(r"[-*_]{3,}", ns)
                or re.match(r"^\s*[-*+]\s+", nxt)
                or re.match(r"^\s*\d+\.\s+", nxt)
                or ("|" in nxt and i + 1 < n and is_table_sep(lines[i + 1]))
            ):
                break
            para.append(ns)
            i += 1
        out.append(render_inline(" ".join(para)) + "\n")

    close_lists()
    return "\n".join(out)


PREAMBLE = r"""\documentclass[10pt,a4paper,oneside]{ctexart}
\usepackage[left=17mm,right=17mm,top=21mm,bottom=21mm,headheight=14pt]{geometry}
\usepackage{fontspec}
\usepackage{xcolor}
\usepackage{amsmath,amssymb}
\usepackage{booktabs}
\usepackage{longtable}
\usepackage{array}
\usepackage{colortbl}
\usepackage{enumitem}
\usepackage{fancyhdr}
\usepackage{titlesec}
\usepackage[most]{tcolorbox}
\usepackage{textcomp}
\usepackage[
  colorlinks=true,
  linkcolor=navy,
  urlcolor=accent,
  bookmarks=true,
  bookmarksnumbered=true,
  pdftitle={ZhushanSlingEnv (zhushan-env v2.3) 完整接口与数据手册},
  pdfauthor={Zhushan UAV RL Simulation Team}
]{hyperref}

% Fonts verified on gpu016
\setCJKmainfont{Noto Sans CJK SC}[AutoFakeBold=2.2]
\setCJKsansfont{Noto Sans CJK SC}[AutoFakeBold=2.2]
\setCJKmonofont{Noto Sans Mono CJK SC}
\setmainfont{Noto Sans CJK SC}[AutoFakeBold=2.2]
\setsansfont{Noto Sans CJK SC}[AutoFakeBold=2.2]
\setmonofont{Noto Sans Mono CJK SC}

% Color palette
\definecolor{navy}{HTML}{0F3D5E}
\definecolor{accent}{HTML}{0E7490}
\definecolor{slate}{HTML}{334155}
\definecolor{muted}{HTML}{64748B}
\definecolor{tblhead}{HTML}{E6F0F6}
\definecolor{tblzebra}{HTML}{F7FAFC}
\definecolor{codebg}{HTML}{F4F7FA}
\definecolor{codefg}{HTML}{0F4C5C}
\definecolor{quotebg}{HTML}{F0F6FA}
\definecolor{rulegray}{HTML}{CBD5E1}
\definecolor{cardbg}{HTML}{F1F5F9}

% Section styling (suppress auto double-numbering since source docs carry 01..10 / 1.1 / 一、)
\setcounter{secnumdepth}{0}
\titleformat{\section}{\Large\bfseries\color{navy}}{}{0em}{}[\vspace{2pt}{\color{accent}\titlerule[1.2pt]}]
\titlespacing*{\section}{0pt}{4pt}{10pt}
\titleformat{\subsection}{\large\bfseries\color{navy}}{}{0em}{}
\titlespacing*{\subsection}{0pt}{12pt}{5pt}
\titleformat{\subsubsection}{\normalsize\bfseries\color{accent}}{}{0em}{}
\titlespacing*{\subsubsection}{0pt}{9pt}{3pt}
\titleformat{\paragraph}[hang]{\normalsize\bfseries\color{slate}}{}{0em}{}
\titlespacing*{\paragraph}{0pt}{6pt}{2pt}

\setlength{\parindent}{0pt}
\setlength{\parskip}{4pt}
\setlength{\LTpre}{6pt}
\setlength{\LTpost}{8pt}
\sloppy
\emergencystretch=2em

% Header / Footer
\pagestyle{fancy}
\fancyhf{}
\fancyhead[L]{\footnotesize\color{muted}ZhushanSlingEnv (\texttt{zhushan\_env v2.3}) \textperiodcentered{} 完整接口与数据手册}
\fancyhead[R]{\footnotesize\color{muted}2026-12-23 \textperiodcentered{} v2.3}
\fancyfoot[L]{\footnotesize\color{muted}gpu016 \& worker14 同步版本 \textperiodcentered{} 2026-12-23}
\fancyfoot[R]{\footnotesize\color{navy}\textbf{第 \thepage\ 页}}
\renewcommand{\headrulewidth}{0.4pt}
\renewcommand{\headrule}{\hbox to\headwidth{\color{rulegray}\leaders\hrule height \headrulewidth\hfill}}
\renewcommand{\footrulewidth}{0pt}

\begin{document}

% ========================= COVER PAGE =========================
\begin{titlepage}
\thispagestyle{empty}
\vspace*{6mm}
{\color{accent}\rule{28mm}{3pt}}\par
\vspace{4mm}
{\fontsize{10.5}{13}\selectfont\bfseries\color{accent} INTERFACE \& DATA SPECIFICATION \textperiodcentered{} VERSION 2.3}\par
\vspace{4mm}
{\fontsize{26}{34}\selectfont\bfseries\color{navy} ZhushanSlingEnv\\整合版接口与数据手册}\par
\vspace{3mm}
{\fontsize{12}{18}\selectfont\color{slate} 面向山地重载无人机吊运的分层强化学习、500 Hz MuJoCo 物理仿真、\\10 Hz 真实飞行数据湖、遥控链路与世界模型视频规范}\par
\vspace{5mm}
{\color{rulegray}\rule{\textwidth}{0.6pt}}\par
\vspace{5mm}

\begin{tcolorbox}[enhanced, colback=quotebg, colframe=quotebg, borderline west={4pt}{0pt}{navy}, arc=2pt, left=10pt, right=10pt, top=8pt, bottom=8pt]
\textbf{\color{navy}文档定位与整合范围}\\[3pt]
\small 本手册参照 \href{https://maniskill.readthedocs.io/}{ManiSkill} 工程文档规范编写，完整汇总 \texttt{README.md} 与 \texttt{docs/01--10} 全部分册，并在代码审计基础上对齐了 \texttt{zhushan\_env v2.3} 全部构造参数默认值、\texttt{zhushan\_env.\_\_all\_\_} 导出符号、\texttt{AeroLift v2.2} 实飞策略、公网 3D 实时游戏入口以及 2026-12-23 大疆云端 10 Hz \texttt{.bin} 真机欧拉角核查结论。
\end{tcolorbox}

\vspace{5mm}
\begin{center}
\renewcommand{\arraystretch}{1.4}
\begin{tabular}{p{0.22\textwidth}p{0.22\textwidth}p{0.22\textwidth}p{0.22\textwidth}}
\cellcolor{cardbg}\centering\textbf{\Large\color{navy}20}\\[2pt]{\scriptsize\color{muted}真实屏山竹山林班\\(Meta 1 m 冠层)} &
\cellcolor{cardbg}\centering\textbf{\Large\color{navy}226,479}\\[2pt]{\scriptsize\color{muted}10 Hz 真实架次\\(83,128 吊运 / 6.05亿帧)} &
\cellcolor{cardbg}\centering\textbf{\Large\color{navy}500 Hz}\\[2pt]{\scriptsize\color{muted}MuJoCo 刚柔摆物理\\(零漂移写实毛竹网格)} &
\cellcolor{cardbg}\centering\textbf{\Large\color{navy}380,695}\\[2pt]{\scriptsize\color{muted}增量 KML 索引\\(+77.3 万历史归档)} \\
\end{tabular}
\end{center}

\vspace{6mm}
{\small
\renewcommand{\arraystretch}{1.3}
\begin{tabular}{@{}lp{0.73\textwidth}@{}}
\toprule
\textcolor{navy}{\textbf{文档版本}} & \texttt{zhushan\_env v2.3}（更新日期：2026-12-23） \\
\midrule
\textcolor{navy}{\textbf{超算部署节点}} & \texttt{gpu016}（主力开发/渲染/全量数据）与 \texttt{worker14}（高并发 RL 训练） \\
\textcolor{navy}{\textbf{统一代码根目录}} & \texttt{/data/bamboo\_mujoco\_sim/zhushan\_env/} \\
\textcolor{navy}{\textbf{统一 Python 环境}} & \texttt{/data/bamboo\_mujoco\_sim/.venv/bin/python} \\
\textcolor{navy}{\textbf{公网 3D 实时游戏端}} & \href{https://115.191.52.36:8449/}{\texttt{https://115.191.52.36:8449/}}（1:1 大疆 RC Plus，旧版 \texttt{/legacy}） \\
\textcolor{navy}{\textbf{实飞终版策略包}} & \texttt{deploy\_real\_flight/}（\texttt{AeroLift-Foundation-RL v2.2}，131 KB，0.23 ms 推理） \\
\textcolor{navy}{\textbf{一键重建脚本}} & \texttt{docs/build\_api\_pdf.py} \\
\bottomrule
\end{tabular}
}

\vfill
{\footnotesize\color{muted}
注：本手册内所有路径、构造参数默认值、Protobuf 字段及实验指标均于 2026-12-23 在 \texttt{gpu016} 实测校验；\\
\texttt{gpu016} 与 \texttt{worker14} 的 \texttt{README.md} 及 \texttt{docs/} 目录保持逐文件 MD5 同步。}
\end{titlepage}

% ========================= TOC =========================
\renewcommand{\contentsname}{\color{navy}目录（Table of Contents）}
\setcounter{tocdepth}{1}
{\small\setlength{\parskip}{2pt}\tableofcontents}
\clearpage
"""

POSTAMBLE = "\n\\end{document}\n"


def main() -> int:
    if BUILD_DIR.exists():
        shutil.rmtree(BUILD_DIR)
    BUILD_DIR.mkdir(parents=True, exist_ok=True)

    parts = [PREAMBLE]
    for idx, (title, path) in enumerate(CHAPTERS):
        if not path.is_file():
            raise FileNotFoundError(f"Missing doc file: {path}")
        print(f"Converting [{idx:02d}] {path.name} ({path.stat().st_size} B)")
        md = path.read_text(encoding="utf-8")
        parts.append(convert_markdown_to_tex(md, title, is_first_doc=(idx == 0)))
    parts.append(POSTAMBLE)

    tex_path = BUILD_DIR / "manual.tex"
    tex_path.write_text("\n".join(parts), encoding="utf-8")
    print(f"Wrote {tex_path} ({tex_path.stat().st_size} B)")

    for pass_no in (1, 2):
        print(f"Running xelatex pass {pass_no}/2...")
        proc = subprocess.run(
            ["xelatex", "-interaction=nonstopmode", "-halt-on-error", "manual.tex"],
            cwd=str(BUILD_DIR),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        (BUILD_DIR / f"pass{pass_no}.stdout").write_text(proc.stdout, encoding="utf-8")
        if proc.returncode != 0:
            print(f"xelatex pass {pass_no} FAILED (rc={proc.returncode}). Tail:")
            print("\n".join(proc.stdout.splitlines()[-45:]))
            return proc.returncode

    pdf_tmp = BUILD_DIR / "manual.pdf"
    if not pdf_tmp.is_file():
        print("manual.pdf missing!")
        return 1

    log_txt = (BUILD_DIR / "manual.log").read_text(encoding="utf-8", errors="replace")
    miss = [l for l in log_txt.splitlines() if "Missing character:" in l]
    print(f"Missing character warnings: {len(miss)}")
    for l in miss[:20]:
        print("  ", l)
    overfull = [l for l in log_txt.splitlines() if "Overfull \\hbox" in l]
    print(f"Overfull \\hbox warnings: {len(overfull)}")
    for l in overfull[:15]:
        print("  ", l)

    shutil.copy2(pdf_tmp, OUT_PDF)
    print(f"Saved consolidated PDF: {OUT_PDF} ({OUT_PDF.stat().st_size} B)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
