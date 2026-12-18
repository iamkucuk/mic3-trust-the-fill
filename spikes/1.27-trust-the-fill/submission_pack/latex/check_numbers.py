#!/usr/bin/env python3
"""Compare every numeric token in summary.tex against SUMMARY_2PAGE.md.

Fails loud (exit 1) if any number is missing, added, altered, rounded, or
reordered between the Markdown source and the generated LaTeX body.
"""

from __future__ import annotations

import difflib
import re
import shutil
import subprocess
import sys
from pathlib import Path

# Match signed/unsigned integers, comma-grouped integers, decimals, and percentages.
# Lookbehind (?<![\dA-Za-z]) avoids treating hyphens in page ranges (6360-6376) or
# hyphenated identifiers (8-step) as negative signs, while keeping true signed numbers
# such as +2.01, -0.00125, (-0.30, [-0.70.
NUM_RE = re.compile(r"(?<![\d\-])[+-]?\d+(?:,\d{3})*(?:\.\d+)?%?")


def extract_markdown_numbers(md_text: str) -> list[str]:
    # Drop image URL targets ](path/to/file.png) so filenames like fig1_..._127.png
    # are not counted as text numbers; keep alt-text/caption inside ![...].
    cleaned = re.sub(r"\]\([^)]+\)", "]", md_text)
    return NUM_RE.findall(cleaned)


def _strip_brace_group(text: str, start: int) -> int:
    """Given index of '{', return index immediately after its matching '}'."""
    depth = 0
    i = start
    while i < len(text):
        ch = text[i]
        if ch == "\\" and i + 1 < len(text):
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    raise ValueError(f"Unbalanced braces starting at offset {start}")


def _strip_command_with_args(text: str, cmd: str, opt_args: int, req_args: int) -> str:
    """Remove occurrences of \\cmd[...]{...} with specified optional/required args."""
    out: list[str] = []
    i = 0
    pattern = "\\" + cmd
    n = len(text)
    while i < n:
        idx = text.find(pattern, i)
        if idx == -1:
            out.append(text[i:])
            break
        end_cmd = idx + len(pattern)
        # Ensure exact command boundary (next char not an ASCII letter)
        if end_cmd < n and text[end_cmd].isalpha():
            out.append(text[i:end_cmd])
            i = end_cmd
            continue
        out.append(text[i:idx])
        pos = end_cmd
        # Optional [...] args
        for _ in range(opt_args):
            while pos < n and text[pos].isspace():
                pos += 1
            if pos < n and text[pos] == "[":
                depth = 0
                while pos < n:
                    if text[pos] == "[":
                        depth += 1
                    elif text[pos] == "]":
                        depth -= 1
                        if depth == 0:
                            pos += 1
                            break
                    pos += 1
        # Required {...} args
        for _ in range(req_args):
            while pos < n and text[pos].isspace():
                pos += 1
            if pos < n and text[pos] == "{":
                pos = _strip_brace_group(text, pos)
        i = pos
    return "".join(out)


def extract_latex_numbers(tex_text: str) -> list[str]:
    m_start = re.search(r"\\begin\{document\}", tex_text)
    m_end = re.search(r"\\end\{document\}", tex_text)
    if not m_start or not m_end:
        raise ValueError("Could not find \\begin{document} ... \\end{document} in TeX")
    body = tex_text[m_start.end() : m_end.start()]

    # Remove LaTeX comments (unescaped %)
    body = re.sub(r"(?<!\\)%[^\n]*", "", body)

    # Expand LaTeX float captions to include their generated counter ("Figure N:" / "Table N:")
    fig_n = 0
    tab_n = 0
    env_stack: list[str] = []
    token_re = re.compile(
        r"\\begin\{(figure|table)\*?\}|\\end\{(figure|table)\*?\}|\\caption\{"
    )
    parts: list[str] = []
    last = 0
    for m in token_re.finditer(body):
        parts.append(body[last : m.start()])
        tok = m.group(0)
        if tok.startswith("\\begin{figure"):
            env_stack.append("figure")
            parts.append(tok)
        elif tok.startswith("\\begin{table"):
            env_stack.append("table")
            parts.append(tok)
        elif tok.startswith("\\end{"):
            if env_stack:
                env_stack.pop()
            parts.append(tok)
        elif tok == "\\caption{":
            cur_env = env_stack[-1] if env_stack else ""
            if cur_env == "figure":
                fig_n += 1
                parts.append(f"Figure {fig_n}: \\caption{{")
            elif cur_env == "table":
                tab_n += 1
                parts.append(f"Table {tab_n}: \\caption{{")
            else:
                parts.append(tok)
        last = m.end()
    parts.append(body[last:])
    body = "".join(parts)

    # Expand \ref{fig:N} and \ref{tab:N} to their numeric target
    body = re.sub(r"\\ref\{(?:fig|tab):(\d+)\}", r"\1", body)

    # Strip \rowcolor{color}[left][right] (optional overhang args follow required color arg)
    body = re.sub(r"\\rowcolor\{[^}]*\}(?:\[[^\]]*\])*", "", body)

    # Strip layout/styling commands whose arguments hold dimensions, paths, or column specs
    for cmd, oargs, rargs in [
        ("includegraphics", 1, 1),
        ("fontsize", 0, 2),
        ("vspace", 0, 1),
        ("hspace", 0, 1),
        ("setlength", 0, 2),
        ("renewcommand", 0, 2),
        ("label", 0, 1),
        ("color", 0, 1),
        ("fcolorbox", 0, 2),
    ]:
        body = _strip_command_with_args(body, cmd, oargs, rargs)

    # Strip tabularx / tabular environment headers (widths and siunitx table-format specs)
    body = _strip_command_with_args(body, "begin{tabularx}", 0, 2)
    body = _strip_command_with_args(body, "begin{tabular}", 0, 1)
    # Strip line-break spacing \\[4pt] and \hrule height 0.9pt
    body = re.sub(r"\\\\\[[^\]]+\]", " ", body)
    body = re.sub(r"\\hrule\s+height\s+[0-9.]+(?:pt|mm|cm|em|ex)", " ", body)

    # Unescape LaTeX percent signs and normalize en-dash ranges (6360--6376 -> 6360-6376)
    body = body.replace("\\%", "%")
    body = re.sub(r"(\d)--(\d)", r"\1-\2", body)

    return NUM_RE.findall(body)


def verify_pdf_text(md_nums: list[str], pdf_path: Path) -> list[str]:
    if not shutil.which("pdftotext"):
        raise RuntimeError("pdftotext not found on PATH")
    res = subprocess.run(
        ["pdftotext", str(pdf_path), "-"],
        check=True,
        capture_output=True,
        text=True,
    )
    pdf_txt = res.stdout
    # Normalize unicode minus / en-dash to ASCII hyphen for matching
    pdf_norm = pdf_txt.replace("\u2212", "-").replace("\u2013", "-")
    missing = [n for n in sorted(set(md_nums)) if n not in pdf_norm]
    return missing


def main(argv: list[str]) -> int:
    if len(argv) not in (3, 4):
        print(
            "Usage: check_numbers.py <SUMMARY_2PAGE.md> <summary.tex> [summary.pdf]",
            file=sys.stderr,
        )
        return 2

    md_path = Path(argv[1])
    tex_path = Path(argv[2])
    pdf_path = Path(argv[3]) if len(argv) == 4 else None

    md_nums = extract_markdown_numbers(md_path.read_text(encoding="utf-8"))
    tex_nums = extract_latex_numbers(tex_path.read_text(encoding="utf-8"))

    if md_nums != tex_nums:
        diff = list(
            difflib.unified_diff(
                md_nums,
                tex_nums,
                fromfile=str(md_path),
                tofile=str(tex_path),
                lineterm="",
            )
        )
        print(
            f"FAIL: number mismatch between {md_path.name} ({len(md_nums)} numbers) "
            f"and {tex_path.name} ({len(tex_nums)} numbers):",
            file=sys.stderr,
        )
        for line in diff:
            print(line, file=sys.stderr)
        return 1

    print(
        f"OK: {len(md_nums)} numbers in {md_path.name} vs {len(tex_nums)} numbers in "
        f"{tex_path.name}: 0 differences"
    )

    if pdf_path is not None:
        missing = verify_pdf_text(md_nums, pdf_path)
        if missing:
            print(
                f"FAIL: {len(missing)} distinct numbers missing from rendered PDF text: {missing}",
                file=sys.stderr,
            )
            return 1
        print(
            f"OK: all {len(set(md_nums))} distinct numbers verified present in {pdf_path.name} text"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
