#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

MD_SOURCE="../SUMMARY_2PAGE.md"
TEMPLATE="summary_template.tex"
FILTER="summary_filter.lua"
TEX_OUT="summary.tex"
PDF_OUT="summary.pdf"

if [[ ! -f "$MD_SOURCE" ]]; then
  echo "ERROR: Missing source Markdown: $MD_SOURCE" >&2
  exit 1
fi

echo "[1/4] Generating $TEX_OUT from $MD_SOURCE via pandoc..."
pandoc "$MD_SOURCE" \
  --from=markdown+pipe_tables+tex_math_dollars \
  --to=latex \
  --standalone \
  --template="$TEMPLATE" \
  --lua-filter="$FILTER" \
  --output="$TEX_OUT"

echo "[2/4] Building $PDF_OUT with latexmk (pdflatex)..."
latexmk -pdf -interaction=nonstopmode -halt-on-error -file-line-error "$TEX_OUT"

echo "[3/4] Checking page count and Overfull hbox warnings..."
PAGES="$(pdfinfo "$PDF_OUT" | awk '/^Pages:/ {print $2}')"
echo "Pages: $PAGES"
if [[ -z "$PAGES" || "$PAGES" -gt 2 ]]; then
  echo "ERROR: $PDF_OUT has $PAGES pages (limit: 2 A4 pages)." >&2
  exit 1
fi

python3 - <<'PY'
import re, sys
from pathlib import Path

log_text = Path("summary.log").read_text(encoding="utf-8", errors="replace")
overfull = re.findall(r"Overfull \\hbox \(([0-9.]+)pt too wide\).*", log_text)
bad = [float(x) for x in overfull if float(x) > 1.0]
all_vals = [float(x) for x in overfull]
print(f"Overfull hbox count (all): {len(all_vals)}; >1.0pt: {len(bad)}")
if bad:
    print("FAIL: Overfull hbox warnings > 1 pt found:", bad, file=sys.stderr)
    for line in log_text.splitlines():
        if "Overfull \\hbox" in line:
            print("  ", line, file=sys.stderr)
    sys.exit(1)
PY

echo "[4/4] Verifying all numbers against $MD_SOURCE..."
python3 check_numbers.py "$MD_SOURCE" "$TEX_OUT" "$PDF_OUT"

echo "Build and verification succeeded: $SCRIPT_DIR/$PDF_OUT ($PAGES pages)"
