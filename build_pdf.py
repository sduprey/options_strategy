"""Build a methodology PDF from a markdown source using headless Chrome.

Usage:
    python3 build_pdf.py                                # both default docs
    python3 build_pdf.py methodology_covered_call.md    # one specific file

Pipeline: markdown -> HTML (python-markdown with tables/fenced_code) -> Chrome --print-to-pdf -> PDF
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import markdown

ROOT = Path(__file__).parent
DEFAULT_DOCS = [
    ROOT / "methodology_covered_call.md",
    ROOT / "methodology_covered_put.md",
    ROOT / "methodology_short_straddle.md",
]

CHROME_PATH = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

CSS = """
@page { size: A4; margin: 18mm 16mm; }
html { font-size: 10.5pt; }
body {
  font-family: -apple-system, "Helvetica Neue", Arial, sans-serif;
  color: #1a1a1a; line-height: 1.45; max-width: 100%;
}
h1 { font-size: 1.9em; border-bottom: 2px solid #444; padding-bottom: 4px; margin-top: 0; }
h2 { font-size: 1.35em; border-bottom: 1px solid #bbb; padding-bottom: 3px; margin-top: 1.4em; }
h3 { font-size: 1.1em; margin-top: 1.1em; }
p, li { margin: 0.35em 0; }
code {
  font-family: "SF Mono", "Menlo", monospace; font-size: 0.92em;
  background: #f4f4f4; padding: 1px 4px; border-radius: 3px;
}
pre {
  background: #f4f4f4; padding: 9px 11px; border-radius: 4px;
  overflow-x: auto; font-size: 0.9em; line-height: 1.35;
}
pre code { background: transparent; padding: 0; }
table {
  border-collapse: collapse; margin: 0.7em 0; font-size: 0.88em;
  page-break-inside: avoid;
}
th, td { border: 1px solid #ccc; padding: 4px 8px; text-align: right; }
th { background: #eee; font-weight: 600; }
td:first-child, th:first-child { text-align: left; }
strong { color: #000; }
blockquote { border-left: 3px solid #bbb; margin: 0.5em 0; padding: 0.1em 0.9em; color: #555; }
hr { border: none; border-top: 1px solid #ccc; margin: 1.2em 0; }
h2, h3 { page-break-after: avoid; }
"""

HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>BTC Covered Call — Methodology</title>
<style>{css}</style>
</head>
<body>
{body}
</body>
</html>
"""


def build_one(md_path: Path) -> None:
    if not md_path.exists():
        print(f"  (skip — missing {md_path.name})")
        return
    if not Path(CHROME_PATH).exists():
        raise SystemExit(f"Chrome not found at {CHROME_PATH}")

    pdf_path = md_path.with_suffix(".pdf")
    md_text = md_path.read_text()
    html_body = markdown.markdown(md_text, extensions=["tables", "fenced_code", "sane_lists"])
    html_doc = HTML_TEMPLATE.format(css=CSS, body=html_body)

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        html_path = tdp / "methodology.html"
        out_pdf = tdp / "out.pdf"
        html_path.write_text(html_doc)

        cmd = [
            CHROME_PATH,
            "--headless=new",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--print-to-pdf={out_pdf}",
            html_path.as_uri(),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if not out_pdf.exists():
            print("STDOUT:", result.stdout)
            print("STDERR:", result.stderr)
            raise SystemExit("Chrome did not produce a PDF")
        shutil.move(str(out_pdf), pdf_path)

    print(f"  -> {pdf_path} ({pdf_path.stat().st_size//1024} KB)")


def main():
    targets = [Path(arg) for arg in sys.argv[1:]] if len(sys.argv) > 1 else DEFAULT_DOCS
    for md in targets:
        build_one(md if md.is_absolute() else (ROOT / md))


if __name__ == "__main__":
    main()
