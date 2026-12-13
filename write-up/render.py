"""Render write-up/writeup.md to write-up/writeup.html (11pt, A4) for printing to PDF."""
from pathlib import Path
from markdown_it import MarkdownIt

HERE = Path(__file__).parent
CSS = """
@page { size: A4; margin: 1.3cm 1.4cm; }
body { font-family: Calibri, Arial, sans-serif; font-size: 11pt; line-height: 1.15; color: #111; }
h1 { font-size: 15pt; margin: 0 0 2pt; }
h2 { font-size: 12.5pt; margin: 7pt 0 2pt; border-bottom: 1px solid #bbb; }
p { margin: 3pt 0; }
ul, ol { margin: 2pt 0; padding-left: 16pt; }
li p { margin: 1pt 0; }
table { border-collapse: collapse; width: 100%; margin: 3pt 0; font-size: 11pt; }
th, td { border: 1px solid #999; padding: 1.5pt 3pt; vertical-align: top; text-align: left; }
th { background: #eee; }
code { font-family: Consolas, monospace; font-size: 11pt; }
a { color: #0645ad; text-decoration: none; }
"""
md = MarkdownIt("commonmark").enable("table")
body = md.render((HERE / "writeup.md").read_text(encoding="utf-8"))
html = f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Track D write-up</title><style>{CSS}</style></head><body>{body}</body></html>"
(HERE / "writeup.html").write_text(html, encoding="utf-8")
print("ok")
