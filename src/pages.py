"""Page-level records: one record per PDF page (the unit FinanceBench marks evidence in).

Run:  python -m src.pages
Writes data/processed/pages.jsonl. Summaries are added later by src.summarize.

Page record fields
  page_id        "3M_2018_10K#p0059": unique per page and stable across runs (cited in answers)
  pdf_id         "3M_2018_10K": unique per PDF; groups a filing's pages
  pdf_file       "3M_2018_10K.pdf": source file name
  pdf_sha256     hash of the PDF bytes: detects a new version of a file with the same name
  page_index     0-based page index; FinanceBench evidence_page_num uses this (verified 43/43)
  page_number    page_index + 1, for humans and citations
  company        "3M" (from the FinanceBench question set)
  doc_type       "10K" / "10Q" / "8K" / "EARNINGS"
  fiscal_period  "2018" or "2023Q2"
  header         "3M | 10K | 2018 | page 60": context a bare table page lacks
  text           page text extracted by PyMuPDF (used for BM25 and as answer context)
  n_tokens       length of text in bge-small tokens (72% of pages exceed its 512 limit)
  has_table      True when the page looks like a financial table (numeric-density heuristic)
  low_text       True when the page has under 50 characters of text (likely a scanned image)
  content_hash   sha256 of text: re-summarize and re-embed only pages whose text changed
"""
from __future__ import annotations

import hashlib
import json
import re

import pymupdf
from transformers import AutoTokenizer

from src import config

NUM_TOKEN = re.compile(r"^\(?\$?-?[\d,]+(\.\d+)?\)?%?$")


def parse_doc_name(name: str) -> tuple[str, str]:
    """'AMCOR_2023Q2_10Q' -> ('10Q', '2023Q2'); 'AMCOR_2022_8K_dated-2022-07-01' -> ('8K', '2022')."""
    period = re.search(r"_(\d{4}(?:Q\d)?)_", name + "_").group(1)
    doc_type = re.search(r"_(10K|10Q|8K|EARNINGS)", name).group(1)
    return doc_type, period


def numeric_ratio(text: str) -> float:
    """Share of whitespace-separated tokens that are numbers like 1,577 or (370) or 5.1%."""
    toks = text.split()
    return sum(bool(NUM_TOKEN.match(t)) for t in toks) / len(toks) if toks else 0.0


def page_records(pdf, company: str, tok):
    """Yield one page record per page of `pdf` (a Path named like 3M_2018_10K.pdf).
    Shared by the full build (main) and the incremental update (src.update_index)."""
    name = pdf.stem
    pdf_sha = hashlib.sha256(pdf.read_bytes()).hexdigest()
    doc_type, period = parse_doc_name(name)
    with pymupdf.open(pdf) as doc:
        for i, page in enumerate(doc):
            text = page.get_text().strip()
            yield {
                "page_id": f"{name}#p{i:04d}",
                "pdf_id": name,
                "pdf_file": pdf.name,
                "pdf_sha256": pdf_sha,
                "page_index": i,
                "page_number": i + 1,
                "company": company,
                "doc_type": doc_type,
                "fiscal_period": period,
                "header": f"{company} | {doc_type} | {period} | page {i + 1}",
                "text": text,
                "n_tokens": len(tok(text, add_special_tokens=False, verbose=False)["input_ids"]),
                "has_table": numeric_ratio(text) >= config.TABLE_NUMERIC_RATIO,
                "low_text": len(text) < 50,
                "content_hash": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            }


def main() -> None:
    names = (config.EVAL_DIR / "docs.txt").read_text(encoding="utf-8").split()
    company_of = {}
    for line in (config.EVAL_DIR / "questions.jsonl").read_text(encoding="utf-8").splitlines():
        q = json.loads(line)
        company_of[q["doc_name"]] = q["company"]
    tok = AutoTokenizer.from_pretrained(config.EMBED_MODEL)
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out = config.PROCESSED_DIR / "pages.jsonl"
    n_pages = n_table = n_low = 0
    with out.open("w", encoding="utf-8") as f:
        for name in names:
            for rec in page_records(config.RAW_DIR / f"{name}.pdf", company_of[name], tok):
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_pages += 1
                n_table += rec["has_table"]
                n_low += rec["low_text"]
    print(f"{n_pages} pages from {len(names)} PDFs -> {out.name}; "
          f"table-like pages {n_table}, low-text pages {n_low}")


if __name__ == "__main__":
    main()
