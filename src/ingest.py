"""Ingestion: PDFs -> cleaned text blocks -> chunks (two strategies) -> JSONL.

Run:  python -m src.ingest
Writes data/processed/chunks_fixed.jsonl and data/processed/chunks_struct.jsonl.
Each PDF is processed on its own: font sizes, running headers and chunks never mix filings.

Chunk record fields
  chunk_id    "3M_2018_10K#fixed-00012": stable ID the LLM cites in answers
  doc_name    filing the chunk comes from, e.g. "3M_2018_10K" (matches FinanceBench doc_name)
  method      "fixed" or "struct": which chunker produced it
  text        the chunk text; struct chunks start with their heading path
  section     heading path, e.g. "PART II > Item 8. Financial Statements"
  page_start  first PDF page (1-based) the chunk covers, for citations
  page_end    last PDF page the chunk covers
  n_tokens    length in embedding-model tokens (must stay < 512 for bge-small)
"""
from __future__ import annotations

import bisect
import json
import re
from collections import Counter
from dataclasses import dataclass

import pymupdf as fitz  # PyMuPDF (the old "fitz" import name is deprecated)
from transformers import AutoTokenizer

from src import config

PAGE_NUM_RE = re.compile(r"^\s*(\d{1,2}-\d{1,3}|\d{1,4}|[ivxlc]+)\s*$", re.I)


@dataclass
class Block:
    page: int          # 1-based PDF page number
    text: str
    size: float        # largest font size in the block
    bold: bool
    is_heading: bool = False
    level: int = 0     # 1 = biggest heading size


def extract_blocks(pdf_path) -> list[Block]:
    """Read every text block with its font size; images are skipped."""
    blocks: list[Block] = []
    with fitz.open(pdf_path) as doc:
        for pno, page in enumerate(doc, start=1):
            for b in page.get_text("dict")["blocks"]:
                if b.get("type") != 0:
                    continue
                spans = [s for line in b["lines"] for s in line["spans"] if s["text"].strip()]
                if not spans:
                    continue
                text = " ".join(
                    " ".join(s["text"] for s in line["spans"]).strip() for line in b["lines"]
                )
                text = re.sub(r"\s+", " ", text).strip()
                blocks.append(Block(
                    page=pno,
                    text=text,
                    size=round(max(s["size"] for s in spans), 1),
                    bold=all(s["flags"] & 16 for s in spans),  # bit 16 = bold in PyMuPDF
                ))
    return blocks


def drop_running_headers(blocks: list[Block], n_pages: int) -> list[Block]:
    """Remove page numbers and running headers/footers that repeat on many pages.
    They add no meaning and would pollute keyword (BM25) matches."""
    norm = lambda t: re.sub(r"\d+", "#", t.lower())
    pages_per_text = Counter()
    for t, p in {(norm(b.text), b.page) for b in blocks if len(b.text) < 80}:
        pages_per_text[t] += 1
    repeated = {t for t, c in pages_per_text.items() if c > max(5, 0.05 * n_pages)}
    return [b for b in blocks if not PAGE_NUM_RE.match(b.text) and norm(b.text) not in repeated]


def mark_headings(blocks: list[Block]) -> float:
    """A heading = a short block in a font clearly bigger than body text.
    Body size = the font size that carries the most characters."""
    chars_by_size = Counter()
    for b in blocks:
        chars_by_size[b.size] += len(b.text)
    body = chars_by_size.most_common(1)[0][0]
    for b in blocks:
        b.is_heading = (len(b.text) < 120 and (b.size >= body + 1.0 or (b.bold and b.size >= body))
                        and not b.text.endswith("."))
    sizes = sorted({b.size for b in blocks if b.is_heading}, reverse=True)
    for b in blocks:
        if b.is_heading:
            b.level = sizes.index(b.size) + 1
    return body


def chunk_fixed(blocks: list[Block], tok) -> list[dict]:
    """Baseline: slide a fixed token window over the whole text, ignoring structure."""
    parts, page_starts, pages, pos = [], [], [], 0
    for b in blocks:
        page_starts.append(pos)
        pages.append(b.page)
        parts.append(b.text)
        pos += len(b.text) + 1  # +1 for the joining newline
    full = "\n".join(parts)
    enc = tok(full, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
    offs = enc["offset_mapping"]
    size, step = config.FIXED_CHUNK_TOKENS, config.FIXED_CHUNK_TOKENS - config.FIXED_OVERLAP_TOKENS
    page_of = lambda char: pages[bisect.bisect_right(page_starts, char) - 1]
    chunks = []
    for i, start in enumerate(range(0, len(offs), step)):
        end = min(start + size, len(offs))
        c0, c1 = offs[start][0], offs[end - 1][1]
        chunks.append({
            "chunk_id": f"fixed-{i:05d}", "method": "fixed", "text": full[c0:c1],
            "section": "", "page_start": page_of(c0), "page_end": page_of(c1 - 1),
            "n_tokens": end - start,
        })
        if end == len(offs):
            break
    return chunks


def chunk_struct(blocks: list[Block], tok) -> list[dict]:
    """Structure-aware: chunks never cross a heading, never split a text block
    (so a table row or a numbered step stays whole), and every chunk carries
    its heading path so context lost at the boundary is restated."""
    n_tok = lambda t: len(tok(t, add_special_tokens=False, verbose=False)["input_ids"])
    chunks, stack, buf = [], [], []  # stack: [(level, heading text)]

    def flush():
        if not buf:
            return
        section = " > ".join(h for _, h in stack)
        body = "\n".join(b.text for b in buf)
        text = f"{section}\n{body}" if section else body
        chunks.append({
            "chunk_id": f"struct-{len(chunks):05d}", "method": "struct", "text": text,
            "section": section, "page_start": buf[0].page, "page_end": buf[-1].page,
            "n_tokens": n_tok(text),
        })
        buf.clear()

    for b in blocks:
        if b.is_heading:
            flush()
            while stack and stack[-1][0] >= b.level:
                stack.pop()
            stack.append((b.level, b.text))
            continue
        header_tokens = n_tok(" > ".join(h for _, h in stack))
        budget = config.STRUCT_MAX_TOKENS - header_tokens
        if buf and n_tok("\n".join(x.text for x in buf + [b])) > budget:
            flush()
        if n_tok(b.text) > budget:  # one oversized block: split it on sentences
            sentences, piece = re.split(r"(?<=[.;:])\s+", b.text), ""
            for s in sentences:
                if piece and n_tok(piece + " " + s) > budget:
                    buf.append(Block(b.page, piece, b.size, b.bold)); flush(); piece = s
                else:
                    piece = f"{piece} {s}".strip()
            if piece:
                buf.append(Block(b.page, piece, b.size, b.bold))
            continue
        buf.append(b)
    flush()
    return chunks


def main() -> None:
    names = (config.EVAL_DIR / "docs.txt").read_text(encoding="utf-8").split()
    missing = [n for n in names if not (config.RAW_DIR / f"{n}.pdf").exists()]
    if missing:
        raise SystemExit(f"Missing PDFs {missing}. Run: python -m src.download")
    tok = AutoTokenizer.from_pretrained(config.EMBED_MODEL)
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    all_chunks = {"fixed": [], "struct": []}
    for name in names:
        pdf = config.RAW_DIR / f"{name}.pdf"
        with fitz.open(pdf) as d:
            n_pages = d.page_count
        blocks = drop_running_headers(extract_blocks(pdf), n_pages)
        body = mark_headings(blocks)
        for method, fn in [("fixed", chunk_fixed), ("struct", chunk_struct)]:
            for c in fn(blocks, tok):
                c["chunk_id"] = f"{name}#{c['chunk_id']}"
                c["doc_name"] = name
                all_chunks[method].append(c)
        print(f"{name}: pages={n_pages} blocks={len(blocks)} body_font={body} "
              f"headings={sum(b.is_heading for b in blocks)}")
    for method, chunks in all_chunks.items():
        out = config.PROCESSED_DIR / f"chunks_{method}.jsonl"
        with out.open("w", encoding="utf-8") as f:
            for c in chunks:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
        lens = sorted(c["n_tokens"] for c in chunks)
        print(f"{method}: {len(chunks)} chunks, tokens median {lens[len(lens)//2]}, "
              f"max {lens[-1]} -> {out.name}")


if __name__ == "__main__":
    main()
