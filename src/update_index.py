"""Incremental index update: add a new filing, or refresh a changed one, without re-embedding
the rest of the corpus.

Run:  python -m src.update_index data/raw/3M_2024_10K.pdf [--company 3M] [--dry-run]
      (--company can be left out when other filings with the same name prefix, e.g. "3M_",
       are already in the corpus)

How it works (all writes are atomic: temp file, then replace; the old files are kept as .bak)
 1. Build page records for the PDF with the same code as the full build (src.pages.page_records).
 2. Compare them with the stored pages of that filing by content_hash (sha256 of the page text):
      new page        -> embed and add
      changed page    -> remove its old vectors, embed and add
      unchanged page  -> skip (no embedding)
      page gone       -> remove its vectors (the new PDF is shorter)
 3. Removing: FAISS IndexFlatIP.remove_ids deletes rows and shifts the later rows up. The same
    rows are deleted from pieces.jsonl, so "line i of pieces.jsonl = vector i" stays true.
    That invariant is what Retriever relies on to map a vector back to its page.
 4. Adding: split only the new or changed pages into pieces (src.index.split_page), embed only
    those pieces, and append them to the index and to pieces.jsonl.
 5. BM25 needs nothing: it is rebuilt in memory from pages.jsonl each time Retriever starts.
    Restart app.py to pick up the update.

Cost: proportional to the changed pages, not the corpus. A ~150-page filing at the measured
2.4 pages/s is about a minute, versus about 18 minutes to rebuild all 2,555 pages.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from src import config
from src.index import split_page
from src.pages import page_records


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def write_atomic(path: Path, write) -> None:
    """Write to path.tmp, keep the old file as path.bak, then swap the new file in."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    write(tmp)
    if path.exists():
        shutil.copy2(path, path.with_suffix(path.suffix + ".bak"))
    os.replace(tmp, path)


def write_jsonl(records: list[dict]):
    def _w(tmp: Path) -> None:
        with tmp.open("w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return _w


def infer_company(pdf_id: str, pages: list[dict]) -> str:
    prefix = pdf_id.split("_")[0] + "_"
    known = {p["company"] for p in pages if p["pdf_id"].startswith(prefix)}
    if len(known) != 1:
        raise SystemExit(f"cannot infer the company for {pdf_id}; pass --company")
    return known.pop()


def update(pdf: Path, company: str | None, pages_path: Path, index_dir: Path,
           model: SentenceTransformer, dry_run: bool = False) -> dict:
    pages = read_jsonl(pages_path)
    pieces = read_jsonl(index_dir / "pieces.jsonl")
    index = faiss.read_index(str(index_dir / "dense.faiss"))
    assert index.ntotal == len(pieces), "index and pieces.jsonl are out of step"

    pdf_id = pdf.stem
    company = company or infer_company(pdf_id, pages)
    new_recs = list(page_records(pdf, company, model.tokenizer))
    old = {p["page_id"]: p for p in pages if p["pdf_id"] == pdf_id}
    new = {r["page_id"]: r for r in new_recs}

    added = [pid for pid in new if pid not in old]
    changed = [pid for pid in new if pid in old and old[pid]["content_hash"] != new[pid]["content_hash"]]
    removed = [pid for pid in old if pid not in new]
    unchanged = len(new) - len(added) - len(changed)
    stats = {"pdf": pdf_id, "company": company, "pages": len(new), "added": len(added),
             "changed": len(changed), "removed": len(removed), "unchanged": unchanged}
    if dry_run or not (added or changed or removed):
        return {**stats, "pieces_removed": 0, "pieces_added": 0, "embed_seconds": 0.0}

    # 1. remove vectors (and pieces) of changed or removed pages
    drop = set(changed) | set(removed)
    rows = np.array([i for i, p in enumerate(pieces) if p["page_id"] in drop], dtype="int64")
    if len(rows):
        index.remove_ids(faiss.IDSelectorBatch(rows))
    pieces = [p for p in pieces if p["page_id"] not in drop]

    # 2. embed only the new and changed pages, append
    todo = [new[pid] for pid in added + changed]
    new_pieces = [pc for rec in todo for pc in split_page(rec, model.tokenizer)]
    t = time.perf_counter()
    emb = model.encode([pc["text"] for pc in new_pieces], batch_size=32, normalize_embeddings=True,
                       convert_to_numpy=True, show_progress_bar=False).astype(np.float32)
    secs = time.perf_counter() - t
    index.add(emb)
    pieces += new_pieces
    assert index.ntotal == len(pieces)

    # 3. page records: keep other filings' order, put this filing's pages in page order
    others = [p for p in pages if p["pdf_id"] != pdf_id]
    pages_out = others + [new[pid] for pid in sorted(new)]

    write_atomic(index_dir / "dense.faiss", lambda tmp: faiss.write_index(index, str(tmp)))
    write_atomic(index_dir / "pieces.jsonl", write_jsonl(pieces))
    write_atomic(pages_path, write_jsonl(pages_out))
    return {**stats, "pieces_removed": int(len(rows)), "pieces_added": len(new_pieces),
            "embed_seconds": round(secs, 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf", nargs="+", type=Path, help="filing PDF(s) named like 3M_2024_10K.pdf")
    ap.add_argument("--company", help="company name, if it cannot be inferred from the file name")
    ap.add_argument("--dry-run", action="store_true", help="report what would change, write nothing")
    ap.add_argument("--pages", type=Path, default=config.PROCESSED_DIR / "pages.jsonl")
    ap.add_argument("--index-dir", type=Path, default=config.INDEX_DIR)
    a = ap.parse_args()
    model = SentenceTransformer(config.EMBED_MODEL, device="cpu")
    for pdf in a.pdf:
        print(json.dumps(update(pdf, a.company, a.pages, a.index_dir, model, a.dry_run)), flush=True)


if __name__ == "__main__":
    main()
