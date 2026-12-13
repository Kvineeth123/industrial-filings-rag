"""Build the dense (small-to-big) index over page pieces.

Run:  python -m src.index
Reads data/processed/pages.jsonl; writes data/index/pieces.jsonl, data/index/dense.faiss.

Piece record fields
  piece_id   "3M_2018_10K#p0059#s01": page_id plus piece number
  page_id    page the piece belongs to; search results collapse back to this
  text       header + a <=400-token window of the page text (64 tokens overlap)
  n_tokens   window length in bge-small tokens

Why pieces: median page = 704 tokens and 72% of pages (1,852 of 2,555) exceed bge-small's 512-token limit,
so embedding whole pages would silently drop their second half. Pieces cover every token.
"""
from __future__ import annotations

import json
import time

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from src import config


def split_page(page: dict, tok) -> list[dict]:
    text = page["text"]
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
    offs = enc["offset_mapping"]
    if not offs:  # page with no text layer: the header alone still identifies it
        return [{"piece_id": f"{page['page_id']}#s00", "page_id": page["page_id"],
                 "text": page["header"], "n_tokens": 0}]
    size, step = config.PIECE_TOKENS, config.PIECE_TOKENS - config.PIECE_OVERLAP
    pieces = []
    for i, start in enumerate(range(0, len(offs), step)):
        end = min(start + size, len(offs))
        body = text[offs[start][0]:offs[end - 1][1]]
        pieces.append({"piece_id": f"{page['page_id']}#s{i:02d}", "page_id": page["page_id"],
                       "text": f"{page['header']}\n{body}", "n_tokens": end - start})
        if end == len(offs):
            break
    return pieces


def main() -> None:
    pages = [json.loads(l) for l in (config.PROCESSED_DIR / "pages.jsonl").open(encoding="utf-8")]
    model = SentenceTransformer(config.EMBED_MODEL, device="cpu")
    pieces = [p for page in pages for p in split_page(page, model.tokenizer)]
    print(f"{len(pages)} pages -> {len(pieces)} pieces "
          f"({len(pieces) / len(pages):.2f} per page)", flush=True)

    t = time.perf_counter()
    emb = model.encode([p["text"] for p in pieces], batch_size=32, normalize_embeddings=True,
                       show_progress_bar=True, convert_to_numpy=True).astype(np.float32)
    secs = time.perf_counter() - t
    # Normalized vectors: inner product = cosine similarity. Flat = exact search, no
    # approximation; at ~6k vectors a query scans them all in about a millisecond.
    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb)

    config.INDEX_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(config.INDEX_DIR / "dense.faiss"))
    with (config.INDEX_DIR / "pieces.jsonl").open("w", encoding="utf-8") as f:
        for p in pieces:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"embedded {len(pieces)} pieces in {secs / 60:.1f} min "
          f"({len(pieces) / secs:.1f} pieces/s); index dim={emb.shape[1]}")


if __name__ == "__main__":
    main()
