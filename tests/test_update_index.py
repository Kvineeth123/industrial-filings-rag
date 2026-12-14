"""Check src.update_index on a temporary copy of the index (the real index is never touched).

Run:  python -m tests.test_update_index        (needs data/ built: src.pages, src.index)

1. Remove a whole filing from the copy, then add it back with update(): every re-added vector
   must equal the original vector of the same piece, and nothing else may change.
2. Run update() again on the same PDF: nothing to do, nothing re-embedded.
3. Corrupt the stored content_hash of two pages of another filing (as if their text had
   changed): update() must re-embed exactly those pages.
4. Search the updated copy and the original: the top-5 pages must be identical.
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from src import config
from src.update_index import read_jsonl, update, write_jsonl

NEW_FILING = "AMCOR_2023Q4_EARNINGS"   # small (14 pages): the "new" filing in test 1
CHANGED_FILING = "3M_2018_10K"         # test 3 marks two of its pages as changed


def vectors_by_piece(index_dir: Path) -> dict[str, np.ndarray]:
    idx = faiss.read_index(str(index_dir / "dense.faiss"))
    vecs = idx.reconstruct_n(0, idx.ntotal)
    return {p["piece_id"]: vecs[i] for i, p in enumerate(read_jsonl(index_dir / "pieces.jsonl"))}


def main() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="update_index_test_"))
    try:
        pages_path, index_dir = tmp / "pages.jsonl", tmp / "index"
        index_dir.mkdir()
        shutil.copy2(config.PROCESSED_DIR / "pages.jsonl", pages_path)
        for f in ("dense.faiss", "pieces.jsonl"):
            shutil.copy2(config.INDEX_DIR / f, index_dir / f)
        original = vectors_by_piece(config.INDEX_DIR)
        model = SentenceTransformer(config.EMBED_MODEL, device="cpu")

        # --- 1. remove NEW_FILING from the copy, then add it back
        pieces = read_jsonl(index_dir / "pieces.jsonl")
        rows = np.array([i for i, p in enumerate(pieces) if p["page_id"].startswith(NEW_FILING + "#")],
                        dtype="int64")
        idx = faiss.read_index(str(index_dir / "dense.faiss"))
        idx.remove_ids(faiss.IDSelectorBatch(rows))
        faiss.write_index(idx, str(index_dir / "dense.faiss"))
        write_jsonl([p for i, p in enumerate(pieces) if i not in set(rows)])(index_dir / "pieces.jsonl")
        write_jsonl([p for p in read_jsonl(pages_path) if p["pdf_id"] != NEW_FILING])(pages_path)

        t = time.perf_counter()
        s1 = update(config.RAW_DIR / f"{NEW_FILING}.pdf", None, pages_path, index_dir, model)
        print("1 add filing:", s1, f"total {time.perf_counter() - t:.1f}s")
        assert s1["added"] == s1["pages"] and s1["changed"] == s1["removed"] == 0
        assert s1["pieces_added"] == len(rows)
        after = vectors_by_piece(index_dir)
        assert after.keys() == original.keys(), "piece ids differ from the full build"
        worst = min(float(np.dot(after[k], original[k])) for k in after)
        print(f"  min cosine(re-added, original) over all pieces = {worst:.6f}")
        assert worst > 0.9999

        # --- 2. same PDF again: nothing to do
        s2 = update(config.RAW_DIR / f"{NEW_FILING}.pdf", None, pages_path, index_dir, model)
        print("2 no change: ", s2)
        assert s2["unchanged"] == s2["pages"] and s2["pieces_added"] == 0

        # --- 3. two pages of CHANGED_FILING look changed (stale hash) -> only they are re-embedded
        pages = read_jsonl(pages_path)
        stale = [f"{CHANGED_FILING}#p0059", f"{CHANGED_FILING}#p0060"]
        for p in pages:
            if p["page_id"] in stale:
                p["content_hash"] = "stale"
        write_jsonl(pages)(pages_path)
        s3 = update(config.RAW_DIR / f"{CHANGED_FILING}.pdf", None, pages_path, index_dir, model)
        print("3 two changed:", s3)
        assert s3["changed"] == 2 and s3["added"] == s3["removed"] == 0
        assert s3["pieces_removed"] == s3["pieces_added"]
        after = vectors_by_piece(index_dir)
        assert after.keys() == original.keys()
        assert min(float(np.dot(after[k], original[k])) for k in after) > 0.9999

        # --- 4. retrieval on the updated copy equals retrieval on the original
        from src.retrieve import Retriever
        q = "What is Amcor's adjusted EBITDA for FY2023?"
        r_orig = Retriever()
        config.PROCESSED_DIR, config.INDEX_DIR = tmp, index_dir  # Retriever reads these paths
        r_copy = Retriever()
        top_o = [p for p, _ in r_orig.search("dense+meta", q, 5)]
        top_c = [p for p, _ in r_copy.search("dense+meta", q, 5)]
        print("4 search:", top_c)
        assert top_o == top_c
        print("ALL CHECKS PASSED")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
