"""Page retrievers: BM25 (keyword), dense small-to-big (meaning), hybrid RRF fusion,
each optionally restricted by a metadata filter read from the question.

All return a ranked list of (page_id, score). Records stay one per page.

  bm25    BM25 over the full raw text of each page. Catches exact line items and terms
          ("purchases of property, plant and equipment") that embeddings can blur.
  dense   bge-small over page pieces; a page scores as its best piece (max pooling),
          the "small-to-big" / parent-document pattern.
  hybrid  Reciprocal rank fusion: score(page) = sum over retrievers of 1 / (RRF_K + rank).
          Uses ranks, not raw scores, because BM25 scores (unbounded) and cosine
          similarities (-1..1) are on different scales and cannot be added directly.
  +meta   Metadata filter ("self-query"): if the question names a company, search only that
          company's filings; if it names a year (and quarter), narrow to filings of the
          latest year mentioned, when such filings exist. FAISS stores vectors only, so the
          filter maps filings -> piece row ids and passes them to FAISS as an ID selector.

Method names: "bm25", "dense", "hybrid", and the same with "+meta", e.g. "hybrid+meta".
"""
from __future__ import annotations

import json
import re

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from src import config

STOP = set("""a an and are as at be by for from has have in is it its of on or that the
this to was were what which with how does do did if then than""".split())


def bm25_tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP]


def normalize_query(q: str) -> str:
    """'FY2022' / 'FY 2022' -> '2022', so the year matches the page headers and text."""
    return re.sub(r"\bFY\s?'?(\d{4})\b", r"\1", q, flags=re.I)


def company_aliases(company: str) -> list[str]:
    """'Lockheed Martin' -> ['lockheed martin', 'lockheed']; 'AES Corporation' -> [..., 'aes']."""
    name = company.lower()
    first = name.split()[0]
    return [name] + ([first] if len(first) >= 3 and first not in {"american"} else [])


def parse_query(q: str, companies: list[str]) -> tuple[set[str], int | None, int | None]:
    """Return (companies named, latest year named, quarter named) from the question."""
    low = normalize_query(q).lower()
    named = {c for c in companies
             if any(re.search(rf"\b{re.escape(a)}\b", low) for a in company_aliases(c))}
    years = [int(y) for y in re.findall(r"\b(20\d{2})\b", low)]
    quarter = re.search(r"\bq([1-4])\b", low)
    return named, (max(years) if years else None), (int(quarter.group(1)) if quarter else None)


class Retriever:
    def __init__(self) -> None:
        self.pages = [json.loads(l) for l in (config.PROCESSED_DIR / "pages.jsonl").open(encoding="utf-8")]
        self.page_ids = [p["page_id"] for p in self.pages]
        self.bm25 = BM25Okapi([bm25_tokens(p["header"] + " " + p["text"]) for p in self.pages])
        self.pieces = [json.loads(l) for l in (config.INDEX_DIR / "pieces.jsonl").open(encoding="utf-8")]
        self.index = faiss.read_index(str(config.INDEX_DIR / "dense.faiss"))
        self.model = SentenceTransformer(config.EMBED_MODEL, device="cpu")
        # Filing metadata, for the filter.
        self.filings = {}  # pdf_id -> (company, fiscal_period)
        for p in self.pages:
            self.filings[p["pdf_id"]] = (p["company"], p["fiscal_period"])
        self.companies = sorted({c for c, _ in self.filings.values()})

    # ---- metadata filter -------------------------------------------------------------
    def allowed_filings(self, query: str) -> set[str] | None:
        """None = no filter (the question names no known company)."""
        named, year, quarter = parse_query(query, self.companies)
        if not named:
            return None
        cands = {f for f, (c, _) in self.filings.items() if c in named}
        if year:
            want = f"{year}Q{quarter}" if quarter else str(year)
            narrowed = {f for f in cands if self.filings[f][1].startswith(want)}
            if narrowed:
                cands = narrowed
        return cands

    # ---- retrievers -------------------------------------------------------------------
    def search_bm25(self, query: str, k: int, allowed: set[str] | None = None):
        scores = self.bm25.get_scores(bm25_tokens(normalize_query(query)))
        if allowed is not None:
            mask = np.array([p["pdf_id"] in allowed for p in self.pages])
            scores = np.where(mask, scores, -np.inf)
        top = np.argsort(-scores)[:k]
        return [(self.page_ids[i], float(scores[i])) for i in top if np.isfinite(scores[i])]

    def search_dense(self, query: str, k: int, allowed: set[str] | None = None):
        q = self.model.encode([config.QUERY_INSTRUCTION + normalize_query(query)],
                              normalize_embeddings=True).astype("float32")
        params = None
        if allowed is not None:
            rows = np.array([i for i, p in enumerate(self.pieces)
                             if p["page_id"].split("#")[0] in allowed], dtype="int64")
            params = faiss.SearchParameters(sel=faiss.IDSelectorBatch(rows))
        sims, idx = self.index.search(q, config.DENSE_TOP_PIECES, params=params)
        best: dict[str, float] = {}
        for s, i in zip(sims[0], idx[0]):  # sorted best-first, so first hit per page = its max
            if i < 0:
                continue
            pid = self.pieces[i]["page_id"]
            if pid not in best:
                best[pid] = float(s)
        return sorted(best.items(), key=lambda x: -x[1])[:k]

    def search_hybrid(self, query: str, k: int, allowed: set[str] | None = None, depth: int = 100):
        fused: dict[str, float] = {}
        for ranked in (self.search_bm25(query, depth, allowed), self.search_dense(query, depth, allowed)):
            for rank, (pid, _) in enumerate(ranked, start=1):
                fused[pid] = fused.get(pid, 0.0) + 1.0 / (config.RRF_K + rank)
        return sorted(fused.items(), key=lambda x: -x[1])[:k]

    def search(self, method: str, query: str, k: int):
        base, _, flag = method.partition("+")
        allowed = self.allowed_filings(query) if flag == "meta" else None
        fn = {"bm25": self.search_bm25, "dense": self.search_dense, "hybrid": self.search_hybrid}[base]
        return fn(query, k, allowed)
