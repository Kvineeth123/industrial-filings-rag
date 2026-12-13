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

  +exp   Metric expansion (src/metrics.py): add the statement and line-item terms behind any
          metric the question names, to both queries.  +xb: to the BM25 query only.
  +rr    Re-rank the first stage's top RERANK_DEPTH pages with a small cross-encoder
         (MiniLM-L6); +rrb with a larger one (bge-reranker-base). See Retriever.rerank.

Method names: base ("bm25", "dense", "hybrid") plus flags, e.g. "hybrid+meta+xb".
"""
from __future__ import annotations

import json
import re

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from src import config
from src.metrics import expand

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
        self.pieces_by_page: dict[str, list[dict]] = {}
        for p in self.pieces:
            self.pieces_by_page.setdefault(p["page_id"], []).append(p)
        self._rerankers = {}  # loaded on first use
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
    def search_bm25(self, query: str, k: int, allowed: set[str] | None = None, extra: str = ""):
        scores = self.bm25.get_scores(bm25_tokens(normalize_query(query) + " " + extra))
        if allowed is not None:
            mask = np.array([p["pdf_id"] in allowed for p in self.pages])
            scores = np.where(mask, scores, -np.inf)
        top = np.argsort(-scores)[:k]
        return [(self.page_ids[i], float(scores[i])) for i in top if np.isfinite(scores[i])]

    def search_dense(self, query: str, k: int, allowed: set[str] | None = None, extra: str = ""):
        q = self.model.encode([config.QUERY_INSTRUCTION + normalize_query(query) + " " + extra],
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

    def search_hybrid(self, query: str, k: int, allowed: set[str] | None = None,
                      bm25_extra: str = "", dense_extra: str = "", depth: int = 100):
        fused: dict[str, float] = {}
        for ranked in (self.search_bm25(query, depth, allowed, bm25_extra),
                       self.search_dense(query, depth, allowed, dense_extra)):
            for rank, (pid, _) in enumerate(ranked, start=1):
                fused[pid] = fused.get(pid, 0.0) + 1.0 / (config.RRF_K + rank)
        return sorted(fused.items(), key=lambda x: -x[1])[:k]

    # ---- re-ranking ---------------------------------------------------------------------
    def rerank(self, query: str, cands: list[tuple[str, float]], k: int, flag: str):
        """Second stage: a cross-encoder reads (question, piece) pairs together and scores
        relevance; a page scores as its best piece, as in dense search. Unlike the bi-encoder,
        which embeds question and piece separately, the cross-encoder sees both at once, so it
        is more accurate but too slow to run over all 6,151 pieces: it only re-orders the
        first stage's top RERANK_DEPTH pages."""
        if flag not in self._rerankers:
            from sentence_transformers import CrossEncoder
            self._rerankers[flag] = CrossEncoder(config.RERANK_MODELS[flag], device="cpu",
                                                 max_length=512)
        ce = self._rerankers[flag]
        q = normalize_query(query)
        pairs, owner = [], []
        for pid, _ in cands:
            for piece in self.pieces_by_page.get(pid, []):
                pairs.append((q, piece["text"]))
                owner.append(pid)
        scores = ce.predict(pairs, batch_size=16, show_progress_bar=False)
        best: dict[str, float] = {}
        for pid, s in zip(owner, scores):
            best[pid] = max(best.get(pid, float("-inf")), float(s))
        return sorted(best.items(), key=lambda x: -x[1])[:k]

    def search(self, method: str, query: str, k: int):
        """method = base + optional flags, e.g. "hybrid+meta+xb".
        meta: metadata filter.  exp: metric expansion on both queries.  xb: on BM25 only.
        rr / rrb: re-rank the top RERANK_DEPTH pages with the small / base cross-encoder."""
        base, *flags = method.split("+")
        rr = next((f for f in flags if f in config.RERANK_MODELS), None)
        depth = max(k, config.RERANK_DEPTH) if rr else k
        allowed = self.allowed_filings(query) if "meta" in flags else None
        terms = expand(query) if ("exp" in flags or "xb" in flags) else ""
        bm25_extra = terms
        dense_extra = terms if "exp" in flags else ""
        if base == "bm25":
            res = self.search_bm25(query, depth, allowed, bm25_extra)
        elif base == "dense":
            res = self.search_dense(query, depth, allowed, dense_extra)
        else:
            res = self.search_hybrid(query, depth, allowed, bm25_extra, dense_extra)
        if rr:
            # Pages the re-ranker saw come first, in its order; any deeper pages keep their
            # first-stage order after them, so Recall@10+ stays comparable.
            head = self.rerank(query, res[:config.RERANK_DEPTH], config.RERANK_DEPTH, rr)
            seen = {p for p, _ in head}
            res = head + [x for x in res if x[0] not in seen]
        return res[:k]
