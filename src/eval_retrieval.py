"""Retrieval evaluation against FinanceBench evidence pages.

Run:  python -m src.eval_retrieval --split dev     (tuning)
      python -m src.eval_retrieval --split test    (reported numbers)
Writes results/retrieval_<split>.json (summary + per-question ranks for error analysis).

Metrics, per question, then averaged over questions (k = 1, 3, 5, 10):
  Recall@k     share of the question's evidence pages that appear in the top k
  Precision@k  share of the top k that are evidence pages (max is evidence/k, e.g. 0.2 at
               k=5 for a one-page question, so read it next to recall)
  Hit@k        1 if at least one evidence page is in the top k
  MRR          1 / rank of the first evidence page (0 if not in the top 100)
  DocAcc@5     share of the top 5 pages that come from the right filing (catches
               "right statement, wrong year" errors across a company's filings)
"""
from __future__ import annotations

import argparse
import json

from src import config
from src.retrieve import Retriever

METHODS = ["bm25", "dense", "hybrid", "bm25+meta", "dense+meta", "hybrid+meta",
           "bm25+meta+xb", "dense+meta+exp", "hybrid+meta+xb", "hybrid+meta+exp"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    split = ap.parse_args().split
    qs = [json.loads(l) for l in (config.EVAL_DIR / "questions.jsonl").open(encoding="utf-8")]
    qs = [q for q in qs if split == "all" or q["split"] == split]
    r = Retriever()
    ks = config.EVAL_KS
    summary, per_q = {}, []
    for m in METHODS:
        agg = {f"{name}@{k}": 0.0 for k in ks for name in ("recall", "precision", "hit")}
        agg.update({"mrr": 0.0, "docacc@5": 0.0})
        for q in qs:
            rel = {f"{q['doc_name']}#p{p:04d}" for p in q["evidence_pages"]}
            ranked = [pid for pid, _ in r.search(m, q["question"], 100)]
            for k in ks:
                got = len(rel & set(ranked[:k]))
                agg[f"recall@{k}"] += got / len(rel)
                agg[f"precision@{k}"] += got / k
                agg[f"hit@{k}"] += float(got > 0)
            first = next((i for i, pid in enumerate(ranked, 1) if pid in rel), None)
            agg["mrr"] += 1 / first if first else 0.0
            agg["docacc@5"] += sum(pid.split("#")[0] == q["doc_name"] for pid in ranked[:5]) / 5
            per_q.append({"method": m, "id": q["id"], "question": q["question"][:120],
                          "evidence": sorted(rel), "first_hit_rank": first, "top5": ranked[:5]})
        summary[m] = {key: round(v / len(qs), 3) for key, v in agg.items()}

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = config.RESULTS_DIR / f"retrieval_{split}.json"
    out.write_text(json.dumps({"split": split, "n_questions": len(qs), "summary": summary,
                               "per_question": per_q}, indent=1), encoding="utf-8")
    cols = ["recall@1", "recall@5", "recall@10", "precision@5", "hit@5", "mrr", "docacc@5"]
    print(f"split={split}  questions={len(qs)}")
    print(f"{'method':16}" + "".join(f"{c:>13}" for c in cols))
    for m in METHODS:
        print(f"{m:16}" + "".join(f"{summary[m][c]:>13.3f}" for c in cols))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
