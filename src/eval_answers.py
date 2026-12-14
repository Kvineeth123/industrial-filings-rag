"""Answer evaluation: deterministic checks, no LLM judge (the local GPU is busy generating).

Run:  python -m src.eval_answers [--file results/answers_all.jsonl] [--out results/answer_eval.json]
Writes results/answer_eval.json and prints a per-split summary.

Per answer:
  retrieval_hit     at least one FinanceBench evidence page was among the pages given
  declined          the model answered "NOT FOUND"
  cited             the answer cites at least one page
  cites_valid       every cited page was actually given to the model (no invented sources)
  num_supported     share of numbers in the answer that appear in the pages given
                    (a FAITHFULNESS proxy: copied inputs should appear verbatim; a computed
                    result, e.g. a ratio, will not, so this is a lower bound)
  numeric_correct   metrics-generated questions only: the reference number appears in the
                    answer within 2% (also accepting x1000 / /1000 unit scaling, e.g. $8.70bn
                    vs 8,700 million). Narrative questions are graded by hand; see README.
"""
from __future__ import annotations

import argparse
import json
import re

from src import config

MALFORMED = re.compile(r"\[[^\]]*#p\d{4}#[^\]]*\]")  # two page IDs in one bracket (same as answer.py)
NUM = re.compile(r"-?\(?\$?\d[\d,]*\.?\d*\)?%?")


def numbers(text: str) -> list[float]:
    out = []
    for m in NUM.findall(text):
        neg = m.startswith("-") or (m.startswith("(") and m.rstrip("%").endswith(")"))  # (1,577) = -1577
        digits = re.sub(r"[^\d.]", "", m).rstrip(".")
        if not digits or digits.count(".") > 1:
            continue
        v = float(digits)
        out.append(-v if neg else v)
    return out


def close(a: float, b: float, tol: float = 0.02) -> bool:
    return abs(a - b) <= tol * max(abs(b), 1e-9)


def numeric_correct(answer: str, reference: str) -> bool | None:
    ref = numbers(reference)
    if not ref:
        return None
    target = ref[0]
    for v in numbers(answer):
        for scale in (1, 1000, 1 / 1000):
            if close(v * scale, target) or close(abs(v) * scale, abs(target)):
                return True
    return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default=str(config.RESULTS_DIR / "answers_all.jsonl"))
    ap.add_argument("--out", default=str(config.RESULTS_DIR / "answer_eval.json"))
    a = ap.parse_args()
    answers = [json.loads(l) for l in open(a.file, encoding="utf-8")]
    qs = {json.loads(l)["id"]: json.loads(l) for l in (config.EVAL_DIR / "questions.jsonl").open(encoding="utf-8")}
    pages = {json.loads(l)["page_id"]: json.loads(l)["text"]
             for l in (config.PROCESSED_DIR / "pages.jsonl").open(encoding="utf-8")}

    rows = []
    for ans in answers:
        q = qs[ans["id"]]
        gold = {f"{q['doc_name']}#p{p:04d}" for p in q["evidence_pages"]}
        context = " ".join(pages[p] for p in ans["retrieved"])
        ctx_nums = numbers(context)
        body = re.sub(r"\[[^\]]+#p\d{4}\]", " ", ans["answer"])  # drop citations before counting
        ans_nums = [v for v in numbers(body) if not (1990 <= v <= 2030 and v == int(v))]  # skip years
        supported = sum(any(close(v, c, 0.001) for c in ctx_nums) for v in ans_nums)
        rows.append({
            "id": ans["id"], "split": q["split"], "question_type": q["question_type"],
            "retrieval_hit": bool(gold & set(ans["retrieved"])),
            "declined": ans["not_found"],
            "status": ans.get("status"),               # v2: ANSWERED / PARTIAL / NOT_FOUND
            "format_ok": ans.get("format_ok"),         # v2: STATUS line found
            "status_conflict": ans.get("status_conflict"),
            "malformed_citations": len(MALFORMED.findall(ans["answer"])),  # computed for v1 too
            "cited": bool(ans["cited"]),
            "cites_valid": not ans["cited_not_retrieved"],
            "num_supported": round(supported / len(ans_nums), 2) if ans_nums else None,
            "numeric_correct": numeric_correct(body, q["answer"]) if q["question_type"] == "metrics-generated" else None,
            "seconds": ans["seconds"],
        })

    def summarize(rs: list[dict]) -> dict:
        n = len(rs)
        numeric = [r for r in rs if r["numeric_correct"] is not None]
        sup = [r["num_supported"] for r in rs if r["num_supported"] is not None]
        return {
            "n": n,
            "retrieval_hit": round(sum(r["retrieval_hit"] for r in rs) / n, 2),
            "declined": sum(r["declined"] for r in rs),
            "partial": sum(r["status"] == "PARTIAL" for r in rs),
            "format_ok": sum(bool(r["format_ok"]) for r in rs),
            "status_conflicts": sum(bool(r["status_conflict"]) for r in rs),
            "malformed_citations": sum(r["malformed_citations"] or 0 for r in rs),
            "cited": round(sum(r["cited"] for r in rs) / n, 2),
            "cites_valid": round(sum(r["cites_valid"] for r in rs) / n, 2),
            "num_supported_mean": round(sum(sup) / len(sup), 2) if sup else None,
            "numeric_correct": f"{sum(r['numeric_correct'] for r in numeric)}/{len(numeric)}",
            "numeric_correct_when_hit": (
                f"{sum(r['numeric_correct'] for r in numeric if r['retrieval_hit'])}/"
                f"{sum(r['retrieval_hit'] for r in numeric)}"),
            "mean_seconds": round(sum(r["seconds"] for r in rs) / n, 1),
        }

    summary = {s: summarize([r for r in rows if s == "all" or r["split"] == s])
               for s in ("dev", "test", "all") if any(s == "all" or r["split"] == s for r in rows)}
    from pathlib import Path
    out = Path(a.out)
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1), encoding="utf-8")
    for s, v in summary.items():
        print(s, json.dumps(v))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
