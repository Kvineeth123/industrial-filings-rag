"""Fetch FinanceBench questions, keep the chosen sectors, split dev/test, list the PDFs needed.

Run:  python -m src.build_eval
Writes eval/questions.jsonl and eval/docs.txt.

Question record fields
  id              FinanceBench ID, e.g. "financebench_id_03029"
  company         "3M"
  doc_name        filing the answer comes from, e.g. "3M_2018_10K"
  question_type   metrics-generated / domain-relevant / novel-generated
  question        the question text
  answer          the expert's reference answer, e.g. "$1577.00"
  evidence_pages  pages holding the evidence, as FinanceBench gives them (see README on 0/1-based)
  split           "dev" (used for tuning) or "test" (used for reported numbers)
"""
from __future__ import annotations

import json
import random
import urllib.request

from src import config


def fetch_rows() -> list[dict]:
    rows, offset = [], 0
    while True:
        with urllib.request.urlopen(config.HF_ROWS_API.format(offset=offset)) as r:
            data = json.load(r)
        rows += [x["row"] for x in data["rows"]]
        offset += 100
        if offset >= data["num_rows_total"]:
            return rows


def main() -> None:
    rows = [r for r in fetch_rows() if r["gics_sector"] in config.SECTORS]
    rows.sort(key=lambda r: r["financebench_id"])
    rng = random.Random(config.SEED)
    # Stratify by company so both splits see every company.
    by_company: dict[str, list[dict]] = {}
    for r in rows:
        by_company.setdefault(r["company"], []).append(r)
    dev_ids = set()
    for group in by_company.values():
        rng.shuffle(group)
        dev_ids |= {r["financebench_id"] for r in group[: round(len(group) * config.DEV_FRACTION)]}

    config.EVAL_DIR.mkdir(parents=True, exist_ok=True)
    with (config.EVAL_DIR / "questions.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({
                "id": r["financebench_id"], "company": r["company"], "doc_name": r["doc_name"],
                "question_type": r["question_type"], "question": r["question"], "answer": r["answer"],
                "evidence_pages": sorted({e["evidence_page_num"] for e in r["evidence"]}),
                "split": "dev" if r["financebench_id"] in dev_ids else "test",
            }, ensure_ascii=False) + "\n")
    docs = sorted({r["doc_name"] for r in rows})
    (config.EVAL_DIR / "docs.txt").write_text("\n".join(docs) + "\n", encoding="utf-8")
    print(f"{len(rows)} questions ({len(dev_ids)} dev, {len(rows) - len(dev_ids)} test), {len(docs)} documents")


if __name__ == "__main__":
    main()
