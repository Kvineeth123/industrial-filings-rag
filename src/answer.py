"""Answer questions from retrieved pages with a local model (Ollama), with page citations.

Run:  python -m src.answer --split dev [--limit N]
      python -m src.answer --query "What was Boeing's FY2022 effective tax rate?"
Needs the Ollama service running with the model pulled (`ollama pull qwen3:4b-instruct-2507-q4_K_M`).
Writes results/answers_<split>.jsonl.

Answer record fields
  id, question, reference      FinanceBench question and expert answer
  retrieved                    page_ids given to the model, best first
  answer                       model output; must cite pages like [3M_2018_10K#p0059]
  cited                        page_ids the answer cites (parsed)
  cited_not_retrieved          citations of pages the model was NOT given (a red flag)
  not_found                    True when the model declined ("NOT FOUND")
  seconds, prompt_tokens, output_tokens, model: speed and cost accounting
"""
from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request

from src import config
from src.retrieve import Retriever

SYSTEM = (
    "You are a financial analyst assistant. Answer ONLY from the filing pages provided. "
    "Each page starts with its ID in square brackets. After every fact or number you use, "
    "cite its page ID in square brackets, e.g. [3M_2018_10K#p0059]. For calculations, show "
    "the formula and the inputs with their citations, then the result. If the pages do not "
    "contain what is needed, reply exactly: NOT FOUND, then one sentence on what is missing. "
    "Be concise."
)
CITE = re.compile(r"\[([A-Za-z0-9_\-]+#p\d{4})\]")


def build_prompt(question: str, pages: list[dict]) -> str:
    blocks = [f"[{p['page_id']}] {p['header']}\n{p['text']}" for p in pages]
    return "Filing pages:\n\n" + "\n\n---\n\n".join(blocks) + f"\n\nQuestion: {question}"


def ollama_chat(prompt: str) -> dict:
    """Native /api/chat. No "think" field: the model is non-thinking (judge review)."""
    body = json.dumps({
        "model": config.GEN_MODEL, "stream": False,
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
        "options": {"num_ctx": config.GEN_NUM_CTX, "temperature": 0, "seed": config.SEED,
                    "num_predict": config.GEN_MAX_TOKENS},
    }).encode("utf-8")
    req = urllib.request.Request(f"{config.OLLAMA_URL}/api/chat", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)


def answer_one(r: Retriever, question: str) -> dict:
    hits = r.search(config.GEN_RETRIEVER, question, config.GEN_TOP_K)
    by_id = {p["page_id"]: p for p in r.pages}
    pages = [by_id[pid] for pid, _ in hits]
    t = time.perf_counter()
    resp = ollama_chat(build_prompt(question, pages))
    text = resp["message"]["content"].strip()
    secs = time.perf_counter() - t
    retrieved = [p["page_id"] for p in pages]
    cited = sorted(set(CITE.findall(text)))
    return {"retrieved": retrieved, "answer": text, "cited": cited,
            "cited_not_retrieved": [c for c in cited if c not in retrieved],
            "not_found": text.upper().startswith("NOT FOUND"),
            "seconds": round(secs, 1), "prompt_tokens": resp.get("prompt_eval_count"),
            "output_tokens": resp.get("eval_count"), "model": config.GEN_MODEL}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    ap.add_argument("--query", help="answer one ad-hoc question and print it")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    r = Retriever()
    if a.query:
        rec = answer_one(r, a.query)
        print(json.dumps(rec, indent=1, ensure_ascii=False))
        return
    qs = [json.loads(l) for l in (config.EVAL_DIR / "questions.jsonl").open(encoding="utf-8")]
    qs = [q for q in qs if a.split == "all" or q["split"] == a.split][: a.limit]
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = config.RESULTS_DIR / f"answers_{a.split}.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for i, q in enumerate(qs, 1):
            rec = {"id": q["id"], "question": q["question"], "reference": q["answer"],
                   **answer_one(r, q["question"])}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{i}/{len(qs)} {q['id']} {rec['seconds']}s cited={len(rec['cited'])} "
                  f"not_found={rec['not_found']}", flush=True)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
