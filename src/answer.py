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

from src import config
from src.llm import DEFAULTS, chat, chat_stream
from src.retrieve import Retriever

# v1: the original free-text prompt. Kept to reproduce results/answers_all.jsonl.
SYSTEM_V1 = (
    "You are a financial analyst assistant. Answer ONLY from the filing pages provided. "
    "Each page starts with its ID in square brackets. After every fact or number you use, "
    "cite its page ID in square brackets, e.g. [3M_2018_10K#p0059]. For calculations, show "
    "the formula and the inputs with their citations, then the result. If the pages do not "
    "contain what is needed, reply exactly: NOT FOUND, then one sentence on what is missing. "
    "Be concise."
)

# v2: a fixed output format with three explicit answer categories, so code can read the
# outcome instead of guessing it from free text. Written after reading v1's failures
# (declining only at the end, answer + NOT FOUND mixed, refusing a computable ratio,
# several page IDs in one bracket).
SYSTEM_V2 = """You are a financial analyst assistant. Use ONLY the filing pages provided, never outside knowledge. Each page starts with its ID in square brackets.

Reply in exactly this format, these five labels in this order:
STATUS: ANSWERED or PARTIAL or NOT_FOUND
ANSWER: one line with the direct answer (a number with units, Yes/No with a short reason, or a short phrase). If STATUS is NOT_FOUND, write: NOT FOUND
EVIDENCE: bullet points; put the page ID after every fact or number, e.g. [3M_2018_10K#p0059]
CALCULATION: the formula, the inputs with their page IDs, and the result; or: none
MISSING: what information is missing; or: none

Rules:
1. ANSWERED: the pages contain everything needed. If a ratio or metric is asked and all of its inputs are on the pages, compute it yourself; a ratio that is not printed is not a reason for NOT_FOUND.
2. PARTIAL: only for questions with several parts, when the pages answer some parts but not others. Answer the parts they support and list the rest under MISSING.
3. NOT_FOUND: the pages do not contain the exact item asked for. Give no number and no Yes/No.
4. Never substitute: a different line item (for example operating income when net income is asked) or a different period (for example the prior year) is not the answer. If only a substitute is on the pages, the status is NOT_FOUND.
5. STATUS must agree with MISSING: if anything the ANSWER needs is listed under MISSING, STATUS cannot be ANSWERED. Never write NOT FOUND in a reply whose STATUS is ANSWERED or PARTIAL.
6. A Yes/No answer must agree with the evidence you cite; do not contradict what the cited pages state.
7. If the question says a metric may not be meaningful for this company, you may answer that, giving the reason with citations.
8. Cite exactly one page ID per bracket, copied as shown, e.g. [3M_2018_10K#p0059]. Never put two IDs in one bracket.
9. Be concise."""

PROMPTS = {"v1": SYSTEM_V1, "v2": SYSTEM_V2}
# Default = v1. Hand grading of the 24 test answers: v1 11 correct / 3 wrong, v2 10 correct /
# 8 wrong. v2's ANSWER line comes before its CALCULATION, so the 4B model commits to a number
# before working it out, and it fills PARTIAL with substitute figures. v2 stays available for
# its machine-readable STATUS (--prompt v2).
SYSTEM = SYSTEM_V1
STATUS = re.compile(r"^\s*\**\s*STATUS\s*:?\**\s*(ANSWERED|PARTIAL|NOT[_ ]FOUND)", re.I | re.M)
MISSING = re.compile(r"^\s*\**\s*MISSING\s*:?\**\s*(.*)$", re.I | re.M)
MALFORMED = re.compile(r"\[[^\]]*#p\d{4}#[^\]]*\]")  # e.g. [X#p0034#p0034]: two IDs in one bracket
CITE = re.compile(r"\[([A-Za-z0-9_\-]+#p\d{4})\]")


def outcome(text: str, prompt: str) -> dict:
    """status: ANSWERED / PARTIAL / NOT_FOUND. v2 reads its STATUS line (format_ok False if the
    model ignored the format); v1 has no format, so it declined only if it starts NOT FOUND."""
    if prompt == "v1":
        nf = text.upper().startswith("NOT FOUND")
        # conflict: an answer that declines only partway through (NOT FOUND not at the start)
        return {"status": "NOT_FOUND" if nf else "ANSWERED", "not_found": nf, "format_ok": None,
                "status_conflict": (not nf) and "NOT FOUND" in text.upper()}
    m = STATUS.search(text)
    status = m.group(1).upper().replace(" ", "_") if m else "ANSWERED"
    miss = MISSING.search(text)
    missing = miss.group(1).strip().strip("*").strip() if miss else ""
    conflict = (status == "ANSWERED" and missing.lower().rstrip(".") not in {"", "none"}) or \
               (status != "NOT_FOUND" and "NOT FOUND" in text.upper()) or \
               len(STATUS.findall(text)) > 1   # the model changed its mind mid-reply
    return {"status": status, "not_found": status == "NOT_FOUND", "format_ok": bool(m),
            "status_conflict": conflict}


def build_prompt(question: str, pages: list[dict]) -> str:
    blocks = [f"[{p['page_id']}] {p['header']}\n{p['text']}" for p in pages]
    return "Filing pages:\n\n" + "\n\n---\n\n".join(blocks) + f"\n\nQuestion: {question}"


def answer_one(r: Retriever, question: str, provider: str = "ollama", model: str | None = None,
               base_url: str | None = None, api_key: str | None = None,
               top_k: int = config.GEN_TOP_K, method: str = config.GEN_RETRIEVER,
               prompt: str = "v1") -> dict:
    """Retrieve pages, ask the chosen LLM, and check its citations."""
    hits, pages = retrieve(r, question, top_k, method)
    t = time.perf_counter()
    resp = chat(PROMPTS[prompt], build_prompt(question, pages), provider, model, base_url, api_key)
    return make_record(resp, hits, pages, time.perf_counter() - t, prompt, provider, model)


def answer_one_stream(r: Retriever, question: str, provider: str = "ollama", model: str | None = None,
                      base_url: str | None = None, api_key: str | None = None,
                      top_k: int = config.GEN_TOP_K, method: str = config.GEN_RETRIEVER,
                      prompt: str = "v1"):
    """answer_one(), streamed, for the UI. Yields, in order:
    ("retrieved", hits)       as soon as the search is done, before the model starts;
    ("partial", text so far)  each time the model writes more;
    ("done", record)          the same record answer_one() returns, plus first_token_seconds.
    """
    hits, pages = retrieve(r, question, top_k, method)
    yield "retrieved", hits
    t = time.perf_counter()
    first = None
    so_far = ""
    for kind, value in chat_stream(PROMPTS[prompt], build_prompt(question, pages),
                                   provider, model, base_url, api_key):
        if kind == "delta":
            if first is None:
                first = time.perf_counter() - t
            so_far += value
            yield "partial", so_far
        else:
            rec = make_record(value, hits, pages, time.perf_counter() - t, prompt, provider, model)
            rec["first_token_seconds"] = round(first, 1) if first is not None else None
            yield "done", rec


def retrieve(r: Retriever, question: str, top_k: int, method: str):
    hits = r.search(method, question, top_k)
    by_id = {p["page_id"]: p for p in r.pages}
    return hits, [by_id[pid] for pid, _ in hits]


def make_record(resp: dict, hits, pages, secs: float, prompt: str, provider: str,
                model: str | None) -> dict:
    """Check the reply's citations and format; the fields every output file and the UI use."""
    text = resp["text"]
    retrieved = [p["page_id"] for p in pages]
    cited = sorted(set(CITE.findall(text)))
    return {"retrieved": retrieved, "scores": [round(s, 4) for _, s in hits], "answer": text,
            "cited": cited, "cited_not_retrieved": [c for c in cited if c not in retrieved],
            **outcome(text, prompt), "malformed_citations": len(MALFORMED.findall(text)),
            "prompt": prompt, "seconds": round(secs, 1),
            "prompt_tokens": resp["prompt_tokens"], "output_tokens": resp["output_tokens"],
            "model": model or DEFAULTS[provider]["model"], "provider": provider}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    ap.add_argument("--query", help="answer one ad-hoc question and print it")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--prompt", choices=["v1", "v2"], default="v1")
    ap.add_argument("--ids", help="comma-separated question ids to answer (for spot checks)")
    a = ap.parse_args()
    r = Retriever()
    if a.query:
        rec = answer_one(r, a.query, prompt=a.prompt)
        print(json.dumps(rec, indent=1, ensure_ascii=False))
        return
    qs = [json.loads(l) for l in (config.EVAL_DIR / "questions.jsonl").open(encoding="utf-8")]
    qs = [q for q in qs if a.split == "all" or q["split"] == a.split][: a.limit]
    if a.ids:
        qs = [q for q in qs if q["id"] in a.ids.split(",")]
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "" if a.prompt == "v1" else f"_{a.prompt}"
    out = config.RESULTS_DIR / f"answers_{a.split}{suffix}{'_spot' if a.ids else ''}.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for i, q in enumerate(qs, 1):
            rec = {"id": q["id"], "question": q["question"], "reference": q["answer"],
                   **answer_one(r, q["question"], prompt=a.prompt)}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{i}/{len(qs)} {q['id']} {rec['seconds']}s cited={len(rec['cited'])} "
                  f"status={rec['status']} format_ok={rec['format_ok']} "
                  f"conflict={rec['status_conflict']}", flush=True)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
