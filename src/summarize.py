"""Sliding-window page summaries with a multimodal Claude model.

Run:  python -m src.summarize --limit 20     (trial run: measure real cost first)
      python -m src.summarize                (all pages; resumable)
Needs Claude API credentials (ANTHROPIC_API_KEY, or a profile from `ant auth login`).

For page x the model sees: the END of page x-1, ALL of page x, the START of page x+1,
plus the page image when the page is table-like or has no text layer. It is told to
summarize ONLY page x; neighbours are context, so facts do not bleed across pages.
This is contextual chunk enrichment (cf. Anthropic's "Contextual Retrieval").

Output: data/processed/summaries.jsonl, one line per page:
  page_id        which page the summary belongs to
  content_hash   hash of the page text it was made from (re-run only if the text changes)
  summary        3-5 sentence summary of page x only
  used_image     whether the page image was sent
  model, stop_reason, input_tokens, output_tokens: for cost accounting in the write-up
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json

import anthropic
import pymupdf

from src import config

SYSTEM = (
    "You write retrieval summaries of single pages from SEC filings and earnings releases. "
    "A search engine will match analysts' questions against your summary, so name what the "
    "page contains: the statement or section (e.g. consolidated statement of cash flows), "
    "the company and period, the line items, metrics and topics covered, and key named "
    "entities. Quote figures only exactly as printed on the page. Summarize ONLY the page "
    "inside <page>. The <previous_page_end> and <next_page_start> excerpts are context for "
    "understanding it; never state facts that appear only in them. Write 3-5 plain sentences "
    "with no preamble."
)


def load_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def page_png_b64(pdf_file: str, page_index: int) -> str:
    with pymupdf.open(config.RAW_DIR / pdf_file) as doc:
        png = doc[page_index].get_pixmap(dpi=config.IMAGE_DPI).tobytes("png")
    return base64.standard_b64encode(png).decode("ascii")


def build_content(prev: dict | None, page: dict, nxt: dict | None, use_image: bool) -> list:
    n = config.NEIGHBOUR_CHARS
    text = (
        f"Document: {page['header']}\n\n"
        f"<previous_page_end>\n{prev['text'][-n:] if prev else '(start of document)'}\n</previous_page_end>\n\n"
        f"<page>\n{page['text'] or '(no extractable text; read the page image)'}\n</page>\n\n"
        f"<next_page_start>\n{nxt['text'][:n] if nxt else '(end of document)'}\n</next_page_start>"
    )
    content = []
    if use_image:
        content.append({"type": "image", "source": {
            "type": "base64", "media_type": "image/png",
            "data": page_png_b64(page["pdf_file"], page["page_index"])}})
    content.append({"type": "text", "text": text})
    return content


async def summarize_one(client, sem, prev, page, nxt) -> dict:
    use_image = page["has_table"] or page["low_text"]
    async with sem:
        resp = await client.beta.messages.create(
            model=config.SUMMARY_MODEL,
            max_tokens=4000,
            system=SYSTEM,
            output_config={"effort": config.SUMMARY_EFFORT},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",  # if a safety classifier declines, retry on a fallback model
            messages=[{"role": "user", "content": build_content(prev, page, nxt, use_image)}],
        )
    summary = " ".join(b.text for b in resp.content if b.type == "text").strip()
    return {
        "page_id": page["page_id"], "content_hash": page["content_hash"], "summary": summary,
        "used_image": use_image, "model": resp.model, "stop_reason": resp.stop_reason,
        "input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens,
    }


async def main_async(limit: int | None) -> None:
    pages = load_jsonl(config.PROCESSED_DIR / "pages.jsonl")
    out = config.PROCESSED_DIR / "summaries.jsonl"
    done = {(s["page_id"], s["content_hash"]) for s in load_jsonl(out) if s["stop_reason"] != "refusal"}

    # Neighbours come from the same PDF only.
    jobs = []
    for i, p in enumerate(pages):
        if (p["page_id"], p["content_hash"]) in done:
            continue
        prev = pages[i - 1] if i > 0 and pages[i - 1]["pdf_id"] == p["pdf_id"] else None
        nxt = pages[i + 1] if i + 1 < len(pages) and pages[i + 1]["pdf_id"] == p["pdf_id"] else None
        jobs.append((prev, p, nxt))
    if limit:
        jobs = jobs[:limit]
    print(f"{len(done)} pages already summarized, {len(jobs)} to do")

    client = anthropic.AsyncAnthropic()
    sem = asyncio.Semaphore(config.SUMMARY_CONCURRENCY)
    tasks = [asyncio.create_task(summarize_one(client, sem, *j)) for j in jobs]
    tok_in = tok_out = failed = 0
    with out.open("a", encoding="utf-8") as f:
        for n, fut in enumerate(asyncio.as_completed(tasks), 1):
            try:
                rec = await fut
            except anthropic.APIError as e:  # keep going; failed pages are retried next run
                failed += 1
                print(f"  failed: {e.__class__.__name__}: {e}")
                continue
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()  # saved as we go, so a crash loses nothing
            tok_in += rec["input_tokens"]
            tok_out += rec["output_tokens"]
            if n % 50 == 0 or n == len(tasks):
                print(f"  {n}/{len(tasks)} done; tokens in={tok_in:,} out={tok_out:,}")
    print(f"finished: {len(tasks) - failed} summarized, {failed} failed; "
          f"input tokens {tok_in:,}, output tokens {tok_out:,}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="summarize at most N pages (trial run)")
    asyncio.run(main_async(ap.parse_args().limit))


if __name__ == "__main__":
    main()
