"""Local web UI for the filing Q&A RAG flow, with bring-your-own-model.

Run:  .\\.venv\\Scripts\\python.exe app.py     then open http://127.0.0.1:7860
Needs the index built (python -m src.pages, python -m src.index) and, for the default
model, Ollama running with `ollama pull qwen3:4b-instruct-2507-q4_K_M`.
API keys typed into the UI are used for that request only and never saved.
"""
from __future__ import annotations

import re

import gradio as gr

from src import config
from src.answer import CITE, answer_one_stream
from src.llm import DEFAULTS, PROVIDERS
from src.retrieve import Retriever, parse_query

print("Loading index and embedding model ...", flush=True)
R = Retriever()
PAGES = {p["page_id"]: p for p in R.pages}
FILE_ROUTE = "/gradio_api/file=" if int(gr.__version__.split(".")[0]) >= 5 else "/file="

EXAMPLES = [
    "What is the FY2018 capital expenditure amount (in USD millions) for 3M? Give a response "
    "to the question by relying on the details shown in the cash flow statement.",
    "Is Boeing's business subject to cyclicality?",
    "What is Lockheed Martin's 2 year total revenue CAGR from FY2020 to FY2022 (in units of "
    "percents and round to one decimal place)?",
    "Who are the primary customers of Boeing as of FY2022?",
    "What was Tesla's total revenue in FY2022?",  # out of scope: not in the corpus
]


def pdf_link(page_id: str) -> str:
    p = PAGES[page_id]
    path = (config.RAW_DIR / p["pdf_file"]).as_posix()
    return f"[{page_id}]({FILE_ROUTE}{path}#page={p['page_number']})"


def render(text: str) -> str:
    """Model text -> Markdown: citations become PDF links, v2 labels bold, line breaks kept."""
    answer = CITE.sub(lambda m: pdf_link(m.group(1)) if m.group(1) in PAGES else m.group(0), text)
    answer = re.sub(r"^\s*\**(STATUS|ANSWER|EVIDENCE|CALCULATION|MISSING)\**\s*:\**",
                    r"**\1:**", answer, flags=re.M)
    return answer.replace("\n", "  \n")


def page_rows(hits, cited=()):
    return [[i + 1, pid, PAGES[pid]["company"], PAGES[pid]["doc_type"], PAGES[pid]["fiscal_period"],
             PAGES[pid]["page_number"], round(score, 4), "yes" if pid in cited else ""]
            for i, (pid, score) in enumerate(hits)]


def page_texts(hits):
    return "\n\n".join(f"### {pdf_link(pid)}\n```\n{PAGES[pid]['text'][:3000]}\n```"
                        for pid, _ in hits)


def ask(question, provider, model, base_url, api_key, top_k, method):
    """A generator: Gradio shows each yield at once, so the answer appears as it is written.
    1. search (about a second) -> the retrieved pages show while the model is still reading;
    2. each new piece of model text -> the answer so far;
    3. the end -> the full answer with checks and timings."""
    if not question.strip():
        yield "Type a question.", [], ""
        return
    hits, rows, texts = [], [], ""
    try:
        for kind, value in answer_one_stream(R, question, provider, model or None, base_url or None,
                                             api_key or None, int(top_k), method):
            if kind == "retrieved":
                hits = value
                rows, texts = page_rows(hits), page_texts(hits)
                yield "*Pages found. The model is reading them; the answer starts below shortly ...*", rows, texts
            elif kind == "partial":
                yield render(value) + " \u258c", rows, texts  # block cursor while still writing
            else:
                rec = value
    except Exception as e:  # show connection or auth problems in the UI instead of crashing
        yield f"**Model call failed:** `{type(e).__name__}: {e}`", rows, texts
        return
    flags = []
    if rec.get("status") == "PARTIAL":
        flags.append("PARTIAL answer: the model says something is missing (read MISSING); "
                     "a number shown may be for a different item or period")
    if rec.get("status_conflict"):
        flags.append("STATUS disagrees with MISSING or with a NOT FOUND in the text")
    if rec.get("format_ok") is False:
        flags.append("the model ignored the answer format")
    if rec.get("malformed_citations"):
        flags.append(f"{rec['malformed_citations']} citation(s) with two page IDs in one bracket")
    if rec["cited_not_retrieved"]:
        flags.append(f"cites pages it was not given: {rec['cited_not_retrieved']}")
    if not rec["cited"] and not rec["not_found"]:
        flags.append("answer has no citations")
    first = rec.get("first_token_seconds")
    meta = (f"\n\n---\n*{rec['provider']} · {rec['model']} · first words after {first} s · "
            f"full answer after {rec['seconds']} s · "
            f"{rec['prompt_tokens']} prompt / {rec['output_tokens']} output tokens*")
    warn = ("\n\n**Check:** " + "; ".join(flags)) if flags else ""
    # Query analysis, shown so an ambiguous or out-of-scope question is visible as such.
    named, year, _ = parse_query(question, R.companies)
    if not named:
        warn += ("\n\n**Note:** no known company in the question, so all filings were searched. "
                 f"The corpus covers {', '.join(R.companies)}.")
    elif year is None:
        warn += (f"\n\n**Note:** no year in the question, so all {', '.join(sorted(named))} "
                 "filings were searched. Add a year (e.g. FY2022) for a precise answer.")
    yield render(rec["answer"]) + warn + meta, page_rows(hits, rec["cited"]), texts


def on_provider(provider):
    d = DEFAULTS[provider]
    return gr.update(value=d["model"]), gr.update(value=d["base_url"], visible=provider != "anthropic")


with gr.Blocks(title="FinancialFiling Q&A") as demo:
    gr.Markdown("# FinancialFiling Q&A\n"
                "Ask about 3M, Boeing, Lockheed Martin, Amcor, AES or American Water Works filings "
                "(FinanceBench subset). Answers cite the exact filing page; click a citation to open it.")
    with gr.Row():
        with gr.Column(scale=3):
            q = gr.Textbox(label="Question", lines=3)
            go = gr.Button("Answer", variant="primary")
            gr.Examples(EXAMPLES, inputs=q)
        with gr.Column(scale=2):
            provider = gr.Dropdown(PROVIDERS, value="ollama", label="LLM provider")
            model = gr.Textbox(value=DEFAULTS["ollama"]["model"], label="Model")
            base_url = gr.Textbox(value=DEFAULTS["ollama"]["base_url"], label="Base URL")
            api_key = gr.Textbox(label="API key (not saved; blank for local models)", type="password")
            with gr.Accordion("Retrieval settings", open=False):
                top_k = gr.Slider(1, 10, value=config.GEN_TOP_K, step=1, label="Pages given to the model")
                # Default = the retriever chosen on dev and used for every reported answer.
                # dense+meta scored best on the held-out test split (Recall@5 0.56).
                method = gr.Dropdown(["hybrid+meta+exp", "dense+meta", "dense+meta+exp", "hybrid+meta",
                                      "dense", "hybrid", "bm25", "dense+meta+rr"],
                                     value=config.GEN_RETRIEVER, label="Retriever",
                                     info="hybrid+meta+exp: chosen on dev, used for the reported "
                                          "answers. dense+meta: best on the test split.")
    out = gr.Markdown(label="Answer")
    table = gr.Dataframe(headers=["rank", "page_id", "company", "type", "period", "page", "score", "cited"],
                         label="Retrieved pages", interactive=False)
    with gr.Accordion("Retrieved page text", open=False):
        texts = gr.Markdown()
    provider.change(on_provider, provider, [model, base_url])
    inputs = [q, provider, model, base_url, api_key, top_k, method]
    go.click(ask, inputs, [out, table, texts])
    q.submit(ask, inputs, [out, table, texts])

if __name__ == "__main__":
    # run_history=False: Gradio 6 otherwise saves every run's inputs (including a typed API
    # key) in the browser's localStorage. Off = nothing recorded, old runs deleted.
    demo.launch(server_name="127.0.0.1", allowed_paths=[str(config.RAW_DIR)], run_history=False)
