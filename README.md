# Filing Q&A for Industrial Companies: Hybrid RAG with Citations

**Track:** D (RAG / LLM Knowledge Systems) · **Scenario:** S2 (Gen AI for Enterprise Documents)

## Problem
Analysts at asset-heavy companies (industrial manufacturing, aerospace, packaging, utilities)
answer questions from long financial filings: 10-Ks, 10-Qs, 8-Ks and earnings releases of
100+ pages, full of tables. This system answers natural-language questions from those
filings, cites the filing, chunk and page it used, and declines when the filings do not
contain the answer.

## Data source
[FinanceBench](https://huggingface.co/datasets/PatronusAI/financebench) (Patronus AI), open-source
sample of 150 expert-written questions with reference answers and evidence pages; PDFs from
[github.com/patronus-ai/financebench](https://github.com/patronus-ai/financebench).
License: CC BY-NC 4.0 (non-commercial use; this is a non-commercial assessment).

**Subset used:** the 34 questions about companies in the Industrials, Materials and Utilities
sectors (3M, Boeing, Lockheed Martin, Amcor, AES, American Water Works), over their 17 filings.

**Why it fits:**
- Real enterprise documents, not synthetic text.
- Questions were written by finance experts, independent of this system. Questions written by
  the system's builder tend to reuse the document's exact words, which flatters keyword search;
  independent questions give an honest hybrid-vs-dense comparison.
- Each question names its evidence pages, so Recall@k can be measured exactly.
- Several filings per company (e.g. 3M 2018 and 2022 10-Ks) act as hard distractors.

**Split:** 10 dev questions (used to tune choices), 24 test questions (used for every reported
number), stratified by company with seed 42.

## Setup
Python 3.12.10. Windows commands shown; on Linux/macOS use `.venv/bin/python`.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.build_eval       # questions + document list
.\.venv\Scripts\python.exe -m src.download         # 17 PDFs, ~34 MB
.\.venv\Scripts\python.exe -m src.pages            # one record per page (2,555 pages)
.\.venv\Scripts\python.exe -m src.index            # 6,151 pieces embedded, ~18 min on a 4-core CPU
.\.venv\Scripts\python.exe -m src.eval_retrieval --split dev
```

Answer generation uses a local open model through [Ollama](https://ollama.com):

```powershell
ollama pull qwen3:4b-instruct-2507-q4_K_M          # 2.5 GB, Apache-2.0, non-thinking build
.\.venv\Scripts\python.exe -m src.answer --split all
.\.venv\Scripts\python.exe -m src.eval_answers
```

## Web UI (bring your own model)
```powershell
.\.venv\Scripts\python.exe app.py                  # then open http://127.0.0.1:7860
```
Ask a question; the answer cites filing pages (click a citation to open that PDF page), and
the retrieved pages, scores and text are shown below it. Choose the model in the panel:

| Provider | What to enter | Examples |
|---|---|---|
| `ollama` (default) | Base URL `http://localhost:11434`, a pulled model name | `qwen3:4b-instruct-2507-q4_K_M`, `llama3.2:3b` |
| `openai` | Any OpenAI-compatible base URL, model, key if needed | LM Studio, llama.cpp server, vLLM, OpenAI, Groq, Ollama `/v1` |
| `anthropic` | Model and API key (or `ant auth login`) | `claude-opus-5-5` |

API keys are used for the request only: never written to disk, and Gradio's in-browser run
history is turned off (`run_history=False`) so inputs are not stored in the browser either.
The app runs on your machine; GitHub only hosts the code.

## Pipeline design
- **One record per PDF page.** FinanceBench marks evidence by page, so Recall@k is an exact
  page match; a filing page is also a natural unit (one statement per page).
- **Text:** PyMuPDF text layer. 18 of 2,555 pages have no text layer (scanned exhibits); none
  are evidence pages; noted as a limitation instead of adding OCR.
- **Why not embed raw pages:** median page = 704 tokens; 73% of pages exceed bge-small's
  512-token input limit and would be silently truncated.
- **Dense, small-to-big:** pages are split into <=400-token pieces (6,151 pieces) embedded with
  `BAAI/bge-small-en-v1.5`; a page scores as its best piece. FAISS `IndexFlatIP` (exact search).
- **BM25** on the full raw page text (exact figures and line items); fused with dense by
  reciprocal rank fusion (RRF, k=60).
- **Metadata filter:** the company named in the question restricts search to its filings; the
  latest year (and quarter) narrows further when such filings exist. `FY2022` -> `2022`.
- **Metric expansion** (`src/metrics.py`): derived metrics (quick ratio, net PPNE, ROA) are
  expanded with the statement and line items they come from.
- **Generation:** top 5 pages to `qwen3:4b-instruct-2507` (Ollama), which must cite page IDs and
  answer `NOT FOUND` when the pages lack the answer.
- `src/summarize.py` (LLM page summaries) and `src/ingest.py` (fixed-size and heading-aware
  chunks) are alternatives that were built but not used in the final pipeline.

## Repository layout
- `app.py` web UI; `src/` pipeline code (`config.py` holds every setting)
- `data/raw/` source PDFs and `data/processed/`, `data/index/` (generated, not committed)
- `eval/` held-out question set (`questions.jsonl`) and document list (`docs.txt`)
- `results/` retrieval and answer evaluation outputs
- `write-up/` the PDF write-up

_Results and video link: to be added._
