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
Python 3.12.10.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.build_eval   # questions + document list
.\.venv\Scripts\python.exe -m src.download     # 17 PDFs, ~34 MB
.\.venv\Scripts\python.exe -m src.pages        # one record per page (2,555 pages)
.\.venv\Scripts\python.exe -m src.summarize --limit 20   # trial run; needs Claude API credentials
.\.venv\Scripts\python.exe -m src.summarize    # all pages (resumable)
.\.venv\Scripts\python.exe -m src.ingest       # baseline: fixed-size and heading-aware chunks
```

Claude API credentials: `ant auth login`, or set `ANTHROPIC_API_KEY`.

## Ingestion design (page-level)
- **One record per PDF page.** FinanceBench marks evidence by page, so Recall@k is an exact
  page match; a filing page is also a natural unit (one statement per page).
- **Text:** PyMuPDF text layer. 18 of 2,555 pages have no text layer (scanned exhibits); none
  are evidence pages. They are summarized from the page image instead of OCR.
- **Why not embed raw pages:** median page = 704 tokens; 73% of pages exceed bge-small's
  512-token input limit and would be silently truncated.
- **Dense search** runs on `header + summary`; **BM25** runs on the raw page text (exact
  figures and line items); results are fused with reciprocal rank fusion (RRF).
- **Summaries** use a sliding window: end of page x-1, all of page x, start of page x+1, with
  the model told to summarize only page x. Table-like pages (309) and text-less pages (18)
  also send the page image, because text extraction flattens table layout.

## Repository layout
- `src/` pipeline code: `config.py` settings, `build_eval.py` question set, `download.py` PDFs,
  `ingest.py` loading and chunking
- `data/raw/` source PDFs (not committed), `data/processed/` chunk files
- `eval/` held-out question set (`questions.jsonl`) and document list (`docs.txt`)
- `results/` experiment outputs
- `write-up/` the PDF write-up

_Results, evaluation and video link: to be added._
