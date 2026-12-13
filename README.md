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
.\.venv\Scripts\python.exe -m src.ingest       # chunks with both strategies
```

## Repository layout
- `src/` pipeline code: `config.py` settings, `build_eval.py` question set, `download.py` PDFs,
  `ingest.py` loading and chunking
- `data/raw/` source PDFs (not committed), `data/processed/` chunk files
- `eval/` held-out question set (`questions.jsonl`) and document list (`docs.txt`)
- `results/` experiment outputs
- `write-up/` the PDF write-up

_Results, evaluation and video link: to be added._
