# FinancialFiling Q&A

Ask a question in plain English about an industrial company's financial filings and get an
answer that **cites the exact PDF page** it came from, or `NOT FOUND` when the filings do not
contain it. Everything runs locally and for free: a small embedding model, a local search index
and a 4-billion-parameter language model on a laptop.

**Track:** D (RAG / LLM Knowledge Systems) · **Scenario:** S2 (Gen AI for Enterprise Documents) ·
**Write-up:** [`write-up/writeup.pdf`](write-up/writeup.pdf)

> **Headline (24 held-out test questions):** dense search + metadata filter finds **56%** of the
> gold evidence pages in its top 5 (Recall@5). The answers are graded by
> hand: 11 correct, 3 partly correct, 3 wrong and 7 declined.
> Fusing in BM25 keyword search *hurt* (p = 0.039 without query expansion; see [Results](#results)).
> Two off-the-shelf cross-encoder re-rankers were tested and rejected: they favour prose over
> the statement tables that hold the answers.

Contents: [Quick start](#quick-start) · [Data](#data) · [How it works, step by step](#how-it-works-step-by-step) ·
[Evaluation](#evaluation) · [Results](#results) · [Where it fails](#where-it-fails) ·
[Web UI](#web-ui-bring-your-own-model) · [Limitations](#limitations-and-next-steps) ·
[Repository layout](#repository-layout)

---

## Quick start

Python 3.12. The commands below are for Windows; on Linux or macOS use `.venv/bin/python`.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.build_eval       # 34 questions + list of 17 documents
.\.venv\Scripts\python.exe -m src.download         # the 17 PDFs, about 34 MB
.\.venv\Scripts\python.exe -m src.pages            # one record per PDF page (2,555 pages)
.\.venv\Scripts\python.exe -m src.index            # 6,151 pieces embedded, about 18 min on a 4-core CPU
.\.venv\Scripts\python.exe -m src.eval_retrieval --split test
```

Answer generation uses a local model through [Ollama](https://ollama.com):

```powershell
ollama pull qwen3:4b-instruct-2507-q4_K_M          # 2.5 GB, Apache-2.0, non-thinking build
.\.venv\Scripts\python.exe -m src.answer --split all
.\.venv\Scripts\python.exe -m src.eval_answers
.\.venv\Scripts\python.exe app.py                  # web UI at http://127.0.0.1:7860
```

## Data

[FinanceBench](https://arxiv.org/abs/2311.11944) (Patronus AI) is an open benchmark of 150
questions written by finance experts. Each question comes with a reference answer and the
evidence page(s). The source is the [dataset on Hugging Face](https://huggingface.co/datasets/PatronusAI/financebench),
and the PDFs come from [github.com/patronus-ai/financebench](https://github.com/patronus-ai/financebench).
The license is CC BY-NC 4.0, which allows non-commercial use such as this assessment.

**Subset:** 34 questions about the Industrials, Materials and Utilities companies: 3M, Boeing,
Lockheed Martin, Amcor, AES and American Water Works. They cover 17 documents filed with the US SEC
(Securities and Exchange Commission): 10-K annual reports, 10-Q quarterly reports, one 8-K
(a report of a one-off event) and one earnings release, 2,555 pages in total.

**Why this data:**
- The documents are real enterprise documents, not synthetic text.
- The questions were written independently of this system. Questions written by a system's
  own builder tend to reuse the document's exact words, which flatters keyword search.
- Every question names its evidence pages, so retrieval can be scored exactly.
- Several filings per company act as hard distractors. For example, 3M's 2018 and 2022 10-Ks
  contain the same line items for different years.

**Split:** stratified by company with seed 42, so every company appears in both halves.
- 10 **dev** questions: every design choice was made on these.
- 24 **test** questions: reported, never tuned on.

## How it works, step by step

```
PDF ──► 1 page records ──► 2 pieces (≤400 tokens) ──► 3 embeddings + FAISS
                                     │
question ─► 6 metadata filter ─► 7 metric expansion ─┬─► 4 dense search ─┐
                                                    └─► 5 BM25 ─────────┴─► fusion ─► 8 re-rank (optional) ─► top 5 pages
                                                                                │
                                              9 local LLM with citation rules ◄─┘ ─► 10 checks
```

### 1. One record per PDF page (`src/pages.py`)

[PyMuPDF](https://pymupdf.readthedocs.io/) reads the text layer of every page. Each page
becomes one record:

| Field | Example | Why it is there |
|---|---|---|
| `page_id` | `3M_2018_10K#p0059` | Unique ID per page. The model cites it, and it is the scoring unit. |
| `pdf_file`, `pdf_sha256` | `3M_2018_10K.pdf`, `9f2c…` | Which file, and its hash, to detect a changed PDF. |
| `page_index` / `page_number` | `59` / `60` | 0-based index (FinanceBench uses this) and the printed page number. |
| `company`, `doc_type`, `fiscal_period` | `3M`, `10K`, `2018` | Metadata for the filter in step 6. |
| `header` | `3M \| 10K \| 2018 \| page 60` | Prefixed to every piece so each piece says where it comes from. |
| `text` | page text | What the LLM reads. |
| `n_tokens` | `704` | Page length in embedding-model tokens (see step 2). |
| `has_table`, `low_text` | `true`, `false` | 309 pages look like tables (≥20% of their words are numbers); 18 have no text layer (scanned exhibits, none are evidence pages). |
| `content_hash` | `a41b…` | Detects an edited page, so only that page needs re-embedding. |

**Why a page, not a chunk:**
- FinanceBench marks evidence by page, so retrieval can be scored as an exact page match.
- A page is what a reader opens to check a citation.
- A statement is usually laid out as one page.

### 2. How pages are cut into ≤400-token pieces (`src/index.py`)

**What a "token" is here.** It is a token of the embedding model's own tokenizer: the WordPiece
tokenizer of `BAAI/bge-small-en-v1.5`, which has 30,522 vocabulary entries and an input limit
of 512 tokens. It is not words, not characters, and not the LLM's tokenizer. Common words are
one token each; rare words and numbers split into pieces. For example:

```
"Purchases of property, plant and equipment (PP&E) 1,577"
→ purchases | of | property | , | plant | and | equipment | ( | pp | & | e | ) | 1 | , | 57 | ##7      (16 tokens)
```

**How a page is measured and cut:**
1. Tokenize the page text with `add_special_tokens=False`, so the count holds only the text's
   own tokens, and with `return_offsets_mapping=True`. The offsets record, for every token,
   the character span it came from.
2. Slide a window of 400 tokens with a step of 400 − 64 = 336. Windows start at tokens 0, 336,
   672 and so on, and each one shares its last 64 tokens with the next.
3. Map each window back to the original text through the offsets, so a piece is an exact
   substring of the page and no text is re-spelled. Prefix the page header to it.
4. A page of 704 tokens (the median) gives two pieces: tokens 0–399 and 336–703.

**Why these numbers:**
- **The model limit is 512 tokens.** The median page is 704 tokens, and 1,852 of 2,555 pages
  (72%) are longer than 512. Embedding whole pages would silently drop their ends.
- **Why 400, not 512.** Each piece also carries the header (9–13 tokens) and the model's two
  special tokens, `[CLS]` and `[SEP]`. The longest full piece is therefore 416 tokens, safely
  under 512. A question (median 37, at most 89 text tokens) plus a piece also fits the MiniLM
  re-ranker's 512-token input in step 8. bge-reranker-base uses a different tokenizer (XLM-R),
  where the same piece is longer; see step 8.
- **Why a 64-token overlap (16%).** A sentence or table row that straddles a cut appears whole
  in at least one piece. The cost is about 19% more pieces (step 400 / 336 = 1.19).
- **The result:** 6,151 pieces, or 2.4 per page. 3,603 of them are full 400-token windows;
  the rest are page tails.
- **The numbers were chosen by reasoning, not tuned.** No grid over size and overlap was run.

**What is lost at the boundaries, and how it is handled:**
- **A cut inside a table** costs nothing at answer time, because the LLM receives the whole
  page, not the piece (this is the "small-to-big" pattern).
- **A statement that continues onto the next page** is not handled. 7 of the 34 questions need
  2–3 pages. A next step is to join such pages.

### 3. Embeddings and the vector index

- **Dense search** means search by embedding vectors: a model turns text into a list of 384
  numbers so that texts with similar meaning get nearby vectors.
- Each piece is embedded with [bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5):
  384 dimensions, 33M parameters. Vectors are L2-normalized (scaled to length 1), so the
  inner product equals cosine similarity.
- Queries get bge's retrieval instruction: `Represent this sentence for searching relevant
  passages: `.
- The index is [FAISS](https://github.com/facebookresearch/faiss/wiki/Faiss-indexes)
  `IndexFlatIP`, an exact search that compares the query with every vector. Its size is
  6,151 × 384 floats × 4 bytes = 9,447,936 B ≈ 9.4 MB. At this size, approximate indexes
  such as HNSW (a graph index) or IVF (a cluster index) add tuning and recall loss for no
  speed gain.
- **Small-to-big:** search runs over pieces, and a page's score is its best piece's score.

### 4–5. Dense search, BM25 and fusion (`src/retrieve.py`)

- **Dense** search finds pages whose meaning is close to the question.
- **BM25** ([rank_bm25](https://github.com/dorianbrown/rank_bm25)) scores exact word
  overlap over the full page text, with stop words removed. Rare words count more than common
  ones, and repeating a word gives diminishing returns.
- **Reciprocal Rank Fusion** ([Cormack et al., 2009](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf))
  merges the two ranked lists. Each list is the top 100 *pages* (dense collapses pieces to
  pages first), and `score(page) = Σ 1 / (60 + rank)`. For example, a page ranked
  1st by dense and 3rd by BM25 scores 1/61 + 1/63 = 0.0323, and a page ranked 2nd by dense
  only scores 1/62 = 0.0161. Ranks are used instead of raw scores because BM25 scores are
  unbounded while cosine is between −1 and 1.
- **Measured outcome:** on this data, fusion is worse than dense alone (see Results).

### 6. Metadata filter ("self-query": the query itself supplies the filter)

A regex finds the company name and the latest year or quarter in the question, and search
runs only inside matching filings. `FY2022` is normalized to `2022` first.
- **Company:** the full name or its first word (`Lockheed`), not tickers.
- **Year:** if several are named, the latest one. A quarter (`Q2`) narrows the search to that
  quarter's 10-Q.
- **No match:** if no filing matches the year, the filter keeps all of that company's
  filings.

- *"What is 3M's FY2018 capex?"* searches only `3M_2018_10K`.
- *"Does 3M maintain a stable dividend?"* names no year, so it searches all three 3M filings.
- *"Tesla FY2022 revenue?"* names no known company, so there is no filter.

FAISS stores only vectors, so the filter is passed as an `IDSelectorBatch` of the allowed piece
row IDs.

### 7. Metric expansion (`src/metrics.py`)

Questions ask for derived metrics, but pages list raw line items. 20 rules add the statement
words behind a metric. For example, `quick ratio` adds `balance sheet current assets cash
equivalents receivables inventories total current liabilities`.

*Caveat:* the rules were written with the public question list in view, test questions
included, so "+exp" test numbers are not clean held-out numbers.

### 8. Optional re-ranker (`+rr`, `+rrb`)

A cross-encoder reads the question and a piece **together** and outputs a relevance score.
That is more accurate than comparing two separately computed vectors, but it is too slow to
run on all 6,151 pieces. So it only re-orders the first stage's top 20 pages, scoring every
piece of each page and keeping the best one. Its score *replaces* the first-stage score for
those 20 pages; it is not mixed with it.

| Flag | Model | Size | License |
|---|---|---|---|
| `+rr` | [cross-encoder/ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) | 22.7M params, 91 MB | Apache-2.0 |
| `+rrb` | [BAAI/bge-reranker-base](https://huggingface.co/BAAI/bge-reranker-base) | 278M params, 1.1 GB | MIT |

**Result: rejected.** On dev, MiniLM lowered hybrid + filter from 0.60 to 0.50, and bge-base lowered it to 0.10. On test, MiniLM moved dense + filter from 0.56 to 0.42 but hybrid + filter from 0.31 to 0.40; bge-base gave 0.29 on both. On the test split they cost about 4.7 s and 28 s per question on CPU (full table in
[Results](#results)).

**Why.** Both models were trained on web-search passages (MS MARCO-style: Bing queries paired with web
paragraphs), so they reward prose that *talks about* a metric over the statement table that *holds* it. Take the 3M FY2018 capital-expenditure (capex) question. The cash-flow statement page (gold,
containing "(1,577)") was ranked 10th by the first stage, then 12th by MiniLM and 15th by
bge-base.
- **MiniLM** put first an MD&A page (Management's Discussion and Analysis, the narrative part
  of a 10-K) about capital spending, which does not contain the number.
- **bge-base** put first a geographic table whose "Total Company" row *does* show $1,577. It is
  a valid source, just not the page FinanceBench marks as gold. So page-level gold scoring also
  under-counts valid alternatives, for every retriever.

Two more caveats:
- **Truncation.** bge-base's XLM-R tokenizer makes pieces longer: with a median-length question,
  1,339 of 6,151 pieces (22%) exceed its 512-token input and lose up to 121 tokens from their
  end. This was not fixed; shorter windows for bge would be needed.
- **Weak scores.** Both models rate even "Purchases of property, plant and equipment (1,577)"
  as barely relevant to a capex question (MiniLM logit −11.2 against −11.4 for an unrelated
  sentence). They rank it correctly but with little margin, which suggests a domain mismatch.

A re-ranker fine-tuned on financial tables is the next thing to try.

### 9. Answer generation (`src/answer.py`, `src/llm.py`)

**Model and settings:**
- The top 5 pages, each with its `page_id`, go to [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)
  (4-bit quantized `q4_K_M` build: weights stored in about 4 bits each) in Ollama.
- Temperature is 0 with seed 42, the context window is 8,192 tokens and output is capped at
  600 tokens. The prompt averages 4.9k tokens.

**Rules in the system prompt:**
- Use only the given pages.
- Put a `[page_id]` after every fact.
- Show formulas for calculations.
- Answer `NOT FOUND` if the pages do not contain the answer.

**Why not the default tag.** The `qwen3:4b` tag is a thinking-only build that ignores
`think:false` and took over 10 minutes per question here, so the separate instruct build is
used.

### 10. Hallucination checks (`src/eval_answers.py`, UI)

- **Citation validity:** every cited `page_id` must be one of the retrieved pages. The UI shows
  a warning when it is not, or when an answer cites nothing.
- **Number support** (an offline metric in `eval_answers.py`, not shown in the UI): the share
  of numbers in an answer that also appear in the retrieved text, within 0.1%. It ignores `$`,
  commas and `%`, and does no unit conversion, so "$1.6 billion" does not match "1,577"
  (million). Whole numbers from 1990 to 2030 are skipped as years, which also skips amounts
  like $2,018M. The reported 87% is the mean over answers that contain at least one number.
- **Blind spot:** both checks miss a wrong yes/no conclusion when its numbers are right. See
  [Where it fails](#where-it-fails).

## Evaluation

| Metric | Meaning | Example |
|---|---|---|
| Recall@5 | Share of a question's gold pages found in the top 5, averaged over questions | 1 of 2 gold pages found → 0.5 |
| Precision@5 | Share of the top 5 that are gold | 1 gold in top 5 → 0.2; the maximum here is 0.25 (1.25 gold pages per question) |
| Hit@5 | 1 if any gold page is in the top 5 | |
| MRR | Mean of 1 ÷ rank of the first gold page | first gold at rank 4 → 0.25 |
| DocAcc@5 | Share of the top 5 from the gold filing | catches wrong-year results |
| Faithfulness | Share of numbers in the answer found in the retrieved text | |
| Correctness | Graded by hand against gold | [`results/manual_grades_test.csv`](results/manual_grades_test.csv) |

Significance uses an exact McNemar test on Hit@5: a paired test that looks only at the
questions where two retrievers disagree.

## Results

**Retrieval** (10 dev questions, 24 test questions):

| Retriever | Dev Recall@5 | Test Recall@5 | Test Recall@10 | Test Precision@5 | Test MRR | s / question (test) |
|---|---|---|---|---|---|---|
| BM25 only | 0.10 | 0.21 | 0.21 | 0.04 | 0.09 | – |
| Dense only | 0.45 | 0.48 | 0.60 | 0.11 | 0.42 | – |
| Hybrid (dense + BM25, RRF) | 0.40 | 0.23 | 0.44 | 0.05 | 0.18 | – |
| Dense + filter | 0.50 | 0.56 | 0.66 | 0.13 | 0.46 | – |
| Hybrid + filter | 0.60 | 0.31 | 0.56 | 0.07 | 0.23 | – |
| Dense + filter + MiniLM re-rank | 0.50 | 0.42 | 0.58 | 0.08 | 0.27 | 4.56 |
| Hybrid + filter + MiniLM re-rank | 0.50 | 0.40 | 0.50 | 0.08 | 0.21 | 4.87 |
| Dense + filter + bge-base re-rank | 0.20 | 0.29 | 0.44 | 0.06 | 0.23 | 28.36 |
| Hybrid + filter + bge-base re-rank | 0.10 | 0.29 | 0.35 | 0.06 | 0.18 | 28.83 |
| Dense + filter + expansion† | 0.60 | 0.64 | 0.80 | 0.15 | 0.47 | – |
| **Hybrid + filter + expansion† (chosen on dev)** | 0.70 | 0.47 | 0.63 | 0.11 | 0.27 | – |

† The expansion rules were written with the public question list in view (test included), so these rows are not clean held-out numbers. The clean headline is **dense + filter, test Recall@5 = 0.56**. Timings marked "–" were not recorded for the original runs (retrieval without a re-ranker takes well under 0.1 s on dev).

- **Fusion hurt.** At matched settings without expansion, dense has a gold page in the top 5 on 8 test questions where hybrid does not, and the reverse happens on 1. That holds with and without the filter (exact McNemar p = 0.039). With expansion on both, it is 8 against 3 (p = 0.23, not significant). BM25 alone reaches 0.21.
- **The filter is the biggest single gain.** Dense Recall@5 rises from 0.48 to 0.56. DocAcc@5 rises from 0.60 to 0.88: fewer wrong-year and wrong-company pages.
- **Re-rankers did not help the best retriever.** See step 8.
- **Selection.** Hybrid + filter + expansion won on dev by one question, so I report it unchanged. The system I would ship is dense + filter.

**Answers** (hybrid + filter + expansion, the system chosen on dev; 24 test questions, graded
by hand):

| Correct | Partly correct | Wrong | Declined (`NOT FOUND`) |
|---|---|---|---|
| 11 | 3 | 3 | 7 |

- 17 of the 18 answers that cite pages cite only retrieved pages.
- On average, 87% of the numbers in an answer appear in the retrieved text.
- Test answers take 136 s on average on a GTX 1650 (4 GB); over all 34 questions the mean is
  142 s.
- 8 of the 11 correct answers had a gold page in the top 5; the other 3 found the figure on
  another page.
- The automatic counter in `answer_eval.json` finds only 4 declines, because it checks just
  the start of each answer; 3 answers decline at the end. The hand grades count 7.
- Five annotated end-to-end examples are in [`results/demo_queries.md`](results/demo_queries.md).

## Where it fails

Of the 12 test questions whose gold page was not in the top 5:
- **Fusion pushed out a good dense hit (8).** Dense + filter + expansion had ranked the gold
  page 1st–5th.
- **Wording mismatch (1).** "Exclude M&A" appears in the filing as "organic"; the gold page
  ranked 70th.
- **No year in the question (1).** All of the company's filings are searched; the gold page
  ranked 29th.
- **Other pages outrank the statement (2).**

The model then:
- declined 6 times, and answered 6 times: 3 correct, 1 partly correct, 2 wrong.
- **Wrong conclusion with no citation (Boeing):** it quoted the Lion Air and Ethiopian Airlines
  lawsuits yet answered "No".
- **Retrieved page left unused (3M):** it refused to compute a quick ratio from a balance sheet
  it had been given.

## Web UI (bring your own model)

```powershell
.\.venv\Scripts\python.exe app.py                  # then open http://127.0.0.1:7860
```

Ask a question and the answer cites filing pages; click a citation to open that PDF page.
Below the answer are the retrieved pages, their scores and their text. Choose the model in the
panel:

| Provider | What to enter | Examples |
|---|---|---|
| `ollama` (default) | Base URL `http://localhost:11434` and a pulled model name | `qwen3:4b-instruct-2507-q4_K_M`, `llama3.2:3b` |
| `openai` | Any OpenAI-compatible base URL, a model, and a key if needed | LM Studio, llama.cpp server, vLLM, OpenAI, Groq, Ollama `/v1` |
| `anthropic` | A model and an API key (or `ant auth login`) | `claude-opus-5-5` |

API keys are used only for the request. They are never written to disk, and Gradio's in-browser
run history is turned off (`run_history=False`), so inputs are not stored in the browser either.

## Limitations and next steps

- **The evaluation set is small.** With 24 test questions, the 95% Wilson interval (a
  confidence interval for a proportion) for the
  chosen system's Hit@5 (12 of 24) is 0.31–0.69. The dev set picked the retriever by a margin
  of one question.
- **Faithfulness covers numbers only.** A claim-level judge calibrated on human labels is the
  next step.
- **Statements spanning two pages are not joined.** Ratios are computed by the LLM rather than
  in code.
- **Speed.** At 142 s per question, 1,000 queries take about 39 hours one at a time on this
  laptop. A batched GPU server (for example vLLM) or a hosted model is needed for real load.
- **Freshness.** Page content hashes let a new filing (about 150 pages) be embedded on its own
  in about 62 s and appended. Replacing changed pages needs `IndexIDMap2` (a FAISS wrapper that
  allows replacing vectors by ID), which is not built yet.
- **Built but not used:** `src/summarize.py` (LLM page summaries) and `src/ingest.py`
  (fixed 448-token chunks and heading-aware chunks).

## Repository layout

- `app.py`: the web UI. `src/`: the pipeline; `config.py` holds every setting.
- `data/raw/`, `data/processed/`, `data/index/`: PDFs and generated files, not committed.
- `eval/`: the question set (`questions.jsonl`) and the document list (`docs.txt`).
- `results/`: retrieval and answer evaluations, hand grades and demo queries.
- `write-up/`: the 2-page write-up (`writeup.md` → `render.py` → `writeup.pdf`).

_Video link: to be added._
