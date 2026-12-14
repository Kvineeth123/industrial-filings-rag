# FinancialFiling Q&A: Track D write-up

**Vineeth Sai Kareti · Track D (RAG) · Scenario S2 (Gen AI for Enterprise Documents)** · [github.com/Kvineeth123/industrial-filings-rag](https://github.com/Kvineeth123/industrial-filings-rag)

## 1 · Problem and domain

Industrial companies run on long, table-heavy PDFs (maintenance reports, procedures, audits, filings), and an answer is only usable if it points to its source page. This project's domain is the financial filings of industrial companies, filed with the SEC (US Securities and Exchange Commission). They share that shape (100–200-page PDFs, tables split across pages) and come with gold answers; maintenance logs and procedures were not tested. The system answers in plain language and **cites the exact page**, so a user checks any answer in one click.

**Data.** [FinanceBench](https://arxiv.org/abs/2311.11944) ([dataset](https://huggingface.co/datasets/PatronusAI/financebench), CC BY-NC 4.0) provides analyst questions with gold answers and evidence pages; GPT-4-Turbo with retrieval failed or refused on 81% of them. My subset (Industrials, Materials, Utilities) is **34 questions over 17 documents (2,555 pages, 6 companies)**: annual 10-Ks, quarterly 10-Qs, one 8-K (event report) and one earnings release. The split is stratified by company (seed 42): **10 dev** questions for every design choice, **24 held-out test** questions.

**Why Track D.** Documents change every quarter, and answers need provenance. RAG (retrieval-augmented generation) indexes new documents without training and cites pages. Fine-tuning (B) bakes facts into weights that go stale and cannot cite; agents (A) add coordination to a one-step task. Everything runs free and local (laptop, 4 GB GPU).

## 2 · Approach and algorithm decisions

**Pipeline:** PDF → page records (PyMuPDF text + company, document type, period) → search pieces → metadata filter → dense + BM25 (keyword) search → fusion → top-5 pages → local LLM → answer with `[page]` citations. All choices were made on dev.

| Decision | Chosen | Rejected alternative (why) |
| --- | --- | --- |
| Chunking | **Page = unit of retrieval and citation.** Pieces of ≤400 tokens with a 64-token overlap, prefixed "3M \| 10K \| 2018 \| page 60". *Tokens* = the embedder's own WordPiece sub-word tokens ("1,577" → `1` `,` `57` `##7`); 400 + a 9–13-token header + 2 special tokens ≤ 416 of its 512 limit. Set by that budget, not tuned; a page scores as its best piece (small-to-big) and the LLM reads the whole page, so a mid-table cut loses nothing. *Not handled:* statements spanning pages (7 of 34 questions need 2–3 pages). | *Whole-page embedding:* 72% of pages exceed the 512-token limit. *Fixed 448-token chunks* (built): break the page citation, feed half-tables. *LLM page summaries* (built, dropped): 2,555 LLM calls that can themselves hallucinate. |
| Embedding | [bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5): 384 dimensions, 33M parameters. Full index in 17.6 min on CPU. | *bge-base / large:* 3–10× the parameters, so ~3–10× slower on CPU; quality not compared empirically. *Hosted:* documents leave the machine. |
| Index and fusion | [FAISS](https://github.com/facebookresearch/faiss/wiki/Faiss-indexes) exact inner-product search (6,151 × 384 × 4 B = 9.4 MB) with an ID filter. BM25 over page text. [Reciprocal Rank Fusion](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf) (RRF) of the two top-100 page lists: score = Σ 1/(60 + rank). | *HNSW / vector DB:* nothing to gain at 6k vectors. *Weighted score sum:* scales differ; a weight tuned on 10 questions overfits. *Cross-encoder re-rankers:* tested and rejected (Section 3). |
| Query analysis | Regex finds company and latest year/quarter; search runs only in those filings. 20 rules expand metric names ("quick ratio" → cash, receivables, current liabilities). | *No filter:* 60% of dense top-5 pages from the right filing (88% filtered). *HyDE (embed an LLM-written draft answer):* one more slow generation. |
| Generator | [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507), 4-bit, via Ollama, temperature 0. About 4.9k prompt tokens. | *Default `qwen3:4b`:* thinking-only, >10 min per question. |
| Hallucination control | Prompt: cite `[page_id]` per fact, else NOT FOUND. UI flags citations to non-retrieved pages; the evaluation checks each number appears in the retrieved text. | *LLM-as-judge:* needs a stronger second model; numbers can be checked exactly. |

## 3 · Results and error analysis

Recall@5 = share of gold pages in the top 5; Precision@5 = share of the top 5 that are gold (capped at 0.25: 1.25 gold pages per question); MRR = mean of 1 ÷ rank of the first gold page; Hit@5 = share of questions with any gold page in the top 5.

| Retriever | Dev Recall@5 | Test Recall@5 | Test Precision@5 | Test MRR |
| --- | --- | --- | --- | --- |
| Dense only | 0.45 | 0.48 | 0.11 | 0.42 |
| Hybrid (dense + BM25, RRF) | 0.40 | 0.23 | 0.05 | 0.18 |
| Dense + filter | 0.50 | **0.56** | 0.13 | 0.46 |
| Hybrid + filter | 0.60 | 0.31 | 0.07 | 0.23 |
| Dense + filter + expansion† | 0.60 | 0.64 | 0.15 | 0.47 |
| **Hybrid + filter + expansion† (chosen on dev)** | **0.70** | 0.47 | 0.11 | 0.27 |

† I wrote the expansion rules with the public question list in view, test questions included, so these rows are not clean held-out numbers. **The clean headline is dense + filter: test Recall@5 = 0.56.** The filter is the largest gain (dense 0.48 → 0.56).

**Fusion hurt.** Without expansion, dense has a gold page in the top 5 on 8 questions where hybrid does not, the reverse on 1, both with and without the filter. Exact McNemar test (paired, on the disagreeing questions): p = 0.039. With expansion it is 8 vs 3 (p = 0.23). BM25 alone reaches 0.21. Hybrid won dev by one question, so I report it unchanged; I would ship dense + filter.

**Re-rankers did not help either.** A cross-encoder (a model that reads question and piece together) re-ordered the top 20 pages. MiniLM-L6 (~4.7 s per question on CPU) took dense + filter's test Recall@5 from 0.56 to 0.42 (hybrid + filter rose 0.31 → 0.40); bge-reranker-base (~28 s) gave 0.29. MiniLM also lost on dev, so neither was adopted. Both are trained on web-search passages: on 3M capex, MiniLM put first a prose page without the figure, while bge's top page did show $1,577 but is not the gold page, so gold-page scoring also under-counts valid sources.

**Answers** (chosen system, prompt v1, hand-graded vs gold, `results/manual_grades_test.csv`): **11 of 24 correct**, 3 partly correct, 3 wrong, 7 declined (NOT FOUND). 17 of 18 citing answers cite only retrieved pages; 8 of the 11 correct had a gold page in the top 5. On average 87% of an answer's numbers appear in the retrieved text (within 0.1%, no unit conversion); 136 s per answer. Five annotated examples: `results/demo_queries.md`.

**Where it fails** (12 test questions with no gold page in the top 5). **(a) Fusion pushed out a good dense hit (8):** dense + filter + expansion had it at rank 1–5. Hypothesis: gold pages are number-heavy tables, while long templated questions ("Assume that you are a public equities analyst…") share words with prose pages. **(b) Wording or period (2):** "exclude M&A" is "organic" in the filing (rank 70); a dividend question with no year searches all three 3M filings (rank 29). **(c) Other pages outrank the statement (2):** Boeing net PP&E, AES ROA. On these misses the model declined 6 times and answered 6 (3 correct as figures repeat elsewhere, 1 partly, 2 wrong). **Blind spot:** on Boeing's legal cases it quotes the Lion Air and Ethiopian Airlines lawsuits yet answers "No" with no citation; a number check cannot catch a wrong conclusion. **A stricter prompt was rejected.** v2 forced a STATUS / ANSWER / EVIDENCE / CALCULATION / MISSING format and was written after reading these failures (post hoc). It fixed the format (34/34) and the Boeing case but scored 10 correct / 8 wrong (v1: 11 / 3): ANSWER comes before CALCULATION, so the 4B model commits to a number first, and PARTIAL invited substitute figures.

## 4 · Production and limitations

**Production consideration: freshness and scale.** `src/update_index.py` compares each page's content hash and re-embeds only new or changed pages (FAISS `remove_ids` plus the piece list kept in step). Tested on a copy: re-adding a 14-page filing took 10.5 s and two edited pages 1.8 s, against ~18 min for a full rebuild, with vectors identical to the full build. BM25 is rebuilt at start-up. Generation, not the 9.4 MB search, is the bottleneck: at 142 s per question (mean over all 34), 1,000 queries take ~39 h sequentially on this laptop, so production needs a batched GPU server (e.g. vLLM) or a hosted model. Out-of-scope questions should stop before the LLM: "Tesla FY2022 revenue?" was correctly NOT FOUND but cost 67 s.

**Limitation before deployment: the evaluation is too small and faithfulness covers numbers only.** 24 test questions give a 95% Wilson interval of 0.31–0.69 for the chosen system's Hit@5 (12 of 24 with a gold page in the top 5), and a one-question dev margin picked the retriever. Needed: all 150 FinanceBench questions plus the firm's own, and a claim-level faithfulness judge calibrated on human labels.

**Next steps:** ship dense + filter; try a table-aware or fine-tuned re-ranker; join statements spanning two pages; compute ratios in code, not by LLM arithmetic.
