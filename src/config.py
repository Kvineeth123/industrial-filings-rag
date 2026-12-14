"""Central settings so every experiment uses the same values (reproducibility)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
INDEX_DIR = ROOT / "data" / "index"
EVAL_DIR = ROOT / "eval"
RESULTS_DIR = ROOT / "results"

# FinanceBench (Patronus AI), open-source sample of 150 questions, CC BY-NC 4.0.
# Questions: Hugging Face dataset PatronusAI/financebench. PDFs: GitHub patronus-ai/financebench.
HF_ROWS_API = ("https://datasets-server.huggingface.co/rows?dataset=PatronusAI/financebench"
               "&config=default&split=train&offset={offset}&length=100")
PDF_RAW_URL = "https://raw.githubusercontent.com/patronus-ai/financebench/main/pdfs/{name}.pdf"

# Subset: companies in asset-heavy sectors, closest to Avathon's industrial domain.
SECTORS = ["Industrials", "Materials", "Utilities"]

# Dev questions are used to tune choices (chunk size, abstain threshold);
# only the test split is used for reported numbers, so tuning cannot leak into results.
DEV_FRACTION = 0.3

# Embedding model. bge-small accepts at most 512 tokens per input, so chunks
# must stay below that once the [CLS]/[SEP] special tokens are added.
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
# Cross-encoder re-rankers, chosen by the method flag: "+rr" (small) or "+rrb" (base).
RERANK_MODELS = {
    "rr": "cross-encoder/ms-marco-MiniLM-L6-v2",   # 22.7M params, 91 MB, Apache-2.0
    "rrb": "BAAI/bge-reranker-base",               # 278M params, 1.1 GB, MIT
}
RERANK_DEPTH = 20   # candidate pages the first-stage retriever hands to the re-ranker

# Fixed-size chunker: window and overlap measured in embedding-model tokens.
FIXED_CHUNK_TOKENS = 448
FIXED_OVERLAP_TOKENS = 64

# Structure-aware chunker: sections longer than this are split on block boundaries.
STRUCT_MAX_TOKENS = 448

# Page-level records: a page counts as "table-like" when at least this share of its
# tokens are numbers. Table pages (and pages with no text) are sent to the summarizer
# as images too, because PyMuPDF text flattens table layout. Chosen on DEV evidence
# pages only: financial statements there score 0.25-0.39, so 0.30 missed some; 0.20
# flags 309 of 2,555 pages (12%).
TABLE_NUMERIC_RATIO = 0.20

# Summarizer: sliding window of neighbour text given as context for page x.
SUMMARY_MODEL = "claude-opus-5-5"
SUMMARY_EFFORT = "low"
NEIGHBOUR_CHARS = 800        # end of page x-1 and start of page x+1
SUMMARY_CONCURRENCY = 8      # parallel requests
IMAGE_DPI = 110              # page render resolution sent to the model

# Small-to-big dense retrieval: each page is split into pieces that fit bge-small's
# 512-token input (400 tokens + 64 overlap + ~15-token header + 2 special tokens),
# pieces are searched, and a page scores as its best piece. Records stay one per page.
PIECE_TOKENS = 400
PIECE_OVERLAP = 64
# bge-v1.5 recommends this prefix on short queries (not on passages).
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
DENSE_TOP_PIECES = 400   # pieces fetched before collapsing to pages
RRF_K = 60               # reciprocal rank fusion constant (Cormack et al., 2009)
EVAL_KS = (1, 3, 5, 10)

# Answer generation: a local open model served by Ollama (free, runs on-premises).
OLLAMA_URL = "http://localhost:11434"
# Qwen3-4B-Instruct-2507, 4-bit (Q4_K_M), 2.5 GB, Apache-2.0. Non-thinking build: the default
# "qwen3:4b" tag is the thinking-only 2507 build, which ignores think:false and /no_think.
GEN_MODEL = "qwen3:4b-instruct-2507-q4_K_M"
GEN_MAX_TOKENS = 600     # hard cap on output tokens, so a runaway answer cannot loop for minutes
GEN_TOP_K = 5            # retrieved pages given to the model
GEN_RETRIEVER = "hybrid+meta+exp"  # chosen on dev (Recall@5 0.70) and used for every reported
# answer. On the held-out test split dense+meta is better (0.56 vs 0.47); see README Results.
GEN_NUM_CTX = 8192       # 5 pages x ~700 tokens (up to ~6,000) + prompt + 600-token answer

SEED = 42
