"""Query expansion for financial metrics (fix C).

Problem it solves: questions ask for DERIVED metrics ("quick ratio", "net PPNE", "ROA"),
but the evidence pages list RAW line items ("Total current assets", "Property, plant and
equipment - net"). Neither BM25 nor a small embedding model reliably bridges that gap.

Each entry maps a metric (regex over the lower-cased question) to the statement and line
items its inputs come from: textbook definitions, not tuned per question. The list covers
common analyst metrics; it was written with the public FinanceBench question set in view,
so it is evaluated on the dev split only and reported as such.
"""
from __future__ import annotations

import re

METRICS: list[tuple[str, str]] = [
    (r"quick ratio|acid.test", "balance sheet current assets cash equivalents receivables "
     "inventories total current liabilities"),
    (r"current ratio|working capital", "balance sheet total current assets total current liabilities"),
    (r"gross (margin|profit)", "income statement net sales revenue cost of sales cost of goods sold gross profit"),
    (r"operating (margin|income|profit)", "income statement operating income revenue net sales"),
    (r"net (profit )?margin|net income", "income statement net income revenue net sales"),
    (r"ebitda", "income statement operating income cash flow statement depreciation amortization"),
    (r"capex|capital expenditure|capital.intensive", "cash flow statement purchases of property plant "
     "and equipment capital expenditures"),
    (r"pp&?n?e\b|ppne|property,? plant", "balance sheet property plant and equipment net accumulated depreciation"),
    (r"return on assets|\broa\b", "income statement net income balance sheet total assets"),
    (r"return on equity|\broe\b", "income statement net income balance sheet total equity"),
    (r"asset turnover", "income statement revenue net sales balance sheet total assets"),
    (r"inventory turnover|sold its inventory", "income statement cost of sales balance sheet inventories"),
    (r"accounts receivable|\bnet ar\b|receivables", "balance sheet accounts receivable net"),
    (r"dividend", "cash flow statement dividends paid shareholders per share"),
    (r"free cash flow", "cash flow statement net cash provided by operating activities purchases of "
     "property plant and equipment"),
    (r"effective tax rate|tax rate", "income statement income before income taxes provision for income taxes"),
    (r"cagr|growth rate|revenue growth", "income statement total revenues net sales"),
    (r"debt.to.equity|leverage|total debt", "balance sheet long-term debt short-term borrowings total equity"),
    (r"interest coverage", "income statement operating income interest expense"),
    (r"restructuring", "restructuring charges costs income statement"),
]


def expand(question: str) -> str:
    """Return the expansion terms for every metric named in the question ('' if none)."""
    low = question.lower()
    return " ".join(terms for pattern, terms in METRICS if re.search(pattern, low))
