# Five end-to-end demo queries with faithfulness notes

These come from the full run with the default system. Retrieval is `hybrid+meta+exp` (top 5
pages), the model is `qwen3:4b-instruct-2507-q4_K_M` at temperature 0, and the prompt is v1;
the answers are in `results/answers_all.jsonl`. The Tesla query was run separately with
`python -m src.answer --query`.

Each example shows:
- **Retrieved pages,** in rank order, with the gold evidence page marked ★.
- **Retrieved context:** the excerpt of the retrieved text that the answer rests on, copied
  from `data/processed/pages.jsonl` with whitespace collapsed.
- **The answer,** shortened.
- **A faithfulness note** (is every claim supported by the retrieved text?) and **correctness**
  (does it match FinanceBench's gold answer?).

---

## 1. Direct lookup: 3M FY2018 capex (`financebench_id_03029`, test)

**Question.** What is the FY2018 capital expenditure amount (in USD millions) for 3M? Rely on the cash flow statement.

**Retrieved pages:**
1. `3M_2018_10K#p0082`
2. `3M_2018_10K#p0038`
3. **`3M_2018_10K#p0059` ★** (cash-flow statement)
4. `3M_2018_10K#p0046`
5. `3M_2018_10K#p0048`

**Retrieved context** (`3M_2018_10K#p0059`):
> Investing Activities · Purchases of property, plant and equipment (PP&E) (1,577) (1,373) (1,420) · Proceeds from sale of PP&E and other assets 262 49 58 …

**Answer.** "$1,577 million … 'Purchases of property, plant and equipment (PP&E)' … [3M_2018_10K#p0059]"

**Gold.** $1,577.

**Faithful: yes. Correct: yes.** The number is copied from the cited gold page; the 2018 column is the first of the three.

## 2. Explanation: Amcor restructuring liability, Q2 FY2023 (`financebench_id_01936`, test)

**Retrieved pages:**
1. **`AMCOR_2023Q2_10Q#p0014` ★**
2. `AMCOR_2023Q2_10Q#p0011`
3. `AMCOR_2023Q2_10Q#p0041`
4. `AMCOR_2023Q2_10Q#p0027`
5. `AMCOR_2023Q2_10Q#p0004`

**Retrieved context** (`AMCOR_2023Q2_10Q#p0014`):
> ($ in millions) Employee Costs · Fixed Asset Related Costs · Other Costs · Total … Liability balance at December 31, 2022 $ 81 $ 2 $ 10 $ 93 · The Company expects the majority of the liability …

**Answer.** "$93 million: Employee Costs $81 million, Fixed Asset Related Costs $2 million, Other Costs $10 million [p0014] … tied to the Russia-Ukraine conflict and exit from Russia [p0011]"

**Gold.** 87% of the restructuring liability is employee-related.

**Faithful: yes. Correct: yes.** 81 ÷ 93 = 87%, and every figure is on p0014.

## 3. Calculation, rescued after a retrieval miss: Lockheed Martin revenue CAGR, FY2020–FY2022 (`financebench_id_03718`, test)

**Retrieved pages.** The gold page (`p0062`, the income statement) is **not** in the top 5; hybrid ranked it 11th.
1. `LOCKHEEDMARTIN_2022_10K#p0070`
2. `LOCKHEEDMARTIN_2022_10K#p0040`
3. `LOCKHEEDMARTIN_2022_10K#p0034`
4. `LOCKHEEDMARTIN_2022_10K#p0080`
5. `LOCKHEEDMARTIN_2022_10K#p0106`

**Retrieved context** (`LOCKHEEDMARTIN_2022_10K#p0034`, the MD&A section):
> Total net sales $ 65,984 $ 67,044 $ 65,398 · Substantially all of our contracts are accounted for using the percentage-of-completion cost-to-cost method …

**Answer.** "Net sales 2020 = $65,398M, 2022 = $65,984M [p0034]; (65,984 / 65,398)^(1/2) − 1 = 0.449% → **0.4%**"

**Gold.** 0.4%.

**Faithful: yes. Correct: yes,** even though retrieval missed. The same totals appear on the MD&A (Management's Discussion and Analysis) page, which the model cited. The formula and the arithmetic are shown.

## 4. Failure, wrong conclusion: Boeing legal battles, FY2022 (`financebench_id_01091`, test)

**Retrieved pages.** The gold page (`p0112`) is **not** in the top 5; hybrid ranked it 8th and dense 2nd.
1. `BOEING_2022_10K#p0003`
2. `BOEING_2022_10K#p0018`
3. `BOEING_2022_10K#p0022`
4. `BOEING_2022_10K#p0004`
5. `BOEING_2022_10K#p0062`

**Retrieved context** (`BOEING_2022_10K#p0018`):
> … proceedings resulting from the October 29, 2018 accident of Lion Air Flight 610 and the March 10, 2019 accident of Ethiopian Airlines Flight 302. The amount of insurance coverage we maintain may be inadequate to cover these or other claims or liabilities.

**Answer (prompt v1).** "No, Boeing has not reported any materially important ongoing legal battles … While the document mentions legal proceedings resulting from the … Lion Air Flight 610 and … Ethiopian Airlines Flight 302 [accidents], these are described as past incidents … NOT FOUND: …"

**Gold.** Yes: multiple lawsuits followed the 2018 Lion Air and 2019 Ethiopian Airlines crashes.

**Faithful: no. Correct: no.** The retrieved text describes the proceedings, yet the model answers "No", cites nothing, and adds "NOT FOUND" at the end.
- **Number check:** passes, because there are no unsupported numbers to catch.
- **Late-decline guard:** this answer is caught by the guard added after grading (`status_conflict` = "NOT FOUND" written partway through).
- **Prompt v2:** answers this one correctly ("Yes … Lion Air … Ethiopian Airlines", with a citation). Overall, though, v2 was rejected (see the README Results).

## 5. Out of scope: Tesla (not in the corpus)

**Question.** What was Tesla's total revenue in FY2022?

**Retrieved pages.** No known company was detected, so search ran across all filings:
1. `BOEING_2022_10K#p0115`
2. `BOEING_2022_10K#p0114`
3. `AES_2022_10K#p0182`
4. `BOEING_2018_10K#p0113`
5. `LOCKHEEDMARTIN_2022_10K#p0080`

**Retrieved context.** Nothing relevant: the pages are segment and revenue tables of other companies.

**Answer.** "NOT FOUND, the provided filing pages do not contain any information about Tesla or its financials." It took 67.3 s, with 4,760 prompt tokens and 20 output tokens.

**Faithful: yes (correct abstention), and no numbers were invented.** The UI now also says "no known company in the question, so all filings were searched". The time is wasted, though: a pre-check could refuse in milliseconds instead of spending 67 s on the LLM.
