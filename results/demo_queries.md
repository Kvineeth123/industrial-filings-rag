# Five end-to-end demo queries with faithfulness notes

These come from the full run (`results/answers_all.jsonl`): `hybrid+meta+exp` retrieval, the top 5 pages, and `qwen3:4b-instruct-2507-q4_K_M` at temperature 0. The Tesla query was run separately with `python -m src.answer --query`.

How to read the notes:
- **Faithful** means every claim in the answer is supported by the retrieved pages it cites.
- **Correct** compares the answer with the FinanceBench gold answer.

## 1. Direct lookup: 3M FY2018 capex (financebench_id_03029, test)

**Question.** What is the FY2018 capital expenditure amount (in USD millions) for 3M? Rely on the cash flow statement.

**Retrieved, in rank order.** The gold page is marked *.
1. 3M_2018_10K#p0082
2. 3M_2018_10K#p0038
3. **3M_2018_10K#p0059*** (cash flow statement)
4. 3M_2018_10K#p0046
5. 3M_2018_10K#p0048

**Answer (shortened).** "$1,577 million … 'Purchases of property, plant and equipment (PP&E)' … [3M_2018_10K#p0059]"

**Gold.** $1,577.

**Annotation.** Faithful and correct. The cited page is the gold page, and the number appears on it.

## 2. Explanation: Amcor restructuring liability, Q2 FY2023 (financebench_id_01936, test)

**Retrieved.** The gold page is marked *.
1. **AMCOR_2023Q2_10Q#p0014***
2. AMCOR_2023Q2_10Q#p0011
3. AMCOR_2023Q2_10Q#p0041
4. AMCOR_2023Q2_10Q#p0027
5. AMCOR_2023Q2_10Q#p0004

**Answer (shortened).** "$93 million: Employee Costs $81 million, Fixed Asset Related Costs $2 million, Other Costs $10 million [p0014] … tied to the Russia-Ukraine conflict and exit from Russia [p0011]"

**Gold.** 87% of the restructuring liability is employee-related.

**Annotation.** Faithful and correct: 81 ÷ 93 = 87%. Every figure is on p0014.

## 3. Calculation: Lockheed Martin 2-year revenue CAGR, FY2020–FY2022 (financebench_id_03718, test)

**Retrieved.** The gold page (p0062) is **not** in the top 5; hybrid ranked it 11th.
1. LOCKHEEDMARTIN_2022_10K#p0070
2. LOCKHEEDMARTIN_2022_10K#p0040
3. LOCKHEEDMARTIN_2022_10K#p0034
4. LOCKHEEDMARTIN_2022_10K#p0080
5. LOCKHEEDMARTIN_2022_10K#p0106

**Answer (shortened).** "Net sales 2020 = $65,398M, 2022 = $65,984M [p0034]; (65,984 / 65,398)^(1/2) − 1 = 0.449% → **0.4%**"

**Gold.** 0.4%.

**Annotation.** Faithful and correct, even though retrieval missed. The same totals appear on the MD&A page p0034, which the model cited. Formula and arithmetic are shown.

## 4. Failure, wrong conclusion: Boeing legal battles, FY2022 (financebench_id_01091, test)

**Retrieved.** The gold page (p0112) is **not** in the top 5; hybrid ranked it 8th, dense 2nd.
1. BOEING_2022_10K#p0003
2. BOEING_2022_10K#p0018
3. BOEING_2022_10K#p0022
4. BOEING_2022_10K#p0004
5. BOEING_2022_10K#p0062

**Answer (shortened).** "No, Boeing has not reported any materially important ongoing legal battles … While the document mentions legal proceedings resulting from the … Lion Air Flight 610 and … Ethiopian Airlines Flight 302 [accidents], these are described as past incidents …"

**Gold.** Yes: multiple lawsuits from the 2018 Lion Air and 2019 Ethiopian Airlines crashes.

**Annotation.** **Not faithful, and wrong.** Retrieved page BOEING_2022_10K#p0018 describes lawsuits from those crashes, yet the model concludes "No" and cites nothing. The number-based faithfulness check passes (it finds no unsupported numbers), so it misses this. Claim-level checking is listed as a limitation in the write-up.

## 5. Out of scope: Tesla (not in the corpus)

**Question.** What was Tesla's total revenue in FY2022?

**Retrieved.** No company was detected, so search ran across all filings:
1. BOEING_2022_10K#p0115
2. BOEING_2022_10K#p0114
3. AES_2022_10K#p0182
4. BOEING_2018_10K#p0113
5. LOCKHEEDMARTIN_2022_10K#p0080

**Answer.** "NOT FOUND, the provided filing pages do not contain any information about Tesla or its financials." It took 67.3 s, with 4,760 prompt tokens and 20 output tokens.

**Annotation.** Correct abstention, with no invented numbers. It was wasteful, though: a pre-check ("no known company named") could refuse in milliseconds instead of spending 67 s on the LLM.
