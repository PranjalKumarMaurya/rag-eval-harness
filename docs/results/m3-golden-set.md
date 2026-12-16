# M3 golden set

`data/golden/golden.jsonl` holds 50 questions about the Reserve Bank of India's Master Directions for commercial banks. Each answerable question gives its evidence as (document, page, exact quote); the quotes are RBI's text, copied from the parsed pages. A model drafted candidates from sampled pages; a reviewer checked each against the RBI PDF and kept, edited or rejected it; the unanswerable questions were written for the set and checked by searching every page.

- Written by: claude-haiku-5-5 (45), claude-opus-5-5 (5)
- Checked against the PDFs by: claude-opus-5-5 (50)
- Spot-checked by the owner: the 15 test questions on 2026-12-16 (PDF page, quote found, answer matches), all correct; one line each in `data/golden/spot_check.jsonl`
- Test split lock (SHA-256 of the test items): `3dd3b337d87bbe54a0f4a73e0bbd8421fbe03c52dffdee0744257610fc3320bd`

## Questions by type and split

| type | dev | test | total |
| --- | --- | --- | --- |
| lookup | 8 | 4 | 12 |
| number | 7 | 3 | 10 |
| table | 6 | 2 | 8 |
| formula | 4 | 2 | 6 |
| multi | 6 | 3 | 9 |
| unanswerable | 4 | 1 | 5 |
| **total** | 35 | 15 | 50 |

Multi questions: 6 join two sections of one document (at least two pages apart), 3 join two documents.

## Questions by document

30 documents are cited; a question counts once for each document it cites, so the column adds up to more than 50.

| document | questions | in test |
| --- | --- | --- |
| rbi-13136 | 1 | 0 |
| rbi-13137 | 2 | 1 |
| rbi-13138 | 1 | 0 |
| rbi-13139 | 2 | 1 |
| rbi-13140 | 2 | 2 |
| rbi-13141 | 2 | 0 |
| rbi-13143 | 2 | 2 |
| rbi-13144 | 1 | 1 |
| rbi-13145 | 3 | 0 |
| rbi-13146 | 1 | 0 |
| rbi-13147 | 1 | 0 |
| rbi-13148 | 2 | 1 |
| rbi-13151 | 2 | 1 |
| rbi-13152 | 2 | 0 |
| rbi-13153 | 2 | 0 |
| rbi-13155 | 2 | 1 |
| rbi-13156 | 2 | 1 |
| rbi-13157 | 1 | 0 |
| rbi-13158 | 1 | 0 |
| rbi-13159 | 3 | 0 |
| rbi-13160 | 1 | 0 |
| rbi-13161 | 1 | 1 |
| rbi-13164 | 1 | 0 |
| rbi-13165 | 1 | 0 |
| rbi-13166 | 1 | 0 |
| rbi-13167 | 2 | 1 |
| rbi-13399 | 2 | 1 |
| rbi-13400 | 1 | 1 |
| rbi-13705 | 1 | 0 |
| rbi-13729 | 2 | 1 |

## Drafting

Model claude-haiku-5-5, prompt m3-draft-v1, m3-draft-v2.

| calls | failed calls | input tokens | output tokens | cost (USD) |
| --- | --- | --- | --- | --- |
| 108 | 0 | 189,485 | 83,518 | 0.0607 |

- Tasks drafted: 108; with a draft: 108; without one (refused, cut off or unreadable): 0
- Drafts breaking a rule when they arrived: 15 of 108 (14%)
- Drafts with a quote not on its page: 4 of 108 (4%)

## Review

By prompt version:

| prompt | drafts | kept |
| --- | --- | --- |
| m3-draft-v1 | 90 | 42 |
| m3-draft-v2 | 18 | 3 |

| drafts | kept as drafted | kept after an edit | rejected | not reviewed |
| --- | --- | --- | --- | --- |
| 108 | 25 | 20 | 63 | 0 |

Why drafts were rejected (a checklist question answered no, or another reason):

| reason | rejected |
| --- | --- |
| asks about the document itself | 32 |
| not needed: stronger or more varied items of this type were kept | 10 |
| Answer fully supported by the quotes? | 4 |
| a worked example's figure, not a rule | 3 |
| One correct answer across all 37 directions? | 2 |
| repeal boilerplate that every direction carries | 2 |
| Self-contained: no "this direction/section/page", and the scope is named? | 1 |
| a worked example's date; rbi-13400 has its own example | 1 |
| history, not a rule a bank follows | 1 |
| not a multi question: both pages state the same limit | 1 |
| not a multi question: one page holds the whole answer | 1 |
| not a multi question: the second page adds nothing to the answer | 1 |
| not a number question: the answer is the customer's consent | 1 |
| not a table question: the answer is stated in a sentence, not read from the table | 1 |
| not a two-document question: one page holds the whole answer | 1 |
| the answer does not answer the question | 1 |

Decisions made by: claude-opus-5-5 (113).
Questions written for the set, not drafted from a sampled page: 5 (5 unanswerable).

## Wording overlap

For each answerable question: the share of its content words (lower case, stopwords removed, a final s dropped) that appear among the content words of its quotes. 1.0 means every word of the question is in the quotes, so a retriever matching words would find them easily; a question asked in a banker's own words scores lower. Unanswerable questions have no quotes and are left out.

| type | questions | min | lower quartile | median | upper quartile | max | under 0.5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| all | 45 | 0.00 | 0.17 | 0.25 | 0.35 | 0.69 | 41 of 45 (91%) |
| lookup | 12 | 0.10 | 0.21 | 0.32 | 0.39 | 0.45 | 12 of 12 (100%) |
| number | 10 | 0.07 | 0.20 | 0.25 | 0.52 | 0.69 | 7 of 10 (70%) |
| table | 8 | 0.00 | 0.08 | 0.13 | 0.22 | 0.33 | 8 of 8 (100%) |
| formula | 6 | 0.05 | 0.14 | 0.21 | 0.31 | 0.40 | 6 of 6 (100%) |
| multi | 9 | 0.18 | 0.25 | 0.31 | 0.35 | 0.52 | 8 of 9 (89%) |

Distribution, all answerable questions:

| overlap | questions |
| --- | --- |
| [0.0, 0.1) | 5 |
| [0.1, 0.2) | 8 |
| [0.2, 0.3) | 13 |
| [0.3, 0.4) | 11 |
| [0.4, 0.5) | 4 |
| [0.5, 0.6) | 2 |
| [0.6, 0.7) | 2 |
| [0.7, 0.8) | 0 |
| [0.8, 0.9) | 0 |
| [0.9, 1.0] | 0 |

## Limits, and what the later modules do about them

- **Size.** A share measured on 50 questions is uncertain by about ±14 percentage points (95 per cent, at a share near one half); on the 15 test questions, by about ±25. Results from M4 on carry confidence intervals, and the set grows if a comparison needs it.
- **Who checked it.** Models wrote the questions and a model checked them against the PDFs; no banking expert did. The owner then spot-checked the 15 test questions the same way: each quote found on its PDF page, each answer matching it. Each answer is RBI's own text, so anyone can check one by finding its quote on the PDF page.
- **Rules repeat.** RBI states some rules in more than one direction, or twice in one. Retrieval is scored on the quote's text wherever it is found, not only on the page given.
- **Rules in force now and from April 1, 2027 sit side by side** (for example rbi-13399 and rbi-13159). Questions whose answer could differ name their direction; an answer taken from the other direction is wrong.
- **Answer wording.** The answers are short and canonical. Generated answers are judged on meaning (numbers by value and unit), not by matching words.
