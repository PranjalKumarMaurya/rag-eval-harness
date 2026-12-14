# M2 parse report

`scripts/parse_corpus.py` parsed every direction in `data/manifest.csv` into
`data/parsed/pages.jsonl`: one record per PDF page with its cleaned Markdown, title and citation
URL. Parser: pymupdf4llm 2.2 on PyMuPDF 2.2, layout engine,
OCR off. Each PDF is checked against its manifest SHA-256 before parsing.

pages.jsonl SHA-256: `4d2b40198f5299a3c5d06954e42e1a9ec9b55d04524ca01b72aa8e45c9e5fd6e`

## Corpus totals

| documents | pages | chars | approx. tokens (chars / 4) | low_text pages | repeated lines removed | page numbers removed |
| --- | --- | --- | --- | --- | --- | --- |
| 37 | 2641 | 4,816,739 | 1,204,184 | 1 | 164 | 2576 |

## Per document

| document | pages | chars | low_text pages | repeated lines removed | page numbers removed |
| --- | --- | --- | --- | --- | --- |
| rbi-13136 | 167 | 264,406 | 0 | 0 | 162 |
| rbi-13137 | 105 | 202,062 | 0 | 0 | 102 |
| rbi-13138 | 14 | 20,909 | 0 | 0 | 13 |
| rbi-13139 | 44 | 81,475 | 0 | 0 | 41 |
| rbi-13140 | 161 | 305,531 | 0 | 0 | 160 |
| rbi-13141 | 103 | 211,565 | 0 | 0 | 102 |
| rbi-13143 | 120 | 182,288 | 0 | 0 | 116 |
| rbi-13144 | 30 | 52,649 | 0 | 0 | 29 |
| rbi-13145 | 61 | 110,456 | 0 | 0 | 61 |
| rbi-13146 | 52 | 94,898 | 0 | 0 | 50 |
| rbi-13147 | 174 | 325,737 | 0 | 0 | 173 |
| rbi-13148 | 94 | 158,909 | 0 | 0 | 93 |
| rbi-13149 | 20 | 30,821 | 0 | 0 | 19 |
| rbi-13150 | 48 | 93,428 | 0 | 0 | 47 |
| rbi-13151 | 57 | 100,335 | 0 | 0 | 56 |
| rbi-13152 | 56 | 113,591 | 0 | 0 | 54 |
| rbi-13153 | 53 | 80,594 | 0 | 0 | 52 |
| rbi-13154 | 74 | 119,402 | 0 | 0 | 72 |
| rbi-13155 | 34 | 68,179 | 0 | 0 | 33 |
| rbi-13156 | 153 | 296,959 | 0 | 0 | 152 |
| rbi-13157 | 25 | 47,862 | 0 | 0 | 24 |
| rbi-13158 | 8 | 11,071 | 0 | 0 | 7 |
| rbi-13159 | 414 | 822,497 | 0 | 0 | 413 |
| rbi-13160 | 41 | 66,362 | 0 | 0 | 40 |
| rbi-13161 | 68 | 113,291 | 0 | 0 | 66 |
| rbi-13162 | 37 | 68,834 | 0 | 0 | 37 |
| rbi-13163 | 11 | 17,118 | 0 | 0 | 10 |
| rbi-13164 | 65 | 111,662 | 0 | 0 | 63 |
| rbi-13165 | 14 | 19,109 | 0 | 0 | 13 |
| rbi-13166 | 31 | 57,919 | 0 | 0 | 30 |
| rbi-13167 | 14 | 28,333 | 0 | 0 | 0 |
| rbi-13168 | 37 | 65,158 | 0 | 0 | 36 |
| rbi-13319 | 12 | 17,650 | 0 | 0 | 12 |
| rbi-13399 | 85 | 163,321 | 0 | 84 | 84 |
| rbi-13400 | 81 | 146,788 | 1 | 80 | 80 |
| rbi-13705 | 49 | 95,597 | 0 | 0 | 48 |
| rbi-13729 | 29 | 49,973 | 0 | 0 | 26 |

## Cleaning rules

- A line is removed from a document when, after collapsing whitespace and replacing each run of
  digits with `#`, it appears on more than half of that document's pages (and on at least 2).
  Blank lines, Markdown table rows and bare numbers are never removed this way.
- A lone page number (1-4 digits, markup and a list dash aside) at the end of a page is removed. A
  bare number anywhere else stays: it may be body text.
- A page with fewer than 50 characters after cleaning is flagged `low_text` and kept.


## Low-text pages

- rbi-13400: pages 58

## Lines removed as repeated

Each distinct normalised line removed, with how many lines it removed in that document.

- rbi-13399: `_Reserve Bank of India (Commercial Banks - Capital Charge for Credit Risk – Standardised Approach) Directions, #_` ×84
- rbi-13400: `_Reserve Bank of India (Commercial Banks-Asset Classification, Provisioning and Income Recognition) Directions, #_` ×80
