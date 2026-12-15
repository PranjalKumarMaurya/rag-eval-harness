# M2 parse report

`scripts/parse_corpus.py` parsed every direction in `data/manifest.csv` into
`data/parsed/pages.jsonl`: one record per PDF page with its cleaned Markdown, title and citation
URL. Parser: pymupdf4llm 2.2 on PyMuPDF 2.2, layout engine,
OCR off. Each PDF is checked against its manifest SHA-256 before parsing.

pages.jsonl SHA-256: `f2bf86279dc2cf6fbf1afacfb57d12a5df9a0d03d9d3f206dbc6f681771dfb13`

## Corpus totals

| documents | pages | chars | approx. tokens (chars / 4) | low_text pages | repeated lines removed | page numbers removed |
| --- | --- | --- | --- | --- | --- | --- |
| 37 | 2641 | 4,811,636 | 1,202,909 | 1 | 164 | 2576 |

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
| rbi-13147 | 174 | 325,528 | 0 | 0 | 173 |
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
| rbi-13159 | 414 | 822,125 | 0 | 0 | 413 |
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
| rbi-13399 | 85 | 162,785 | 0 | 84 | 84 |
| rbi-13400 | 81 | 146,882 | 1 | 80 | 80 |
| rbi-13705 | 49 | 95,597 | 0 | 0 | 48 |
| rbi-13729 | 29 | 45,893 | 0 | 0 | 26 |

## Cleaning rules

- A line is removed from a document when, after collapsing whitespace and replacing each run of
  digits with `#`, it appears on more than half of that document's pages (and on at least 2).
  Blank lines, Markdown table rows and bare numbers are never removed this way.
- If the parser glued such a line to the start of a body line, only that part is cut. This needs at
  least 30 characters, all in bold or italics, so that a sentence that starts
  with the title is safe.
- A lone page number (1-4 digits, markup and a list dash aside) at the end of a page is removed. A
  bare number anywhere else stays: it may be body text.
- A page with fewer than 50 characters after cleaning is flagged `low_text` and kept.

## Formula repair

A page is **damaged** when its text, markup aside, has any of: U+FFFD; a Malayalam or Sinhala
letter (the PDFs store large math symbols under those codes); a run of math letters in which every
letter is doubled; a Hindi word with a foreign letter inside.

| stage | pages left to repair |
| --- | --- |
| after cleaning | 75 |
| after the text repair | 37 |
| after the glyph repair | 35 |
| after vision | 0 |

The rungs, cheapest first: text repair (lines, page), glyph repair (glyphs), then vision. 20 of the 37 pages that the text repair left hold a Markdown table.

| repair | pages |
| --- | --- |
| none | 2566 |
| lines | 38 |
| page | 0 |
| glyphs | 2 |
| vision | 35 |
| flagged | 0 |

- **lines**: the known Hindi letterhead is corrected, and a damaged line outside a table is
  replaced by the most similar run of plain PDF lines (difflib ratio of at least 0.95),
  if that text is itself sound and drops no math letter.
- **page**: the whole page becomes plain text, only if it has no Markdown table and its plain text
  is sound.
- **glyphs**: the page is parsed again after its formula font's map from glyph to text is corrected
  in memory, which gives the right letters. The page stops here only if it has no damage left, the
  guard accepts it, and it has no **stacked formula**. That is one of these, by position: a root
  sign; a formula character 0.08 to 0.9 font sizes above or below the baseline of a neighbour at
  most 2.5 font sizes away (sub- or superscript); a thin line at most 250 points long with formula
  characters above and below it (fraction). Fixed here: rbi-13159 p155, rbi-13159 p158. Stacked formulas found:
  fraction on 19, root on 7, sub- or superscript on 35. Those pages go on to vision with the corrected letters.
  The comparison with vision alone is in `m2-glyph-vs-vision.md`.
- **vision**: a model reread the page image. Its answer is accepted only if the guard,
  m2-guard-v5, finds that it
  - has no damage, and keeps at least 98% of the words outside formulas;
  - has exactly the numbers on the page, each as often as it is printed, and none added;
  - has the numbers of each printed row in the same order;
  - has exactly the letters on the page, in formulas too.

  The page is read by glyph id, the number of the shape that is drawn, because the PDFs' text layer
  has many formula letters wrong. Symbols and layout, such as what stands above a fraction bar, are
  not checked, so **this does not prove that a formula is right**. The steps, each tried only if the
  guard rejected the answer before it: claude-haiku-5-5 with m2-glyph-v1 (150 dpi); claude-haiku-5-5 with m2-glyph-v2 (200 dpi); claude-sonnet-5-5 with m2-glyph-v2 (200 dpi). The answers in use were given
  under the earlier prompt versions, which had the same rules but sent the damaged Markdown. They
  still count, because the guard compares them with the page.
- **flagged**: not repaired by any rung; the text from the glyph repair is kept.

API calls of the runs that gave these answers, from the spend ledger:

| run | API calls | input tokens | output tokens | cost (USD) |
| --- | --- | --- | --- | --- |
| m2-vision-2026-12-14 | 43 | 198,357 | 48,485 | 0.0865 |

### Verdicts, then and now

40 answers to 35 pages. Accepted when answered: 34. Accepted by the current guard, m2-guard-v5: 39.

| page | model | prompt | verdict when answered | recall now | missing words now | accepted now | used | cost (USD) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rbi-13399 p71 | claude-haiku-5-5 | m2-formula-v1 | m2-guard-v1: word recall 0.900 is below 0.98 | 0.984 | sovereigns ×1, eligible ×1, non ×1 | yes | yes | 0.0009 |
| rbi-13399 p71 | claude-haiku-5-5 | m2-formula-v2 | m2-guard-v1: word recall 0.905 is below 0.98 | 0.990 | eligible ×1, non ×1 | yes | no | 0.0012 |
| rbi-13399 p71 | claude-sonnet-5-5 | m2-formula-v2 | m2-guard-v1: word recall 0.905 is below 0.98 | 0.990 | eligible ×1, non ×1 | yes | no | 0.0180 |
| rbi-13729 p18 | claude-haiku-5-5 | m2-formula-v1 | m2-guard-v1: accepted | 1.000 | none | no: letters differ: missing C ×1; added c ×1 | no | 0.0006 |
| rbi-13729 p18 | claude-haiku-5-5 | m2-formula-v2 | m2-guard-v5: accepted | 1.000 | none | yes | yes | 0.0007 |
| rbi-13729 p25 | claude-haiku-5-5 | m2-formula-v1 | m2-guard-v1: word recall 0.979 is below 0.98 | 1.000 | none | yes | yes | 0.0018 |
| rbi-13729 p25 | claude-haiku-5-5 | m2-formula-v2 | m2-guard-v1: word recall 0.979 is below 0.98 | 1.000 | none | yes | no | 0.0013 |
| rbi-13729 p25 | claude-sonnet-5-5 | m2-formula-v2 | m2-guard-v1: word recall 0.979 is below 0.98 | 1.000 | none | yes | no | 0.0266 |

The table lists the pages with more than one answer or a rejected one. Of a page's accepted answers,
the first on the list of steps is used.

**Finding.** Escalation showed identical failures across models, so the check was wrong. Guard v1
took `10years` as one word, and it glued a superscript to the number before it (1-1² became `1-12`).
Guard v2 splits digits from letters and joins the PDF's text spans with spaces. The limit of
98% did not change. Guard v3 added a second check: every number outside the formulas
must be in the answer at least as often as on the page. Guard v4 counts the numbers in formulas too,
so that a copy in a formula cannot stand in for a number lost from the text. Guard v5 also rejects
added numbers, swapped numbers and wrong letters.

### How much the guard notices

<!-- Generated by experiments/guard_damage_test.py -->

One change at a time to the first answer to each of 37 pages, and how many of the changes each guard version caught:

| damage | cases | guard v3 | guard v4 | guard v5 |
| --- | --- | --- | --- | --- |
| formula letter changed (ρ to p, K to k) | 384 | 0 | 0 | 382 |
| number added, in a formula | 373 | 6 | 93 | 373 |
| number added, outside formulas | 708 | 58 | 72 | 708 |
| number changed by 1, in a formula | 373 | 20 | 371 | 373 |
| number changed by 1, outside formulas | 708 | 592 | 708 | 708 |
| prose line deleted | 282 | 262 | 270 | 282 |
| table row deleted | 194 | 155 | 185 | 194 |
| two neighbouring numbers swapped, prose line | 163 | 0 | 0 | 55 |
| two neighbouring numbers swapped, table row | 344 | 0 | 0 | 219 |
| undamaged answers rejected | 43 | 0 | 0 | 2 |

Undamaged answers that v5 rejects:

- rbi-13159 p155 (claude-haiku-5-5, m2-formula-v1): letters differ: missing none; added T ×4, M ×4
- rbi-13729 p18 (claude-haiku-5-5, m2-formula-v1): letters differ: missing C ×1; added c ×1

It makes one small error at a time in a good answer (`experiments/guard_damage_test.py`). Two
numbers that swapped places are noticed only if they are printed on the same row.

### Overrides

Places where the PDF itself is wrong, checked by a person (`data/guard_overrides.json`). Each
applies only to that text on that page:

| page | the PDF has | an answer must have | reason | verified by | date |
| --- | --- | --- | --- | --- | --- |
| rbi-13159 p156 | adaausting | adjusting | RBI's page prints the misspelt word 'adaausting' in the risk weight formula; the word meant is 'adjusting' | Pranjal Kumar Maurya | 2026-12-15 |

### Checks deferred to M9

Formula letters are checked here by rule (a). Two checks are still to come in M9:

- **(b)** a second model compares each formula with the page image;
- **(c)** a person checks formulas by eye, to measure how far (a) and (b) can be trusted. So far
  that was done for 3 of the 37 pages: rbi-13400 p47, rbi-13399 p71 and rbi-13729 p25.

### Flagged pages

- none

### Known improvement: formula-only crops

A model now retypes a whole page to repair one formula, so it can also change sound text, and the
guard has to compare the whole page. Sending only a crop of each damaged formula, and replacing only
that text, would leave the rest of the page untouched.

## Low-text pages

- rbi-13400: pages 58

## Lines removed as repeated

Each distinct normalised line removed, with how many lines it removed in that document.

- rbi-13399: `_Reserve Bank of India (Commercial Banks - Capital Charge for Credit Risk – Standardised Approach) Directions, #_` ×84; also cut from the start of 1 body line(s)
- rbi-13400: `_Reserve Bank of India (Commercial Banks-Asset Classification, Provisioning and Income Recognition) Directions, #_` ×80
