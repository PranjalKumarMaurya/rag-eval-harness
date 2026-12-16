# M4 chunking

The parsed pages of each Master Direction are joined into one text stream, so a paragraph can run across a page break, and then cut into **units** (what search will match) and **sections** (what a reader gets around a unit: its heading group, at most 8,000 characters). Every unit keeps its pages and the exact character spans on them, for the citation. Three strategies cut the same streams and write the same record, so M6 can compare them:

- **structure**: one unit per numbered paragraph or sub-paragraph; tables and footnotes are units of their own; a unit over 3,000 characters is split by its sub-paragraphs, then by sentences, and a table by rows with its header repeated. Units link to their previous, next, parent section, children and the paragraphs, annexes and footnotes they refer to.
- **recursive**: blocks, then lines, then sentences, packed to about 1,800 characters (at least 300, at most 3,000); for text without numbering.
- **fixed**: every 1,800 characters, moved back to the last space; the baseline.

Made by `uv run python scripts/chunk_corpus.py --report`. The units are in `data/chunks/<strategy>/` (git-ignored: they hold RBI text).

- 37 documents, 2,641 pages, 4,811,636 characters of parsed text.
- 270 footnote blocks at page ends are kept apart from the body text; 116 of them are moved past the first block of the next page, because the sentence or table above them runs on there.
- 65 contents pages are kept whole, apart from the text.

## Summary

|  | structure | recursive | fixed |
| --- | --- | --- | --- |
| units | 7,961 | 3,025 | 2,699 |
| sections | 2,156 | 1,483 | 1,423 |
| documents that come back whole | 37/37 | 37/37 | 37/37 |
| golden quotes in one unit | 72/72 | 72/72 | 65/72 |
| golden quotes in one section | 72/72 | 72/72 | 68/72 |
| median unit (characters) | 391 | 1,663 | 1,798 |
| cuts inside a sentence | 0 | 0 | 1,940 |
| references resolved (paragraph, annex, footnote …) | 2,060/2,166 | not read | not read |
| units under 100 characters | 577 | 0 | 1 |
| units.jsonl SHA-256 (first 16) | `6dd2befceac83363` | `e600975ffbf09484` | `f9eaef1bc5e0621c` |

## Golden quote containment

Each of the golden set's 72 quotes is found on its page; it is contained if one unit's spans hold every character of it (and, at the section level, one section's). The target is all of them.

Quotes cut between two units:

| strategy | item | document | page | quote chars | held by section |
| --- | --- | --- | --- | --- | --- |
| fixed | d103 | rbi-13161 | 35 | 140 | rbi-13161:s019 |
| fixed | d104 | rbi-13160 | 6 | 169 | none |
| fixed | d105 | rbi-13151 | 24 | 58 | rbi-13151:s011 |
| fixed | d309 | rbi-13155 | 17 | 185 | none |
| fixed | d505 | rbi-13148 | 34 | 212 | none |
| fixed | d509 | rbi-13141 | 14 | 238 | rbi-13141:s007 |
| fixed | d511 | rbi-13145 | 43 | 241 | none |

## Losslessness per document

A document comes back whole if its units, joined (without the table headers they repeat), give its stream exactly; if each unit's spans are where its text is on the pages; and if every character of every page is in exactly one unit.

| document | pages | characters | structure | recursive | fixed |
| --- | --- | --- | --- | --- | --- |
| rbi-13136 | 167 | 264,406 | whole | whole | whole |
| rbi-13137 | 105 | 202,062 | whole | whole | whole |
| rbi-13138 | 14 | 20,909 | whole | whole | whole |
| rbi-13139 | 44 | 81,475 | whole | whole | whole |
| rbi-13140 | 161 | 305,531 | whole | whole | whole |
| rbi-13141 | 103 | 211,565 | whole | whole | whole |
| rbi-13143 | 120 | 182,288 | whole | whole | whole |
| rbi-13144 | 30 | 52,649 | whole | whole | whole |
| rbi-13145 | 61 | 110,456 | whole | whole | whole |
| rbi-13146 | 52 | 94,898 | whole | whole | whole |
| rbi-13147 | 174 | 325,528 | whole | whole | whole |
| rbi-13148 | 94 | 158,909 | whole | whole | whole |
| rbi-13149 | 20 | 30,821 | whole | whole | whole |
| rbi-13150 | 48 | 93,428 | whole | whole | whole |
| rbi-13151 | 57 | 100,335 | whole | whole | whole |
| rbi-13152 | 56 | 113,591 | whole | whole | whole |
| rbi-13153 | 53 | 80,594 | whole | whole | whole |
| rbi-13154 | 74 | 119,402 | whole | whole | whole |
| rbi-13155 | 34 | 68,179 | whole | whole | whole |
| rbi-13156 | 153 | 296,959 | whole | whole | whole |
| rbi-13157 | 25 | 47,862 | whole | whole | whole |
| rbi-13158 | 8 | 11,071 | whole | whole | whole |
| rbi-13159 | 414 | 822,125 | whole | whole | whole |
| rbi-13160 | 41 | 66,362 | whole | whole | whole |
| rbi-13161 | 68 | 113,291 | whole | whole | whole |
| rbi-13162 | 37 | 68,834 | whole | whole | whole |
| rbi-13163 | 11 | 17,118 | whole | whole | whole |
| rbi-13164 | 65 | 111,662 | whole | whole | whole |
| rbi-13165 | 14 | 19,109 | whole | whole | whole |
| rbi-13166 | 31 | 57,919 | whole | whole | whole |
| rbi-13167 | 14 | 28,333 | whole | whole | whole |
| rbi-13168 | 37 | 65,158 | whole | whole | whole |
| rbi-13319 | 12 | 17,650 | whole | whole | whole |
| rbi-13399 | 85 | 162,785 | whole | whole | whole |
| rbi-13400 | 81 | 146,882 | whole | whole | whole |
| rbi-13705 | 49 | 95,597 | whole | whole | whole |
| rbi-13729 | 29 | 45,893 | whole | whole | whole |

## Integrity

Where the cuts fall, and whether every unit's citation fields hold: document id, title and URL as on its pages, page range equal to its spans, spans inside their pages, context starting with the title, characters, tokens and SHA-256 matching the text, and every edge pointing at a unit or section that exists. A contents page is a unit of its own, so the break between two contents pages is not counted as a table split.

|  | structure | recursive | fixed |
| --- | --- | --- | --- |
| cuts between units | 7,924 | 2,988 | 2,662 |
| … inside a line | 0 | 0 | 2,501 |
| … inside a table row | 0 | 0 | 392 |
| … inside a $$ block | 0 | 0 | 0 |
| … between two rows of a table | 263 | 284 | 108 |
| … … with the header repeated | 263 | 0 | 0 |
| units with a citation field wrong | 0 | 0 | 0 |

## Sizes and endings

Characters per unit. A unit over 3,000 would be one block that cannot be cut (a $$ block or one table row). Structure keeps no minimum for paragraphs: a short numbered paragraph is a unit of its own. *Ends mid-sentence*: the last line has no . : ; ? ! and is not a table row, heading, title or deletion mark (often a table's caption, or a footnote without a stop). *Cuts inside a sentence*: such a unit whose next unit goes on with the same sentence.

| strategy | min | p5 | median | p95 | max | over 3,000 | under 300 | under 100 | ends mid-sentence | cuts inside a sentence |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| structure | 8 | 77 | 391 | 1,779 | 3,000 | 0 | 3,074 (38.6%) | 577 (7.2%) | 604 (7.6%) | 0 |
| recursive | 195 | 1,100 | 1,663 | 1,794 | 3,000 | 0 | 1 (0.0%) | 0 (0.0%) | 238 (7.9%) | 0 |
| fixed | 59 | 1,774 | 1,798 | 1,800 | 1,800 | 0 | 3 (0.1%) | 1 (0.0%) | 1,958 (72.5%) | 1,940 |

## Kinds

Every unit has a kind. Recursive and fixed units are *table*, *footnote* or *contents* only when all their text is; otherwise *text*. Which kinds to index waits for M6.

| kind | structure | recursive | fixed |
| --- | --- | --- | --- |
| paragraph | 4,700 | 0 | 0 |
| subparagraph | 1,377 | 0 | 0 |
| table | 791 | 271 | 65 |
| footnote | 270 | 2 | 1 |
| contents | 92 | 75 | 76 |
| text | 731 | 2,677 | 2,557 |

## Dilution

A quote's length divided by the length of the unit that holds it: 1.0 if the unit is the quote, near 0 if the quote is a small part of a long unit (whose embedding may then match the question less well). M6 compares this with retrieval misses.

| strategy | quotes held | min | p5 | median | p95 | max |
| --- | --- | --- | --- | --- | --- | --- |
| structure | 72 | 0.019 | 0.025 | 0.139 | 0.671 | 0.988 |
| recursive | 72 | 0.014 | 0.021 | 0.062 | 0.147 | 0.182 |
| fixed | 65 | 0.012 | 0.021 | 0.059 | 0.137 | 0.154 |

The 10 lowest per strategy:

| strategy | item | document | page | quote chars | unit chars | share | unit |
| --- | --- | --- | --- | --- | --- | --- | --- |
| structure | d412 | rbi-13399 | 61 | 52 | 2,687 | 0.019 | rbi-13399:0153 |
| structure | d316 | rbi-13138 | 8 | 48 | 2,271 | 0.021 | rbi-13138:0018 |
| structure | d319 | rbi-13141 | 51 | 43 | 1,955 | 0.022 | rbi-13141:0192 |
| structure | d401 | rbi-13159 | 151 | 26 | 1,045 | 0.025 | rbi-13159:0455 |
| structure | d412 | rbi-13399 | 61 | 67 | 2,687 | 0.025 | rbi-13399:0153 |
| structure | d308 | rbi-13140 | 161 | 38 | 1,194 | 0.032 | rbi-13140:0617 |
| structure | d412 | rbi-13399 | 61 | 88 | 2,687 | 0.033 | rbi-13399:0153 |
| structure | d102 | rbi-13167 | 5 | 80 | 2,412 | 0.033 | rbi-13167:0008 |
| structure | d326 | rbi-13729 | 10 | 95 | 2,664 | 0.036 | rbi-13729:0018 |
| structure | d325 | rbi-13153 | 29 | 71 | 1,858 | 0.038 | rbi-13153:0123 |
| recursive | d403 | rbi-13400 | 47 | 21 | 1,528 | 0.014 | rbi-13400:0059 |
| recursive | d401 | rbi-13159 | 151 | 26 | 1,743 | 0.015 | rbi-13159:0189 |
| recursive | d406 | rbi-13159 | 156 | 33 | 1,788 | 0.018 | rbi-13159:0194 |
| recursive | d316 | rbi-13138 | 8 | 48 | 2,271 | 0.021 | rbi-13138:0009 |
| recursive | d407 | rbi-13147 | 97 | 38 | 1,795 | 0.021 | rbi-13147:0127 |
| recursive | d319 | rbi-13141 | 51 | 43 | 1,955 | 0.022 | rbi-13141:0064 |
| recursive | d319 | rbi-13141 | 51 | 46 | 1,689 | 0.027 | rbi-13141:0065 |
| recursive | d605 | rbi-13156 | 60 | 48 | 1,628 | 0.029 | rbi-13156:0075 |
| recursive | d308 | rbi-13140 | 161 | 38 | 1,146 | 0.033 | rbi-13140:0192 |
| recursive | d412 | rbi-13399 | 61 | 52 | 1,519 | 0.034 | rbi-13399:0075 |
| fixed | d403 | rbi-13400 | 47 | 21 | 1,800 | 0.012 | rbi-13400:0053 |
| fixed | d401 | rbi-13159 | 151 | 26 | 1,795 | 0.014 | rbi-13159:0167 |
| fixed | d406 | rbi-13159 | 156 | 33 | 1,799 | 0.018 | rbi-13159:0172 |
| fixed | d407 | rbi-13147 | 97 | 38 | 1,797 | 0.021 | rbi-13147:0112 |
| fixed | d308 | rbi-13140 | 161 | 38 | 1,773 | 0.021 | rbi-13140:0170 |
| fixed | d319 | rbi-13141 | 51 | 43 | 1,800 | 0.024 | rbi-13141:0057 |
| fixed | d319 | rbi-13141 | 51 | 46 | 1,800 | 0.026 | rbi-13141:0057 |
| fixed | d605 | rbi-13156 | 60 | 48 | 1,800 | 0.027 | rbi-13156:0067 |
| fixed | d316 | rbi-13138 | 8 | 48 | 1,799 | 0.027 | rbi-13138:0007 |
| fixed | d412 | rbi-13399 | 61 | 52 | 1,798 | 0.029 | rbi-13399:0067 |

## References (structure)

Only the structure strategy reads references. *linked*: to the units or section meant, in the same document or, after a direction's title, in that one (`refs`). *unresolved*: kept as written (`refs_unresolved`): Acts, circulars, amendment directions and other texts outside the corpus, or a paragraph that is not there. *document*: one of the 37 directions named by title alone (`refs_documents`, not an edge). *self*: the unit's own paragraph or document, dropped.

| kind | for example | linked | unresolved | document | self |
| --- | --- | --- | --- | --- | --- |
| paragraph | paragraph N, paragraphs N to M | 1,299 | 42 | 0 | 48 |
| sub-paragraph | sub-paragraph (iii), clause (b) | 32 | 16 | 0 | 105 |
| section | Annex II, Chapter IV, Part A | 550 | 48 | 0 | 0 |
| footnote | a footnote marker in the text | 179 | 0 | 0 | 0 |
| title | a direction named by its title | 0 | 304 | 431 | 35 |
| act | a section of an Act | 0 | 281 | 0 | 0 |
| circular | a circular by number | 0 | 55 | 0 | 0 |

References to a paragraph, sub-paragraph, annex, chapter or footnote: 2,060 of 2,166 resolved (95.1%). Stored per unit, without repeats: 3,590 `refs`, 679 `refs_unresolved`, 400 `refs_documents`.

## Paths between the evidence of multi questions

For each multi question, the units that hold its quotes, and the shortest path between the farthest two along the stored edges: previous and next unit, parent section (two units of one section are 2 hops apart), previous and next section, children and `refs`. Edges count both ways. `refs_documents` is not an edge. Previous and next link every unit of a document, so within one document there is always a path and its length is what tells; *no path*: no edge leads from one document to the other.

|  | structure | recursive | fixed |
| --- | --- | --- | --- |
| same unit | 0 | 0 | 0 |
| 1 hop | 0 | 0 | 0 |
| 2+ hops | 7 | 6 | 3 |
| no path | 2 | 3 | 6 |

| item | documents | structure | recursive | fixed |
| --- | --- | --- | --- | --- |
| d502 | 1 | 5 (section ×2, ref ×2, next section) | 5 (section ×2, next section ×3) | 5 (section ×2, next section ×3) |
| d504 | 1 | 7 (next ×6, ref) | 10 (next, section ×2, next section ×7) | 11 (next ×9, section ×2) |
| d505 | 1 | 4 (ref ×2, next ×2) | 8 (next ×3, section ×2, next section ×3) | a quote is cut between units |
| d506 | 1 | 6 (next, ref ×3, child ×2) | 6 (next ×6) | 6 (next ×6) |
| d509 | 1 | 9 (section ×2, next section ×4, ref ×2, next) | 27 (next, section ×2, next section ×24) | a quote is cut between units |
| d511 | 1 | 4 (section ×2, next section, next) | 3 (next ×3) | a quote is cut between units |
| d602 | 2 | no path | no path | no path |
| d603 | 2 | 13 (ref ×8, next section ×3, section, next) | no path | no path |
| d605 | 2 | no path | no path | no path |
