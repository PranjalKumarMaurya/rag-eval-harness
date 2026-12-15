# M2b: mutation testing of the guard

Mutation testing makes one small change at a time in the code (a `>` becomes `>=`, a string gets
`XX` around it, a `1` becomes `2`) and runs the tests against each changed copy, a **mutant**. A
mutant that no test notices has **survived**, which points to behaviour that no test pins down.

- Tool: mutmut 3.10.0, run on the laptop with `uv run --with mutmut==3.10.0 mutmut run --max-children 4`.
  It is not a dependency of the project; `[tool.mutmut]` in `pyproject.toml` holds the settings.
- Mutated: `src/rag_eval/guard.py` only (the check that decides whether a paid answer can be used).
- Tests: the four files that reach the guard: `test_guard.py`, `test_vision.py`, `test_recipes.py`,
  `test_glyph_repair.py`. For each mutant, mutmut runs only the tests that call the changed function.
- Date: 2026-12-15, branch `m2b-testing`.

## Results

| run | mutants | killed | survived | timeout | score | time |
| --- | --- | --- | --- | --- | --- | --- |
| first run, the tests as they were | 471 | 413 | 58 | 0 | 87.7% | 1 min 42 s |
| after the 29 new tests | 471 | 442 | 29 | 0 | 93.8% | about 50 s |

The second run killed exactly the 29 mutants that the new tests aim at; no other mutant changed. The
29 left are below, each with the reason it stays.

## Real gaps: a test for each (29 mutants)

Each test is in `tests/test_guard.py`, in the section "gaps found by mutation testing".

| function | the change that survived | the test that now kills it |
| --- | --- | --- |
| `words` (13) | a gap between digits (`3*2`) becomes `XX XX`, not a space | `test_a_gap_between_digits_is_a_word_break_and_adds_no_letters` |
| `_plain` (18) | the same in the text that letters and numbers are read from | the same test |
| `_plain` (23) | a Malayalam or Sinhala code point becomes `XX XX`, not a space | `test_latex_leftovers_and_misencoded_symbols_are_not_letters` |
| `_latex_as_text` (10) | `\frac45` leaves `XX` letters | the same test |
| `_latex_as_text` (38) | a leftover backslash (`\,`, `\\`) becomes `XX XX` | the same test |
| `_latex_as_text` (30, 31) | `\min` is no longer kept as letters | `test_max_and_min_are_letters_and_differ` |
| `letters` (22) | `max` and `min` are dropped, so `\max` and `\min` count the same | the same test |
| `page_blocks` (13) | `doc[page - 2]`: the page before. Every test PDF had one page, where that is the same page | `test_page_blocks_reads_the_page_it_is_given` |
| `_prose` (10) | the spans of a line are joined with `XXXX`, so a header in two spans is not recognised | `test_a_header_in_several_spans_or_with_other_spaces_is_still_left_out` |
| `page_rows` (19) | a row read by glyph without the header's space is no longer recognised as the header | the same test |
| `_prose` (30, 32, 34) | the lowest line is picked without `key=line[:2]`, so two identical lines on one baseline compare their span dicts and raise `TypeError` | `test_two_identical_lines_on_one_baseline_are_both_kept` |
| `_join` (13) | the word gap is `WORD_GAP / size`, not `* size`: every kerning gap becomes a space | `test_only_a_gap_wider_than_a_fifth_of_the_font_size_is_a_space` |
| `_join` (18) | a baseline must move 1.5 points, not 0.5, to end a number: `1-1²` raised 1 point reads `1-12` | `test_a_baseline_that_moves_by_one_point_ends_a_number` |
| `word_recall` (3, 7) | a page with no words outside formulas divides by zero, or gets 2.0 | `test_word_recall_of_a_page_without_words_is_one` |
| `rejection` (20) | `recall <= MIN_RECALL`: exactly 98% is rejected, though the rule says "at least 98%" | `test_recall_of_exactly_the_limit_passes` |
| `listed` (4, 5, 6, 8, 9) | the list in a reason shows more or fewer than ten items, or drops the `…` | `test_listed_shows_at_most_ten_and_says_when_there_are_more` |
| `_in_order` (19) | `best[index - 1]` in the table of the longest common subsequence | `test_in_order_is_the_longest_common_subsequence` (Hypothesis, against the textbook recursion) |
| `_shared` (4, 5, 6) | repeats are counted wrong in the evidence a swap reason prints | `test_shared_counts_repeats` |
| `swaps` (7) | an answer line with only two numbers is never compared | `test_a_swap_is_found_in_an_answer_line_with_only_two_numbers` |

The ones that matter most for the guard's verdicts: `letters` (22) would accept `\min` where the page
has `\max`; `_join` (13, 18) and `_plain` (18) would split or glue numbers and letters differently
from the page; `rejection` (20) would reject an answer that the documented limit accepts; `_prose`
(30, 32, 34) would crash on a page with two identical lowest lines.

## Left as they are (29 mutants)

**Equivalent: no input can tell them apart (16).**

- `read_overrides` (4): `encoding="UTF-8"` is the same codec as `"utf-8"`.
- `page_blocks` (2, 4, 5, 6): `filetype=None`, missing, `"XXpdfXX"` or `"PDF"`. PyMuPDF detects a PDF
  from its bytes; all four open the same document (checked).
- `page_blocks` (7): `cast(None, …)`. `typing.cast` returns its argument and checks nothing.
- `page_blocks` (15): `get_text("DICT")` gives the same result as `"dict"` (checked).
- `_spelled` (9): `rstrip("XX0XX")` strips the characters X and 0. A number holds no X, so it is
  `rstrip("0")`.
- `_latex_as_text` (37): a leftover backslash is kept, not made a space. A backslash is neither a
  letter nor a digit, so letters and numbers come out the same.
- `letters` (23): `max` and `min` upper-cased instead of lower-cased. It happens to the page and to
  the answer alike, so they compare the same.
- `_in_order` (5): the first table row gets one extra zero at the end. That entry is never read: the
  first item of `left` replaces the row, and with no items the answer is 0 either way.
- `swaps` (6): lines with one number join the candidates. A line must share at least two numbers with
  a row, so a one-number line is never chosen.
- `swaps` (14): `best_line = None` instead of `[]`. Both are false where it is tested.
- `swaps` (16, 17): the start value `(2, 0)` or `(1, 1)` instead of `(1, 0)`. Any line that shares two
  numbers has at least one of them in order, so it beats all three start values.
- `swaps` (27): the threshold uses the in-order count instead of the shared count. The threshold only
  lets more lines through; `candidate > best` still picks the same best line.

**Float boundaries that a real page does not reach (3).** `_join` (12, 17) and `page_rows` (13) turn
`>` into `>=` or `<=` into `<` where a gap or a baseline distance equals a limit exactly (0.2 font
sizes, 0.5 points, 3.0 points). Positions in a PDF are floats in thousandths of a point, so equality
is chance, and a test would pin a choice that has no meaning.

**Message wording only (9).** `build_reference` (24) and `rejection` (5, 9, 11, 13, 33, 46, 47) change
the words of an error or a reason, such as `XXthe answer is emptyXX`, `THE ANSWER HAS U+FFFD`, the
`; ` between moved rows, or `none` for no added letters. The verdict is unchanged, and the tests
check the key words (`U+FFFD`, `exactly once`). `swaps` (34) belongs here too: among lines that are
equally good, it quotes the last one instead of the first, which can change only the evidence
printed, not the verdict.

**Platform-dependent, not testable here (1).** `read_overrides` (2): `encoding=None` reads with the
locale's encoding. On this Linux computer that is UTF-8, and the Reproduce workflow sets
`PYTHONUTF8=1` on Windows, so no test here can see it. On a Windows machine without UTF-8 mode an
override with a non-ASCII character would be misread, and that is why the code names `utf-8`.

## How to run it again

```sh
uv run --with mutmut==3.10.0 mutmut run --max-children 4   # about 1-2 minutes on 4 cores
uv run --with mutmut==3.10.0 mutmut results                # the mutants that are not killed
uv run --with mutmut==3.10.0 mutmut show <name>            # one mutant's change
```

mutmut works in `mutants/` (gitignored). A run with a list of mutant names regenerates the mutants and
forgets the earlier results, so the counts above come from two full runs.
