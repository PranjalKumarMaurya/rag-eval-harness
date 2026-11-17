# rag-eval-harness

Public proof project: a RAG (retrieval-augmented generation) pipeline over RBI (Reserve Bank of India)
PDFs, plus an evaluation harness that measures it honestly. Owner: Pranjal Kumar Maurya.
Built module by module; the owner designs each module and must be able to explain every line.

## Hard rules
1. **Secrets.** Never read, print, echo, cat, grep or log `.env`. Code loads keys via environment
   variables only. Never write a key into any file, test, log or commit.
2. **Git.** Commit on request only; never push; never `--force`. Remote is the personal account via
   the `github-personal` SSH alias. Small commits with messages that explain why.
3. **Scope.** One module per session. Touch only the files the session's task names; anything else,
   ask first.
4. **Spend.** No paid API call outside the budget-checked client. Tests never call a paid API
   (mock it). State the expected cost before any real run.
5. **Evidence.** "Done" means a test or command ran and its output is shown. No claims without output.
6. **Explain.** After each change, say in plain words what it does and why, and name the
   alternative you didn't take.
7. **Public repo.** Nothing from any employer's codebase, data or prompts.

## Owner fills in at Session 2 (M0)
- Stack and versions:
- Commands (setup / test / lint / run):
- Layout (where things live):
- Conventions (style, typing, test naming):

## End of every session
Write `docs/sessions/SNN-<module>.md` from `docs/sessions/TEMPLATE.md`.
