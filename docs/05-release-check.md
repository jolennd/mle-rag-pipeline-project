# Release check

Run on 2026-12-10 in the repository, before the repository is shared. Each result below is what the command returned. The traceability row is R47.

## Secrets

`git grep -n -I -E` on the tracked files (without `uv.lock`) for each pattern:

| pattern | matches |
|---|---|
| `sk-[A-Za-z0-9]` | none |
| `gsk_` | one: `tests/test_frozen_settings.py`, a detector pattern in a test, not a key |
| `AIza` | one: `tests/test_frozen_settings.py`, a detector pattern in a test, not a key |
| `hf_[A-Za-z0-9]` | none |
| `ghp_` | none |
| `_API_KEY=` followed by a value | none |

`.env.example` holds five `*_API_KEY=` lines (Groq, Mistral, OpenRouter, Google, OpenAI). Every one is empty.

## Personal paths

`git grep -n -I -E '/Users/|jolenndarensbourg|jolennd'` on the tracked files: no matches.

## Files that must stay out of git

- `git ls-files private .env CLAUDE.md` lists nothing, so none of them is tracked.
- `git log --all --name-only` lists no path under `private/`, no `.env` and no `CLAUDE.md`, so none of them was ever committed.

## Fresh clone

A fresh clone of `main` on 2026-12-10 passed `make validate-gates` (295 passed, 2 deselected, ruff clean). One real `ask` on the password-reset question was answered from `account-password` with a top score of 0.8276.

## Commit order of the evaluation

| step | commit |
|---|---|
| Freeze of the abstention settings (tag `freeze-2026-12-10`). It also holds the generation and ask code. | `514aa23` |
| Evaluation module and `evaluate` command | `ca04422` |
| Results of the single final run (`reports/final-run.json`, `reports/final-run.md`) | `9f5c2da` |

The tag `freeze-2026-12-10` exists in the repository.
