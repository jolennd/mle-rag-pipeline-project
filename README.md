# Northstar RAG assistant

A local-first retrieval-augmented assistant for the fictional Northstar support team. It answers from a 10-file knowledge base with `[document-id]` citations, abstains when the evidence is missing or does not apply, and treats retrieved text as untrusted data. The deliverables are this application and the [evaluation report](reports/evaluation_report.md). The assignment is in [project-description.md](project-description.md).

Status: a prototype. The final run never gave a wrong answer, but it refused 8 of 13 supported questions, so it is not ready for live support colleagues (see the report).

## How it works

1. Ingestion loads the Markdown files, checks them against a committed hash manifest and splits them into chunks (one per document by default, or one per paragraph). Each chunk keeps `document_id`, title and chunk position.
2. Each chunk is embedded with `sentence-transformers/all-MiniLM-L6-v2` at a pinned revision and stored in a local Qdrant collection (in memory, rebuilt by one command).
3. A question retrieves the top 3 chunks. Layer 3 drops paragraphs that look like embedded instructions. Layer 1 keeps only chunks at or above a score threshold. Layer 2 checks that the question's distinctive words appear in the kept chunks. Otherwise the assistant abstains.
4. A deterministic extractive generator (no key) answers with the best sentences of the evidence, each followed by its `[document-id]`.
5. Every citation must be in the retrieved evidence, otherwise the answer is rejected.

## Setup

Use [uv](https://docs.astral.sh/uv/getting-started/installation/) and the Python version in [`.python-version`](.python-version) (3.13.17 or a newer 3.13 patch release).

```bash
uv sync
cp .env.example .env
```

The first run downloads the embedding model, about 90 MB, from the Hugging Face hub. Later runs use the local cache. The model revision is pinned and `trust_remote_code` is never enabled.

`.env` is git-ignored. Never commit it. `.env.example` lists every setting, and its abstention values are the frozen values (document 0.631, paragraph 0.686, term coverage 0.50). The default chunk mode is `document`.

Live generation is optional and not evaluated. Provider keys stay empty by default, and the deterministic no-key path always works. `GENERATOR=live` has no client wired into the command line yet. Free-tier providers must only get non-sensitive exercise data.

## Commands

```bash
uv run northstar-rag rebuild                 # rebuild the index from the sources
uv run northstar-rag summary                 # chunk counts and one sample chunk with its metadata
uv run northstar-rag ask "Does Finance review a complete duplicate payment request?"
uv run northstar-rag calibrate               # score the calibration cases in both modes (no threshold chosen)
uv run northstar-rag evaluate --cases PATH --output PATH
make validate-gates                          # ruff and the fast tests (no model, no network)
make test                                    # all tests
```

Every command accepts `--format json`. To use the frozen settings file instead of the threshold variables, set `FROZEN_SETTINGS_PATH=config/frozen_settings.json`. `CALIBRATION_PATH` selects the case file for `calibrate`.

`evaluate` is the single final run. It loads the embedding model in offline mode and never downloads it, so run `rebuild` or `ask` once before it to cache the model. A missing cache stops it with an error that says so. It refuses to run when `config/frozen_settings.json` no longer matches the hash in `reports/frozen-calibration.json`, and it refuses to overwrite an existing output file. The final run is already saved in `reports/final-run.json` and `reports/final-run.md`, so a new run needs a new output path and is not part of the results.

## Results

Final run of the 16 final questions (13 supported, 3 unsupported) at the frozen settings, top_k 3, extractive generator. Source: `reports/final-run.json`.

| metric | document mode (primary) | paragraph mode |
|---|---|---|
| Decision accuracy | 0.5000 | 0.4375 |
| Wrong answers | 0 | 0 |
| Wrong abstentions | 8 | 9 |
| recall@3 | 1.0000 | 1.0000 |
| MRR | 0.9231 | 0.9615 |
| Citation validity | 1.0000 | 1.0000 |
| Faithfulness (rule proxy) | 1.0000 over 5 answers | 1.0000 over 4 answers |
| Relevance (rule proxy) | 1.0000 over 5 answers | 1.0000 over 4 answers |

Faithfulness and relevance are rule proxies, and faithfulness is close to true by construction for the extractive generator. The per-question tables, the failure analysis and the threshold evidence are in [reports/evaluation_report.md](reports/evaluation_report.md).

## The four submission questions

Full answers are in [section 7 of the evaluation report](reports/evaluation_report.md#7-the-four-submission-questions).

1. **Which retrieval failures matter most?** A faithful answer from the wrong document matters most, because the colleague sees a valid citation and trusts it. Next come accepted near misses, then refused supported questions (the main failure of the final run), then followed injections.
2. **How was the no-answer threshold selected?** By a rule written before the numbers: a score window that keeps every unsupported question out and every answer chunk in. On the 16 calibration and probe cases the window is empty in both modes, so I chose the abstain-first point just above the highest unsupported score (0.631 and 0.686). It was not tuned to separate the classes.
3. **What suggests an answer is faithful?** The citation check rejects ids outside the evidence, and the extractive answers are literal sentences of the cited document. This is weak evidence, because faithfulness is close to true by construction and a valid citation does not prove the sentence answers the question.
4. **What would change before live use?** An applicability check that is not a similarity score, a larger labelled set with near misses and a held-out part, a human reviewer with redacted logs and monitoring, a broader injection detector, a persistent index and a separate evaluation of any live provider.

## Documentation

- [Evaluation report](reports/evaluation_report.md)
- [Project brief](docs/00-project-brief.md), [traceability table](docs/01-traceability.md), [data sources](docs/02-data-sources.md), [design](docs/03-design.md)
- [Test catalogue](docs/04-test-catalogue.md)
- [Release check](docs/05-release-check.md)
- Decisions: [ADR 1 scope](docs/adr/0001-project-scope.md), [ADR 2 index](docs/adr/0002-index-backend-qdrant-local.md), [ADR 3 embedding model](docs/adr/0003-embedding-model-minilm-pinned.md), [ADR 4 chunking](docs/adr/0004-chunking-modes.md), [ADR 5 abstention](docs/adr/0005-abstention-layered-rule.md), [ADR 6 generation](docs/adr/0006-generation-extractive-with-citation-check.md)

## Known limitations

- The score threshold cannot tell topic from applicability, so the system refuses most supported final questions.
- The sets are small (6 calibration, 10 probe, 16 final cases) and the final run happened once.
- Faithfulness and relevance are rule proxies.
- The injection detector is lexical and can miss reworded attacks.
- No live provider was tested.
- The index lives in memory by default.
- The `langchain-*` packages, `pydantic` and `ipykernel` stay in `pyproject.toml` and `uv.lock`. No file in `src/` imports them. They support the optional live providers, which are not wired, and removing them is deferred because it needs a lockfile update.

## References

- [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401), Lewis et al., 2020
- [Sentence-BERT](https://arxiv.org/abs/1908.10084), Reimers and Gurevych, 2019
- [OWASP LLM Prompt Injection Prevention Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/LLM_Prompt_Injection_Prevention_Cheat_Sheet.html)
- [Qdrant local quickstart](https://qdrant.tech/documentation/quickstart/)
