# Design
Components (package `src/northstar_rag/`, thin `click` CLI with `--format json`):

| Module | Job |
|---|---|
| `config.py` | All settings from the environment (`.env.example` lists them). No hard-coded paths or thresholds. |
| `ingestion.py` | Load Markdown, check hashes against the manifest, chunk by mode (`paragraph` or `document`). Each chunk keeps `document_id`, `title`, `chunk_index`, `source_hash`. |
| `retrieval.py` | Embed with the pinned model (title prepended to the embedded text), index in Qdrant, top-k search, layered abstention rule. |
| `generation.py` | `answer_question`: layer 3, layers 1 and 2, prompt, generator, citation check. Deterministic extractive generator by default (no key). Optional live provider behind the same interface, selected by the `GENERATOR` setting (`extractive` or `live`, with `LLM_PROVIDER` and its key). Citation validator. Retrieved-instruction handling. The `Answer` also lists what retrieval returned (document id, chunk position, score, no text) for every outcome, abstentions included. |
| `evaluation.py` | recall@k, MRR, decision accuracy, rubric-based answer relevance and faithfulness, per-question table, report writer. |
| `pipeline.py` | The shared path from a question to an `Answer`, with no click. `PipelineSettings` (chunk mode, top-k, min score, min coverage) read from the environment. `Pipeline.build` verifies the sources, builds the index once and keeps the client, embedder and generator open. `Pipeline.ask` retrieves the top-k chunks and calls `generation.answer_question`. The CLI and the evaluation both use it. |
| `cli.py` | Thin: it parses arguments, calls the modules and prints. Console script `northstar-rag` (click group `main`, `--format text|json`). Now: `rebuild` (rebuild the index from the sources), `summary` (chunk counts and a sample chunk), `calibrate` (score the calibration cases in both modes, no threshold) and `ask QUESTION` (build the pipeline once, answer one question with citations or abstain, print the answer, the evidence and the safety events; it takes no path and no file). Later: `evaluate`. |

Flow: knowledge base -> chunk -> embed -> Qdrant collection. Question -> top-k -> `answer_question` (layer 3 drop flagged paragraphs -> layer 1 keep the chunks at or above the threshold, abstain when none remains -> layer 2 term coverage on the kept chunks -> prompt -> generator -> citation check) -> cited answer, or an abstention (below_threshold, insufficient_term_coverage or invalid_citations).

## Decisions (see `docs/adr/` for reasons)
- **Index:** Qdrant local mode. In memory by default. An optional storage path comes from the environment. Chunk metadata is stored as the payload next to the vector, so there is no sidecar file to keep in sync. One command rebuilds from the sources.
- **Embedding model:** `sentence-transformers/all-MiniLM-L6-v2`, revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` (the single snapshot in the local cache). 384 dimensions.
  1. The code always loads with this revision. A test checks that the config passes it.
  2. Evaluation runs use offline mode, so a missing cache fails loudly.
  3. The README states that the first run downloads about 90 MB.
  4. `trust_remote_code` is never enabled. The safetensors file is the one loaded.
- **Chunking:** a setting read from the environment, with at least two modes. `document` (primary, default): one chunk per document, 10 chunks. `paragraph` (comparison row): one chunk per paragraph, no merging, no overlap, title prepended to the embedded text, 22 chunks. Document mode became primary on 2026-12-09 (ADR 4, amendment). Metadata per chunk: `document_id`, `title`, `chunk_index`, `source_hash`. Both modes are compared on `calibration.json` only (recall@k, MRR, failures).
  - Known risk to measure: a limiting condition can sit in a different paragraph from the rule it limits (in `billing-refunds`, the escalation rule is paragraph 3 and the refund rule is paragraph 1). If a condition is missed, test one fix: give the generator the full source document whenever one of its chunks is accepted.
- **Abstention (layered):**
  1. Score threshold on each retrieved chunk's cosine score, set from the calibration score gap. A chunk below the threshold is not evidence and does not count toward term coverage. The answer abstains when no chunk remains (the same outcome as a top-1 check, because chunks are ordered best first). The `MIN_SCORE_DOCUMENT`, `MIN_SCORE_PARAGRAPH` and `MIN_TERM_COVERAGE` values in `.env.example` are placeholders chosen at the freeze commit, not chosen values. The threshold is chosen per chunking mode and both are recorded.
  2. Tolerant term coverage on the accepted evidence (stemming or a fraction of the question's distinctive terms). The minimum coverage is an environment setting. Limitation: paraphrase. A question that uses different words from the source can be wrongly rejected, and a question that reuses source words can be wrongly accepted. In paragraph mode the hazard is chunk-level coverage: the needed term may sit in a neighbouring paragraph of the same document.
  3. Flagged paragraphs never count as answer evidence. Layer 3 runs first, on the retrieved list. A chunk is split into paragraphs (blank-line split, as in ingestion), flagged paragraphs are dropped and the rest stays as evidence under the same document id. A chunk with no unflagged paragraph left is dropped entirely. This holds in both chunking modes. A question about retrieved-content safety must still be answerable from the unflagged chunks of `retrieved-content-safety`.
  - Score-only is kept as the baseline row of the calibration table.
  - Hypotheses to test, not facts: cal04 and cal05 score high but should abstain, and cal06 scores low.
- **Safety:** retrieved text is data. The prompt separates instructions from evidence. The generator output is checked: every `[document-id]` must be in the retrieved evidence, otherwise the answer is rejected. The malicious example is built from pieces in tests so that a plain search does not match.

Handoffs (who owns which files, and what each step hands to the next):
- Human: approves at the review points, edits thresholds and fixed scope, commits, tags and pushes. Agents never run `git add` or `git commit`.
- Claude (docs step): `docs/` and `stack.toml` only. Later: `src/northstar_rag/` and `tests/` under the red-tests-first rule, in batches of 3 to 5.
- Ingestion hands retrieval a list of chunks with fixed metadata (tested). Retrieval hands generation accepted evidence or an abstain decision (tested). Generation hands evaluation a result with answer, citations and decision (tested).
- The source hash manifest (`data/source_manifest.json`) is regenerated by a documented step if the corpus ever changes on purpose. No script yet.
- Frozen settings are committed alone before `questions.json` is run. The final run output is saved and not re-run to improve scores.
