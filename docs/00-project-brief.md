# Project brief

Problem: Northstar support colleagues need answers about billing, account access, programme policies, technical incidents and privacy. The answers must come only from the approved knowledge base, carry `[document-id]` citations, and be withheld when the evidence is missing or does not apply. The deliverable is a local-first RAG application and `reports/evaluation_report.md`, which gives reviewers evidence to decide whether the assistant moves beyond a prototype.

Users: Northstar support colleagues (asking questions). Reviewers (reading the evaluation report).

Constraints:
- Local-first. A deterministic no-key path always works. Live providers are optional, documented and evaluated separately.
- Retrieved text is untrusted data. Retrieved instructions are never followed.
- Source documents stay unchanged (hash manifest). Labels are never edited to improve metrics.
- Settings are chosen on `calibration.json` only, frozen in their own commit, then `questions.json` is run once.
- No model is trained. The embedding model is pretrained, used as is, with a pinned revision and no `trust_remote_code`.
- No hosted vector service and no published ports.
- Config from the environment only. Tests never download models or call a provider.
- Window: class days 74 to 76. The deadline is not confirmed.

Source and refresh rate: 10 Markdown files in `data/knowledge_base/` (22 paragraphs, 748 words). Static teaching fixture. The index is rebuilt on demand by one command, with no scheduled refresh. Question sets in `data/evaluation/`: `calibration.json` (6 cases), `questions.json` (final, not opened before the freeze commit), and an optional probe set (see below).

Natural key of the source: `document_id` is the filename stem (for example `billing-refunds`). Chunk key is `(document_id, chunk_index)`.

Grain of the output: The index has one point per chunk. Default and primary chunking mode `document`: 10 chunks. Comparison mode `paragraph`: 22 chunks. The evaluation report has one row per question in `questions.json`.

Tables: none. The outputs are a vector index and a report (see ADR 0001).

Output files: A Qdrant collection (in memory by default, optional storage path from the environment). A chunk summary. Cited answers or abstentions. The calibration table. `reports/evaluation_report.md`. A hash manifest of the sources.

Acceptance numbers: The three milestone checklists and the report metrics, each mapped to a named test in `01-traceability.md`. There are no partitions.
- Chunk counts reconcile to the source: 10 documents, 22 paragraph chunks, 10 document chunks, vector size 384.
- Rebuild is idempotent: the same command twice gives the same point count and the same chunk ids.
- Report metrics: recall@k, MRR, answer relevance, faithfulness, decision accuracy.
- No numeric pass targets are invented. Targets come from the calibration baseline (the score-only row) and are locked before the final run.

Batch or incremental, and why: Batch. The flow is load, chunk, embed, index, rebuilt on demand. The corpus is tiny and static, so a full rebuild is cheaper and safer than incremental updates. Rerunning gives the same result, and a failed step stops with a clear error.

First check that fails when the output is wrong: the source hash manifest test (`test_sources_match_manifest`). A changed source document fails before any index is built.

## Decisions taken (details in `docs/adr/`)
1. Index backend: Qdrant local mode (ADR 0002).
2. Embedding model: `sentence-transformers/all-MiniLM-L6-v2` at a pinned revision (ADR 0003).
3. Chunking: document mode primary and default, paragraph mode as the comparison row, selected by environment setting (ADR 0004).
4. Abstention: layered rule, score-only kept as the baseline row (ADR 0005).

## Optional probe set
The set exists at `data/evaluation/probe.json`: 10 labelled questions (5 supported, 5 unsupported) in the same file format as `calibration.json`. It was drafted from the knowledge base only and never from `questions.json`. The project owner reviewed the labels and approved the questions on 2026-12-10, and owns the labels. It serves as a second calibration set (ADR 0005, note 2026-12-10). It is optional, and the main calibration still uses `calibration.json`.

## Open items for the human
- Confirm the deadline (none found in the calendar or the day note).
- Done 2026-12-10: the cleanup follow-up in ADR 0001. The audit found every listed leftover already absent. Two stale comments, two unused markers and two ignore lines were removed.
