# ADR 4: Chunking has two modes, document primary and paragraph as the comparison
Status: accepted (2026-12-09)

Context: The knowledge base has 10 documents and 22 paragraphs of 24 to 43 words each. Every document has one `#` title and no subheadings. Merging paragraphs up to the embedder's limit would give 10 whole-document chunks, which is the baseline and not the primary design. A limiting condition can sit in a different paragraph from the rule it limits: in `billing-refunds`, the escalation rule for requests unrelated to duplicate payment (paragraph 3) is separate from the refund rule (paragraph 1).

Decision: Chunking is a setting read from the environment with at least two modes.
- `paragraph` (primary): one chunk per paragraph, no merging, no overlap, title prepended to the embedded text. 22 chunks expected.
- `document` (baseline): one chunk per document. 10 chunks.
Metadata per chunk: `document_id`, `title`, `chunk_index`, `source_hash`.
Both modes are compared on `calibration.json` only (recall@k, MRR and the failures), and the result is written below once measured. The probe set, if approved, is a second calibration set.
If a condition is missed in paragraph mode, test exactly one fix: give the generator the full source document whenever one of its chunks is accepted.

Result of the comparison: see the comparison table further down in this file (amendment of 2026-12-09), which is built from the calibration runs listed there.

Consequences: The split separates a rule from its limits, which is a risk to measure and not an assumption. Paragraph chunks give a meaningful chunk-count summary and precise citations. The cost is a possible missed condition. Whole-document chunks avoid that but dilute the vector and make chunk position trivial.

## Amendment 2026-12-09
Status stays accepted. This amendment changes which mode is primary. The text above records the original decision and is kept unchanged.

Decision: `document` mode is primary and the default (10 chunks). `paragraph` mode is the comparison row (22 chunks). `CHUNK_MODE` still selects either mode, and an unknown value still fails.

Evidence: calibration runs 1 and 2 (`reports/calibration-run-1.json`, `reports/calibration-run-2.json`), made on `calibration.json` only. `questions.json` was not used.

| Measure | document | paragraph |
|---|---|---|
| Score gap (lowest supported top-1 minus highest unsupported top-1) | 0.0925 | 0.0543 |
| Chunk-level MRR | 0.833 | 0.611 |
| Document-level MRR | tie | tie |
| Required terms in the top 3 | tie | tie |

Caveat: `calibration.json` has six cases. A gap of 0.0925 against 0.0543 and an MRR of 0.833 against 0.611 are differences on six questions, so they are indicative and not statistically firm. The decision is made on this evidence because the two modes tie on the document-level and term measures and document mode is ahead on the other two.

Consequences: the thresholds in ADR 5 are chosen first for `document` mode and then for `paragraph` as the comparison row. The known risk of a limit sitting in another paragraph no longer applies to the primary mode, since each document is one chunk. The cost is a less precise chunk position in citations (every chunk index is 0) and a diluted vector per document. The one-fix test in the decision above (give the generator the full source document) is only needed for the paragraph row. Document-mode chunk text keeps a blank line between paragraphs, so paragraph-level safety filtering works (ADR 5, layer 3). `embedding_text` is unchanged, so no vector and no calibration value moves.
