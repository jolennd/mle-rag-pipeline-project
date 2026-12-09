# ADR 4: Chunking is paragraph mode, with whole-document mode as the baseline
Status: accepted (2026-12-09)

Context: The knowledge base has 10 documents and 22 paragraphs of 24 to 43 words each. Every document has one `#` title and no subheadings. Merging paragraphs up to the embedder's limit would give 10 whole-document chunks, which is the baseline and not the primary design. A limiting condition can sit in a different paragraph from the rule it limits: in `billing-refunds`, the escalation rule for requests unrelated to duplicate payment (paragraph 3) is separate from the refund rule (paragraph 1).

Decision: Chunking is a setting read from the environment with at least two modes.
- `paragraph` (primary): one chunk per paragraph, no merging, no overlap, title prepended to the embedded text. 22 chunks expected.
- `document` (baseline): one chunk per document. 10 chunks.
Metadata per chunk: `document_id`, `title`, `chunk_index`, `source_hash`.
Both modes are compared on `calibration.json` only (recall@k, MRR and the failures), and the result is written below once measured. The probe set, if approved, is a second calibration set.
If a condition is missed in paragraph mode, test exactly one fix: give the generator the full source document whenever one of its chunks is accepted.

Result of the comparison: pending (filled in after the calibration runs).

Consequences: The split separates a rule from its limits, which is a risk to measure and not an assumption. Paragraph chunks give a meaningful chunk-count summary and precise citations. The cost is a possible missed condition. Whole-document chunks avoid that but dilute the vector and make chunk position trivial.
