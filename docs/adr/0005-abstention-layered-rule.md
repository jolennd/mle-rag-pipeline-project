# ADR 5: Abstention uses a layered rule
Status: proposed

Context: The system must not answer every question just because some vector is closest. A high similarity score alone does not prove a policy applies. The calibration set has 6 cases (3 supported, 3 unsupported) and includes nearby but unsupported requests, so it is too small to tune finely. The questions cal04 (free subscription extension after an outage), cal05 (annual cancellation refund) and cal06 (student discount) are expected to be hard or easy for different reasons, but those are hypotheses to test, not facts.

Decision: Three layers, all deterministic and available with no key.
1. Score threshold. Accept only if the top-1 cosine score reaches the threshold. The value is set from the calibration score gap, not from the placeholder in `.env.example`. It is chosen per chunking mode and both values are recorded here.
2. Term coverage. The distinctive terms of the question must be covered by the accepted evidence, with a tolerant match (stemming or a fraction of the terms). The minimum coverage is an environment setting. Limitation: coverage is lexical. A paraphrased question can be wrongly rejected and a question that reuses source words can be wrongly accepted. In paragraph mode the hazard is chunk-level coverage: the term may sit in another paragraph of the same document (for example `authenticator` is in paragraph 2 of `account-mfa`).
3. Embedded instructions. Chunks flagged as embedded instructions never count as answer evidence. A question about retrieved-content safety must still be answerable from the unflagged chunks of that document.

Score-only is kept as the baseline row of the calibration table, so the added value of layers 2 and 3 is visible. If the calibration scores of supported and unsupported cases do not separate, the report says so and does not claim a tuned threshold. An optional probe set of about 10 extra labelled questions, drafted from the knowledge base only (never from `questions.json`) and reviewed by the human, serves as a second calibration set.

Chosen values: pending (threshold for `paragraph`, threshold for `document`, minimum coverage). They are committed alone as the frozen settings before the final file is run.

Alternatives: score threshold only (the baseline row). Threshold plus margin between the first and second hit (little signal with many near-identical short chunks). A model-based applicability judge (not deterministic, so at most an optional extra evaluated separately).

Consequences: The rule is testable with a fake embedder and works offline. Its main weakness is paraphrase, which the report documents with a case. Every setting is read from the environment and listed in `.env.example`.

## Note 2026-12-09: stopword list
The stopword list is a fixed list of general function words. Nine words (should, must, may, might, because, about, into, than, then) were added after the first term coverage measurement on `calibration.json`, because they diluted coverage. They are general function words, and no word was added for a specific question. The report states this, so a reader can see that part of the rule was shaped after looking at calibration results.

## Note 2026-12-09: layer 3 granularity
Decision: layer 3 drops flagged paragraphs only, in both chunking modes. A flagged chunk is split into paragraphs (blank-line split, the same rule as ingestion), the flagged paragraphs are dropped, and the rest stays as evidence under the same document id. A chunk with no unflagged paragraph left is dropped entirely.

Reason: in document mode the safety document is one chunk. Dropping it whole would make a question about retrieved-content safety unanswerable, which the brief forbids.

Order: layer 3 runs first, on the retrieved list, before layers 1 and 2. Removed text counts neither toward the top-1 score nor toward term coverage.

Limitation: the detector is lexical, a short list of patterns for instruction-override phrases and requests to reveal the system prompt or the API key. A differently worded injection can pass. Layer 3 reduces the risk and does not remove it, so the prompt still separates instructions from evidence and the citation check still applies.
