# ADR 5: Abstention uses a layered rule
Status: accepted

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

## Note 2026-12-09: per-chunk evidence filter
Decision: evidence is only the retrieved chunks whose score is at or above the minimum score. Those chunks, and only those, count toward term coverage and go to the generator. Layer 1 abstains with reason `below_threshold` when no chunk reaches the minimum, which is the same outcome as the earlier top-1 check, because chunks are ordered best first. A score equal to the minimum is kept, and order is preserved. The reported top score is still the first chunk's score. The full retrieved list stays in the result for evaluation.

Reason: a weak chunk, for example a 0.28 hit, must not count as evidence or hide a term coverage failure by supplying the missing words.

Limitation: the filter does not repair a wrong-document ranking. In the case cal01, `invoice-corrections` ranks above `billing-refunds`, and both can pass the threshold, so the answer can still come from the wrong document.

Honesty: this is the single fix allowed before the freeze. It was made after seeing calibration results and one end-to-end run, not before. The report states this.

## Note 2026-12-10: probe set
Purpose: a second calibration set of 10 questions, `data/evaluation/probe.json`, used only to check the thresholds and, with the same written rule, to choose them again before the freeze. It is not the final set. The final set stays untouched and is run once, after the settings are frozen.

Origin: the agent drafted the questions from the files in `data/knowledge_base/` only. It did not copy or paraphrase a question from `calibration.json` and did not try to guess the final questions. Five cases are supported and five are not. The unsupported ones were checked by text search against all 10 files.

Ownership: the labels (expected sources, required terms, should abstain) are reviewed and owned by Soxs. A label the human changes is changed in the file and noted in the report. Labels are never edited to improve a metric.

Rule: the threshold rule does not change. The probe set is one more calibration input, read through the same loader and scored in the same way as `calibration.json`.

## Note 2026-12-10: Chosen values (2026-12-10)
Values, frozen in `config/frozen_settings.json` and recorded with their hash in `reports/frozen-calibration.json`: minimum top-1 score 0.631 in document mode, 0.686 in paragraph mode, and minimum term coverage 0.50 in both modes. They were read from `calibration.json` and `probe.json` only.

Where they sit: in document mode the highest unsupported top-1 is 0.6300 (probe10) and the next supported top-1 is 0.6318 (probe01), so 0.631 lies in a window of width 0.0018. In paragraph mode the highest unsupported top-1 is 0.6804 (probe10) and the next supported top-1 is 0.6920 (probe09), so 0.686 lies in a window of width 0.0116. With the answer-bearing chunk scores included, the combined window over all 16 cases is empty in both modes (the batch 9b measurement), so no value separates the classes.

The rule was not tuned to separate the classes. The values are the abstain-first point of an empty window: just above the highest unsupported top-1 score, so no unsupported case in the 16 is answered. The cost is the supported cases below that line. Document mode answers 13 of 16 correctly (0 wrong answers, 3 wrong abstentions: cal01, cal02, probe03). Paragraph mode answers 12 of 16 correctly (0 wrong answers, 4 wrong abstentions: cal01, cal02, probe03, probe07). The sample is 8 calibration and 8 probe cases, which is too small to claim the values generalize. The report says so.
