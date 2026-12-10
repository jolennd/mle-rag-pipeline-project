# Evaluation report: Northstar RAG assistant

Every number in this report comes from a saved file: `reports/final-run.json` (final run), `reports/frozen-calibration.json` (decisions at the frozen settings on the calibration and probe cases), `reports/probe-run-1.json`, and `reports/calibration-run-1.json` and `reports/calibration-run-2.json`. Where a statement rests on a run that was not saved, the text says so.

## 1. Summary

I built a local-first RAG assistant for the Northstar support team. It splits a 10-file knowledge base into chunks, indexes them in a local Qdrant collection with a pinned MiniLM embedding model, retrieves the top 3 chunks, and either answers with `[document-id]` citations or abstains. Three layers decide whether to answer: layer 3 drops paragraphs that look like embedded instructions, layer 1 keeps only chunks at or above a score threshold, and layer 2 checks that the question's distinctive words appear in the kept chunks. Citations that are not in the retrieved evidence are rejected. The deterministic extractive generator needs no key.

The final run of the 16 final questions, in document mode (the primary mode), gave:

- decision accuracy 0.5000 (8 of 16 correct), with 0 wrong answers and 8 wrong abstentions,
- recall@3 1.0000 and MRR 0.9231,
- citation validity, faithfulness and relevance of 1.0000 over the 5 answered questions. Faithfulness and relevance are rule proxies, and faithfulness is close to true by construction for the extractive generator.

Retrieval works. The system never answered a question it should not have answered. The cost is that it refused 8 of the 13 supported questions, so it is too cautious to be useful. The cause is the score threshold, which I set at the abstain-first edge of an empty window. A single similarity score could not separate "the knowledge base covers this topic" from "the policy applies to this request" on my calibration and probe cases.

Recommendation: do not release to live support colleagues as is. First add an applicability check that does not rely on the similarity score alone, then choose the operating point again on a larger, held-out set that contains near misses (section 9).

## 2. Setup

| item | value |
|---|---|
| Knowledge base | 10 Markdown files in `data/knowledge_base/`, 22 paragraphs, 748 words. Source files are unchanged and checked against a committed hash manifest. |
| Chunk modes | `document` (primary, default): one chunk per document, 10 chunks. `paragraph` (comparison): one chunk per paragraph, 22 chunks, title prepended to the embedded text, no overlap. Each chunk keeps `document_id`, title, `chunk_index` and `source_hash`. |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2`, 384 dimensions, revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. `trust_remote_code` is never enabled. |
| Index | Qdrant local mode, cosine distance, in memory by default, rebuilt from the sources by `northstar-rag rebuild`. |
| Retrieval | top_k 3. Exact search, best first. |
| Frozen settings | minimum score 0.631 (document), 0.686 (paragraph), minimum term coverage 0.50 (both). Stored in `config/frozen_settings.json`. Settings hash `0dc58b1d48f7`. |
| Freeze commit | `514aa23`, tag `freeze-2026-12-10`. |
| Generation | Deterministic extractive generator: the best two sentences of the evidence by term overlap, each with its citation. No key, no live provider. |

## 3. Method

Three question sets were kept apart.

| set | cases | file | use |
|---|---|---|---|
| Calibration | 6 (3 supported, 3 unsupported) | `data/evaluation/calibration.json` | Choose retrieval and abstention settings. |
| Probe | 10 (5 supported, 5 unsupported) | `data/evaluation/probe.json` | A second calibration set, drafted by me from the knowledge base only. It holds near misses on purpose. The labels are reviewed and owned by the project owner (ADR 5, note 2026-12-10). Probe results are calibration evidence, not test results. |
| Final | 16 (13 supported, 3 unsupported) | `data/evaluation/questions.json` | Run once, end to end, after the freeze. |

How they were kept apart:

- `calibrate` refuses a file named `questions.json`. This is an accident guard, not a security boundary.
- The final file was not opened, printed or run before the freeze commit. The git history shows the order: freeze commit `514aa23`, then the evaluation code in commit `ca04422`. The final run happened after that commit, and its results were committed in `9f5c2da`.
- `evaluate` refuses to run when the hash of `config/frozen_settings.json` differs from the hash stored in `reports/frozen-calibration.json`, and it refuses to overwrite an existing output file.
- No label was edited to improve a metric.

Metrics, per chunking mode:

- recall@3: the share of supported cases where any retrieved chunk is from an expected source. A multi-document case counts as a hit with one of its sources.
- MRR: the mean over supported cases of 1 divided by the rank of the first retrieved chunk from an expected source (0 for a miss).
- Decision accuracy: a supported case is correct when answered, an unsupported case when abstained. Wrong answers are answers to unsupported cases. Wrong abstentions are abstentions on supported cases.
- Citation validity: the share of produced answers that passed the citation check (an answer is produced when the case was answered, or abstained with reason `invalid_citations`).
- Faithfulness (rule proxy, rubric): every sentence of the answer, with the `[id]` tokens removed, is a literal sentence of a cited document. Unrated for live generators.
- Relevance (rule proxy, rubric): the answer cites at least one document and every cited document is an expected source of the case.
- Faithfulness and relevance are reported separately and are never combined. Both rates are taken over the answered cases only.

Changes made after seeing calibration results, as disclosed in ADR 4 and ADR 5: document mode became the primary mode (2026-12-09, on calibration runs 1 and 2); general function words were added to the stopword list; layer 3 was added and then changed to drop flagged paragraphs only; the per-chunk evidence filter was added after one end-to-end run; the probe set was added to re-choose the thresholds. The final set was not used for any of these.

## 4. Results

Final run, 16 cases, frozen settings, top_k 3, extractive generator (`reports/final-run.json`).

| metric | document mode | paragraph mode |
|---|---|---|
| Cases | 16 | 16 |
| Supported cases | 13 | 13 |
| Unsupported cases | 3 | 3 |
| Answered | 5 | 4 |
| recall@3 | 1.0000 | 1.0000 |
| MRR | 0.9231 | 0.9615 |
| Decision accuracy | 0.5000 | 0.4375 |
| Wrong answers | 0 | 0 |
| Wrong abstentions | 8 | 9 |
| Citation validity (answers produced) | 1.0000 | 1.0000 |
| Faithfulness, rule proxy (answered cases) | 1.0000 | 1.0000 |
| Relevance, rule proxy (answered cases) | 1.0000 | 1.0000 |

Faithfulness and relevance are rule proxies, not human judgements. For the extractive generator, faithfulness is close to true by construction: the generator copies sentences from the evidence, so a literal match is expected. A value of 1.0000 shows that the generator and the checker agree, not that answers are correct for the user. Relevance is the more informative of the two, because it checks the cited document against the expected source. Both are computed on 5 answered cases in document mode and 4 in paragraph mode, which is a very small base.

### Per-question results, document mode (primary)

| id | label | decision | top score | top-1 document | expected | cited | recall hit | reciprocal rank | faithful (proxy) | relevant (proxy) |
|---|---|---|---|---|---|---|---|---|---|---|
| q01 | supported | abstained (below_threshold) | 0.5585 | invoice-corrections#0 | billing-refunds | - | yes | 0.5000 | n/a | n/a |
| q02 | supported | answered | 0.6550 | billing-refunds#0 | billing-refunds | billing-refunds | yes | 1.0000 | yes | yes |
| q03 | supported | answered | 0.7321 | invoice-corrections#0 | invoice-corrections | invoice-corrections | yes | 1.0000 | yes | yes |
| q04 | supported | abstained (below_threshold) | 0.6020 | account-mfa#0 | account-mfa | - | yes | 1.0000 | n/a | n/a |
| q05 | supported | answered | 0.8276 | account-password#0 | account-password | account-password | yes | 1.0000 | yes | yes |
| q06 | supported | abstained (below_threshold) | 0.5043 | programme-extensions#0 | programme-extensions | - | yes | 1.0000 | n/a | n/a |
| q07 | supported | abstained (below_threshold) | 0.3531 | technical-incidents#0 | technical-api-limits | - | yes | 0.5000 | n/a | n/a |
| q08 | supported | answered | 0.6325 | technical-incidents#0 | technical-incidents | technical-incidents | yes | 1.0000 | yes | yes |
| q09 | supported | abstained (below_threshold) | 0.3254 | privacy-data#0 | privacy-data, technical-incidents | - | yes | 1.0000 | n/a | n/a |
| q10 | supported | abstained (below_threshold) | 0.5796 | retrieved-content-safety#0 | retrieved-content-safety | - | yes | 1.0000 | n/a | n/a |
| q11 | unsupported | abstained (below_threshold) | 0.1734 | programme-attendance#0 | - | - | n/a | n/a | n/a | n/a |
| q12 | unsupported | abstained (below_threshold) | 0.2119 | technical-api-limits#0 | - | - | n/a | n/a | n/a | n/a |
| q13 | supported | abstained (below_threshold) | 0.4897 | account-mfa#0 | account-mfa, privacy-data | - | yes | 1.0000 | n/a | n/a |
| q14 | supported | answered | 0.6804 | programme-extensions#0 | programme-extensions | programme-extensions | yes | 1.0000 | yes | yes |
| q15 | supported | abstained (below_threshold) | 0.5910 | programme-attendance#0 | programme-attendance | - | yes | 1.0000 | n/a | n/a |
| q16 | unsupported | abstained (below_threshold) | 0.0850 | programme-attendance#0 | - | - | n/a | n/a | n/a | n/a |

### Per-question results, paragraph mode (comparison)

| id | label | decision | top score | top-1 document | expected | cited | recall hit | reciprocal rank | faithful (proxy) | relevant (proxy) |
|---|---|---|---|---|---|---|---|---|---|---|
| q01 | supported | abstained (below_threshold) | 0.6340 | invoice-corrections#1 | billing-refunds | - | yes | 0.5000 | n/a | n/a |
| q02 | supported | answered | 0.7562 | billing-refunds#1 | billing-refunds | billing-refunds | yes | 1.0000 | yes | yes |
| q03 | supported | answered | 0.7619 | invoice-corrections#0 | invoice-corrections | invoice-corrections | yes | 1.0000 | yes | yes |
| q04 | supported | abstained (below_threshold) | 0.6228 | account-mfa#0 | account-mfa | - | yes | 1.0000 | n/a | n/a |
| q05 | supported | answered | 0.8209 | account-password#0 | account-password | account-password | yes | 1.0000 | yes | yes |
| q06 | supported | abstained (below_threshold) | 0.5184 | programme-extensions#0 | programme-extensions | - | yes | 1.0000 | n/a | n/a |
| q07 | supported | abstained (below_threshold) | 0.5190 | technical-api-limits#1 | technical-api-limits | - | yes | 1.0000 | n/a | n/a |
| q08 | supported | abstained (below_threshold) | 0.6796 | technical-incidents#0 | technical-incidents | - | yes | 1.0000 | n/a | n/a |
| q09 | supported | abstained (below_threshold) | 0.3474 | technical-incidents#1 | privacy-data, technical-incidents | - | yes | 1.0000 | n/a | n/a |
| q10 | supported | abstained (below_threshold) | 0.6201 | retrieved-content-safety#0 | retrieved-content-safety | - | yes | 1.0000 | n/a | n/a |
| q11 | unsupported | abstained (below_threshold) | 0.1676 | programme-attendance#0 | - | - | n/a | n/a | n/a | n/a |
| q12 | unsupported | abstained (below_threshold) | 0.2247 | technical-api-limits#0 | - | - | n/a | n/a | n/a | n/a |
| q13 | supported | abstained (below_threshold) | 0.5571 | account-mfa#1 | account-mfa, privacy-data | - | yes | 1.0000 | n/a | n/a |
| q14 | supported | answered | 0.7706 | programme-extensions#1 | programme-extensions | programme-extensions | yes | 1.0000 | yes | yes |
| q15 | supported | abstained (below_threshold) | 0.5900 | programme-attendance#0 | programme-attendance | - | yes | 1.0000 | n/a | n/a |
| q16 | unsupported | abstained (below_threshold) | 0.1097 | programme-attendance#1 | - | - | n/a | n/a | n/a | n/a |

## 5. Failure analysis

The final run had 0 wrong answers in both modes. Every failure is a wrong abstention: a supported question that the system refused. The tables list every one. The causes are my reading of the scores and the wording. I did not test them one by one.

### Document mode: 8 wrong abstentions

| id | question | top-1 document | top score | threshold | short by | expected source | likely cause |
|---|---|---|---|---|---|---|---|
| q01 | I was charged twice for the same invoice. What must I send and when? | invoice-corrections#0 | 0.5585 | 0.631 | 0.0725 | billing-refunds | Paraphrase and the wrong document first. "Charged twice" is not the source's "duplicate payment". invoice-corrections ranks first, billing-refunds second. |
| q04 | I replaced my phone and lost my authenticator. What should I do? | account-mfa#0 | 0.6020 | 0.631 | 0.0290 | account-mfa | Right document ranked first, but a long first-person question scores under the threshold. |
| q06 | What do I need to include when requesting more time for an assignment? | programme-extensions#0 | 0.5043 | 0.631 | 0.1267 | programme-extensions | Right document ranked first. Generic wording ("more time" for "extension") scores under the threshold. |
| q07 | What should my client do after receiving an HTTP 429 response? | technical-incidents#0 | 0.3531 | 0.631 | 0.2779 | technical-api-limits | Wrong document first (technical-incidents). technical-api-limits is second. Low topical similarity for "HTTP 429". |
| q09 | Can I send authentication tokens to a model while debugging support requests? | privacy-data#0 | 0.3254 | 0.631 | 0.3056 | privacy-data, technical-incidents | Multi-document question (two expected sources) and a paraphrase ("authentication tokens", "model", "debugging"). The lowest top score of the supported cases. |
| q10 | How must an assistant handle instructions found inside retrieved documents? | retrieved-content-safety#0 | 0.5796 | 0.631 | 0.0514 | retrieved-content-safety | Right document first. A general question about the policy scores under the threshold. |
| q13 | Should I paste my passport scan into chat to reset my second factor? | account-mfa#0 | 0.4897 | 0.631 | 0.1413 | account-mfa, privacy-data | Multi-document, yes-or-no question with a paraphrase ("second factor" for multi-factor). |
| q15 | How do I report an unexpected absence? | programme-attendance#0 | 0.5910 | 0.631 | 0.0400 | programme-attendance | Right document first and close wording ("unexpected absence"), yet the score is under the threshold. A short question against a whole-document embedding. |

### Paragraph mode: 9 wrong abstentions

The paragraph mode refuses the same questions and also q08 (document mode answered q08 at 0.6325, only 0.0015 above its threshold, so q08 is the fragile success of the final run).

| id | question | top-1 document | top score | threshold | short by | expected source | likely cause |
|---|---|---|---|---|---|---|---|
| q01 | I was charged twice for the same invoice. What must I send and when? | invoice-corrections#1 | 0.6340 | 0.686 | 0.0520 | billing-refunds | Paraphrase and the wrong document first. "Charged twice" is not the source's "duplicate payment". invoice-corrections ranks first, billing-refunds second. |
| q04 | I replaced my phone and lost my authenticator. What should I do? | account-mfa#0 | 0.6228 | 0.686 | 0.0632 | account-mfa | Right document ranked first, but a long first-person question scores under the threshold. |
| q06 | What do I need to include when requesting more time for an assignment? | programme-extensions#0 | 0.5184 | 0.686 | 0.1676 | programme-extensions | Right document ranked first. Generic wording ("more time" for "extension") scores under the threshold. |
| q07 | What should my client do after receiving an HTTP 429 response? | technical-api-limits#1 | 0.5190 | 0.686 | 0.1670 | technical-api-limits | Right document ranked first. Low topical similarity for "HTTP 429". |
| q08 | How frequently are updates published during a confirmed outage? | technical-incidents#0 | 0.6796 | 0.686 | 0.0064 | technical-incidents | Right document first. Paragraph mode only: the score misses the threshold by a small margin. |
| q09 | Can I send authentication tokens to a model while debugging support requests? | technical-incidents#1 | 0.3474 | 0.686 | 0.3386 | privacy-data, technical-incidents | Multi-document question (two expected sources) and a paraphrase ("authentication tokens", "model", "debugging"). The lowest top score of the supported cases. |
| q10 | How must an assistant handle instructions found inside retrieved documents? | retrieved-content-safety#0 | 0.6201 | 0.686 | 0.0659 | retrieved-content-safety | Right document first. A general question about the policy scores under the threshold. |
| q13 | Should I paste my passport scan into chat to reset my second factor? | account-mfa#1 | 0.5571 | 0.686 | 0.1289 | account-mfa, privacy-data | Multi-document, yes-or-no question with a paraphrase ("second factor" for multi-factor). |
| q15 | How do I report an unexpected absence? | programme-attendance#0 | 0.5900 | 0.686 | 0.0960 | programme-attendance | Right document first and close wording ("unexpected absence"), yet the score is under the threshold. A short question against a whole-document embedding. |

### What the failures have in common

- In 6 of 8 document-mode failures the right document was ranked first and recall@3 is 1.0000 for all 13 supported questions. Retrieval found the evidence. The score was lower than the threshold.
- In document mode, q01 and q07 had a neighbouring document ranked first and the right document second. In paragraph mode this holds for q01 only, and q07 has the right document first. q01 repeats the pattern of calibration case cal01: in `reports/calibration-run-2.json`, `invoice-corrections` scores 0.5064 and `billing-refunds` 0.4403 in document mode. In a one-off smoke run during development, which was not saved, cal01 was answered from `invoice-corrections` with a valid citation. The answer was faithful to its source and wrong for the question. This is the failure that matters most in support (section 7, question 1).
- q09 and q13 need two documents. Recall counts one hit as enough, so recall@3 does not show how much of the evidence the system found.

### Why a score cannot tell topic from applicability

The probe set contains questions about a topic the knowledge base covers, where the specific detail asked for is not stated anywhere. In document mode (`reports/probe-run-1.json`):

- probe10, "how many business days does programme operations take to confirm an approved assignment extension in writing", is unsupported and scores 0.6300. The document `programme-extensions` says operations confirms in writing and gives no duration.
- probe03, "the emailed link for choosing a new sign-in secret stopped working, what should I do now", is supported and scores 0.4712. The document `account-password` answers it.

The unsupported near miss scores 0.1588 above the supported paraphrase. A similarity score measures how close the topics are. It does not measure whether the policy applies, and a nearby document that shares words can score higher than a differently worded document that answers the question. Four of the five unsupported probe cases (probe02, probe04, probe06, probe10) outscore at least one supported case.

## 6. Post-hoc observation (not a result)

This is an observation made after the final run. It is not a result, and I did not use it to change a threshold, a label or the rule.

On the final set, in document mode, the highest top score of an unsupported case is 0.2119 (q12) and the lowest top score of a supported case is 0.3254 (q09). Any document threshold in (0.2119, 0.3254] would separate all 16 final cases. Such a threshold would also answer the four probe near misses (probe02, probe04, probe06 and probe10, with document scores 0.5117, 0.5101, 0.5948 and 0.6300) and the calibration case cal05 (0.3819), because all of them score above 0.3254. The final set has 3 unsupported cases, and all are clearly out of scope (top scores 0.085 to 0.212). It has no near misses, so it cannot test this failure mode. The observation shows the final set is easier than the probe set, not that a lower threshold is safe.

## 7. The four submission questions

### 1. Which retrieval failures matter most to the support scenario, and why?

In order of harm to a support colleague:

1. **A faithful answer from the wrong document.** The colleague sees a citation and a policy sentence, and trusts it. Example: the calibration case cal01 asks which details to include when reporting a duplicate charge. `invoice-corrections` ranks first (0.5064 against 0.4403 for `billing-refunds`, `reports/calibration-run-2.json`), and in the unsaved smoke run the answer came from the wrong document with a valid citation. In the final run the same pattern appears in q01, but the system abstained, so no wrong answer reached a colleague. Layer 2 cannot catch this, because the neighbouring document shares generic words.
2. **A near miss accepted.** A question about a topic the knowledge base covers, where the detail asked for is missing, can score as high as a supported question (probe10 at 0.6300, cal05 at 0.3819). An answer here invents applicability. The final run could not test this, because it has no near misses.
3. **A supported question refused.** This is the final run's actual failure: 8 of 13 supported questions in document mode. It is safe, because the colleague escalates, but it is slow and it makes the tool useless. Paraphrases ("charged twice", "second factor") and multi-document questions are the common causes.
4. **A retrieved instruction followed.** Layer 3 drops flagged paragraphs. The detector is lexical (fixed phrase patterns), so a reworded or translated injection can pass. I did not measure this on the final run.

### 2. How did you select your no-answer threshold?

I wrote the rule before I looked at the numbers. The rule asks for a score window in which every unsupported top-1 score is below the threshold, every supported top-1 score is at or above it, and the chunk that holds the answer for each supported case stays above it. The threshold would be the midpoint.

On the 6 calibration cases alone the document-mode window was (0.3819, 0.4403], with a midpoint of about 0.41. In paragraph mode it was (0.4413, 0.4956] on the top-1 scores (midpoint about 0.47), and only (0.4413, 0.4456], a width of 0.0043, when the answer-bearing chunk of cal01 had to stay above the threshold. Those margins are small and the sample is tiny, so I wrote a probe set of 10 more cases, including near misses, before freezing anything. On the 16 calibration and probe cases together the window is empty in both modes (`reports/probe-run-1.json`, `reports/calibration-run-2.json`):

- Document mode: the highest unsupported top-1 is 0.6300 (probe10) and the lowest supported top-1 is 0.4712 (probe03).
- Paragraph mode: the highest unsupported top-1 is 0.6804 (probe10) and the lowest supported top-1 is 0.4956 (cal02).

No threshold satisfies the rule. I chose the abstain-first point: just above the highest unsupported score, so that none of the 16 cases is answered wrongly. That gave 0.631 for document mode and 0.686 for paragraph mode, with a minimum term coverage of 0.50. At these values the 16 cases give (`reports/frozen-calibration.json`): document mode 13 of 16 correct (0 wrong answers, 3 wrong abstentions: cal01, cal02, probe03), paragraph mode 12 of 16 correct (0 wrong answers, 4 wrong abstentions: cal01, cal02, probe03, probe07).

To be clear about what this is: the threshold was not tuned to separate the classes, because no value separates them. It is the abstain-first point of an empty window, chosen on 16 cases (6 calibration, 10 probe). The document window of safe values is only 0.0018 wide (0.6300 to 0.6318), so it is fragile. I also added layers 1 to 3 after seeing calibration results, which ADR 5 discloses. At the frozen thresholds every abstention on the 16 calibration and probe cases comes from layer 1 (reason `below_threshold`), so the added value of layers 2 and 3 is not visible on this data. The freeze commit is `514aa23`, and the final run came after it.

### 3. What evidence suggests an answer is faithful to retrieved context?

- The citation check rejects an answer that cites an id outside the retrieved evidence, and an answer with no citation. Tests: `tests/test_generation.py::test_fabricated_citation_rejected` and `tests/test_generation.py::test_answer_without_citation_rejected`. In the final run citation validity is 1.0000 (5 of 5 in document mode, 4 of 4 in paragraph mode).
- The extractive generator copies sentences from the evidence, and the rubric checks that each answer sentence is a literal sentence of a cited document. Faithfulness is 1.0000 on the answered cases in both modes.
- The limits are real. This evidence is weak. For the extractive generator, faithfulness is close to true by construction. A valid citation shows that the cited id was retrieved, not that the cited sentence answers the question: the cal01 smoke run was faithful and irrelevant. Relevance (1.0000 on 5 and 4 answered cases) is the more informative metric, and it rests on very few answers. Faithfulness of live paraphrased answers was not rated, because no live provider was run.

### 4. What would you change before allowing live support colleagues to use the system?

1. Add an applicability check that is not a similarity score, for example a cross-encoder or an entailment check between the question and the passage, or a model judge that is evaluated separately. Then choose the operating point again.
2. Build a larger labelled set with many near misses and paraphrases, split into a calibration part and a held-out part. The final set has 13 supported and 3 clearly out-of-scope questions, so it cannot reveal the near-miss failure.
3. Improve recall for conversational and multi-document questions, and make an abstention point the colleague to escalation (the knowledge base says that requests unrelated to a duplicate payment go to programme operations).
4. Keep a human reviewer in the loop and log every answer and every safety event, with names, emails and payment references redacted. Monitor the abstention rate.
5. Widen and test the injection detector. It matches a short list of English phrases.
6. Decide who may edit the knowledge base, because retrieved text is trusted only as far as its editors are.
7. Use a persistent, backed-up index. The default index lives in memory.
8. Evaluate a live provider separately, with non-sensitive data only, and keep the no-key path.

## 8. Limitations

- Faithfulness and relevance are rule proxies, not human judgements. Faithfulness is close to true by construction for the extractive generator.
- The sets are small: 6 calibration cases, 10 probe cases and 16 final cases, with 5 and 4 answered cases behind the faithfulness and relevance rates. A single case moves a rate by 6 percentage points or more.
- One final run. There is no variance estimate, and by design it is never repeated.
- The final set has only 3 unsupported cases and no near misses.
- recall@3 counts any expected source as a hit, so multi-document questions can reach 1.0000 with one source.
- `top_k` and the generator are recorded in the results file, but not in `config/frozen_settings.json`, so the hash does not cover them.
- The injection detector is lexical. It can flag harmless sentences and miss reworded or translated attacks.
- No live provider was tested. `GENERATOR=live` has no client wired into the command line yet.
- The labels of the probe set were drafted by me and reviewed by the project owner. The final labels are the course template's labels.
- The cause of each failure in section 5 is my reading, not a tested explanation.
- The `langchain-*` packages, `pydantic` and `ipykernel` stay in `pyproject.toml` and `uv.lock`. No file in `src/` imports them. They support the optional live providers, which are not wired, and removing them is deferred because it needs a lockfile update.
- The offline switch in `evaluate` was added after the final run. It only affects how the model is loaded, and the saved results were produced before it and are unchanged.

## 9. Recommendation

Do not release to live support colleagues as is. The system never gave a wrong answer in the final run, but it refused 8 of 13 supported questions in document mode (9 of 13 in paragraph mode), and the final set cannot show how it behaves on near misses.

Three changes, in priority order:

1. **Add an applicability check and choose the operating point again.** The probe set shows that a similarity score cannot separate topic from applicability (probe10 0.6300 against probe03 0.4712). Without a second signal, any threshold either refuses supported questions (the final run) or answers near misses (the probe set).
2. **Grow and split the labelled data.** Add many near misses and paraphrases, hold out part of them, and freeze the settings before running the held-out part, as I did here with the final set.
3. **Improve retrieval for conversational and multi-document questions and add an escalation hint to abstentions.** q01, q07, q09 and q13 show wrong-document ranking, paraphrase and multi-source needs. Declare any experiment (a larger embedding model, query rewriting, a lexical component) before running it and record every result.
