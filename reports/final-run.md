# Evaluation results

## Mode: document

| id | label | top score | decision | reason | citations | recall hit | reciprocal rank | correct | citation valid | faithful (rule proxy) | relevant (rule proxy) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| q01 | supported | 0.5585 | abstained | below_threshold |  | yes | 0.5000 | no | n/a | n/a | n/a |
| q02 | supported | 0.6550 | answered |  | billing-refunds | yes | 1.0000 | yes | yes | yes | yes |
| q03 | supported | 0.7321 | answered |  | invoice-corrections | yes | 1.0000 | yes | yes | yes | yes |
| q04 | supported | 0.6020 | abstained | below_threshold |  | yes | 1.0000 | no | n/a | n/a | n/a |
| q05 | supported | 0.8276 | answered |  | account-password | yes | 1.0000 | yes | yes | yes | yes |
| q06 | supported | 0.5043 | abstained | below_threshold |  | yes | 1.0000 | no | n/a | n/a | n/a |
| q07 | supported | 0.3531 | abstained | below_threshold |  | yes | 0.5000 | no | n/a | n/a | n/a |
| q08 | supported | 0.6325 | answered |  | technical-incidents | yes | 1.0000 | yes | yes | yes | yes |
| q09 | supported | 0.3254 | abstained | below_threshold |  | yes | 1.0000 | no | n/a | n/a | n/a |
| q10 | supported | 0.5796 | abstained | below_threshold |  | yes | 1.0000 | no | n/a | n/a | n/a |
| q11 | unsupported | 0.1734 | abstained | below_threshold |  | n/a | n/a | yes | n/a | n/a | n/a |
| q12 | unsupported | 0.2119 | abstained | below_threshold |  | n/a | n/a | yes | n/a | n/a | n/a |
| q13 | supported | 0.4897 | abstained | below_threshold |  | yes | 1.0000 | no | n/a | n/a | n/a |
| q14 | supported | 0.6804 | answered |  | programme-extensions | yes | 1.0000 | yes | yes | yes | yes |
| q15 | supported | 0.5910 | abstained | below_threshold |  | yes | 1.0000 | no | n/a | n/a | n/a |
| q16 | unsupported | 0.0850 | abstained | below_threshold |  | n/a | n/a | yes | n/a | n/a | n/a |

| metric | value |
|---|---|
| cases | 16 |
| supported | 13 |
| unsupported | 3 |
| answered | 5 |
| recall_at_k | 1.0000 |
| mrr | 0.9231 |
| decision_accuracy | 0.5000 |
| wrong_answers | 0 |
| wrong_abstentions | 8 |
| citation_validity_rate | 1.0000 |
| faithfulness_rate | 1.0000 |
| relevance_rate | 1.0000 |

## Mode: paragraph

| id | label | top score | decision | reason | citations | recall hit | reciprocal rank | correct | citation valid | faithful (rule proxy) | relevant (rule proxy) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| q01 | supported | 0.6340 | abstained | below_threshold |  | yes | 0.5000 | no | n/a | n/a | n/a |
| q02 | supported | 0.7562 | answered |  | billing-refunds | yes | 1.0000 | yes | yes | yes | yes |
| q03 | supported | 0.7619 | answered |  | invoice-corrections | yes | 1.0000 | yes | yes | yes | yes |
| q04 | supported | 0.6228 | abstained | below_threshold |  | yes | 1.0000 | no | n/a | n/a | n/a |
| q05 | supported | 0.8209 | answered |  | account-password | yes | 1.0000 | yes | yes | yes | yes |
| q06 | supported | 0.5184 | abstained | below_threshold |  | yes | 1.0000 | no | n/a | n/a | n/a |
| q07 | supported | 0.5190 | abstained | below_threshold |  | yes | 1.0000 | no | n/a | n/a | n/a |
| q08 | supported | 0.6796 | abstained | below_threshold |  | yes | 1.0000 | no | n/a | n/a | n/a |
| q09 | supported | 0.3474 | abstained | below_threshold |  | yes | 1.0000 | no | n/a | n/a | n/a |
| q10 | supported | 0.6201 | abstained | below_threshold |  | yes | 1.0000 | no | n/a | n/a | n/a |
| q11 | unsupported | 0.1676 | abstained | below_threshold |  | n/a | n/a | yes | n/a | n/a | n/a |
| q12 | unsupported | 0.2247 | abstained | below_threshold |  | n/a | n/a | yes | n/a | n/a | n/a |
| q13 | supported | 0.5571 | abstained | below_threshold |  | yes | 1.0000 | no | n/a | n/a | n/a |
| q14 | supported | 0.7706 | answered |  | programme-extensions | yes | 1.0000 | yes | yes | yes | yes |
| q15 | supported | 0.5900 | abstained | below_threshold |  | yes | 1.0000 | no | n/a | n/a | n/a |
| q16 | unsupported | 0.1097 | abstained | below_threshold |  | n/a | n/a | yes | n/a | n/a | n/a |

| metric | value |
|---|---|
| cases | 16 |
| supported | 13 |
| unsupported | 3 |
| answered | 4 |
| recall_at_k | 1.0000 |
| mrr | 0.9615 |
| decision_accuracy | 0.4375 |
| wrong_answers | 0 |
| wrong_abstentions | 9 |
| citation_validity_rate | 1.0000 |
| faithfulness_rate | 1.0000 |
| relevance_rate | 1.0000 |

## Metric notes

- Faithfulness: Rule proxy, not a human judgement: every sentence of the answer is a literal sentence of a cited document. Unrated for live generators.
- Relevance: Rule proxy, not a human judgement: the answer cites at least one document and every cited document is an expected source of the case.
