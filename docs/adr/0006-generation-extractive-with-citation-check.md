# ADR 6: Generation is extractive by default, and every answer passes a citation check
Status: proposed

Context: The assistant must answer from the evidence with citations, work with no key, and treat retrieved text as untrusted data. A live provider is optional and must be evaluated separately from the deterministic path.

Decision:
- The default generator is deterministic and extractive. It needs no key and no network.
- A live provider is optional. It is selected by `GENERATOR=live`, needs `LLM_PROVIDER` and that provider's key, and is evaluated separately.
- Every answer is checked. Every bracketed token made only of letters, digits and hyphens (any case) counts as a citation. The answer must hold at least one, and every token must equal the document id of a chunk in the evidence exactly, so an uppercase tag, a longer id or a numeric token is rejected. Brackets that hold anything else, such as `[see below]` or `[1.5]`, are ignored. Otherwise the answer is rejected and the result is an abstention with reason `invalid_citations`.
- The prompt keeps instructions and evidence apart. The evidence sits between markers, is declared untrusted data, and cannot close its own block.
- The result, `Answer`, also lists what retrieval returned (document id, chunk position and score, never text) for every outcome, abstentions included, so evaluation and failure analysis can score retrieval on every question.
- One function, `answer_question`, runs layer 3, layers 1 and 2, the generator and the citation check in that order, so the CLI and the evaluation use the same path.

Alternatives: a live provider by default (not deterministic, needs a key, cannot be tested offline). No citation check (a fabricated or missing citation would pass, which is unsafe).

Consequences: Extractive answers are literal sentences from the evidence, so faithfulness is easy to judge. Fluency is limited. Live answers are paraphrases and stay unrated until the human reviews them.
