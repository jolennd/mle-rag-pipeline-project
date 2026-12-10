"""Evaluation metrics for the question sets. Pure functions, no model and no file access.

`evaluate_mode` runs every case through `ask` (a function from a question to a
`generation.Answer`) and returns one result per case plus aggregates. The case schema is the
one of `calibration.load_cases`.

Retrieval: recall@k is the share of supported cases with a chunk of an expected source among
the retrieved chunks. The reciprocal rank is 1 / rank of the first such chunk, 0 for a miss,
and MRR is its mean over the supported cases.

Decision: a supported case is correct when answered, an unsupported case when abstained. A
wrong answer is an answer to an unsupported case, a wrong abstention an abstention on a
supported case.

Citation validity: an answer was produced when the case was answered, or abstained with reason
"invalid_citations". The rate is the share of produced answers that passed the citation check.

Faithfulness and relevance are RULE PROXIES, reported separately, never combined.
- Faithfulness: every sentence of the answer (citation tokens removed) is a literal sentence of
  a cited document, whitespace collapsed. It is unrated (None) for a live generator, whose
  paraphrases wait for a human review.
- Relevance: the answer cites at least one document and every cited document is an expected
  source. An answered unsupported case is not relevant.
Both rates are taken over the answered cases.
"""

from collections.abc import Callable, Mapping, Sequence

from northstar_rag import generation, ingestion
from northstar_rag.calibration import CalibrationCase

METRIC_NOTES = {
    "faithfulness": (
        "Rule proxy, not a human judgement: every sentence of the answer is a literal sentence "
        "of a cited document. Unrated for live generators."
    ),
    "relevance": (
        "Rule proxy, not a human judgement: the answer cites at least one document and every "
        "cited document is an expected source of the case."
    ),
}

EXTRACTIVE = "extractive"
Answer = generation.Answer


def _norm(text: str) -> str:
    return " ".join(text.split())


def _document_sentences(documents: Sequence[ingestion.Document]) -> dict[str, set[str]]:
    return {
        doc.document_id: {
            sentence
            for paragraph in doc.paragraphs
            for sentence in generation._sentences(_norm(paragraph))
        }
        for doc in documents
    }


def _is_faithful(answer: Answer, sentences: Mapping[str, set[str]]) -> bool:
    allowed: set[str] = set()
    for document_id in answer.citations:
        allowed |= sentences.get(document_id, set())
    stripped = generation._CITATION_TOKEN.sub(" ", answer.answer)
    parts = generation._sentences(_norm(stripped))
    return bool(parts) and all(part in allowed for part in parts)


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _rate(flags: list[bool]) -> float | None:
    return sum(flags) / len(flags) if flags else None


def _case_result(
    case: CalibrationCase,
    answer: Answer,
    sentences: Mapping[str, set[str]],
    generator_kind: str,
) -> dict:
    answered = not answer.abstained
    produced = answered or answer.reason == "invalid_citations"
    row = {
        "id": case.id,
        "label": "unsupported" if case.should_abstain else "supported",
        "question": case.question,
        "expected_sources": list(case.expected_sources),
        "top_score": answer.top_score,
        "decision": "answered" if answered else "abstained",
        "reason": answer.reason,
        "answer": answer.answer,
        "citations": list(answer.citations),
        "retrieved": [
            {
                "document_id": ref.document_id,
                "chunk_index": ref.chunk_index,
                "score": ref.score,
            }
            for ref in answer.retrieved
        ],
        "correct": answered != case.should_abstain,
        "recall_hit": None,
        "reciprocal_rank": None,
        "citation_valid": answered if produced else None,
        "faithful": None,
        "relevant": None,
    }
    if not case.should_abstain:
        rank = next(
            (
                position
                for position, ref in enumerate(answer.retrieved, start=1)
                if ref.document_id in case.expected_sources
            ),
            None,
        )
        row["recall_hit"] = rank is not None
        row["reciprocal_rank"] = 1 / rank if rank else 0
    if answered:
        if generator_kind == EXTRACTIVE:
            row["faithful"] = _is_faithful(answer, sentences)
        row["relevant"] = bool(answer.citations) and all(
            cited in case.expected_sources for cited in answer.citations
        )
    return row


def evaluate_mode(
    cases: Sequence[CalibrationCase],
    ask: Callable[[str], Answer],
    documents: Sequence[ingestion.Document],
    *,
    generator_kind: str = EXTRACTIVE,
) -> dict:
    """Run every case through `ask` and score it. See the module docstring."""
    sentences = _document_sentences(documents)
    rows = [
        _case_result(case, ask(case.question), sentences, generator_kind)
        for case in cases
    ]
    supported = [row for row in rows if row["label"] == "supported"]
    answered = [row for row in rows if row["decision"] == "answered"]
    produced = [row for row in rows if row["citation_valid"] is not None]
    rated = [row for row in answered if row["faithful"] is not None]
    aggregates = {
        "cases": len(rows),
        "supported": len(supported),
        "unsupported": len(rows) - len(supported),
        "answered": len(answered),
        "recall_at_k": _rate([row["recall_hit"] for row in supported]),
        "mrr": _mean([row["reciprocal_rank"] for row in supported]),
        "decision_accuracy": _rate([row["correct"] for row in rows]),
        "wrong_answers": sum(1 for row in answered if row["label"] == "unsupported"),
        "wrong_abstentions": sum(
            1
            for row in rows
            if row["decision"] == "abstained" and row["label"] == "supported"
        ),
        "citation_validity_rate": _rate([row["citation_valid"] for row in produced]),
        "faithfulness_rate": _rate([row["faithful"] for row in rated]),
        "relevance_rate": _rate([row["relevant"] for row in answered]),
    }
    return {"cases": rows, "aggregates": aggregates}


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def _flag(value: bool | None) -> str:
    return {True: "yes", False: "no", None: "n/a"}[value]


def render_markdown(result: dict) -> str:
    """One case table and one aggregate table per mode, then the metric notes."""
    lines = ["# Evaluation results", ""]
    for mode, report in result["modes"].items():
        lines += [
            f"## Mode: {mode}",
            "",
            "| id | label | top score | decision | reason | citations | recall hit | reciprocal rank | correct | citation valid | faithful (rule proxy) | relevant (rule proxy) |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for row in report["cases"]:
            lines.append(
                f"| {row['id']} | {row['label']} | {_fmt(row['top_score'])} | {row['decision']} "
                f"| {row['reason'] or ''} | {', '.join(row['citations'])} "
                f"| {_flag(row['recall_hit'])} | {_fmt(row['reciprocal_rank'])} "
                f"| {_flag(row['correct'])} | {_flag(row['citation_valid'])} "
                f"| {_flag(row['faithful'])} | {_flag(row['relevant'])} |"
            )
        lines += ["", "| metric | value |", "|---|---|"]
        for name, value in report["aggregates"].items():
            shown = _fmt(value) if isinstance(value, float) or value is None else value
            lines.append(f"| {name} | {shown} |")
        lines.append("")
    lines += ["## Metric notes", ""]
    lines += [
        f"- {name.capitalize()}: {text}" for name, text in result["notes"].items()
    ]
    return "\n".join(lines) + "\n"
