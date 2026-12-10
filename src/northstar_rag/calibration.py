"""Score the calibration cases for each chunking mode.

This only measures. It reports scores and the score gap, and it does not choose a threshold.
That choice is a separate decision made on these numbers (ADR 5).
"""

import json
from dataclasses import dataclass
from pathlib import Path

from northstar_rag import index, ingestion, retrieval

REFUSED_FILE_NAME = "questions.json"
_STRING_LISTS = ("expected_sources", "required_terms")


class CalibrationError(ValueError):
    """The calibration file is refused, missing or malformed."""


@dataclass(frozen=True)
class CalibrationCase:
    """One labelled calibration question."""

    id: str
    question: str
    expected_sources: tuple[str, ...]
    required_terms: tuple[str, ...]
    should_abstain: bool


def refuse_final_questions(path: Path) -> None:
    """Fail before opening anything if the path is the final question file.

    The path is resolved (symlinks followed) and both the given name and the resolved name
    are compared with questions.json, ignoring case. This is an accident guard, not a
    security boundary: a copy under another name is not caught.
    """
    names = {Path(path).name.lower(), Path(path).resolve().name.lower()}
    if REFUSED_FILE_NAME in names:
        raise CalibrationError(
            f"Refusing to read {REFUSED_FILE_NAME}. It is the final question set and is run only once, "
            "after the settings are frozen."
        )


def _parse_case(position: int, raw: object) -> CalibrationCase:
    """Validate one case. Errors name the case id (or its position) and the field."""
    if not isinstance(raw, dict):
        raise CalibrationError(f"Case #{position}: expected an object")
    label = raw["id"] if isinstance(raw.get("id"), str) else f"#{position}"
    for field in ("id", "question", *_STRING_LISTS, "should_abstain"):
        if field not in raw:
            raise CalibrationError(f"Case {label}: missing field {field!r}")
    for field in ("id", "question"):
        if not isinstance(raw[field], str) or not raw[field].strip():
            raise CalibrationError(
                f"Case {label}: field {field!r} must be a non-empty string"
            )
    for field in _STRING_LISTS:
        value = raw[field]
        if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
            raise CalibrationError(
                f"Case {label}: field {field!r} must be a list of strings"
            )
    if not isinstance(raw["should_abstain"], bool):
        raise CalibrationError(
            f"Case {label}: field 'should_abstain' must be true or false"
        )
    return CalibrationCase(
        id=raw["id"],
        question=raw["question"],
        expected_sources=tuple(raw["expected_sources"]),
        required_terms=tuple(raw["required_terms"]),
        should_abstain=raw["should_abstain"],
    )


def load_cases(
    path: Path, *, allow_final_questions: bool = False
) -> list[CalibrationCase]:
    """Load and validate the cases. The final question file is refused before it is opened.

    Only the `evaluate` command passes allow_final_questions=True, for the single final run.
    """
    path = Path(path)
    if not allow_final_questions:
        refuse_final_questions(path)
    if not path.is_file():
        raise CalibrationError(f"Calibration file not found: {path}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise CalibrationError(f"{path} is not valid JSON: {error}") from error
    if not isinstance(raw, list) or not raw:
        raise CalibrationError(f"{path} must hold a non-empty list of cases")
    cases = [_parse_case(position, item) for position, item in enumerate(raw, start=1)]
    ids = [case.id for case in cases]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise CalibrationError(f"Duplicate case ids: {', '.join(duplicates)}")
    return cases


def _normalize(text: str) -> str:
    """Lowercase and collapse whitespace. Required terms are matched this way."""
    return " ".join(text.lower().split())


def _term_fields(
    case: CalibrationCase, ranking: list, top_k: int
) -> tuple[int | None, bool | None]:
    """Return (first_term_rank, terms_in_top_k_context) for the required terms.

    first_term_rank is the 1-based rank of the first chunk whose text holds all the terms.
    terms_in_top_k_context is true when every term is in at least one of the top_k chunks.
    The chunk text is used, never the title. Both are None when the case has no terms.
    """
    if not case.required_terms:
        return None, None
    terms = [_normalize(term) for term in case.required_terms]
    texts = [_normalize(r.text) for r in ranking]
    first = next(
        (n for n, text in enumerate(texts, start=1) if all(t in text for t in terms)),
        None,
    )
    in_context = all(any(t in text for text in texts[:top_k]) for t in terms)
    return first, in_context


def _score_case(case: CalibrationCase, ranking: list, top_k: int) -> dict:
    """Describe one case in one mode, given the full ranking of every chunk."""
    rank = None
    if case.expected_sources:
        rank = next(
            (
                n
                for n, r in enumerate(ranking, start=1)
                if r.document_id in case.expected_sources
            ),
            None,
        )
    first_term_rank, terms_in_context = _term_fields(case, ranking, top_k)
    return {
        "id": case.id,
        "question": case.question,
        "should_abstain": case.should_abstain,
        "expected_sources": list(case.expected_sources),
        "top_k_chunks": [
            {
                "document_id": r.document_id,
                "chunk_index": r.chunk_index,
                "title": r.title,
                "score": r.score,
            }
            for r in ranking[:top_k]
        ],
        "top1_score": ranking[0].score,
        "expected_in_top_k": (rank is not None and rank <= top_k)
        if case.expected_sources
        else None,
        "first_correct_rank": rank,
        "first_term_rank": first_term_rank,
        "terms_in_top_k_context": terms_in_context,
    }


def calibrate(
    cases: list[CalibrationCase],
    documents: list[ingestion.Document],
    model,
    *,
    top_k: int,
    collection_prefix: str,
    embedding_model: str,
    embedding_revision: str,
) -> dict:
    """Score every case in each chunking mode. One in-memory collection per mode."""
    modes = {}
    for mode in ingestion.CHUNK_MODES:
        chunks = ingestion.chunk_documents(documents, mode)
        name = f"{collection_prefix}_calibrate_{mode}"
        built = index.build_index(
            chunks,
            model,
            collection_name=name,
            embedding_model=embedding_model,
            embedding_revision=embedding_revision,
            chunk_mode=mode,
            persist=False,
        )
        try:
            scored = [
                _score_case(
                    case,
                    retrieval.retrieve(
                        built.client, name, model, case.question, len(chunks)
                    ),
                    top_k,
                )
                for case in cases
            ]
        finally:
            built.close()
        supported = [c["top1_score"] for c in scored if not c["should_abstain"]]
        unsupported = [c["top1_score"] for c in scored if c["should_abstain"]]
        modes[mode] = {
            "cases": scored,
            "lowest_supported_top1": min(supported) if supported else None,
            "highest_unsupported_top1": max(unsupported) if unsupported else None,
        }
    return {"top_k": top_k, "modes": modes}
