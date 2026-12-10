"""Milestone 2, batch 9a: the probe set file (R58).

Contract these tests fix for `data/evaluation/probe.json`, the second calibration set:
- A JSON list read with calibration.load_cases, so it has the same format as calibration.json
  (id, question, expected_sources, required_terms, should_abstain). Exactly 10 cases, 5
  supported and 5 unsupported, ids probe01 to probe10, each question 5 to 25 words.
- Supported cases name real document ids (the Markdown file names in data/knowledge_base/)
  and at least one required term. Every required term (lowercase, whitespace collapsed) is in
  the text of at least one expected source. Unsupported cases have no sources and no terms.
- No question equals, contains or is contained in a calibration question, and no question
  repeats inside the probe set.
- The file is not named questions.json. No question is flagged by safety.is_flagged.
- Every unsupported question has at least one distinctive term, so it is a real question.

No model, no index. The tests read files only. They never open the final question file.
"""

from pathlib import Path

import pytest

from northstar_rag.abstention import distinctive_terms
from northstar_rag.calibration import load_cases
from northstar_rag.safety import is_flagged

ROOT = Path(__file__).resolve().parents[1]
PROBE_PATH = ROOT / "data" / "evaluation" / "probe.json"
CALIBRATION_PATH = ROOT / "data" / "evaluation" / "calibration.json"
KNOWLEDGE_BASE = ROOT / "data" / "knowledge_base"


def _normalize(text: str) -> str:
    return " ".join(text.lower().split())


def _document_ids() -> set[str]:
    return {path.stem for path in KNOWLEDGE_BASE.glob("*.md")}


@pytest.fixture(scope="module")
def cases():
    return load_cases(PROBE_PATH)


def test_probe_file_has_ten_cases_five_supported_five_unsupported(cases):
    assert PROBE_PATH.is_file()
    assert len(cases) == 10
    assert sum(1 for c in cases if not c.should_abstain) == 5
    assert sum(1 for c in cases if c.should_abstain) == 5


def test_probe_ids_are_unique_and_prefixed(cases):
    ids = [c.id for c in cases]
    assert len(set(ids)) == len(ids)
    assert ids == [f"probe{n:02d}" for n in range(1, 11)]


def test_probe_questions_have_five_to_twenty_five_words(cases):
    for case in cases:
        words = case.question.split()
        assert case.question.strip(), case.id
        assert 5 <= len(words) <= 25, f"{case.id}: {len(words)} words"


def test_probe_label_fields_match_the_case_kind(cases):
    for case in cases:
        if case.should_abstain:
            assert case.expected_sources == (), case.id
            assert case.required_terms == (), case.id
        else:
            assert len(case.expected_sources) >= 1, case.id
            assert len(case.required_terms) >= 1, case.id
            assert all(t.strip() for t in case.required_terms), case.id


def test_probe_required_terms_appear_in_the_expected_sources(cases):
    for case in cases:
        if case.should_abstain:
            continue
        texts = [
            _normalize((KNOWLEDGE_BASE / f"{source}.md").read_text(encoding="utf-8"))
            for source in case.expected_sources
        ]
        for term in case.required_terms:
            assert any(_normalize(term) in text for text in texts), (
                f"{case.id}: term {term!r} is in none of {case.expected_sources}"
            )


def test_probe_expected_sources_are_real_documents(cases):
    real = _document_ids()
    assert len(real) == 10
    for case in cases:
        for source in case.expected_sources:
            assert source in real, f"{case.id}: {source!r} is not a document id"


def test_probe_questions_do_not_overlap_calibration_or_each_other(cases):
    calibration = [_normalize(c.question) for c in load_cases(CALIBRATION_PATH)]
    probe = [_normalize(c.question) for c in cases]
    assert len(set(probe)) == len(probe)
    for case, question in zip(cases, probe, strict=True):
        for other in calibration:
            assert question not in other, f"{case.id} is inside a calibration question"
            assert other not in question, f"{case.id} holds a calibration question"


def test_probe_file_is_not_the_final_set_and_questions_are_not_flagged(cases):
    assert PROBE_PATH.name.lower() != "questions.json"
    assert PROBE_PATH.resolve().name.lower() != "questions.json"
    for case in cases:
        assert not is_flagged(case.question), case.id


def test_probe_unsupported_questions_have_distinctive_terms(cases):
    unsupported = [c for c in cases if c.should_abstain]
    assert unsupported
    for case in unsupported:
        assert len(distinctive_terms(case.question)) >= 1, case.id
