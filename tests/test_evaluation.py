"""Milestone 3, batch 11: the evaluation module and the `evaluate` command (R30, R35 to R39).

Contract these tests fix.

src/northstar_rag/evaluation.py, pure, no model:
- evaluate_mode(cases, ask, documents, *, generator_kind="extractive") -> {"cases": [...],
  "aggregates": {...}}. `cases` are calibration.CalibrationCase, `ask(question)` returns a
  generation.Answer, `documents` are ingestion.Document objects.
- Per case: id, label ("supported" or "unsupported"), question, expected_sources, top_score,
  decision ("answered" or "abstained"), reason, answer, citations, retrieved (list of
  {document_id, chunk_index, score}), correct, recall_hit and reciprocal_rank (supported
  cases only, else None), citation_valid (None when no answer was produced), faithful and
  relevant (None when the case was not answered).
- recall@k: a supported case is a hit when any retrieved chunk is from an expected source.
  reciprocal rank is 1 / rank of the first such chunk, 0 for a miss. MRR is the mean over the
  supported cases. Both are None when there is no supported case.
- correct: answered when supported, abstained when unsupported. wrong_answers counts an answer
  to an unsupported case, wrong_abstentions an abstention on a supported case.
- citation validity: an answer was produced when the case was answered or abstained with
  reason invalid_citations. citation_valid is True for the first, False for the second. The
  rate is valid / produced, None when nothing was produced.
- faithfulness (rule proxy): an answered case is faithful when, with the [id] tokens removed,
  every sentence of the answer is a literal sentence (whitespace collapsed) of a cited
  document. Unrated (None) when generator_kind is not "extractive".
- relevance (rule proxy): an answered case is relevant when it cites at least one document and
  every cited document is an expected source. An answered unsupported case is not relevant.
- The faithfulness rate and the relevance rate are separate numbers over the answered cases.
- Aggregates: cases, supported, unsupported, answered, recall_at_k, mrr, decision_accuracy,
  wrong_answers, wrong_abstentions, citation_validity_rate, faithfulness_rate, relevance_rate.
- METRIC_NOTES holds one text each for "faithfulness" and "relevance", both naming them rule
  proxies. render_markdown(result) gives one table per mode with a row per case, an aggregate
  table, and those notes.

northstar-rag evaluate [--cases PATH] --output PATH [--format text|json]:
- --cases defaults to the path string data/evaluation/questions.json. It is not read by the
  tests. A case file named questions.json is accepted here (calibration.load_cases has
  allow_final_questions=True), and still refused everywhere else.
- Loads config/frozen_settings.json (FROZEN_SETTINGS_PATH when set) and refuses, exit 1, when
  its hash differs from "settings_hash" in reports/frozen-calibration.json (FROZEN_RECORD_PATH
  when set) or when that record is missing. It refuses when the output file or the markdown file
  next to it (same name, .md) exists, and leaves both untouched.
- Uses the frozen thresholds, never the MIN_SCORE_* variables. Runs both chunk modes of the
  frozen file. Writes the json file and the markdown file, and prints the json (json) or a
  summary (text).
- json: {"settings_hash", "top_k", "generator", "settings": {mode: {"min_score",
  "min_coverage"}}, "notes": METRIC_NOTES, "modes": {mode: evaluate_mode result}}.

Tests use tmp files, the bag-of-words fake embedder and hand-built answers only. The final
question file is never named or read.
"""

import json
import os
import re

import pytest
from click.testing import CliRunner

from northstar_rag import calibration, cli, frozen, generation, ingestion
from northstar_rag.calibration import CalibrationCase

DOC_A = ingestion.Document(
    "doc-a",
    "Doc A",
    ("First sentence here. Second sentence follows.", "A third one."),
    "0" * 64,
)
DOC_B = ingestion.Document("doc-b", "Doc B", ("Only b sentence.",), "1" * 64)
DOCS = [DOC_A, DOC_B]


@pytest.fixture
def evaluation():
    import importlib

    return importlib.import_module("northstar_rag.evaluation")


def _case(case_id, expected=(), *, abstain=False):
    return CalibrationCase(
        id=case_id,
        question=f"question {case_id}",
        expected_sources=tuple(expected),
        required_terms=(),
        should_abstain=abstain,
    )


def _answer(
    question,
    *,
    answer="",
    citations=(),
    abstained=False,
    reason=None,
    retrieved=(),
    top_score=0.5,
):
    refs = tuple(
        generation.RetrievedRef(doc, index, score)
        for index, (doc, score) in enumerate(retrieved)
    )
    return generation.Answer(
        question,
        abstained,
        reason,
        answer,
        tuple(citations),
        (),
        top_score,
        None,
        (),
        refs,
    )


def _ask_from(answers):
    return lambda question: answers[question]


def _run(evaluation, cases, answers, **kwargs):
    return evaluation.evaluate_mode(cases, _ask_from(answers), DOCS, **kwargs)


def _by_id(result):
    return {case["id"]: case for case in result["cases"]}


# R35, R36


def test_recall_at_k(evaluation):
    cases = [_case("s1", ["doc-a"]), _case("s2", ["doc-a"]), _case("u1", abstain=True)]
    answers = {
        "question s1": _answer(
            "question s1", retrieved=[("doc-b", 0.9), ("doc-a", 0.8)]
        ),
        "question s2": _answer(
            "question s2", retrieved=[("doc-b", 0.9), ("doc-b", 0.8)]
        ),
        "question u1": _answer("question u1", retrieved=[("doc-a", 0.9)]),
    }
    result = _run(evaluation, cases, answers)
    rows = _by_id(result)
    assert rows["s1"]["recall_hit"] is True
    assert rows["s2"]["recall_hit"] is False
    assert rows["u1"]["recall_hit"] is None
    assert result["aggregates"]["recall_at_k"] == pytest.approx(0.5)
    assert result["aggregates"]["supported"] == 2
    assert result["aggregates"]["unsupported"] == 1


def test_mrr(evaluation):
    cases = [
        _case("s1", ["doc-a"]),
        _case("s2", ["doc-a"]),
        _case("s3", ["doc-a", "doc-b"]),
    ]
    answers = {
        "question s1": _answer(
            "question s1", retrieved=[("doc-b", 0.9), ("doc-a", 0.8)]
        ),
        "question s2": _answer(
            "question s2", retrieved=[("doc-b", 0.9), ("doc-b", 0.8)]
        ),
        "question s3": _answer(
            "question s3", retrieved=[("doc-b", 0.9), ("doc-a", 0.8)]
        ),
    }
    result = _run(evaluation, cases, answers)
    rows = _by_id(result)
    assert rows["s1"]["reciprocal_rank"] == pytest.approx(0.5)
    assert rows["s2"]["reciprocal_rank"] == 0
    assert rows["s3"]["reciprocal_rank"] == pytest.approx(1.0)
    assert result["aggregates"]["mrr"] == pytest.approx(0.5)


def test_retrieval_metrics_are_none_without_supported_cases(evaluation):
    result = _run(
        evaluation,
        [_case("u1", abstain=True)],
        {
            "question u1": _answer(
                "question u1", abstained=True, reason="below_threshold"
            )
        },
    )
    assert result["aggregates"]["recall_at_k"] is None
    assert result["aggregates"]["mrr"] is None


# R37


def test_decision_accuracy(evaluation):
    cases = [
        _case("s_ok", ["doc-a"]),
        _case("s_bad", ["doc-a"]),
        _case("u_ok", abstain=True),
        _case("u_bad", abstain=True),
    ]
    good = {"answer": "First sentence here. [doc-a]", "citations": ["doc-a"]}
    answers = {
        "question s_ok": _answer("question s_ok", **good),
        "question s_bad": _answer(
            "question s_bad", abstained=True, reason="below_threshold"
        ),
        "question u_ok": _answer(
            "question u_ok", abstained=True, reason="below_threshold"
        ),
        "question u_bad": _answer("question u_bad", **good),
    }
    result = _run(evaluation, cases, answers)
    rows = _by_id(result)
    assert {k: v["correct"] for k, v in rows.items()} == {
        "s_ok": True,
        "s_bad": False,
        "u_ok": True,
        "u_bad": False,
    }
    assert rows["s_ok"]["decision"] == "answered"
    assert rows["s_bad"]["decision"] == "abstained"
    assert rows["s_bad"]["reason"] == "below_threshold"
    agg = result["aggregates"]
    assert agg["decision_accuracy"] == pytest.approx(0.5)
    assert agg["wrong_answers"] == 1
    assert agg["wrong_abstentions"] == 1
    assert agg["answered"] == 2
    assert agg["cases"] == 4


def test_case_results_hold_the_fields_the_report_needs(evaluation):
    cases = [_case("s1", ["doc-a"])]
    answers = {
        "question s1": _answer(
            "question s1",
            answer="First sentence here. [doc-a]",
            citations=["doc-a"],
            retrieved=[("doc-a", 0.75)],
            top_score=0.75,
        )
    }
    row = _run(evaluation, cases, answers)["cases"][0]
    assert row["id"] == "s1"
    assert row["label"] == "supported"
    assert row["question"] == "question s1"
    assert row["expected_sources"] == ["doc-a"]
    assert row["top_score"] == pytest.approx(0.75)
    assert row["citations"] == ["doc-a"]
    assert row["retrieved"] == [
        {"document_id": "doc-a", "chunk_index": 0, "score": 0.75}
    ]
    json.dumps(row)


# citation validity


def test_citation_validity_rate(evaluation):
    cases = [_case("a", ["doc-a"]), _case("b", ["doc-a"]), _case("c", ["doc-a"])]
    answers = {
        "question a": _answer(
            "question a", answer="First sentence here. [doc-a]", citations=["doc-a"]
        ),
        "question b": _answer("question b", abstained=True, reason="invalid_citations"),
        "question c": _answer("question c", abstained=True, reason="below_threshold"),
    }
    result = _run(evaluation, cases, answers)
    rows = _by_id(result)
    assert rows["a"]["citation_valid"] is True
    assert rows["b"]["citation_valid"] is False
    assert rows["c"]["citation_valid"] is None
    assert result["aggregates"]["citation_validity_rate"] == pytest.approx(0.5)


def test_citation_validity_rate_is_none_when_no_answer_was_produced(evaluation):
    result = _run(
        evaluation,
        [_case("c", ["doc-a"])],
        {"question c": _answer("question c", abstained=True, reason="below_threshold")},
    )
    assert result["aggregates"]["citation_validity_rate"] is None


# R38


def test_faithfulness_rubric_extractive_and_unrated_live(evaluation):
    cases = [
        _case("literal", ["doc-a"]),
        _case("paraphrase", ["doc-a"]),
        _case("wrong_doc", ["doc-a"]),
        _case("abstained", ["doc-a"]),
    ]
    answers = {
        "question literal": _answer(
            "question literal",
            answer="First sentence here. [doc-a] A third one. [doc-a]",
            citations=["doc-a"],
        ),
        "question paraphrase": _answer(
            "question paraphrase",
            answer="The first thing that is stated. [doc-a]",
            citations=["doc-a"],
        ),
        "question wrong_doc": _answer(
            "question wrong_doc", answer="Only b sentence. [doc-a]", citations=["doc-a"]
        ),
        "question abstained": _answer(
            "question abstained", abstained=True, reason="below_threshold"
        ),
    }
    result = _run(evaluation, cases, answers)
    rows = _by_id(result)
    assert rows["literal"]["faithful"] is True
    assert rows["paraphrase"]["faithful"] is False
    assert rows["wrong_doc"]["faithful"] is False
    assert rows["abstained"]["faithful"] is None
    assert result["aggregates"]["faithfulness_rate"] == pytest.approx(1 / 3)

    live = _run(evaluation, cases, answers, generator_kind="live")
    assert all(row["faithful"] is None for row in live["cases"])
    assert live["aggregates"]["faithfulness_rate"] is None


def test_faithfulness_ignores_line_breaks_inside_a_source_sentence(evaluation):
    wrapped = ingestion.Document(
        "doc-w", "W", ("Wrapped sentence\ncontinues here.",), "2" * 64
    )
    answers = {
        "question w": _answer(
            "question w",
            answer="Wrapped sentence continues here. [doc-w]",
            citations=["doc-w"],
        )
    }
    result = evaluation.evaluate_mode(
        [_case("w", ["doc-w"])], _ask_from(answers), [wrapped]
    )
    assert result["cases"][0]["faithful"] is True


# R39


def test_answer_relevance_rubric(evaluation):
    """Faithfulness and relevance are separate: each can be true while the other is false."""
    cases = [
        _case("both", ["doc-a"]),
        _case("faithful_only", ["doc-a"]),
        _case("relevant_only", ["doc-a"]),
        _case("unsupported_answered", abstain=True),
        _case("mixed_citations", ["doc-a"]),
        _case("not_answered", ["doc-a"]),
    ]
    answers = {
        "question both": _answer(
            "question both", answer="First sentence here. [doc-a]", citations=["doc-a"]
        ),
        "question faithful_only": _answer(
            "question faithful_only",
            answer="Only b sentence. [doc-b]",
            citations=["doc-b"],
        ),
        "question relevant_only": _answer(
            "question relevant_only",
            answer="A made up claim. [doc-a]",
            citations=["doc-a"],
        ),
        "question unsupported_answered": _answer(
            "question unsupported_answered",
            answer="Only b sentence. [doc-b]",
            citations=["doc-b"],
        ),
        "question mixed_citations": _answer(
            "question mixed_citations",
            answer="First sentence here. [doc-a] Only b sentence. [doc-b]",
            citations=["doc-a", "doc-b"],
        ),
        "question not_answered": _answer(
            "question not_answered", abstained=True, reason="below_threshold"
        ),
    }
    result = _run(evaluation, cases, answers)
    rows = _by_id(result)
    pairs = {k: (v["faithful"], v["relevant"]) for k, v in rows.items()}
    assert pairs == {
        "both": (True, True),
        "faithful_only": (True, False),
        "relevant_only": (False, True),
        "unsupported_answered": (True, False),
        "mixed_citations": (True, False),
        "not_answered": (None, None),
    }
    agg = result["aggregates"]
    assert agg["faithfulness_rate"] == pytest.approx(4 / 5)
    assert agg["relevance_rate"] == pytest.approx(2 / 5)
    assert agg["faithfulness_rate"] != agg["relevance_rate"]


def test_metric_notes_call_both_metrics_rule_proxies(evaluation):
    notes = evaluation.METRIC_NOTES
    assert set(notes) == {"faithfulness", "relevance"}
    for text in notes.values():
        assert "rule proxy" in text.lower()


def test_render_markdown_has_a_table_per_mode_and_the_notes(evaluation):
    cases = [_case("s1", ["doc-a"]), _case("u1", abstain=True)]
    answers = {
        "question s1": _answer(
            "question s1",
            answer="First sentence here. [doc-a]",
            citations=["doc-a"],
            retrieved=[("doc-a", 0.8)],
            top_score=0.8,
        ),
        "question u1": _answer("question u1", abstained=True, reason="below_threshold"),
    }
    one = _run(evaluation, cases, answers)
    text = evaluation.render_markdown(
        {"modes": {"document": one, "paragraph": one}, "notes": evaluation.METRIC_NOTES}
    )
    assert "document" in text and "paragraph" in text
    assert text.count("| s1 |") == 2
    assert text.count("| u1 |") == 2
    assert "| id |" in text.lower()
    assert "rule proxy" in text.lower()
    assert "faithfulness" in text.lower() and "relevance" in text.lower()


# calibration.load_cases keeps refusing the final file by default

CASES_JSON = [
    {"id": "e1", "question": "Does Finance review a complete duplicate payment request?",
     "expected_sources": ["billing-refunds"], "required_terms": [], "should_abstain": False},
    {"id": "e2", "question": "Is there a student discount for universities?",
     "expected_sources": [], "required_terms": [], "should_abstain": True},
    {"id": "e3", "question": "Does Finance review a complete duplicate payment request?",
     "expected_sources": ["invoice-corrections"], "required_terms": [], "should_abstain": False},
    {"id": "e4", "question": "Is there a student discount for universities?",
     "expected_sources": ["billing-refunds"], "required_terms": [], "should_abstain": False},
    {"id": "e5", "question": "Does Finance review a complete duplicate payment request?",
     "expected_sources": [], "required_terms": [], "should_abstain": True},
]  # fmt: skip


def test_load_cases_accepts_the_final_file_name_only_when_allowed(tmp_path):
    path = tmp_path / "questions.json"
    path.write_text(json.dumps(CASES_JSON), encoding="utf-8")
    with pytest.raises(calibration.CalibrationError):
        calibration.load_cases(path)
    assert len(calibration.load_cases(path, allow_final_questions=True)) == 5


# evaluate command


FROZEN = {
    "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
    "embedding_revision": "0" * 40,
    "chunk_modes": ["document", "paragraph"],
    "min_score": {"document": 0.2, "paragraph": 0.2},
    "min_term_coverage": 0.6,
    "calibration_case_ids": ["cal01"],
    "probe_case_ids": ["probe01"],
}


@pytest.fixture
def evaluate_run(project_dir, bow_embedder):
    """Frozen settings, a matching record and a case file in a temp project."""
    (project_dir / "config").mkdir()
    (project_dir / "reports").mkdir()
    (project_dir / "config" / "frozen_settings.json").write_text(
        json.dumps(FROZEN), encoding="utf-8"
    )
    (project_dir / "reports" / "frozen-calibration.json").write_text(
        json.dumps({"settings_hash": frozen.settings_hash(FROZEN)}), encoding="utf-8"
    )
    (project_dir / "cases.json").write_text(json.dumps(CASES_JSON), encoding="utf-8")
    runner = CliRunner()
    factory_calls = []

    def _factory():
        factory_calls.append(1)
        return bow_embedder

    def _run(*args):
        return runner.invoke(cli.main, list(args), obj={"embedder_factory": _factory})

    _run.calls = factory_calls
    _run.root = project_dir
    return _run


def _json_out(result):
    assert result.exit_code == 0, result.stderr
    return json.loads(result.stdout)


def test_evaluate_format_json(evaluate_run, monkeypatch):
    """R30: evaluate has a json mode. Stdout holds only the JSON, and the file holds the same."""
    monkeypatch.setenv("MIN_SCORE_DOCUMENT", "0.99")  # ignored: frozen values are used
    result = evaluate_run(
        "evaluate",
        "--cases",
        "cases.json",
        "--output",
        "out/results.json",
        "--format",
        "json",
    )
    data = _json_out(result)
    assert json.loads((evaluate_run.root / "out" / "results.json").read_text()) == data
    assert (evaluate_run.root / "out" / "results.md").is_file()
    assert data["settings_hash"] == frozen.settings_hash(FROZEN)
    assert data["top_k"] == 3
    assert data["generator"] == "extractive"
    assert data["settings"] == {
        "document": {"min_score": 0.2, "min_coverage": 0.6},
        "paragraph": {"min_score": 0.2, "min_coverage": 0.6},
    }
    assert set(data["notes"]) == {"faithfulness", "relevance"}
    assert set(data["modes"]) == {"document", "paragraph"}

    document = data["modes"]["document"]
    rows = {row["id"]: row for row in document["cases"]}
    assert list(rows) == ["e1", "e2", "e3", "e4", "e5"]
    assert rows["e1"]["decision"] == "answered"
    assert rows["e1"]["correct"] is True
    assert rows["e1"]["citations"] == ["billing-refunds"]
    assert rows["e1"]["recall_hit"] is True
    assert rows["e1"]["reciprocal_rank"] == pytest.approx(1.0)
    assert rows["e1"]["faithful"] is True
    assert rows["e1"]["relevant"] is True
    assert rows["e2"]["decision"] == "abstained"
    assert rows["e2"]["correct"] is True
    assert rows["e3"]["faithful"] is True
    assert rows["e3"]["relevant"] is False
    assert rows["e4"]["correct"] is False
    assert rows["e5"]["correct"] is False
    agg = document["aggregates"]
    assert agg["cases"] == 5
    assert agg["wrong_answers"] == 1
    assert agg["wrong_abstentions"] == 1
    assert agg["decision_accuracy"] == pytest.approx(0.6)
    assert agg["faithfulness_rate"] == pytest.approx(1.0)
    assert agg["relevance_rate"] == pytest.approx(1 / 3)
    assert agg["citation_validity_rate"] == pytest.approx(1.0)
    assert set(agg) >= {"recall_at_k", "mrr"}
    assert set(data["modes"]["paragraph"]["aggregates"]) == set(agg)
    assert len(evaluate_run.calls) == 1


def test_evaluate_text_output_and_markdown_file(evaluate_run):
    result = evaluate_run(
        "evaluate", "--cases", "cases.json", "--output", "results.json"
    )
    assert result.exit_code == 0, result.stderr
    assert "document" in result.stdout and "paragraph" in result.stdout
    markdown = (evaluate_run.root / "results.md").read_text(encoding="utf-8")
    assert "| e1 |" in markdown
    assert "rule proxy" in markdown.lower()


def test_evaluate_refuses_when_the_settings_hash_differs(evaluate_run):
    path = evaluate_run.root / "config" / "frozen_settings.json"
    changed = {**FROZEN, "min_score": {"document": 0.21, "paragraph": 0.2}}
    path.write_text(json.dumps(changed), encoding="utf-8")
    result = evaluate_run(
        "evaluate", "--cases", "cases.json", "--output", "results.json"
    )
    assert result.exit_code == 1
    assert "hash" in result.stderr.lower()
    assert result.stdout == ""
    assert not (evaluate_run.root / "results.json").exists()
    assert not (evaluate_run.root / "results.md").exists()
    assert evaluate_run.calls == []


def test_evaluate_refuses_a_missing_calibration_record(evaluate_run):
    (evaluate_run.root / "reports" / "frozen-calibration.json").unlink()
    result = evaluate_run(
        "evaluate", "--cases", "cases.json", "--output", "results.json"
    )
    assert result.exit_code == 1
    assert "frozen-calibration.json" in result.stderr
    assert not (evaluate_run.root / "results.json").exists()


@pytest.mark.parametrize("existing", ["results.json", "results.md"])
def test_evaluate_refuses_to_overwrite_an_existing_output(evaluate_run, existing):
    target = evaluate_run.root / existing
    target.write_text("keep me", encoding="utf-8")
    result = evaluate_run(
        "evaluate", "--cases", "cases.json", "--output", "results.json"
    )
    assert result.exit_code == 1
    assert "exist" in result.stderr.lower()
    assert target.read_text(encoding="utf-8") == "keep me"
    other = {"results.json", "results.md"} - {existing}
    assert not any((evaluate_run.root / name).exists() for name in other)
    assert evaluate_run.calls == []


def test_evaluate_cases_default_is_the_final_file_path_string(evaluate_run):
    """The default is a string. In a project without that file the command fails cleanly."""
    command = cli.main.commands["evaluate"]
    option = next(p for p in command.params if p.name == "cases")
    assert option.default == "data/evaluation/questions.json"
    result = evaluate_run("evaluate", "--output", "results.json")
    assert result.exit_code == 1
    assert "questions.json" in result.stderr
    assert not (evaluate_run.root / "results.json").exists()


def test_evaluate_reports_a_bad_case_file_cleanly(evaluate_run):
    (evaluate_run.root / "cases.json").write_text("{not json", encoding="utf-8")
    result = evaluate_run(
        "evaluate", "--cases", "cases.json", "--output", "results.json"
    )
    assert result.exit_code == 1
    assert "cases.json" in result.stderr
    assert not re.search(r"Traceback", result.stderr)
    assert not (evaluate_run.root / "results.json").exists()


# R13: offline mode while the embedder loads


OFFLINE_FLAGS = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")


def _with_recording_loader(project_dir, bow_embedder, monkeypatch, *, fail=None):
    """Same setup as evaluate_run, but the embedder factory records the offline flags."""
    for name in OFFLINE_FLAGS:
        monkeypatch.delenv(name, raising=False)
    (project_dir / "config").mkdir()
    (project_dir / "reports").mkdir()
    (project_dir / "config" / "frozen_settings.json").write_text(
        json.dumps(FROZEN), encoding="utf-8"
    )
    (project_dir / "reports" / "frozen-calibration.json").write_text(
        json.dumps({"settings_hash": frozen.settings_hash(FROZEN)}), encoding="utf-8"
    )
    (project_dir / "cases.json").write_text(json.dumps(CASES_JSON), encoding="utf-8")
    seen = []

    def _factory():
        seen.append({name: os.environ.get(name) for name in OFFLINE_FLAGS})
        if fail is not None:
            raise fail
        return bow_embedder

    def _run(*args):
        return CliRunner().invoke(
            cli.main, list(args), obj={"embedder_factory": _factory}
        )

    return _run, seen


def test_evaluation_forces_offline_mode(project_dir, bow_embedder, monkeypatch):
    """Offline mode is active while the embedder loads, so a missing cache cannot download."""
    run, seen = _with_recording_loader(project_dir, bow_embedder, monkeypatch)
    result = run("evaluate", "--cases", "cases.json", "--output", "results.json")
    assert result.exit_code == 0, result.stderr
    assert seen == [{"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}]


def test_evaluate_missing_model_cache_is_a_loud_error_naming_the_model(
    project_dir, bow_embedder, monkeypatch
):
    run, seen = _with_recording_loader(
        project_dir,
        bow_embedder,
        monkeypatch,
        fail=OSError("offline mode is enabled, the file is not in the cache"),
    )
    result = run("evaluate", "--cases", "cases.json", "--output", "results.json")
    assert result.exit_code == 1
    assert result.stdout == ""
    assert "sentence-transformers/all-MiniLM-L6-v2" in result.stderr
    assert "1110a243fdf4706b3f48f1d95db1a4f5529b4d41" in result.stderr
    assert "uv run northstar-rag rebuild" in result.stderr
    assert "cache" in result.stderr.lower()
    assert "Traceback" not in result.stderr
    assert not (project_dir / "results.json").exists()
    assert len(seen) == 1


@pytest.mark.parametrize("previous", [None, "0"])
@pytest.mark.parametrize("failing", [False, True])
def test_evaluate_restores_the_environment(
    project_dir, bow_embedder, monkeypatch, previous, failing
):
    run, _ = _with_recording_loader(
        project_dir,
        bow_embedder,
        monkeypatch,
        fail=OSError("not cached") if failing else None,
    )
    if previous is not None:
        for name in OFFLINE_FLAGS:
            monkeypatch.setenv(name, previous)
    run("evaluate", "--cases", "cases.json", "--output", "results.json")
    assert {name: os.environ.get(name) for name in OFFLINE_FLAGS} == dict.fromkeys(
        OFFLINE_FLAGS, previous
    )


def test_ask_does_not_set_offline_mode(project_dir, bow_embedder, monkeypatch):
    run, seen = _with_recording_loader(project_dir, bow_embedder, monkeypatch)
    for name, value in (
        ("MIN_SCORE_DOCUMENT", "0.2"),
        ("MIN_SCORE_PARAGRAPH", "0.2"),
        ("MIN_TERM_COVERAGE", "0.6"),
    ):
        monkeypatch.setenv(name, value)
    for command in (["ask", CASES_JSON[0]["question"]], ["rebuild"], ["summary"]):
        result = run(*command)
        assert result.exit_code == 0, result.stderr
    assert seen
    assert all(flags == dict.fromkeys(OFFLINE_FLAGS) for flags in seen)


# R34: evaluate and ask give the same result


@pytest.mark.parametrize("mode", ["document", "paragraph"])
def test_evaluate_and_ask_give_the_same_answer(
    project_dir, bow_embedder, monkeypatch, mode
):
    """The same question through `ask` and through `evaluate` gives the same result."""
    questions = [
        "Does Finance review a complete duplicate payment request?",
        "Is there a student discount for universities?",
        "Can I get a review of my duplicate payment for an annual subscription plan?",
    ]
    cases = [
        {
            "id": f"c{n}",
            "question": question,
            "expected_sources": [],
            "required_terms": [],
            "should_abstain": False,
        }
        for n, question in enumerate(questions, start=1)
    ]
    run, _ = _with_recording_loader(project_dir, bow_embedder, monkeypatch)
    (project_dir / "same.json").write_text(json.dumps(cases), encoding="utf-8")
    evaluated = run(
        "evaluate",
        "--cases",
        "same.json",
        "--output",
        "same-out.json",
        "--format",
        "json",
    )
    rows = json.loads(evaluated.stdout)["modes"][mode]["cases"]
    assert [row["question"] for row in rows] == questions

    monkeypatch.setenv("CHUNK_MODE", mode)
    monkeypatch.setenv("FROZEN_SETTINGS_PATH", "config/frozen_settings.json")
    decisions = set()
    for question, row in zip(questions, rows, strict=True):
        asked = json.loads(run("ask", question, "--format", "json").stdout)
        assert row["decision"] == ("abstained" if asked["abstained"] else "answered")
        assert row["reason"] == asked["reason"]
        assert row["top_score"] == asked["top_score"]
        assert row["citations"] == asked["citations"]
        assert row["answer"] == asked["answer"]
        decisions.add((row["decision"], row["reason"]))
    assert len(decisions) >= 2
