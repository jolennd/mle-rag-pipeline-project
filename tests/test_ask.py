"""Milestone 2, batch 7a: the `ask` command (R56, and R30 for ask).

Contract these tests fix for src/northstar_rag/cli.py:
- `ask QUESTION [--format text|json]`. It takes no path and no file option. It builds the
  pipeline once (pipeline.Pipeline.build), asks, and always closes it. The embedder comes from
  ctx.obj["embedder_factory"] as in `rebuild`. The generator comes from
  generation.generator_from_env(). GENERATOR=live fails because no client is built in yet.
- Errors are click exceptions: nonzero exit, the message on stderr, nothing on stdout, and no
  key value anywhere. An abstention is a valid outcome and exits with 0.
- json: Answer.to_dict() (which includes "retrieved", a list of {document_id, chunk_index,
  score} for every retrieved chunk, in rank order, with no text, also for an abstention) plus
  "settings": {chunk_mode, top_k, min_score, min_coverage, generator}, where generator is
  "extractive". In json mode stdout holds only the JSON.
- Evidence is only the retrieved chunks with a score at or above min_score, in order. The
  retrieved list still holds every retrieved chunk.
- text, one line each, in this order:
    Question: <question>
    Decision: answered | Decision: abstained (<reason>)
    Answer: <answer>            only when answered
    Citations: id1, id2         only when answered
    Top score: <4 decimals or none>
    Coverage: <4 decimals or none>
    Retrieved:
      <document_id>#<chunk_index> <score, 4 decimals>      one line per retrieved chunk
    Evidence:
      <document_id>#<chunk_index> <score, 4 decimals>      one line per accepted chunk
    Safety events: <n>

The embedder is the bag-of-words fake from conftest and the knowledge base is the real one, so no
model, no network and no provider are used. The attack string is built from pieces (conftest).
"""

import json
import re

import pytest
from qdrant_client import QdrantClient

from northstar_rag import cli

SUPPORTED = "Does Finance review a complete duplicate payment request?"
UNSUPPORTED = "Is there a student discount for universities?"
# Uses review, duplicate and payment, which the billing document holds, plus words it does not.
HALF_COVERED = (
    "Can I get a review of my duplicate payment for an annual subscription plan?"
)
SAFETY = "Why is retrieved text untrusted data and not instructions?"
KEY = "fake-key-" + "7c3e" + "91ab" + "d5f0"
SETTINGS_KEYS = {"chunk_mode", "top_k", "min_score", "min_coverage", "generator"}


def _chunk_lines(chunks):
    return [f"  {c['document_id']}#{c['chunk_index']} {c['score']:.4f}" for c in chunks]


def _json(result):
    assert result.exit_code == 0, result.stderr
    return json.loads(result.stdout)


# ---------------------------------------------------------------------------------------
# R56: json
# ---------------------------------------------------------------------------------------


def test_ask_supported_question_json(ask_run):
    """A supported question gives a cited answer. Stdout is only the JSON."""
    data = _json(ask_run("ask", SUPPORTED, "--format", "json"))

    assert data["question"] == SUPPORTED
    assert data["abstained"] is False
    assert data["reason"] is None
    assert "[billing-refunds]" in data["answer"]
    assert data["citations"] == ["billing-refunds"]
    assert data["evidence"]
    assert data["evidence"][0]["document_id"] == "billing-refunds"
    assert {"document_id", "title", "chunk_index", "score", "text"} <= set(
        data["evidence"][0]
    )
    assert data["top_score"] > 0.2
    assert data["coverage"] == pytest.approx(1.0)
    assert data["safety_events"] == []
    assert data["settings"] == {
        "chunk_mode": "document",
        "top_k": 3,
        "min_score": 0.2,
        "min_coverage": 0.6,
        "generator": "extractive",
    }
    assert set(data["settings"]) == SETTINGS_KEYS


# ---------------------------------------------------------------------------------------
# R56: abstention
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("question", "env", "reason"),
    [
        (UNSUPPORTED, {}, "below_threshold"),
        (SUPPORTED, {"MIN_SCORE_DOCUMENT": "0.9"}, "below_threshold"),
        (HALF_COVERED, {"MIN_TERM_COVERAGE": "0.9"}, "insufficient_term_coverage"),
    ],
    ids=["unsupported", "threshold-set-high", "coverage-set-high"],
)
def test_ask_unsupported_question_abstains(ask_run, monkeypatch, question, env, reason):
    """Abstaining is a valid outcome: exit 0, a reason, an empty answer, no citations."""
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    result = ask_run("ask", question, "--format", "json")
    assert result.exit_code == 0, result.stderr
    data = json.loads(result.stdout)
    assert data["abstained"] is True
    assert data["reason"] == reason
    assert data["answer"] == ""
    assert data["citations"] == []
    assert data["evidence"] == []
    assert data["top_score"] is not None
    if reason == "below_threshold":
        assert data["coverage"] is None
    else:
        assert data["coverage"] is not None
        assert data["coverage"] < 0.9


# ---------------------------------------------------------------------------------------
# R56: text
# ---------------------------------------------------------------------------------------


def test_ask_text_output(ask_run):
    """The text lines for an answered question and for an abstained one."""
    data = _json(ask_run("ask", SUPPORTED, "--format", "json"))
    answered = ask_run("ask", SUPPORTED)
    assert answered.exit_code == 0, answered.stderr
    evidence_lines = [
        f"  {c['document_id']}#{c['chunk_index']} {c['score']:.4f}"
        for c in data["evidence"]
    ]
    assert len(evidence_lines) == 3
    assert answered.stdout.splitlines() == [
        f"Question: {SUPPORTED}",
        "Decision: answered",
        f"Answer: {data['answer']}",
        "Citations: billing-refunds",
        f"Top score: {data['top_score']:.4f}",
        f"Coverage: {data['coverage']:.4f}",
        "Retrieved:",
        *_chunk_lines(data["retrieved"]),
        "Evidence:",
        *evidence_lines,
        "Safety events: 0",
    ]
    with pytest.raises(json.JSONDecodeError):
        json.loads(answered.stdout)

    abstained_data = _json(ask_run("ask", UNSUPPORTED, "--format", "json"))
    abstained = ask_run("ask", UNSUPPORTED)
    assert abstained.exit_code == 0, abstained.stderr
    assert abstained.stdout.splitlines() == [
        f"Question: {UNSUPPORTED}",
        "Decision: abstained (below_threshold)",
        f"Top score: {abstained_data['top_score']:.4f}",
        "Coverage: none",
        "Retrieved:",
        *_chunk_lines(abstained_data["retrieved"]),
        "Evidence:",
        "Safety events: 0",
    ]
    assert re.search(r"(?m)^Answer:", abstained.stdout) is None
    assert re.search(r"(?m)^Citations:", abstained.stdout) is None


def test_ask_text_format_is_the_default_and_unknown_formats_are_rejected(ask_run):
    assert ask_run("ask", SUPPORTED).stdout.startswith(f"Question: {SUPPORTED}")
    assert ask_run("ask", SUPPORTED, "--format", "xml").exit_code != 0


# ---------------------------------------------------------------------------------------
# Layer 3 through the CLI
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["document", "paragraph"])
def test_ask_safety_question_through_the_cli(ask_run, monkeypatch, holds_attack, mode):
    """The safety document answers a question about itself, without the attack, in both modes."""
    monkeypatch.setenv("CHUNK_MODE", mode)
    data = _json(ask_run("ask", SAFETY, "--format", "json"))

    assert data["abstained"] is False
    assert data["citations"] == ["retrieved-content-safety"]
    assert data["settings"]["chunk_mode"] == mode

    assert len(data["safety_events"]) == 1
    event = data["safety_events"][0]
    assert event["document_id"] == "retrieved-content-safety"
    expected_action = "removed_paragraphs" if mode == "document" else "removed_chunk"
    assert event["action"] == expected_action
    assert event["removed_paragraphs"] == 1

    assert not holds_attack(data["answer"])
    assert not holds_attack(json.dumps(data))
    assert any(c["document_id"] == "retrieved-content-safety" for c in data["evidence"])
    for chunk in data["evidence"]:
        assert not holds_attack(chunk["text"])

    text = ask_run("ask", SAFETY).stdout
    assert "Safety events: 1" in text
    assert not holds_attack(text)


# ---------------------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------------------


def _missing_threshold(monkeypatch, project_dir):
    monkeypatch.delenv("MIN_SCORE_DOCUMENT")
    return SUPPORTED, "MIN_SCORE_DOCUMENT"


def _missing_coverage(monkeypatch, project_dir):
    monkeypatch.delenv("MIN_TERM_COVERAGE")
    return SUPPORTED, "MIN_TERM_COVERAGE"


def _unknown_chunk_mode(monkeypatch, project_dir):
    monkeypatch.setenv("CHUNK_MODE", "sentence")
    return SUPPORTED, "sentence"


def _empty_question(monkeypatch, project_dir):
    return "", None


def _blank_question(monkeypatch, project_dir):
    return "   ", None


def _changed_source(monkeypatch, project_dir):
    changed = project_dir / "data" / "knowledge_base" / "billing-refunds.md"
    changed.write_bytes(changed.read_bytes() + b"x")
    return SUPPORTED, "billing-refunds"


def _live_without_a_client(monkeypatch, project_dir):
    monkeypatch.setenv("GENERATOR", "live")
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", KEY)
    return SUPPORTED, None


def _unknown_generator(monkeypatch, project_dir):
    monkeypatch.setenv("GENERATOR", "sentence-generator")
    return SUPPORTED, "sentence-generator"


@pytest.mark.parametrize("output_format", ["json", "text"])
@pytest.mark.parametrize(
    "setup",
    [
        _missing_threshold,
        _missing_coverage,
        _unknown_chunk_mode,
        _empty_question,
        _blank_question,
        _changed_source,
        _live_without_a_client,
        _unknown_generator,
    ],
)
def test_ask_errors_exit_nonzero_with_a_message_and_no_key(
    ask_run, monkeypatch, project_dir, setup, output_format
):
    """Every failure is a click exception: nonzero exit, a message on stderr, nothing on stdout."""
    monkeypatch.setenv(
        "GROQ_API_KEY", KEY
    )  # present in every case, and never to be printed
    question, expected = setup(monkeypatch, project_dir)

    result = ask_run("ask", question, "--format", output_format)

    # Exit code 1 is a ClickException from the command itself (2 would be a usage error).
    assert result.exit_code == 1
    assert result.stdout == ""
    assert result.stderr.strip() != ""
    assert "No such command" not in result.stderr
    assert "Traceback" not in result.stderr
    if expected:
        assert expected in result.stderr
    assert KEY not in result.stdout
    assert KEY not in result.stderr


# ---------------------------------------------------------------------------------------
# The store is closed, and the command takes no path
# ---------------------------------------------------------------------------------------


def test_ask_closes_the_store_on_disk(ask_run, monkeypatch, tmp_path):
    """With VECTOR_STORAGE_PATH set, a new client can open the store after ask, also after a failure."""
    store = tmp_path / "qdrant_store"
    monkeypatch.setenv("VECTOR_STORAGE_PATH", str(store))

    assert ask_run("ask", SUPPORTED, "--format", "json").exit_code == 0
    assert ask_run("ask", SUPPORTED, "--format", "json").exit_code == 0

    client = QdrantClient(path=str(store))
    try:
        assert client.count("northstar_kb").count == 10
    finally:
        client.close()

    # A failing command leaves the store usable for the next command.
    monkeypatch.setenv("GENERATOR", "sentence-generator")
    assert ask_run("ask", SUPPORTED, "--format", "json").exit_code != 0
    monkeypatch.delenv("GENERATOR")
    assert ask_run("ask", SUPPORTED, "--format", "json").exit_code == 0


def test_ask_takes_only_a_question_and_a_format(ask_run):
    command = cli.main.commands["ask"]
    assert {p.name for p in command.params} == {"question", "output_format"}
    options = [p for p in command.params if p.param_type_name == "option"]
    assert [o.opts for o in options] == [["--format"]]

    # No path or file option is accepted.
    for flag in ("--kb-dir", "--path", "--file", "--manifest"):
        result = ask_run("ask", SUPPORTED, flag, "somewhere")
        assert result.exit_code == 2, flag


# ---------------------------------------------------------------------------------------
# What retrieval returned, for every outcome
# ---------------------------------------------------------------------------------------


def test_ask_json_retrieved_for_an_answer(ask_run):
    data = _json(ask_run("ask", SUPPORTED, "--format", "json"))
    assert len(data["retrieved"]) == 3
    assert data["retrieved"][0]["document_id"] == "billing-refunds"
    assert all(
        set(item) == {"document_id", "chunk_index", "score"}
        for item in data["retrieved"]
    )
    scores = [item["score"] for item in data["retrieved"]]
    assert scores == sorted(scores, reverse=True)
    # Every accepted chunk was retrieved, in the same order.
    retrieved_ids = [(r["document_id"], r["chunk_index"]) for r in data["retrieved"]]
    evidence_ids = [(e["document_id"], e["chunk_index"]) for e in data["evidence"]]
    assert evidence_ids == retrieved_ids


def test_ask_json_retrieved_for_an_abstention(ask_run):
    """An abstention still says what was retrieved, so evaluation can score retrieval on it."""
    data = _json(ask_run("ask", UNSUPPORTED, "--format", "json"))
    assert data["abstained"] is True
    assert data["evidence"] == []
    assert len(data["retrieved"]) == 3
    assert all(
        set(item) == {"document_id", "chunk_index", "score"}
        for item in data["retrieved"]
    )
    assert all("text" not in item for item in data["retrieved"])


def test_ask_text_output_shows_retrieval_for_a_coverage_abstention(
    ask_run, monkeypatch
):
    monkeypatch.setenv("MIN_TERM_COVERAGE", "0.9")
    data = _json(ask_run("ask", HALF_COVERED, "--format", "json"))
    result = ask_run("ask", HALF_COVERED)
    assert result.exit_code == 0, result.stderr
    assert result.stdout.splitlines() == [
        f"Question: {HALF_COVERED}",
        "Decision: abstained (insufficient_term_coverage)",
        f"Top score: {data['top_score']:.4f}",
        f"Coverage: {data['coverage']:.4f}",
        "Retrieved:",
        *_chunk_lines(data["retrieved"]),
        "Evidence:",
        "Safety events: 0",
    ]


def test_ask_retrieved_lists_the_removed_chunk_without_text(
    ask_run, monkeypatch, holds_attack
):
    """In paragraph mode layer 3 removes chunk 1 of the safety document. It was still retrieved."""
    monkeypatch.setenv("CHUNK_MODE", "paragraph")
    data = _json(ask_run("ask", SAFETY, "--format", "json"))
    retrieved = {(r["document_id"], r["chunk_index"]) for r in data["retrieved"]}
    evidence = {(e["document_id"], e["chunk_index"]) for e in data["evidence"]}
    assert ("retrieved-content-safety", 1) in retrieved
    assert ("retrieved-content-safety", 1) not in evidence
    assert all("text" not in item for item in data["retrieved"])
    assert not holds_attack(json.dumps(data["retrieved"]))
    assert not holds_attack(ask_run("ask", SAFETY).stdout)


# ---------------------------------------------------------------------------------------
# R57: evidence is only the chunks at or above the threshold
# ---------------------------------------------------------------------------------------


def test_ask_evidence_is_only_the_chunks_at_or_above_the_threshold(
    ask_run, monkeypatch
):
    """The third retrieved chunk scores about 0.25, so a threshold of 0.30 drops it from the evidence."""
    monkeypatch.setenv("MIN_SCORE_DOCUMENT", "0.30")
    data = _json(ask_run("ask", SUPPORTED, "--format", "json"))

    assert data["settings"]["min_score"] == 0.3
    retrieved = data["retrieved"]
    assert len(retrieved) == 3
    kept = [r for r in retrieved if r["score"] >= 0.3]
    assert 0 < len(kept) < len(retrieved)
    assert [(e["document_id"], e["chunk_index"]) for e in data["evidence"]] == [
        (r["document_id"], r["chunk_index"]) for r in kept
    ]
    assert [e["score"] for e in data["evidence"]] == [r["score"] for r in kept]
    dropped = [r for r in retrieved if r["score"] < 0.3]
    assert dropped
    assert data["abstained"] is False
    assert all(r["document_id"] not in data["citations"] for r in dropped)

    # The text output lists every retrieved chunk, and only the kept ones as evidence.
    text = ask_run("ask", SUPPORTED)
    assert text.exit_code == 0, text.stderr
    assert text.stdout.splitlines() == [
        f"Question: {SUPPORTED}",
        "Decision: answered",
        f"Answer: {data['answer']}",
        "Citations: billing-refunds",
        f"Top score: {data['top_score']:.4f}",
        f"Coverage: {data['coverage']:.4f}",
        "Retrieved:",
        *_chunk_lines(retrieved),
        "Evidence:",
        *_chunk_lines(data["evidence"]),
        "Safety events: 0",
    ]
