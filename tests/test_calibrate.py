"""Milestone 2, batch 3b: the `calibrate` command (R48, R49, and R30 for this command).

Contract these tests fix for `northstar-rag calibrate [--format text|json]` in cli.py:
- Reads the cases from CALIBRATION_PATH (default data/evaluation/calibration.json). Each case
  has id, question, expected_sources (list), required_terms (list), should_abstain (bool).
  A missing file, a bad case or a missing field fails with the case id and field named.
- Verifies the sources, then builds one in-memory collection per chunking mode (paragraph and
  document) with the embedder from ctx.obj["embedder_factory"], like `rebuild`. It scores each
  case with retrieval.retrieve and TOP_K (default 3). It does not use CHUNK_MODE.
- Refuses any file named questions.json: the path is resolved (symlinks followed), the name is
  compared case-insensitively, and it fails before opening, with a nonzero exit and the message
  on stderr. This is an accident guard, not a security boundary.
- It does not choose a threshold. No key in the output mentions one.
- json: {"top_k": int, "modes": {"paragraph": MODE, "document": MODE}} where
  MODE = {"cases": [CASE, ...] in file order, "lowest_supported_top1": float or null,
          "highest_unsupported_top1": float or null}
  CASE = {"id", "question", "should_abstain", "expected_sources",
          "top_k_chunks": [{"document_id", "chunk_index", "title", "score"}] best first,
          "top1_score": float,
          "expected_in_top_k": bool, or null when the case has no expected sources,
          "first_correct_rank": int or null}
  first_correct_rank is 1-based over the full ranking of every chunk in the mode, so it can be
  used for MRR. It is null when the case has no expected sources or none of them exist.
  lowest_supported_top1 is the lowest top-1 score among cases with should_abstain false,
  highest_unsupported_top1 the highest among cases with should_abstain true (null if none).
- text: readable lines with each mode, each case id and both score-gap values.

No model is loaded. The fake calibration files here are written to tmp_path, and the real
evaluation files are never read.
"""

import builtins
import io
import json
import os
import re

import pytest

from northstar_rag import ingestion


def _write_cases(path, cases):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cases), encoding="utf-8")
    return path


def _case(case_id, question, expected=(), supported=True):
    return {
        "id": case_id,
        "question": question,
        "expected_sources": list(expected),
        "required_terms": ["term"] if supported else [],
        "should_abstain": not supported,
    }


@pytest.fixture
def fake_cases(kb_dir):
    """Five fake cases. Two questions equal a chunk's embedded text, so their rank is known."""
    documents = ingestion.load_documents(kb_dir)
    paragraph_chunk = next(
        c
        for c in ingestion.chunk_documents(documents, "paragraph")
        if c.document_id == "billing-refunds" and c.chunk_index == 0
    )
    document_chunk = next(
        c
        for c in ingestion.chunk_documents(documents, "document")
        if c.document_id == "account-mfa"
    )
    return [
        _case("fx01", paragraph_chunk.embedding_text, ["billing-refunds"]),
        _case("fx02", document_chunk.embedding_text, ["account-mfa"]),
        _case("fx03", "Anything at all", ["nonexistent-doc"]),
        _case("fx04", "Unrelated question one", supported=False),
        _case("fx05", "Unrelated question two", supported=False),
    ]


@pytest.fixture
def calibration_file(project_dir, fake_cases, monkeypatch):
    """The fake cases in a file, selected through CALIBRATION_PATH."""
    path = _write_cases(project_dir / "fake_eval" / "cases.json", fake_cases)
    monkeypatch.setenv("CALIBRATION_PATH", str(path))
    return path


def _calibrate_json(run):
    result = run("calibrate", "--format", "json")
    assert result.exit_code == 0, result.stderr
    return json.loads(result.stdout)


def _keys(node):
    """All dictionary keys anywhere in a parsed JSON value."""
    if isinstance(node, dict):
        for key, value in node.items():
            yield key
            yield from _keys(value)
    elif isinstance(node, list):
        for item in node:
            yield from _keys(item)


# R48
def test_calibrate_scores_every_case_for_both_modes(run, calibration_file, monkeypatch):
    """Every case is scored in both modes with top-k chunks, top-1 score, hit flag and first rank."""
    monkeypatch.setenv("TOP_K", "2")
    data = _calibrate_json(run)

    assert data["top_k"] == 2
    assert set(data["modes"]) == {"paragraph", "document"}
    for mode, report in data["modes"].items():
        cases = report["cases"]
        assert [c["id"] for c in cases] == ["fx01", "fx02", "fx03", "fx04", "fx05"], (
            mode
        )
        for case in cases:
            chunks = case["top_k_chunks"]
            assert len(chunks) == 2, (mode, case["id"])
            for chunk in chunks:
                assert set(chunk) == {"document_id", "chunk_index", "title", "score"}
            scores = [c["score"] for c in chunks]
            assert scores == sorted(scores, reverse=True)
            assert case["top1_score"] == scores[0]
            assert all(-1.0 - 1e-6 <= s <= 1.0 + 1e-6 for s in scores)  # float rounding

            rank = case["first_correct_rank"]
            if case["expected_sources"]:
                assert case["expected_in_top_k"] == (rank is not None and rank <= 2)
            else:
                assert case["expected_in_top_k"] is None
                assert rank is None

    by_id = {
        mode: {c["id"]: c for c in r["cases"]} for mode, r in data["modes"].items()
    }

    # A question equal to a chunk's embedded text ranks that chunk first with a perfect score.
    assert by_id["paragraph"]["fx01"]["first_correct_rank"] == 1
    assert by_id["paragraph"]["fx01"]["expected_in_top_k"] is True
    assert by_id["paragraph"]["fx01"]["top1_score"] == pytest.approx(1.0, abs=1e-5)
    assert by_id["document"]["fx02"]["first_correct_rank"] == 1
    assert by_id["document"]["fx02"]["expected_in_top_k"] is True
    assert by_id["document"]["fx02"]["top1_score"] == pytest.approx(1.0, abs=1e-5)

    # An expected source that does not exist is a miss, not an error.
    for mode in by_id:
        assert by_id[mode]["fx03"]["first_correct_rank"] is None
        assert by_id[mode]["fx03"]["expected_in_top_k"] is False

    # Each mode has its own collection. The perfect match is the chunk itself in that mode.
    top = by_id["paragraph"]["fx01"]["top_k_chunks"][0]
    assert (top["document_id"], top["chunk_index"]) == ("billing-refunds", 0)
    top = by_id["document"]["fx02"]["top_k_chunks"][0]
    assert (top["document_id"], top["chunk_index"]) == ("account-mfa", 0)
    document_mode = data["modes"]["document"]["cases"]
    assert {
        c["chunk_index"] for case in document_mode for c in case["top_k_chunks"]
    } == {0}


def test_calibrate_reports_score_gap_per_mode(
    run, calibration_file, project_dir, fake_cases, monkeypatch
):
    """Per mode it reports the lowest supported and highest unsupported top-1 score, and picks no threshold."""
    data = _calibrate_json(run)
    for mode, report in data["modes"].items():
        supported = [
            c["top1_score"] for c in report["cases"] if not c["should_abstain"]
        ]
        unsupported = [c["top1_score"] for c in report["cases"] if c["should_abstain"]]
        assert report["lowest_supported_top1"] == min(supported), mode
        assert report["highest_unsupported_top1"] == max(unsupported), mode
    assert not [k for k in _keys(data) if "threshold" in k.lower()]

    # With no unsupported cases there is no highest unsupported score, and the reverse.
    only_supported = _write_cases(
        project_dir / "fake_eval" / "supported.json", fake_cases[:3]
    )
    only_unsupported = _write_cases(
        project_dir / "fake_eval" / "unsupported.json", fake_cases[3:]
    )
    monkeypatch.setenv("CALIBRATION_PATH", str(only_supported))
    for report in _calibrate_json(run)["modes"].values():
        assert report["highest_unsupported_top1"] is None
        assert report["lowest_supported_top1"] is not None
    monkeypatch.setenv("CALIBRATION_PATH", str(only_unsupported))
    for report in _calibrate_json(run)["modes"].values():
        assert report["lowest_supported_top1"] is None
        assert report["highest_unsupported_top1"] is not None


# R30
def test_calibrate_format_json(run, calibration_file, monkeypatch, tmp_path):
    """--format json gives only parseable JSON on stdout, and errors go to stderr."""
    result = run("calibrate", "--format", "json")
    assert result.exit_code == 0, result.stderr
    assert isinstance(json.loads(result.stdout), dict)

    missing = tmp_path / "no_such_file.json"
    monkeypatch.setenv("CALIBRATION_PATH", str(missing))
    failed = run("calibrate", "--format", "json")
    assert failed.exit_code != 0
    assert failed.stdout == ""
    assert "no_such_file.json" in failed.stderr


def test_calibrate_text_format_is_readable(run, calibration_file):
    """The default text output names both modes, every case id, and both score-gap values."""
    result = run("calibrate")
    assert result.exit_code == 0, result.stderr
    with pytest.raises(json.JSONDecodeError):
        json.loads(result.stdout)
    for expected in ("paragraph", "document", "fx01", "fx02", "fx03", "fx04", "fx05"):
        assert expected in result.stdout
    assert re.search(r"(?i)lowest.*supported", result.stdout)
    assert re.search(r"(?i)highest.*unsupported", result.stdout)


def test_calibrate_rejects_malformed_file(
    run, calibration_file, fake_cases, monkeypatch
):
    """A case without should_abstain fails with the case id and the field named, and no stdout."""
    broken = [dict(case) for case in fake_cases]
    del broken[1]["should_abstain"]
    _write_cases(calibration_file, broken)

    result = run("calibrate", "--format", "json")
    assert result.exit_code != 0
    assert result.stdout == ""
    assert "fx02" in result.stderr
    assert "should_abstain" in result.stderr


def test_calibrate_settings_from_environment(run, project_dir, fake_cases, monkeypatch):
    """CALIBRATION_PATH defaults to data/evaluation/calibration.json and TOP_K defaults to 3."""
    default_path = _write_cases(
        project_dir / "data" / "evaluation" / "calibration.json", fake_cases
    )
    assert default_path.exists()

    data = _calibrate_json(run)
    assert data["top_k"] == 3
    assert len(data["modes"]["paragraph"]["cases"]) == 5
    assert all(len(c["top_k_chunks"]) == 3 for c in data["modes"]["paragraph"]["cases"])

    other = _write_cases(project_dir / "other" / "one_case.json", fake_cases[:1])
    monkeypatch.setenv("CALIBRATION_PATH", str(other))
    monkeypatch.setenv("TOP_K", "1")
    data = _calibrate_json(run)
    assert data["top_k"] == 1
    assert len(data["modes"]["document"]["cases"]) == 1
    assert len(data["modes"]["document"]["cases"][0]["top_k_chunks"]) == 1


def test_calibrate_ignores_storage_path_and_leaves_no_folder(
    run, calibration_file, monkeypatch, tmp_path
):
    """With VECTOR_STORAGE_PATH set, calibrate still scores both modes and creates no storage folder."""
    store = tmp_path / "qdrant_store"
    monkeypatch.setenv("VECTOR_STORAGE_PATH", str(store))

    data = _calibrate_json(run)

    assert set(data["modes"]) == {"paragraph", "document"}
    assert all(len(report["cases"]) == 5 for report in data["modes"].values())
    assert not store.exists()


def _spy_on_opens(monkeypatch):
    """Record every attempt to open a file that resolves to a name like questions.json."""
    seen = []

    def watch(real):
        def spy(file, *args, **kwargs):
            if isinstance(file, (str, bytes, os.PathLike)):
                resolved = os.path.realpath(file)
                if os.path.basename(os.fsdecode(resolved)).lower() == "questions.json":
                    seen.append(os.fsdecode(resolved))
            return real(file, *args, **kwargs)

        return spy

    monkeypatch.setattr(builtins, "open", watch(builtins.open))
    monkeypatch.setattr(io, "open", watch(io.open))
    monkeypatch.setattr(os, "open", watch(os.open))
    return seen


# R49
@pytest.mark.parametrize("variant", ["direct", "uppercase", "symlink"])
def test_calibrate_refuses_questions_json(
    run, fake_cases, monkeypatch, tmp_path, variant
):
    """A file named questions.json, in any case or behind a symlink, is refused before it is opened."""
    folder = tmp_path / "elsewhere"
    target = _write_cases(
        folder / ("QUESTIONS.JSON" if variant == "uppercase" else "questions.json"),
        fake_cases,  # valid content, so only the name can make this fail
    )
    path = target
    if variant == "symlink":
        path = folder / "innocent-name.json"
        path.symlink_to(target)
    monkeypatch.setenv("CALIBRATION_PATH", str(path))
    opened = _spy_on_opens(monkeypatch)

    result = run("calibrate", "--format", "json")

    assert result.exit_code != 0
    assert result.stdout == ""
    assert "questions.json" in result.stderr.lower()
    assert opened == []
