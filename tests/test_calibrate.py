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
          "first_correct_rank": int or null,
          "first_term_rank": int or null, "terms_in_top_k_context": bool or null}
  first_correct_rank is 1-based over the full ranking of every chunk in the mode, so it can be
  used for MRR. It is null when the case has no expected sources or none of them exist.
  first_term_rank is the 1-based rank, over the same full ranking, of the first chunk whose
  text holds ALL of the case's required_terms. Matching is case-insensitive and
  whitespace-normalized, on the chunk text only (not the title). It is null when the case has no
  required_terms or no single chunk holds them all.
  terms_in_top_k_context is true when every required term appears in the text of at least one of
  the top_k chunks (same normalization), false otherwise, null when there are no required_terms.
  lowest_supported_top1 is the lowest top-1 score among cases with should_abstain false,
  highest_unsupported_top1 the highest among cases with should_abstain true (null if none).
- text: readable lines with each mode, each case id and both score-gap values.
  Each case line also ends with "first term rank: <n or n/a>, terms in top-k: <yes, no or n/a>".

No model is loaded. The fake calibration files here are written to tmp_path, and the real
evaluation files are never read.
"""

import builtins
import io
import itertools
import json
import os
import re

import pytest

from northstar_rag import index, ingestion, retrieval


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


# --- R50: term fields ---------------------------------------------------------------------


def _norm(text):
    """Lowercase and collapse whitespace, the matching rule for required terms."""
    return " ".join(text.lower().split())


@pytest.fixture
def paragraph_chunks(kb_dir):
    """The 22 real paragraph chunks (the knowledge base is pinned by the manifest)."""
    return ingestion.chunk_documents(ingestion.load_documents(kb_dir), "paragraph")


def _chunk(chunks, document_id, chunk_index=0):
    return next(
        c
        for c in chunks
        if (c.document_id, c.chunk_index) == (document_id, chunk_index)
    )


def _others(chunks, chunk):
    return [_norm(c.text) for c in chunks if c is not chunk]


def _unique_words(chunk, chunks, count=2):
    """Words (6+ letters) that appear in this chunk's text and in no other chunk's text."""
    others = _others(chunks, chunk)
    words = dict.fromkeys(re.findall(r"[a-z]{6,}", _norm(chunk.text)))
    found = [w for w in words if not any(w in text for text in others)]
    assert len(found) >= count, f"need {count} unique words in {chunk.document_id}"
    return found[:count]


def _unique_phrase(chunk, chunks):
    """Two consecutive words that appear in this chunk's text and in no other chunk's text."""
    others = _others(chunks, chunk)
    words = _norm(chunk.text).split()
    for first, second in itertools.pairwise(words):
        both_words = re.fullmatch(r"[a-z]{3,}", first) and re.fullmatch(
            r"[a-z]{3,}", second
        )
        if both_words and not any(f"{first} {second}" in text for text in others):
            return first, second
    raise AssertionError(f"no unique two-word phrase in {chunk.document_id}")


def _oracle(kb_dir, fake_embedder, mode, question, terms, top_k):
    """Expected (first_term_rank, terms_in_top_k_context), from retrieval.retrieve on its own index."""
    chunks = ingestion.chunk_documents(ingestion.load_documents(kb_dir), mode)
    built = index.build_index(
        chunks,
        fake_embedder,
        collection_name=f"oracle_{mode}",
        embedding_model="fake/embedder",
        embedding_revision="rev-123",
        chunk_mode=mode,
        persist=False,
    )
    try:
        ranking = retrieval.retrieve(
            built.client, built.collection_name, fake_embedder, question, len(chunks)
        )
    finally:
        built.close()
    needed = [_norm(t) for t in terms]
    first = next(
        (
            n
            for n, r in enumerate(ranking, start=1)
            if all(t in _norm(r.text) for t in needed)
        ),
        None,
    )
    context = [_norm(r.text) for r in ranking[:top_k]]
    in_context = all(any(t in text for text in context) for t in needed)
    return first, in_context


@pytest.fixture
def score(run, project_dir, monkeypatch):
    """Score the given cases and return {mode: {case id: case}} for a chosen TOP_K."""

    def _score(cases, top_k=3):
        path = _write_cases(project_dir / "term_eval" / "cases.json", cases)
        monkeypatch.setenv("CALIBRATION_PATH", str(path))
        monkeypatch.setenv("TOP_K", str(top_k))
        data = _calibrate_json(run)
        return {m: {c["id"]: c for c in r["cases"]} for m, r in data["modes"].items()}

    return _score


def _terms_case(case_id, question, terms):
    return {
        **_case(case_id, question, ["billing-refunds"]),
        "required_terms": list(terms),
    }


# R50
def test_first_term_rank_is_one_when_terms_only_in_rank_one_chunk(
    score, paragraph_chunks, kb_dir, fake_embedder
):
    """Terms found only in the rank-1 chunk give first_term_rank 1 (paragraph) and match the oracle."""
    chunk = _chunk(paragraph_chunks, "billing-refunds")
    terms = _unique_words(chunk, paragraph_chunks)
    results = score([_terms_case("tr01", chunk.embedding_text, terms)])

    paragraph = results["paragraph"]["tr01"]
    assert paragraph["first_correct_rank"] == 1
    assert paragraph["first_term_rank"] == 1
    assert paragraph["terms_in_top_k_context"] is True
    for mode, cases in results.items():
        expected = _oracle(kb_dir, fake_embedder, mode, chunk.embedding_text, terms, 3)
        assert expected[0] is not None, mode
        assert (
            cases["tr01"]["first_term_rank"],
            cases["tr01"]["terms_in_top_k_context"],
        ) == expected


def test_first_term_rank_matches_full_ranking_when_terms_not_in_rank_one(
    score, paragraph_chunks, kb_dir, fake_embedder
):
    """Terms in a chunk that is not rank 1 give that chunk's rank in the full ranking."""
    question_chunk = _chunk(paragraph_chunks, "account-mfa")
    term_chunk = _chunk(paragraph_chunks, "technical-api-limits")
    terms = _unique_words(term_chunk, paragraph_chunks)
    results = score([_terms_case("tr02", question_chunk.embedding_text, terms)])

    # The question equals another chunk, so the term chunk cannot be rank 1 in paragraph mode.
    paragraph = results["paragraph"]["tr02"]
    assert paragraph["top_k_chunks"][0]["document_id"] == "account-mfa"
    assert paragraph["first_term_rank"] is not None
    assert paragraph["first_term_rank"] > 1
    for mode, cases in results.items():
        expected = _oracle(
            kb_dir, fake_embedder, mode, question_chunk.embedding_text, terms, 3
        )
        assert expected[0] is not None, mode
        assert (
            cases["tr02"]["first_term_rank"],
            cases["tr02"]["terms_in_top_k_context"],
        ) == expected


def test_terms_split_over_chunks_give_null_rank_and_context_depends_on_top_k(
    score, paragraph_chunks, kb_dir, fake_embedder
):
    """Terms split over two chunks give a null rank, and the context flag is true only if both chunks are in the top k."""
    first = _chunk(paragraph_chunks, "billing-refunds")
    second = _chunk(paragraph_chunks, "technical-api-limits")
    terms = [
        _unique_words(first, paragraph_chunks, 1)[0],
        _unique_words(second, paragraph_chunks, 1)[0],
    ]
    cases = [_terms_case("tr03", first.embedding_text, terms)]

    # Every chunk is in the top k: both terms are in the context.
    everything = score(cases, top_k=22)
    for mode, by_id in everything.items():
        assert by_id["tr03"]["first_term_rank"] is None, mode
        assert by_id["tr03"]["terms_in_top_k_context"] is True, mode

    # Only the best chunk is in the top k: the second term is outside it.
    narrow = score(cases, top_k=1)
    for mode, by_id in narrow.items():
        assert by_id["tr03"]["first_term_rank"] is None, mode
        assert by_id["tr03"]["terms_in_top_k_context"] is False, mode
        expected = _oracle(kb_dir, fake_embedder, mode, first.embedding_text, terms, 1)
        assert expected == (None, False)


def test_terms_that_appear_nowhere_or_only_in_titles_give_null_and_false(
    score, paragraph_chunks
):
    """Terms missing from every chunk text, including a word found only in a title, give null and false."""
    all_text = " ".join(_norm(c.text) for c in paragraph_chunks)
    title_only = next(
        word
        for c in paragraph_chunks
        for word in re.findall(r"[a-z]{5,}", c.title.lower())
        if word not in all_text
    )
    valid = _unique_words(
        _chunk(paragraph_chunks, "billing-refunds"), paragraph_chunks, 1
    )
    results = score(
        [
            _terms_case("tr04a", "Anything at all", ["zzqx-nowhere-term"]),
            _terms_case("tr04b", "Anything at all", [title_only]),
            _terms_case("tr04c", "Anything at all", ["zzqx-nowhere-term", *valid]),
        ],
        top_k=22,
    )
    for mode, by_id in results.items():
        for case_id in ("tr04a", "tr04b", "tr04c"):
            assert by_id[case_id]["first_term_rank"] is None, (mode, case_id)
            assert by_id[case_id]["terms_in_top_k_context"] is False, (mode, case_id)


def test_case_without_required_terms_gives_null_for_both(score):
    """A case with no required terms, supported or not, gets null for both term fields."""
    supported = {
        **_case("tr05a", "What is a refund?", ["billing-refunds"]),
        "required_terms": [],
    }
    results = score([supported, _case("tr05b", "Unrelated question", supported=False)])
    for mode, by_id in results.items():
        for case_id in ("tr05a", "tr05b"):
            assert by_id[case_id]["first_term_rank"] is None, (mode, case_id)
            assert by_id[case_id]["terms_in_top_k_context"] is None, (mode, case_id)


def test_term_matching_ignores_case_and_line_wrapping(
    score, paragraph_chunks, kb_dir, fake_embedder
):
    """An uppercase word and a two-word phrase split over lines still match the chunk text."""
    chunk = _chunk(paragraph_chunks, "billing-refunds")
    word = _unique_words(chunk, paragraph_chunks, 1)[0]
    first, second = _unique_phrase(chunk, paragraph_chunks)
    terms = [word.upper(), f"{first.upper()}\n   {second}"]
    results = score([_terms_case("tr06", chunk.embedding_text, terms)])

    paragraph = results["paragraph"]["tr06"]
    assert paragraph["first_term_rank"] == 1
    assert paragraph["terms_in_top_k_context"] is True
    for mode, cases in results.items():
        expected = _oracle(kb_dir, fake_embedder, mode, chunk.embedding_text, terms, 3)
        assert expected[0] is not None, mode
        assert (
            cases["tr06"]["first_term_rank"],
            cases["tr06"]["terms_in_top_k_context"],
        ) == expected


def test_calibrate_text_shows_both_term_fields(
    run, project_dir, monkeypatch, paragraph_chunks, kb_dir, fake_embedder
):
    """The text output prints first term rank and terms in top-k for every case in both modes."""
    chunk = _chunk(paragraph_chunks, "billing-refunds")
    terms = _unique_words(chunk, paragraph_chunks)
    cases = [
        _terms_case("tx01", chunk.embedding_text, terms),
        {**_case("tx02", "No terms here", ["billing-refunds"]), "required_terms": []},
    ]
    path = _write_cases(project_dir / "term_eval" / "cases.json", cases)
    monkeypatch.setenv("CALIBRATION_PATH", str(path))

    result = run("calibrate")
    assert result.exit_code == 0, result.stderr

    mode, lines = None, {}
    for line in result.stdout.splitlines():
        if line.startswith("Mode: "):
            mode = line.removeprefix("Mode: ").strip()
        for case_id in ("tx01", "tx02"):
            if line.strip().startswith(f"{case_id}:"):
                lines[(mode, case_id)] = line

    assert set(lines) == {
        (m, c) for m in ("paragraph", "document") for c in ("tx01", "tx02")
    }
    for m in ("paragraph", "document"):
        rank, in_context = _oracle(
            kb_dir, fake_embedder, m, chunk.embedding_text, terms, 3
        )
        assert f"first term rank: {rank}" in lines[(m, "tx01")]
        assert f"terms in top-k: {'yes' if in_context else 'no'}" in lines[(m, "tx01")]
        assert "first term rank: n/a" in lines[(m, "tx02")]
        assert "terms in top-k: n/a" in lines[(m, "tx02")]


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
