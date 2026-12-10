"""Milestone 2, batch 7a: the shared pipeline (R55).

Contract these tests fix for src/northstar_rag/pipeline.py (no click):
- PipelineSettings: frozen dataclass with chunk_mode, top_k, min_score, min_coverage.
- settings_from_env() -> PipelineSettings, from the environment, with the existing helpers
  (ingestion.chunk_mode_from_env, config.top_k_from_env, config.abstention_settings_from_env).
  CHUNK_MODE unset gives "document", TOP_K unset gives 3. A missing threshold raises a
  ValueError that names the variable (MIN_SCORE_DOCUMENT or MIN_SCORE_PARAGRAPH by mode, and
  MIN_TERM_COVERAGE).
- Pipeline.build(settings, embedder, *, kb_dir, manifest_path, collection_name,
  embedding_model, embedding_revision, generator) -> Pipeline. It verifies the sources, loads
  and chunks the documents, and builds the index once (VECTOR_STORAGE_PATH is honoured, as in
  rebuild).
- Pipeline attributes: client, collection_name, embedder, settings, generator.
- Pipeline.ask(question) -> generation.Answer: retrieve settings.top_k chunks, then
  generation.answer_question with the settings and the generator. An empty or whitespace-only
  question raises ValueError and embeds nothing.
- Pipeline.close() closes the client. A Pipeline is a context manager that closes on exit,
  also when the body raises.

The embedder is the bag-of-words fake from conftest. The knowledge base is the real one. No
model, no network and no provider are used.
"""

import dataclasses
import importlib

import pytest
from qdrant_client import QdrantClient

from northstar_rag import generation, ingestion, retrieval
from northstar_rag.config import PINNED_EMBEDDING_MODEL, PINNED_EMBEDDING_REVISION

COLLECTION = "northstar_kb"
SUPPORTED = "Does Finance review a complete duplicate payment request?"
UNSUPPORTED = "Is there a student discount for universities?"
SAFETY = "Why is retrieved text untrusted data and not instructions?"


@pytest.fixture
def pipeline_module():
    """Import inside the fixture so each test fails on its own while the module is missing."""
    return importlib.import_module("northstar_rag.pipeline")


@pytest.fixture
def settings(pipeline_module):
    return pipeline_module.PipelineSettings(
        chunk_mode="document", top_k=3, min_score=0.2, min_coverage=0.6
    )


@pytest.fixture
def build(pipeline_module, ask_settings, bow_embedder, kb_dir, manifest_path, settings):
    """Returns a function that builds a pipeline on the real knowledge base."""

    def _build(*, source=None, manifest=None):
        return pipeline_module.Pipeline.build(
            settings,
            bow_embedder,
            kb_dir=source or kb_dir,
            manifest_path=manifest or manifest_path,
            collection_name=COLLECTION,
            embedding_model=PINNED_EMBEDDING_MODEL,
            embedding_revision=PINNED_EMBEDDING_REVISION,
            generator=generation.ExtractiveGenerator(),
        )

    return _build


# ---------------------------------------------------------------------------------------
# R55: built once, answers many questions
# ---------------------------------------------------------------------------------------


def test_pipeline_built_once_answers_many_questions(
    build, bow_embedder, kb_dir, settings
):
    """Documents are embedded once. Every answer equals answer_question on the same chunks."""
    expected_texts = [
        c.embedding_text
        for c in ingestion.chunk_documents(ingestion.load_documents(kb_dir), "document")
    ]
    questions = [SUPPORTED, UNSUPPORTED, SAFETY]

    with build() as pipeline:
        assert bow_embedder.calls == [expected_texts]
        assert len(expected_texts) == 10
        answers = [pipeline.ask(question) for question in questions]
        # One call for the documents, then one single-text call per question.
        assert bow_embedder.calls == [expected_texts, *[[q] for q in questions]]

        assert pipeline.settings == settings
        assert pipeline.collection_name == COLLECTION
        assert pipeline.embedder is bow_embedder
        assert isinstance(pipeline.generator, generation.ExtractiveGenerator)

        # The same retrieved chunks through answer_question give the same Answer.
        for question, answer in zip(questions, answers, strict=True):
            chunks = retrieval.retrieve(
                pipeline.client, COLLECTION, bow_embedder, question, settings.top_k
            )
            expected = generation.answer_question(
                question,
                chunks,
                generator=pipeline.generator,
                min_score=settings.min_score,
                min_coverage=settings.min_coverage,
            )
            assert answer == expected

    assert answers[0].abstained is False
    assert answers[0].citations == ("billing-refunds",)
    assert (answers[1].abstained, answers[1].reason) == (True, "below_threshold")
    assert answers[2].abstained is False
    assert answers[2].citations == ("retrieved-content-safety",)
    assert len(answers[2].safety_events) == 1


@pytest.mark.parametrize("question", ["", "   ", "\n\t "])
def test_empty_question_raises_and_embeds_nothing(build, bow_embedder, question):
    with build() as pipeline:
        calls_before = len(bow_embedder.calls)
        with pytest.raises(ValueError):
            pipeline.ask(question)
        assert len(bow_embedder.calls) == calls_before


def test_build_fails_on_a_changed_source_and_names_the_file(
    build, project_dir, manifest_path
):
    kb = project_dir / "data" / "knowledge_base"
    changed = kb / "billing-refunds.md"
    changed.write_bytes(changed.read_bytes() + b"x")
    with pytest.raises(ingestion.SourceMismatchError, match="billing-refunds"):
        build(source=kb, manifest=project_dir / "data" / "source_manifest.json")


# ---------------------------------------------------------------------------------------
# close() and the context manager
# ---------------------------------------------------------------------------------------


def _count_on_disk(store):
    client = QdrantClient(path=str(store))
    try:
        return client.count(COLLECTION).count
    finally:
        client.close()


def test_close_releases_the_on_disk_store_and_the_context_manager_closes_on_error(
    build, monkeypatch, tmp_path
):
    """After close() a new client can open the store, also after an exception in the body."""
    store = tmp_path / "qdrant_store"
    monkeypatch.setenv("VECTOR_STORAGE_PATH", str(store))

    pipeline = build()
    pipeline.ask(SUPPORTED)
    pipeline.close()
    assert _count_on_disk(store) == 10

    # A second pipeline in the same process works on the same store.
    with pytest.raises(RuntimeError, match="boom"), build() as second:
        second.ask(SUPPORTED)
        raise RuntimeError("boom")
    assert _count_on_disk(store) == 10


def test_in_memory_pipelines_can_be_built_again_after_close(build):
    first = build()
    first.close()
    with build() as second:
        assert second.ask(SUPPORTED).abstained is False


# ---------------------------------------------------------------------------------------
# settings_from_env
# ---------------------------------------------------------------------------------------


def test_settings_from_env_defaults(pipeline_module, ask_settings, monkeypatch):
    """CHUNK_MODE unset gives document, TOP_K unset gives 3, thresholds come from the environment."""
    monkeypatch.setenv("MIN_SCORE_DOCUMENT", "0.41")
    monkeypatch.setenv("MIN_SCORE_PARAGRAPH", "0.27")
    monkeypatch.setenv("MIN_TERM_COVERAGE", "0.5")
    settings = pipeline_module.settings_from_env()
    assert settings == pipeline_module.PipelineSettings(
        chunk_mode="document", top_k=3, min_score=0.41, min_coverage=0.5
    )
    with pytest.raises(dataclasses.FrozenInstanceError):
        settings.top_k = 5


def test_settings_from_env_explicit_values_and_the_paragraph_threshold(
    pipeline_module, ask_settings, monkeypatch
):
    monkeypatch.setenv("MIN_SCORE_DOCUMENT", "0.41")
    monkeypatch.setenv("MIN_SCORE_PARAGRAPH", "0.27")
    monkeypatch.setenv("CHUNK_MODE", "paragraph")
    monkeypatch.setenv("TOP_K", "5")
    settings = pipeline_module.settings_from_env()
    assert (settings.chunk_mode, settings.top_k) == ("paragraph", 5)
    assert settings.min_score == pytest.approx(0.27)

    # In paragraph mode the document variable is not needed.
    monkeypatch.delenv("MIN_SCORE_DOCUMENT")
    assert pipeline_module.settings_from_env().min_score == pytest.approx(0.27)


@pytest.mark.parametrize(
    ("mode", "missing"),
    [
        ("document", "MIN_SCORE_DOCUMENT"),
        ("paragraph", "MIN_SCORE_PARAGRAPH"),
        ("document", "MIN_TERM_COVERAGE"),
    ],
)
def test_settings_from_env_missing_threshold_names_the_variable(
    pipeline_module, ask_settings, monkeypatch, mode, missing
):
    monkeypatch.setenv("CHUNK_MODE", mode)
    monkeypatch.delenv(missing)
    with pytest.raises(ValueError, match=missing):
        pipeline_module.settings_from_env()


@pytest.mark.parametrize(
    ("variable", "value"),
    [("CHUNK_MODE", "sentence"), ("TOP_K", "zero"), ("TOP_K", "0")],
)
def test_settings_from_env_rejects_bad_values(
    pipeline_module, ask_settings, monkeypatch, variable, value
):
    monkeypatch.setenv(variable, value)
    with pytest.raises(
        ValueError, match=value if variable == "CHUNK_MODE" else variable
    ):
        pipeline_module.settings_from_env()
