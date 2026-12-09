"""Milestone 2, batch 3a: top-k retrieval (R15) and its determinism.

Contract these tests fix for src/northstar_rag/retrieval.py (proposed names):
- retrieve(client, collection_name, model, question, k) -> list[RetrievedChunk]
- RetrievedChunk: frozen dataclass with exactly document_id, title, chunk_index,
  source_hash, text and score (cosine similarity from the index, higher is better).
- The question is embedded once with the same model as the chunks, with
  normalize_embeddings=True.
- Retrieval is exact: all points are fetched and sorted in code, so the order is
  deterministic. Order: score descending, then document_id, then chunk_index.
- k below 1 raises ValueError. k above the chunk count returns every chunk.

The index is a real in-memory Qdrant collection built with the fake embedder. No model,
no network, and no evaluation file is read.
"""

import dataclasses
import importlib

import numpy as np
import pytest

from northstar_rag import index, ingestion

COLLECTION = "northstar_retrieval_test"
SIX_FIELDS = {"document_id", "title", "chunk_index", "source_hash", "text", "score"}


@pytest.fixture
def retrieval():
    """Import inside the fixture so each test fails on its own while the module is missing."""
    return importlib.import_module("northstar_rag.retrieval")


class SpyModel:
    """Wraps the fake embedder and records how encode was called."""

    def __init__(self, inner):
        self.inner = inner
        self.calls = []

    def get_sentence_embedding_dimension(self):
        return self.inner.get_sentence_embedding_dimension()

    def encode(self, sentences, **kwargs):
        self.calls.append((sentences, kwargs))
        return self.inner.encode(sentences, **kwargs)


def _build(chunks, model):
    return index.build_index(
        chunks,
        model,
        collection_name=COLLECTION,
        embedding_model="fake/embedder",
        embedding_revision="rev-123",
        chunk_mode="paragraph",
    )


@pytest.fixture
def tiny_chunks(tiny_kb):
    """Three paragraph chunks from the fake knowledge base."""
    return ingestion.chunk_documents(ingestion.load_documents(tiny_kb), "paragraph")


@pytest.fixture
def built_tiny(tiny_chunks, fake_embedder):
    """A real in-memory index over the three tiny chunks, closed after the test."""
    built = _build(tiny_chunks, fake_embedder)
    yield built
    built.close()


def _keys(results):
    return [(r.document_id, r.chunk_index) for r in results]


# R15
def test_top_k_ordered_by_score(retrieval, built_tiny, tiny_chunks, fake_embedder):
    """Returns at most k results, scores descending, and an exact-text question ranks its chunk first."""
    client, name = built_tiny.client, built_tiny.collection_name

    for chunk in tiny_chunks:
        spy = SpyModel(fake_embedder)
        full = retrieval.retrieve(client, name, spy, chunk.embedding_text, 3)

        # The question is embedded once, as one text, normalized.
        assert len(spy.calls) == 1
        sentences, kwargs = spy.calls[0]
        assert (sentences if isinstance(sentences, list) else [sentences]) == [
            chunk.embedding_text
        ]
        assert kwargs.get("normalize_embeddings") is True

        # The chunk whose embedded text equals the question is rank 1, with a perfect score.
        assert (full[0].document_id, full[0].chunk_index) == (
            chunk.document_id,
            chunk.chunk_index,
        )
        assert full[0].score == pytest.approx(1.0, abs=1e-5)

        scores = [r.score for r in full]
        assert scores == sorted(scores, reverse=True)

        # A smaller k gives the top of the same ranking, never more than k results.
        for k in (1, 2):
            top = retrieval.retrieve(
                client, name, fake_embedder, chunk.embedding_text, k
            )
            assert len(top) <= k
            assert top == full[:k]


def test_ties_break_deterministically(retrieval, tmp_path, fake_embedder):
    """Equal scores are ordered by document_id then chunk_index, the same on every call."""
    kb = tmp_path / "tie_kb"
    kb.mkdir()
    (kb / "a-doc.md").write_text(
        "# Shared Title\n\nSame words here.\n\nSame words here.\n"
    )
    (kb / "b-doc.md").write_text("# Shared Title\n\nSame words here.\n")
    (kb / "c-doc.md").write_text("# Other Title\n\nDifferent words entirely.\n")
    chunks = ingestion.chunk_documents(ingestion.load_documents(kb), "paragraph")
    tied_text = chunks[0].embedding_text
    assert chunks[1].embedding_text == chunks[2].embedding_text == tied_text

    # Index the chunks in reverse order, so insertion order cannot explain a correct result.
    built = _build(list(reversed(chunks)), fake_embedder)
    try:
        runs = [
            retrieval.retrieve(built.client, COLLECTION, fake_embedder, tied_text, 4)
            for _ in range(3)
        ]
    finally:
        built.close()

    first = runs[0]
    assert first[0].score == first[1].score == first[2].score
    assert first[3].score < first[0].score
    assert _keys(first) == [("a-doc", 0), ("a-doc", 1), ("b-doc", 0), ("c-doc", 0)]
    assert runs[1] == first
    assert runs[2] == first


def test_results_carry_metadata_and_text(
    retrieval, built_tiny, tiny_chunks, fake_embedder
):
    """Every result has all six fields, matching the chunk, and the score is the cosine similarity."""
    question = "any question about alpha"
    results = retrieval.retrieve(
        built_tiny.client, built_tiny.collection_name, fake_embedder, question, 3
    )
    assert len(results) == 3

    by_key = {(c.document_id, c.chunk_index): c for c in tiny_chunks}
    query = fake_embedder.encode([question])[0]
    for result in results:
        assert isinstance(result, retrieval.RetrievedChunk)
        assert {f.name for f in dataclasses.fields(result)} == SIX_FIELDS
        chunk = by_key[(result.document_id, result.chunk_index)]
        assert result.title == chunk.title
        assert result.source_hash == chunk.source_hash
        assert result.text == chunk.text
        expected = float(np.dot(query, fake_embedder.encode([chunk.embedding_text])[0]))
        assert result.score == pytest.approx(expected, abs=1e-5)

    # A result is a value: it cannot be changed after retrieval.
    with pytest.raises(dataclasses.FrozenInstanceError):
        results[0].score = 0.0


def test_k_edge_cases(retrieval, built_tiny, tiny_chunks, fake_embedder):
    """k below 1 raises ValueError, and k above the chunk count returns every chunk."""
    client, name = built_tiny.client, built_tiny.collection_name

    for bad_k in (0, -1):
        with pytest.raises(ValueError, match="k"):
            retrieval.retrieve(client, name, fake_embedder, "question", bad_k)

    everything = retrieval.retrieve(client, name, fake_embedder, "question", 100)
    assert len(everything) == len(tiny_chunks) == 3
    assert set(_keys(everything)) == {
        (c.document_id, c.chunk_index) for c in tiny_chunks
    }
