"""Milestone 1, batch 2a: the vector index (R6, R8).

Contract these tests fix for src/northstar_rag/index.py (proposed names):
- build_index(chunks, model, *, collection_name, embedding_model, embedding_revision,
  chunk_mode) -> object with `.client` (an in-memory QdrantClient) and `.collection_name`.
  `model` is anything with encode(list_of_texts) and get_sentence_embedding_dimension(),
  so the fake embedder and a SentenceTransformer are interchangeable.
  It embeds `chunk.embedding_text` and stores one point per chunk.
- read_config(client, collection_name) -> dict read back from the client, not from the
  build result. It holds at least: collection_name, vector_size, distance, chunk_mode,
  embedding_model, embedding_revision.

No model is loaded and no evaluation file is read.
"""

import importlib

import numpy as np
import pytest
from qdrant_client import models

from northstar_rag import ingestion

COLLECTION = "northstar_test"
MODEL_NAME = "fake/embedder"
MODEL_REVISION = "rev-123"


@pytest.fixture
def index_module():
    """Import inside the fixture so each test fails on its own while the module is missing."""
    return importlib.import_module("northstar_rag.index")


@pytest.fixture
def tiny_chunks(tiny_kb):
    """Three paragraph chunks from the fake knowledge base."""
    return ingestion.chunk_documents(ingestion.load_documents(tiny_kb), "paragraph")


def _build(index_module, chunks, model):
    return index_module.build_index(
        chunks,
        model,
        collection_name=COLLECTION,
        embedding_model=MODEL_NAME,
        embedding_revision=MODEL_REVISION,
        chunk_mode="paragraph",
    )


# R6
def test_collection_has_point_per_chunk_with_payload(
    index_module, tiny_chunks, fake_embedder
):
    built = _build(index_module, tiny_chunks, fake_embedder)
    client = built.client
    assert len(tiny_chunks) == 3

    # One point per chunk.
    assert client.count(COLLECTION).count == len(tiny_chunks)

    # Cosine distance, vector size taken from the embedder.
    vectors = client.get_collection(COLLECTION).config.params.vectors
    assert vectors.size == fake_embedder.get_sentence_embedding_dimension()
    assert vectors.distance == models.Distance.COSINE

    points, _ = client.scroll(
        COLLECTION, limit=100, with_payload=True, with_vectors=True
    )
    assert len(points) == len(tiny_chunks)
    by_key = {(p.payload["document_id"], p.payload["chunk_index"]): p for p in points}
    assert len(by_key) == len(tiny_chunks)

    for chunk in tiny_chunks:
        point = by_key[(chunk.document_id, chunk.chunk_index)]
        # Metadata is the payload next to the vector.
        assert point.payload["title"] == chunk.title
        assert point.payload["source_hash"] == chunk.source_hash
        assert point.payload["text"] == chunk.text
        # The vector is the embedding of the title-prepended text, not of the body alone.
        embedded = fake_embedder.encode([chunk.embedding_text])[0]
        body_only = fake_embedder.encode([chunk.text])[0]
        assert np.allclose(point.vector, embedded, atol=1e-6)
        assert not np.allclose(point.vector, body_only, atol=1e-6)


# R8
def test_index_config_recorded(index_module, tiny_chunks, fake_embedder):
    built = _build(index_module, tiny_chunks, fake_embedder)

    # Read back from the client alone, so the record lives in the index, not in the caller.
    config = index_module.read_config(built.client, COLLECTION)

    expected = {
        "collection_name": COLLECTION,
        "vector_size": fake_embedder.get_sentence_embedding_dimension(),
        "distance": "cosine",
        "chunk_mode": "paragraph",
        "embedding_model": MODEL_NAME,
        "embedding_revision": MODEL_REVISION,
    }
    assert expected.items() <= config.items()


def test_close_allows_second_build_with_storage_path(
    index_module, tiny_chunks, fake_embedder, tmp_path, monkeypatch
):
    """BuiltIndex.close() releases the storage folder so a second build in one process works."""
    monkeypatch.setenv("VECTOR_STORAGE_PATH", str(tmp_path / "qdrant_store"))

    first = _build(index_module, tiny_chunks, fake_embedder)
    first_ids = sorted(p.id for p in first.client.scroll(COLLECTION, limit=100)[0])
    first.close()

    second = _build(index_module, tiny_chunks, fake_embedder)
    try:
        assert second.client.count(COLLECTION).count == len(tiny_chunks)
        second_ids = sorted(
            p.id for p in second.client.scroll(COLLECTION, limit=100)[0]
        )
        assert second_ids == first_ids
    finally:
        second.close()
