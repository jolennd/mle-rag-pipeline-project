"""The one place the real embedding model is used (marker: model).

Run with `pytest -m model`. It needs the pinned model in the local Hugging Face cache and
never downloads: offline mode is forced. `make validate-gates` skips it (`-m "not model"`).
No other test may load the real model.
"""

import socket

import numpy as np
import pytest

from northstar_rag import embedding, index, ingestion


@pytest.mark.model
def test_real_embedder_from_local_cache_builds_real_index(monkeypatch, kb_dir):
    """The real pinned model loads offline, gives 384-dim unit vectors, and indexes all 22 chunks."""
    # Offline mode: a missing cache fails loudly instead of downloading. The constant is set too,
    # because huggingface_hub reads the variable once at import time.
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", True)
    for name in ("EMBEDDING_MODEL", "EMBEDDING_REVISION", "VECTOR_STORAGE_PATH"):
        monkeypatch.delenv(name, raising=False)

    # Any network attempt fails the test. Attempts are recorded so they cannot be swallowed.
    attempts = []

    def no_network(self, address):
        attempts.append(address)
        raise AssertionError(f"network attempt to {address!r}")

    monkeypatch.setattr(socket.socket, "connect", no_network)

    model_name, revision = embedding.resolve_model_and_revision()
    embedder = embedding.load_embedder()
    assert embedder.get_sentence_embedding_dimension() == 384

    vectors = embedder.encode(
        ["refund policy", "reset my password"], normalize_embeddings=True
    )
    assert vectors.shape == (2, 384)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-4)

    chunks = ingestion.chunk_documents(ingestion.load_documents(kb_dir), "paragraph")
    assert len(chunks) == 22
    built = index.build_index(
        chunks,
        embedder,
        collection_name="northstar_model_test",
        embedding_model=model_name,
        embedding_revision=revision,
        chunk_mode="paragraph",
    )
    try:
        assert built.client.count("northstar_model_test").count == 22
        config = index.read_config(built.client, "northstar_model_test")
        assert config["vector_size"] == 384
        assert config["embedding_revision"] == revision
    finally:
        built.close()
    assert attempts == []
