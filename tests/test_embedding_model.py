"""The one place the real embedding model is used (marker: model).

Run with `pytest -m model`. It needs the pinned model in the local Hugging Face cache and
never downloads: offline mode is forced. `make validate-gates` skips it (`-m "not model"`).
No other test may load the real model.
"""

import json
import socket

import numpy as np
import pytest
from click.testing import CliRunner

from northstar_rag import cli, embedding, index, ingestion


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


@pytest.mark.model
def test_calibrate_with_real_model_on_real_calibration(
    monkeypatch, tmp_path, kb_dir, manifest_path
):
    """Calibrate runs with the real model on the real calibration.json: 6 cases, 2 modes, scores in range."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", True)
    attempts = []

    def no_network(self, address):
        attempts.append(address)
        raise AssertionError(f"network attempt to {address!r}")

    monkeypatch.setattr(socket.socket, "connect", no_network)

    # Run from an empty temp folder with absolute paths, so no .env or relative path is involved.
    monkeypatch.chdir(tmp_path)
    for name in (
        "EMBEDDING_MODEL",
        "EMBEDDING_REVISION",
        "VECTOR_STORAGE_PATH",
        "CHUNK_MODE",
        "TOP_K",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("KNOWLEDGE_BASE_DIR", str(kb_dir))
    monkeypatch.setenv("SOURCE_MANIFEST_PATH", str(manifest_path))
    monkeypatch.setenv(
        "CALIBRATION_PATH", str(kb_dir.parent / "evaluation" / "calibration.json")
    )

    # No embedder factory is passed, so the command loads the real embedder.
    result = CliRunner().invoke(cli.main, ["calibrate", "--format", "json"])
    assert result.exit_code == 0, result.stderr

    data = json.loads(result.stdout)
    assert set(data["modes"]) == {"paragraph", "document"}
    for report in data["modes"].values():
        assert len(report["cases"]) == 6
        for case in report["cases"]:
            assert -1.0 - 1e-6 <= case["top1_score"] <= 1.0 + 1e-6  # float rounding
            assert len(case["top_k_chunks"]) == data["top_k"]
            rank = case[
                "first_term_rank"
            ]  # new keys: present, with the right types only
            assert rank is None or (
                isinstance(rank, int) and not isinstance(rank, bool) and rank >= 1
            )
            assert case["terms_in_top_k_context"] in (None, True, False)
    assert attempts == []
