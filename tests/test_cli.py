"""Milestone 1, batch 2b: the command line (R7, R9, R30).

Contract these tests fix for src/northstar_rag/cli.py (proposed names):
- `main`: the click group behind the console script `northstar-rag`.
  Commands now: `rebuild` and `summary`. Both take `--format text|json` (default text).
- The embedder comes from an injectable factory: `ctx.obj["embedder_factory"]`, a callable
  with no arguments. When absent it defaults to `embedding.load_embedder`, imported lazily
  inside the command. These tests pass the fake embedder, so no model is loaded.
- In json mode stdout holds only the JSON. Errors go to stderr and the exit code is nonzero.
- `rebuild` verifies the sources, chunks them, builds the index and closes the client.
  json: {"collection", "chunk_mode", "point_count", "point_ids" (sorted), "config"}
  where "config" is index.read_config(...) with the resolved model name and revision.
- `summary` needs no embedder. json: {"document_count", "chunk_mode",
  "chunk_counts": {"paragraph": n, "document": n},
  "sample_chunk": {document_id, title, chunk_index, source_hash, text}}
  The sample is the first chunk, in the current chunk mode.
- Settings, all from the environment (names for .env.example), with defaults:
  KNOWLEDGE_BASE_DIR (data/knowledge_base), INDEX_COLLECTION (northstar_kb),
  SOURCE_MANIFEST_PATH (data/source_manifest.json), CHUNK_MODE (paragraph),
  VECTOR_STORAGE_PATH (empty, in memory). Relative paths are relative to the working directory.

No model is loaded and no evaluation file is read.
"""

import importlib
import json
import re
import shutil

import pytest
from click.testing import CliRunner
from qdrant_client import QdrantClient

from northstar_rag import ingestion
from northstar_rag.config import PINNED_EMBEDDING_MODEL, PINNED_EMBEDDING_REVISION

SETTINGS = (
    "KNOWLEDGE_BASE_DIR",
    "INDEX_COLLECTION",
    "SOURCE_MANIFEST_PATH",
    "CHUNK_MODE",
    "VECTOR_STORAGE_PATH",
    "EMBEDDING_MODEL",
    "EMBEDDING_REVISION",
)


@pytest.fixture
def project_dir(tmp_path, monkeypatch, kb_dir, manifest_path):
    """A temp working directory holding a copy of the real knowledge base and manifest.

    All settings are unset, so the defaults apply and nothing is written to the repo.
    """
    for name in SETTINGS:
        monkeypatch.delenv(name, raising=False)
    shutil.copytree(kb_dir, tmp_path / "data" / "knowledge_base")
    shutil.copy(manifest_path, tmp_path / "data" / "source_manifest.json")
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.fixture
def run(project_dir, fake_embedder):
    """Invoke the CLI in process with the fake embedder passed through the factory."""
    cli = importlib.import_module("northstar_rag.cli")
    runner = CliRunner()

    def _run(*args):
        return runner.invoke(
            cli.main, list(args), obj={"embedder_factory": lambda: fake_embedder}
        )

    return _run


# R7
@pytest.mark.parametrize("storage", ["memory", "disk"])
def test_rebuild_is_idempotent(run, monkeypatch, tmp_path, storage):
    """Two rebuilds in one process give the same point count and ids, in memory and on disk."""
    store = tmp_path / "qdrant_store"
    if storage == "disk":
        monkeypatch.setenv("VECTOR_STORAGE_PATH", str(store))

    first = run("rebuild", "--format", "json")
    second = run("rebuild", "--format", "json")
    assert first.exit_code == 0, first.stderr
    assert second.exit_code == 0, second.stderr

    a, b = json.loads(first.stdout), json.loads(second.stdout)
    assert a["point_count"] == b["point_count"] == 22
    assert a["point_ids"] == b["point_ids"]
    assert len(set(a["point_ids"])) == 22

    if storage == "disk":
        # The collection really lives in the storage folder and the client was closed.
        client = QdrantClient(path=str(store))
        try:
            assert client.count("northstar_kb").count == 22
        finally:
            client.close()


# R9
def test_summary_shows_counts_and_sample_chunk(run, kb_dir):
    """Summary gives the document count, chunks per mode and one sample chunk with metadata."""
    documents = ingestion.load_documents(kb_dir)
    first_chunk = ingestion.chunk_documents(documents, "paragraph")[0]

    result = run("summary", "--format", "json")
    assert result.exit_code == 0, result.stderr
    data = json.loads(result.stdout)
    assert data["document_count"] == 10
    assert data["chunk_counts"] == {"paragraph": 22, "document": 10}
    assert data["chunk_mode"] == "paragraph"
    assert data["sample_chunk"] == {
        "document_id": first_chunk.document_id,
        "title": first_chunk.title,
        "chunk_index": first_chunk.chunk_index,
        "source_hash": first_chunk.source_hash,
        "text": first_chunk.text,
    }

    # The text format shows the same facts for a person.
    text = run("summary").stdout
    assert re.search(r"(?m)^\s*paragraph\W+22\b", text)
    assert re.search(r"(?m)^\s*document\W+10\b", text)
    assert first_chunk.document_id in text
    assert first_chunk.title in text
    assert first_chunk.source_hash in text


# R30
def test_format_json_output(run, monkeypatch):
    """--format json gives only parseable JSON on stdout, and errors go to stderr."""
    for command in ("rebuild", "summary"):
        result = run(command, "--format", "json")
        assert result.exit_code == 0, result.stderr
        assert isinstance(json.loads(result.stdout), dict)

    # A failure in json mode: nonzero exit, empty stdout, the reason on stderr.
    monkeypatch.setenv("CHUNK_MODE", "sentence")
    failed = run("rebuild", "--format", "json")
    assert failed.exit_code != 0
    assert failed.stdout == ""
    assert "sentence" in failed.stderr


def test_rebuild_fails_on_changed_source(run, monkeypatch, project_dir, tmp_path):
    """A changed source file fails rebuild before any index is built, and stderr names the file."""
    store = tmp_path / "qdrant_store"
    monkeypatch.setenv("VECTOR_STORAGE_PATH", str(store))
    changed = project_dir / "data" / "knowledge_base" / "billing-refunds.md"
    changed.write_bytes(changed.read_bytes() + b"x")

    result = run("rebuild", "--format", "json")
    assert result.exit_code != 0
    assert result.stdout == ""
    assert "billing-refunds" in result.stderr

    # No collection was built. The storage folder is absent or holds no collection.
    if store.exists():
        client = QdrantClient(path=str(store))
        try:
            assert client.get_collections().collections == []
        finally:
            client.close()


def test_text_format_is_default_and_unknown_format_is_rejected(run):
    """Rebuild prints readable text by default, including model and revision, and rejects other formats."""
    result = run("rebuild")
    assert result.exit_code == 0, result.stderr
    for expected in (
        "22",
        "northstar_kb",
        PINNED_EMBEDDING_MODEL,
        PINNED_EMBEDDING_REVISION,
    ):
        assert expected in result.stdout
    with pytest.raises(json.JSONDecodeError):
        json.loads(result.stdout)

    assert run("rebuild", "--format", "xml").exit_code != 0


def test_settings_come_from_the_environment(run, monkeypatch, tiny_kb):
    """INDEX_COLLECTION and KNOWLEDGE_BASE_DIR override the defaults (northstar_kb, data/knowledge_base)."""
    default = json.loads(run("rebuild", "--format", "json").stdout)
    assert default["collection"] == "northstar_kb"

    monkeypatch.setenv("INDEX_COLLECTION", "other_collection")
    renamed = json.loads(run("rebuild", "--format", "json").stdout)
    assert renamed["collection"] == "other_collection"
    assert renamed["config"]["collection_name"] == "other_collection"

    monkeypatch.setenv("KNOWLEDGE_BASE_DIR", str(tiny_kb))
    summary = json.loads(run("summary", "--format", "json").stdout)
    assert summary["document_count"] == 2
    assert summary["chunk_counts"] == {"paragraph": 3, "document": 2}
