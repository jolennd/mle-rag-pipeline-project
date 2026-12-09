"""Milestone 1, batch 1: ingestion and chunking (R1 to R5).

Contract these tests fix for src/northstar_rag/ingestion.py:
- load_documents(kb_dir) -> list of documents, sorted by document_id
- chunk_documents(documents, mode) -> list of chunks, mode is "paragraph" or "document"
- verify_sources(kb_dir, manifest_path) -> None, raises SourceMismatchError on any difference
- chunk_mode_from_env() -> reads CHUNK_MODE, returns "document" when unset (ADR 4 amendment),
  raises ValueError for an unknown mode
- chunk attributes: document_id, title, chunk_index (0-based), source_hash,
  text (the chunk body) and embedding_text (title prepended, what gets embedded)

No model is loaded and no evaluation file is read.
"""

import importlib
import json

import pytest


@pytest.fixture
def ingestion():
    """Import inside the fixture so each test fails on its own while the module is missing."""
    return importlib.import_module("northstar_rag.ingestion")


def _squash(text: str) -> str:
    """Collapse whitespace so tests do not depend on how line wraps are kept."""
    return " ".join(text.split())


# R1
def test_sources_match_manifest(ingestion, kb_dir, manifest_path, tmp_path):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    on_disk = sorted(p.name for p in kb_dir.glob("*.md"))
    assert manifest["algorithm"] == "sha256"
    assert sorted(manifest["files"]) == on_disk
    assert len(on_disk) == 10

    # The real, unchanged sources pass.
    ingestion.verify_sources(kb_dir, manifest_path)

    def fresh_copy(name):
        copy = tmp_path / name
        copy.mkdir()
        for path in kb_dir.glob("*.md"):
            (copy / path.name).write_bytes(path.read_bytes())
        return copy

    # One changed byte fails loudly, before anything is indexed.
    changed = fresh_copy("kb_changed")
    target = changed / "billing-refunds.md"
    target.write_bytes(target.read_bytes() + b"x")
    with pytest.raises(ingestion.SourceMismatchError, match="billing-refunds"):
        ingestion.verify_sources(changed, manifest_path)

    # A file in the folder but not in the manifest fails, naming the file.
    added = fresh_copy("kb_added")
    (added / "surprise-extra.md").write_text("# Extra\n\nNot in the manifest.\n")
    with pytest.raises(ingestion.SourceMismatchError, match="surprise-extra"):
        ingestion.verify_sources(added, manifest_path)

    # A file in the manifest but missing from the folder fails, naming the file.
    missing = fresh_copy("kb_missing")
    (missing / "privacy-data.md").unlink()
    with pytest.raises(ingestion.SourceMismatchError, match="privacy-data"):
        ingestion.verify_sources(missing, manifest_path)


# R2
@pytest.mark.parametrize("mode", ["paragraph", "document"])
def test_chunk_has_required_metadata(ingestion, tiny_kb, sha256_of, mode):
    chunks = ingestion.chunk_documents(ingestion.load_documents(tiny_kb), mode)
    assert chunks, "no chunks were produced"

    titles = {"alpha-doc": "Alpha Title", "beta-doc": "Beta Title"}
    for chunk in chunks:
        assert chunk.document_id in titles
        assert chunk.title == titles[chunk.document_id]
        assert isinstance(chunk.chunk_index, int)
        assert chunk.source_hash == sha256_of(tiny_kb / f"{chunk.document_id}.md")

    keys = [(c.document_id, c.chunk_index) for c in chunks]
    assert len(set(keys)) == len(keys), "(document_id, chunk_index) must be unique"

    if mode == "paragraph":
        assert keys == [("alpha-doc", 0), ("alpha-doc", 1), ("beta-doc", 0)]
        by_key = {(c.document_id, c.chunk_index): c for c in chunks}
        assert _squash(by_key[("alpha-doc", 0)].text) == "First alpha paragraph."
        assert _squash(by_key[("alpha-doc", 1)].text) == (
            "Second alpha paragraph continues on a second line."
        )
    else:
        assert keys == [("alpha-doc", 0), ("beta-doc", 0)]
        alpha = chunks[0]
        assert "First alpha paragraph." in alpha.text
        assert "continues on a second line." in alpha.text


def test_real_chunks_carry_manifest_hash(ingestion, kb_dir, manifest_path):
    """Chunk source_hash on the real knowledge base equals the committed manifest entry."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))["files"]
    chunks = ingestion.chunk_documents(ingestion.load_documents(kb_dir), "paragraph")
    for chunk in chunks:
        assert chunk.title.strip()
        assert chunk.source_hash == manifest[f"{chunk.document_id}.md"]


# R3
def test_chunk_counts_per_mode(ingestion, kb_dir):
    documents = ingestion.load_documents(kb_dir)
    assert len(documents) == 10

    paragraph = ingestion.chunk_documents(documents, "paragraph")
    document = ingestion.chunk_documents(documents, "document")

    assert len(paragraph) == 22
    assert len(document) == 10
    assert {c.document_id for c in paragraph} == {c.document_id for c in document}
    assert {c.chunk_index for c in document} == {0}
    keys = [(c.document_id, c.chunk_index) for c in paragraph]
    assert len(set(keys)) == 22


# R4
def test_unknown_chunk_mode_fails(ingestion, tiny_kb, monkeypatch):
    documents = ingestion.load_documents(tiny_kb)

    # With CHUNK_MODE unset the default is document (ADR 4 amendment, 2026-12-09).
    monkeypatch.delenv("CHUNK_MODE", raising=False)
    assert ingestion.chunk_mode_from_env() == "document"

    # The mode comes from the environment.
    monkeypatch.setenv("CHUNK_MODE", "document")
    assert ingestion.chunk_mode_from_env() == "document"
    monkeypatch.setenv("CHUNK_MODE", "paragraph")
    assert ingestion.chunk_mode_from_env() == "paragraph"

    # An unknown mode fails loudly and names the bad value. No silent fallback.
    monkeypatch.setenv("CHUNK_MODE", "sentence")
    with pytest.raises(ValueError, match="sentence"):
        ingestion.chunk_mode_from_env()
    with pytest.raises(ValueError, match="sentence"):
        ingestion.chunk_documents(documents, "sentence")


# R5
@pytest.mark.parametrize("mode", ["paragraph", "document"])
def test_title_prepended_to_embedded_text(ingestion, tiny_kb, mode):
    chunks = ingestion.chunk_documents(ingestion.load_documents(tiny_kb), mode)
    assert chunks
    for chunk in chunks:
        # The embedded text starts with the title and still holds the chunk body.
        assert chunk.embedding_text.startswith(chunk.title)
        assert _squash(chunk.text) in _squash(chunk.embedding_text)
        # The title is not lost from the metadata.
        assert chunk.title in {"Alpha Title", "Beta Title"}


# Robustness of paragraph splitting (load_documents)
def test_load_documents_splits_on_whitespace_blank_lines_and_crlf(ingestion, tmp_path):
    title = "# Messy Title"
    first = ["First paragraph wraps", "over two lines."]
    second = ["Second paragraph."]
    expected = ("First paragraph wraps over two lines.", "Second paragraph.")

    def render(blank: str, eol: str) -> bytes:
        lines = [title, "", *first, blank, *second, ""]
        return eol.join(lines).encode("utf-8")

    clean = tmp_path / "clean"
    clean.mkdir()
    (clean / "file-a.md").write_bytes(render("", "\n"))
    (clean / "file-b.md").write_bytes(render("", "\n"))

    messy = tmp_path / "messy"
    messy.mkdir()
    # A: the blank line between the paragraphs holds spaces and a tab.
    (messy / "file-a.md").write_bytes(render("  \t ", "\n"))
    # B: CRLF line endings throughout.
    (messy / "file-b.md").write_bytes(render("", "\r\n"))

    clean_docs = {d.document_id: d for d in ingestion.load_documents(clean)}
    messy_docs = {d.document_id: d for d in ingestion.load_documents(messy)}

    assert set(messy_docs) == {"file-a", "file-b"}
    for document_id, doc in messy_docs.items():
        assert doc.title == "Messy Title", document_id
        assert doc.paragraphs == expected, document_id
        assert doc.paragraphs == clean_docs[document_id].paragraphs, document_id
