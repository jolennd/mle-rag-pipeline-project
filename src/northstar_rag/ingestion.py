"""Load the Markdown knowledge base, check it against the hash manifest, and chunk it."""

import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

CHUNK_MODES = ("paragraph", "document")
DEFAULT_CHUNK_MODE = "document"


class SourceMismatchError(Exception):
    """The knowledge base on disk differs from the committed manifest."""


@dataclass(frozen=True)
class Document:
    """One source file. `document_id` is the filename stem."""

    document_id: str
    title: str
    paragraphs: tuple[str, ...]
    source_hash: str


@dataclass(frozen=True)
class Chunk:
    """One unit to embed. `embedding_text` is the title followed by the body."""

    document_id: str
    title: str
    chunk_index: int
    source_hash: str
    text: str
    embedding_text: str


def _sha256(path: Path) -> str:
    """Hash the raw bytes of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def chunk_mode_from_env() -> str:
    """Read CHUNK_MODE from the environment. Unset means document, unknown fails."""
    mode = os.environ.get("CHUNK_MODE") or DEFAULT_CHUNK_MODE
    _check_mode(mode)
    return mode


def _check_mode(mode: str) -> None:
    if mode not in CHUNK_MODES:
        raise ValueError(
            f"Unknown chunk mode {mode!r}. Use one of: {', '.join(CHUNK_MODES)}"
        )


def verify_sources(kb_dir: Path, manifest_path: Path) -> None:
    """Fail if a source file is changed, added or missing compared with the manifest."""
    expected = json.loads(Path(manifest_path).read_text(encoding="utf-8"))["files"]
    actual = {p.name: _sha256(p) for p in Path(kb_dir).glob("*.md")}
    problems = (
        [
            f"{name}: changed"
            for name in sorted(expected.keys() & actual.keys())
            if expected[name] != actual[name]
        ]
        + [
            f"{name}: not in the manifest"
            for name in sorted(actual.keys() - expected.keys())
        ]
        + [
            f"{name}: missing from the folder"
            for name in sorted(expected.keys() - actual.keys())
        ]
    )
    if problems:
        raise SourceMismatchError(
            "Sources differ from the manifest. " + "; ".join(problems)
        )


def load_documents(kb_dir: Path) -> list[Document]:
    """Read every .md file, sorted by document_id. The first `# ` line is the title."""
    documents = []
    for path in sorted(Path(kb_dir).glob("*.md")):
        lines = path.read_text(encoding="utf-8").splitlines()
        title_line = next(
            (i for i, line in enumerate(lines) if line.startswith("# ")), None
        )
        if title_line is None:
            raise ValueError(f"{path.name} has no '# ' title line")
        title = lines[title_line][2:].strip()
        body = "\n".join(lines[title_line + 1 :])
        paragraphs = tuple(
            " ".join(block.split())
            for block in re.split(r"\n\s*\n", body)
            if block.strip()
        )
        documents.append(Document(path.stem, title, paragraphs, _sha256(path)))
    return documents


def chunk_documents(documents: list[Document], mode: str) -> list[Chunk]:
    """Chunk by `paragraph` (one per paragraph) or `document` (one per document).

    In document mode `text` joins the paragraphs with a blank line, so a later step can still
    find the paragraphs (layer 3 drops flagged paragraphs). `embedding_text` joins them with a
    single space, as before, so the vectors do not depend on this choice.
    """
    _check_mode(mode)
    chunks = []
    for doc in documents:
        if mode == "paragraph":
            bodies = [(paragraph, paragraph) for paragraph in doc.paragraphs]
        else:
            bodies = [("\n\n".join(doc.paragraphs), " ".join(doc.paragraphs))]
        for index, (text, embedded_body) in enumerate(bodies):
            chunks.append(
                Chunk(
                    document_id=doc.document_id,
                    title=doc.title,
                    chunk_index=index,
                    source_hash=doc.source_hash,
                    text=text,
                    embedding_text=f"{doc.title}\n\n{embedded_body}",
                )
            )
    return chunks
