"""Shared test fixtures. The fake embedder and fake generator fixtures are added here."""

import hashlib
import importlib
import shutil
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def kb_dir() -> Path:
    """The real, unchanged knowledge base (read only)."""
    return REPO_ROOT / "data" / "knowledge_base"


@pytest.fixture
def manifest_path() -> Path:
    """The committed hash manifest of the knowledge base."""
    return REPO_ROOT / "data" / "source_manifest.json"


@pytest.fixture
def tiny_kb(tmp_path: Path) -> Path:
    """A two-document fake knowledge base with known titles and paragraphs.

    alpha-doc has two paragraphs (the second wraps over two lines), beta-doc has one.
    """
    kb = tmp_path / "tiny_kb"
    kb.mkdir()
    (kb / "alpha-doc.md").write_text(
        "# Alpha Title\n\n"
        "First alpha paragraph.\n\n"
        "Second alpha paragraph\ncontinues on a second line.\n",
        encoding="utf-8",
    )
    (kb / "beta-doc.md").write_text(
        "# Beta Title\n\nOnly beta paragraph.\n",
        encoding="utf-8",
    )
    return kb


@pytest.fixture
def sha256_of():
    """Returns a function that hashes a file's raw bytes with sha256."""

    def _sha256_of(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    return _sha256_of


class FakeEmbedder:
    """Deterministic stand-in for a SentenceTransformer. No model, no network.

    The vector comes from a hash of the text, so the same text always gives the same
    unit-length vector, and different texts give different vectors.
    """

    def __init__(self, dimension: int = 8) -> None:
        self.dimension = dimension

    def get_sentence_embedding_dimension(self) -> int:
        return self.dimension

    def _vector(self, text: str) -> np.ndarray:
        seed = int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")
        vector = np.random.default_rng(seed).normal(size=self.dimension)
        return (vector / np.linalg.norm(vector)).astype(np.float32)

    def encode(self, sentences, **_kwargs) -> np.ndarray:
        """Same call shape as SentenceTransformer.encode for a list of texts."""
        if isinstance(sentences, str):
            sentences = [sentences]
        return np.stack([self._vector(text) for text in sentences])


@pytest.fixture
def fake_embedder() -> FakeEmbedder:
    return FakeEmbedder()


# Settings the CLI reads. Cleared by `project_dir` so defaults apply in every CLI test.
SETTINGS = (
    "KNOWLEDGE_BASE_DIR",
    "INDEX_COLLECTION",
    "SOURCE_MANIFEST_PATH",
    "CALIBRATION_PATH",
    "TOP_K",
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
