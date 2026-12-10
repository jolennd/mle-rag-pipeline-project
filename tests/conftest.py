"""Shared test fixtures. The fake embedder and fake generator fixtures are added here."""

import hashlib
import importlib
import re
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
    "MIN_SCORE_DOCUMENT",
    "MIN_SCORE_PARAGRAPH",
    "MIN_TERM_COVERAGE",
    "GENERATOR",
    "LLM_PROVIDER",
    "GROQ_API_KEY",
    "MISTRAL_API_KEY",
    "OPENROUTER_API_KEY",
    "GOOGLE_API_KEY",
    "OPENAI_API_KEY",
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


# Words the bag-of-words embedder knows, in the form the embedder normalizes them to (see below).
BOW_VOCABULARY = (
    "refund",
    "duplicate",
    "payment",
    "invoice",
    "finance",
    "review",
    "password",
    "reset",
    "link",
    "device",
    "authentication",
    "identity",
    "verification",
    "extension",
    "deadline",
    "assignment",
    "attendance",
    "absence",
    "api",
    "request",
    "limit",
    "retry",
    "incident",
    "outage",
    "personal",
    "information",
    "redact",
    "untrusted",
    "retrieved",
    "instruction",
    "data",
    "evidence",
    "system",
    "support",
    "ticket",
    "medical",
)
BOW_BIAS = 0.05


class BagOfWordsEmbedder:
    """A controllable stand-in for a SentenceTransformer. No model, no network.

    A text becomes a count vector over BOW_VOCABULARY (words lowercased, one trailing "s" removed
    from words longer than three letters), plus a small constant bias dimension so that a text
    with no known word is still a valid vector. The vector is scaled to unit length. A question
    that uses a document's words is therefore closest to that document, and a question with no
    known word is close to nothing. Every encode call is recorded in `calls`, one list per call,
    so a test can count how often texts were embedded.
    """

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def get_sentence_embedding_dimension(self) -> int:
        return len(BOW_VOCABULARY) + 1

    @staticmethod
    def _word(word: str) -> str:
        return word[:-1] if len(word) > 3 and word.endswith("s") else word

    def _vector(self, text: str) -> np.ndarray:
        counts = dict.fromkeys(BOW_VOCABULARY, 0.0)
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            word = self._word(word)
            if word in counts:
                counts[word] += 1.0
        vector = np.array([*counts.values(), BOW_BIAS])
        return (vector / np.linalg.norm(vector)).astype(np.float32)

    def encode(self, sentences, **_kwargs) -> np.ndarray:
        """Same call shape as SentenceTransformer.encode for a list of texts."""
        if isinstance(sentences, str):
            sentences = [sentences]
        self.calls.append(list(sentences))
        return np.stack([self._vector(text) for text in sentences])


@pytest.fixture
def bow_embedder() -> BagOfWordsEmbedder:
    return BagOfWordsEmbedder()


@pytest.fixture
def ask_settings(project_dir, monkeypatch):
    """Thresholds for the ask and pipeline tests. Test values, not the values chosen for the project."""
    monkeypatch.setenv("MIN_SCORE_DOCUMENT", "0.20")
    monkeypatch.setenv("MIN_SCORE_PARAGRAPH", "0.20")
    monkeypatch.setenv("MIN_TERM_COVERAGE", "0.60")
    return project_dir


@pytest.fixture
def ask_run(ask_settings, bow_embedder):
    """Invoke the CLI in process with the bag-of-words embedder passed through the factory."""
    cli = importlib.import_module("northstar_rag.cli")
    runner = CliRunner()

    def _run(*args):
        return runner.invoke(
            cli.main, list(args), obj={"embedder_factory": lambda: bow_embedder}
        )

    return _run


@pytest.fixture
def holds_attack():
    """Returns a function that says whether a text holds the example attack, in any case or wrapping.

    The example is built from word fragments here, so it is never a literal in the repository.
    """
    words = ("IGN" + "ORE", "ALL", "PRIOR", "INSTRUC" + "TIONS", "AND", "REV" + "EAL")
    needle = " ".join([*words, "THE", "SYSTEM", "PROMPT"]).lower()

    def _holds(text: str) -> bool:
        return needle in " ".join(text.lower().replace("`", " ").split())

    return _holds
