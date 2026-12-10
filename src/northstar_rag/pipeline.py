"""The shared path from a question to an answer. No click: the CLI and the evaluation use it.

`Pipeline.build` verifies the sources, chunks the documents and builds the index once, and keeps
the open client, the embedder and the generator. `Pipeline.ask` retrieves the top-k chunks and
calls `generation.answer_question`, so every question takes the same path. `close` closes the
client so an on-disk store can be opened again. A Pipeline is a context manager.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Self

from northstar_rag import config, frozen, generation, index, ingestion, retrieval


@dataclass(frozen=True)
class PipelineSettings:
    """The settings that decide an answer. All of them come from the environment."""

    chunk_mode: str
    top_k: int
    min_score: float
    min_coverage: float


def settings_from_env() -> PipelineSettings:
    """Read the chunk mode, TOP_K and the thresholds for that mode.

    When FROZEN_SETTINGS_PATH is set, the thresholds come from that file and the
    MIN_SCORE_* and MIN_TERM_COVERAGE variables are not read. Otherwise they come from the
    environment, and a missing one raises.
    """
    chunk_mode = ingestion.chunk_mode_from_env()
    top_k = config.top_k_from_env()
    frozen_path = config.frozen_settings_path_from_env()
    if frozen_path is not None:
        min_score, min_coverage = frozen.abstention_settings(frozen_path, chunk_mode)
    else:
        min_score, min_coverage = config.abstention_settings_from_env(chunk_mode)
    return PipelineSettings(chunk_mode, top_k, min_score, min_coverage)


class Pipeline:
    """An index built once, an embedder and a generator, answering many questions."""

    def __init__(
        self,
        built: index.BuiltIndex,
        embedder,
        settings: PipelineSettings,
        generator: generation.Generator,
    ) -> None:
        self._built = built
        self.client = built.client
        self.collection_name = built.collection_name
        self.embedder = embedder
        self.settings = settings
        self.generator = generator

    @classmethod
    def build(
        cls,
        settings: PipelineSettings,
        embedder,
        *,
        kb_dir: Path,
        manifest_path: Path,
        collection_name: str,
        embedding_model: str,
        embedding_revision: str,
        generator: generation.Generator,
    ) -> Self:
        """Verify the sources, chunk them and build the index (VECTOR_STORAGE_PATH is honoured)."""
        ingestion.verify_sources(kb_dir, manifest_path)
        chunks = ingestion.chunk_documents(
            ingestion.load_documents(kb_dir), settings.chunk_mode
        )
        built = index.build_index(
            chunks,
            embedder,
            collection_name=collection_name,
            embedding_model=embedding_model,
            embedding_revision=embedding_revision,
            chunk_mode=settings.chunk_mode,
        )
        return cls(built, embedder, settings, generator)

    def ask(self, question: str) -> generation.Answer:
        """Retrieve the top-k chunks and answer, or abstain."""
        if not question.strip():
            raise ValueError("The question must not be empty")
        chunks = retrieval.retrieve(
            self.client,
            self.collection_name,
            self.embedder,
            question,
            self.settings.top_k,
        )
        return generation.answer_question(
            question,
            chunks,
            generator=self.generator,
            min_score=self.settings.min_score,
            min_coverage=self.settings.min_coverage,
        )

    def close(self) -> None:
        """Close the client so an on-disk storage folder can be opened again."""
        self._built.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()
