"""Build the Qdrant collection (one point per chunk) and read its configuration back."""

import os
import uuid
from dataclasses import dataclass

from qdrant_client import QdrantClient, models

from northstar_rag.ingestion import Chunk

# Fixed namespace, so a chunk always gets the same point id.
_ID_NAMESPACE = uuid.UUID("6f1d3a52-0c0e-4a7b-9d57-2f3b5c0a8e11")


@dataclass(frozen=True)
class BuiltIndex:
    """A built collection and the client that holds it."""

    client: QdrantClient
    collection_name: str

    def close(self) -> None:
        """Close the client so an on-disk storage folder can be opened again."""
        self.client.close()


def point_id(document_id: str, chunk_index: int) -> str:
    """Stable id derived from the chunk key (document_id, chunk_index)."""
    return str(uuid.uuid5(_ID_NAMESPACE, f"{document_id}:{chunk_index}"))


def _open_client(persist: bool = True) -> QdrantClient:
    """In-memory by default. VECTOR_STORAGE_PATH keeps it on disk. Local mode only.

    With persist=False the storage path is ignored, so several collections can be built.
    """
    path = os.environ.get("VECTOR_STORAGE_PATH") if persist else None
    return QdrantClient(path=path) if path else QdrantClient(":memory:")


def build_index(
    chunks: list[Chunk],
    model,
    *,
    collection_name: str,
    embedding_model: str,
    embedding_revision: str,
    chunk_mode: str,
    persist: bool = True,
) -> BuiltIndex:
    """Embed each chunk's embedding_text and store one point per chunk."""
    if not chunks:
        raise ValueError("No chunks to index")
    client = _open_client(persist)
    if client.collection_exists(collection_name):
        client.delete_collection(collection_name)
    client.create_collection(
        collection_name,
        vectors_config=models.VectorParams(
            size=model.get_sentence_embedding_dimension(),
            distance=models.Distance.COSINE,
        ),
        metadata={
            "chunk_mode": chunk_mode,
            "embedding_model": embedding_model,
            "embedding_revision": embedding_revision,
        },
    )
    vectors = model.encode(
        [c.embedding_text for c in chunks], normalize_embeddings=True
    )
    client.upsert(
        collection_name,
        points=[
            models.PointStruct(
                id=point_id(chunk.document_id, chunk.chunk_index),
                vector=vector.tolist(),
                payload={
                    "document_id": chunk.document_id,
                    "title": chunk.title,
                    "chunk_index": chunk.chunk_index,
                    "source_hash": chunk.source_hash,
                    "text": chunk.text,
                },
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ],
    )
    return BuiltIndex(client, collection_name)


def read_config(client: QdrantClient, collection_name: str) -> dict:
    """Read the index configuration back from the collection itself."""
    config = client.get_collection(collection_name).config
    vectors = config.params.vectors
    return {
        **(config.metadata or {}),
        "collection_name": collection_name,
        "vector_size": vectors.size,
        "distance": vectors.distance.value.lower(),
    }


def point_ids(client: QdrantClient, collection_name: str) -> list[str]:
    """All point ids in the collection, sorted."""
    count = client.count(collection_name).count
    points, _ = client.scroll(collection_name, limit=max(count, 1))
    return sorted(str(point.id) for point in points)
