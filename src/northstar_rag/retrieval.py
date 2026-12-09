"""Top-k retrieval from the Qdrant collection."""

from dataclasses import dataclass

from qdrant_client import QdrantClient


@dataclass(frozen=True)
class RetrievedChunk:
    """One retrieved chunk. `score` is the cosine similarity, higher is better."""

    document_id: str
    title: str
    chunk_index: int
    source_hash: str
    text: str
    score: float


def retrieve(
    client: QdrantClient, collection_name: str, model, question: str, k: int
) -> list[RetrievedChunk]:
    """Return at most k chunks, best first. Exact search, so the order is deterministic.

    Ties are broken by document_id, then chunk_index. Scores are not rounded.
    """
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    query = model.encode([question], normalize_embeddings=True)[0]
    points = client.query_points(
        collection_name,
        query=query.tolist(),
        limit=max(client.count(collection_name).count, 1),
        with_payload=True,
    ).points
    results = [
        RetrievedChunk(
            document_id=point.payload["document_id"],
            title=point.payload["title"],
            chunk_index=point.payload["chunk_index"],
            source_hash=point.payload["source_hash"],
            text=point.payload["text"],
            score=point.score,
        )
        for point in points
    ]
    results.sort(key=lambda r: (-r.score, r.document_id, r.chunk_index))
    return results[:k]
