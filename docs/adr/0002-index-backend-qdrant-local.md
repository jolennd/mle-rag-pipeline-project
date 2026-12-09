# ADR 2: Index backend is Qdrant local mode
Status: accepted (2026-12-09)

Context: The brief accepts a local Qdrant collection or an in-process FAISS index. The corpus is small (22 chunks in paragraph mode). Every chunk must keep its `document_id`, title and chunk position so a citation can be built from a hit. `qdrant-client` is already a project dependency. No hosted vector service and no published ports are allowed.

Decision: Use Qdrant local mode through `qdrant-client`. The index lives in memory by default. An optional storage path is read from the environment (`VECTOR_STORAGE_PATH`, empty by default). Each chunk's metadata (`document_id`, `title`, `chunk_index`, `source_hash`) is stored as the payload with its vector. One command rebuilds the collection from the source documents. The index configuration (collection name, vector size 384, distance metric, chunking mode) is recorded and shown.

Alternatives: FAISS in process. It would need a separate metadata file kept in sync with the vector ids. It is a fine choice but adds that sync risk.

Consequences: No sidecar file. Rebuilding is cheap, so an in-memory index is safe. With the storage path set, the folder is derived data and is git-ignored. The index holds vectors of corpus text, which is non-sensitive here. A different backend later would change `retrieval.py` only.
