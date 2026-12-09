# ADR 3: Embedding model is all-MiniLM-L6-v2 at a pinned revision
Status: accepted (2026-12-09)

Context: The brief asks for the embedding model name and version. Scores from the model drive the abstention threshold, so the model must not change silently. The model runs on CPU and is already in the local Hugging Face cache. Tests must never download models.

Decision: Use `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions), revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, taken from the single snapshot in the local cache. Constraints, each with a named test in the traceability table:
1. The code always loads the model with this revision, and a test checks that the config passes it (R10).
2. Evaluation runs use offline mode, so a missing cache fails loudly (R13).
3. The README states that the first run downloads about 90 MB (R14).
4. `trust_remote_code` is never enabled (R11). The safetensors file is the one loaded (R12).
The `MIN_SCORE_DOCUMENT`, `MIN_SCORE_PARAGRAPH` and `MIN_TERM_COVERAGE` values and `TOP_K=3` in `.env.example` are placeholders chosen at the freeze commit, not chosen settings. Real values come only from the calibration set (ADR 5).

Alternatives: `all-mpnet-base-v2` (768 dimensions, slower, larger). A hosted embedding API (breaks local-first, would send corpus text to a provider). Both rejected.

Consequences: Reproducible scores. A different model needs a new revision, a new calibration and a new ADR. Tests use a small fake embedder, so they stay fast and offline. Known weakness: a small general model can score nearby but unsupported questions high, which the abstention rule must handle.
