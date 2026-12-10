# ADR 1: Project scope
Status: accepted

Accepted 2026-12-10 by the project owner. The scope held through the project.

Context: The project is a local RAG assistant for the Northstar support team. It indexes a small knowledge base, answers with citations, abstains when the evidence is missing or does not apply, and produces an evaluation report. The brief asks for no service, no schedule and no trained model, so the scope should say what is left out as clearly as what is built.

Decision:

In scope:
- Loading and chunking the Markdown knowledge base, with metadata per chunk.
- Embeddings with a pinned pretrained model and a local vector index (Qdrant local mode).
- Top-k retrieval, a layered abstention rule, and cited answers with citation checks.
- Handling of instructions embedded in retrieved text.
- A command-line interface, including one command that rebuilds the index.
- Evaluation on the calibration set and the final question set, and the evaluation report.
- Tests, with a fake embedder and a fake generator.

Out of scope:
- No database. The index is a vector collection, not a relational store.
- No scheduler or orchestration. One command rebuilds the index on demand.
- No trained model. The embedding model is pretrained and pinned.
- No web service or API. The interface is the command line.
- No deployment, container image or hosted service.
- No monitoring.

`stack.toml` already records `cli = "click"` and `later` for every other tool area, so it needs no change.

The existing CI workflow stays as it is. Removing the database and transform leftovers is a separate approval, and nothing is deleted before then. The proposed cleanup is:
- Delete `tests/integration/test_reference.py` and `tests/integration/test_transform_checks.py`.
- Delete the folder `tests/reference/`.
- Remove the `engine` fixture from `tests/conftest.py` and keep `tests/test_smoke.py`.
- Review the pytest markers (`reference`, `transform`, `dbserver`, `docker`, `deploy`, `data`, `behavioral`) in `pyproject.toml` and keep only those used.
- Review the Makefile: the `reference-record` and `upgrade-check` targets and the includes of `make/db.mk`, `make/transform.mk`, `make/orchestrate.mk` and `make/registry.mk`.

Consequences: Less to build and test. If the assistant later needs a service, a schedule or a database, a new ADR reopens that part of the scope. The cleanup stays an open row (R45) in the traceability table until approved.

Note 2026-12-10: the cleanup audit found every file, fixture, marker, Makefile target and include on the list already absent from this repository. The edits made were two stale comments, two unused marker declarations and two ignore lines.
