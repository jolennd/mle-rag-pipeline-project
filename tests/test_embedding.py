"""Milestone 1, batch 2a: how the embedder is loaded (R10, R11, R12).

Contract these tests fix for src/northstar_rag/embedding.py (proposed names):
- a module-level name `SentenceTransformer` (imported from sentence_transformers), so a
  test can replace it with a stub
- resolve_model_and_revision() -> (model, revision), the pair load_embedder() uses.
  It applies the same rule and raises the same ValueError.
- load_embedder() -> calls SentenceTransformer(model_name, revision=..., trust_remote_code=False,
  model_kwargs={"use_safetensors": True}). The model name comes from EMBEDDING_MODEL and the
  revision from EMBEDDING_REVISION. When they are unset the pinned MiniLM defaults apply.
  load_embedder() takes no trust_remote_code parameter.

Rule: the pinned revision applies only to the pinned default model. An unset or empty
EMBEDDING_REVISION means the pin for the default model. For any other EMBEDDING_MODEL the
revision must be set, otherwise load_embedder() raises ValueError naming EMBEDDING_REVISION.

The stub records its arguments. No model is downloaded or loaded.
"""

import importlib
import inspect
from typing import ClassVar

import pytest

PINNED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
PINNED_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


class StubSentenceTransformer:
    """Records how it was constructed. Never loads weights."""

    calls: ClassVar[list[tuple[tuple, dict]]] = []

    def __init__(self, *args, **kwargs):
        type(self).calls.append((args, kwargs))


@pytest.fixture
def embedding(monkeypatch):
    """The embedding module with the sentence-transformers call replaced by a stub."""
    for name in ("EMBEDDING_MODEL", "EMBEDDING_REVISION", "TRUST_REMOTE_CODE"):
        monkeypatch.delenv(name, raising=False)
    module = importlib.import_module("northstar_rag.embedding")
    StubSentenceTransformer.calls = []
    monkeypatch.setattr(module, "SentenceTransformer", StubSentenceTransformer)
    return module


def _only_call():
    assert len(StubSentenceTransformer.calls) == 1
    args, kwargs = StubSentenceTransformer.calls[0]
    name = args[0] if args else kwargs.get("model_name_or_path")
    return name, kwargs


# R10
def test_embedder_loaded_with_pinned_revision(embedding, monkeypatch):
    embedding.load_embedder()
    name, kwargs = _only_call()
    assert name == PINNED_MODEL
    assert kwargs["revision"] == PINNED_REVISION

    # The environment can choose another model and revision. A revision is always passed.
    StubSentenceTransformer.calls = []
    monkeypatch.setenv("EMBEDDING_MODEL", "other/model")
    monkeypatch.setenv("EMBEDDING_REVISION", "abc123")
    embedding.load_embedder()
    name, kwargs = _only_call()
    assert name == "other/model"
    assert kwargs["revision"] == "abc123"


# R11
def test_trust_remote_code_never_enabled(embedding, monkeypatch):
    embedding.load_embedder()
    _, kwargs = _only_call()
    assert kwargs["trust_remote_code"] is False

    # No environment setting and no parameter can turn it on.
    StubSentenceTransformer.calls = []
    monkeypatch.setenv("TRUST_REMOTE_CODE", "true")
    embedding.load_embedder()
    _, kwargs = _only_call()
    assert kwargs["trust_remote_code"] is False
    assert (
        "trust_remote_code" not in inspect.signature(embedding.load_embedder).parameters
    )


# R12
def test_loads_safetensors_weights(embedding):
    embedding.load_embedder()
    _, kwargs = _only_call()
    assert kwargs["model_kwargs"]["use_safetensors"] is True


def test_empty_revision_uses_pin_for_default_model(embedding, monkeypatch):
    # Empty string behaves like unset: the default model gets the pinned revision.
    monkeypatch.setenv("EMBEDDING_REVISION", "")
    embedding.load_embedder()
    name, kwargs = _only_call()
    assert name == PINNED_MODEL
    assert kwargs["revision"] == PINNED_REVISION

    # The same holds when the default model is named explicitly.
    StubSentenceTransformer.calls = []
    monkeypatch.setenv("EMBEDDING_MODEL", PINNED_MODEL)
    embedding.load_embedder()
    name, kwargs = _only_call()
    assert name == PINNED_MODEL
    assert kwargs["revision"] == PINNED_REVISION


@pytest.mark.parametrize("revision", [None, ""], ids=["unset", "empty"])
def test_custom_model_without_revision_fails(embedding, monkeypatch, revision):
    monkeypatch.setenv("EMBEDDING_MODEL", "other/model")
    if revision is not None:
        monkeypatch.setenv("EMBEDDING_REVISION", revision)
    with pytest.raises(ValueError, match="EMBEDDING_REVISION"):
        embedding.load_embedder()
    # It fails before anything is loaded.
    assert StubSentenceTransformer.calls == []


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({}, (PINNED_MODEL, PINNED_REVISION)),
        ({"EMBEDDING_REVISION": ""}, (PINNED_MODEL, PINNED_REVISION)),
        (
            {"EMBEDDING_MODEL": PINNED_MODEL, "EMBEDDING_REVISION": ""},
            (PINNED_MODEL, PINNED_REVISION),
        ),
        ({"EMBEDDING_REVISION": "abc123"}, (PINNED_MODEL, "abc123")),
        (
            {"EMBEDDING_MODEL": "other/model", "EMBEDDING_REVISION": "abc123"},
            ("other/model", "abc123"),
        ),
    ],
    ids=[
        "unset",
        "empty-revision",
        "pinned-model-empty-revision",
        "revision-override",
        "other-model",
    ],
)
def test_resolved_pair_matches_what_load_embedder_uses(
    embedding, monkeypatch, env, expected
):
    """resolve_model_and_revision returns exactly the (model, revision) that load_embedder passes on."""
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    assert embedding.resolve_model_and_revision() == expected

    embedding.load_embedder()
    name, kwargs = _only_call()
    assert (name, kwargs["revision"]) == expected


def test_resolver_rejects_custom_model_without_revision(embedding, monkeypatch):
    """The resolver raises the same ValueError as the loader for another model with no revision."""
    monkeypatch.setenv("EMBEDDING_MODEL", "other/model")
    with pytest.raises(ValueError, match="EMBEDDING_REVISION"):
        embedding.resolve_model_and_revision()
