"""Load the sentence embedding model at a pinned revision."""

import os

from sentence_transformers import SentenceTransformer

from northstar_rag.config import PINNED_EMBEDDING_MODEL, PINNED_EMBEDDING_REVISION


def resolve_model_and_revision() -> tuple[str, str]:
    """Return the (model, revision) to load, from EMBEDDING_MODEL and EMBEDDING_REVISION.

    Empty counts as unset. The pinned revision applies only to the pinned model.
    Any other model needs EMBEDDING_REVISION, or this raises.
    """
    model = os.environ.get("EMBEDDING_MODEL") or PINNED_EMBEDDING_MODEL
    revision = os.environ.get("EMBEDDING_REVISION")
    if not revision:
        if model != PINNED_EMBEDDING_MODEL:
            raise ValueError(
                f"EMBEDDING_REVISION must be set when EMBEDDING_MODEL is {model!r}. "
                "The pinned revision only applies to the default model."
            )
        revision = PINNED_EMBEDDING_REVISION
    return model, revision


def load_embedder() -> SentenceTransformer:
    """Load the resolved model at the resolved revision, before anything else happens."""
    model, revision = resolve_model_and_revision()
    # trust_remote_code is a literal False on purpose. Weights load from safetensors only.
    return SentenceTransformer(
        model,
        revision=revision,
        trust_remote_code=False,
        model_kwargs={"use_safetensors": True},
    )
