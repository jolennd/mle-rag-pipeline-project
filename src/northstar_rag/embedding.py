"""Load the sentence embedding model at a pinned revision."""

import os
from collections.abc import Iterator
from contextlib import contextmanager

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


# Switches that stop the Hugging Face libraries from using the network.
OFFLINE_FLAGS = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")


@contextmanager
def offline_mode() -> Iterator[None]:
    """Turn on offline mode for the libraries, then restore the previous environment.

    Used by `evaluate` only. A model that is not in the local cache then fails to load instead
    of being downloaded. Each variable goes back to its old value, or is removed if it was unset.
    """
    previous = {name: os.environ.get(name) for name in OFFLINE_FLAGS}
    for name in OFFLINE_FLAGS:
        os.environ[name] = "1"
    try:
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def load_embedder(*, offline: bool = False) -> SentenceTransformer:
    """Load the resolved model at the resolved revision, before anything else happens.

    With offline=True only the local cache is used (local_files_only), and nothing is downloaded.
    """
    model, revision = resolve_model_and_revision()
    extra = {"local_files_only": True} if offline else {}
    # trust_remote_code is a literal False on purpose. Weights load from safetensors only.
    return SentenceTransformer(
        model,
        revision=revision,
        trust_remote_code=False,
        model_kwargs={"use_safetensors": True},
        **extra,
    )
