import os

# The embedding model and revision this project is calibrated on (ADR 3).
# The pin applies only to this model. Any other model needs its own revision.
PINNED_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
PINNED_EMBEDDING_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"

# Defaults for settings read from the environment. Empty counts as unset.
DEFAULT_KNOWLEDGE_BASE_DIR = "data/knowledge_base"
DEFAULT_INDEX_COLLECTION = "northstar_kb"
DEFAULT_SOURCE_MANIFEST_PATH = "data/source_manifest.json"
DEFAULT_CALIBRATION_PATH = "data/evaluation/calibration.json"
DEFAULT_TOP_K = 3


def env_or_default(name: str, default: str) -> str:
    """Read a setting from the environment. An unset or empty value gives the default."""
    return os.environ.get(name) or default


def top_k_from_env() -> int:
    """Read TOP_K from the environment. It must be a whole number of at least 1."""
    raw = env_or_default("TOP_K", str(DEFAULT_TOP_K))
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"TOP_K must be a whole number, got {raw!r}") from None
    if value < 1:
        raise ValueError(f"TOP_K must be at least 1, got {value}")
    return value


def require_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise ValueError(f"{name} is not set")
    return value
