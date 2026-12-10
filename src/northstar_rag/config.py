import math
import os
from pathlib import Path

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
DEFAULT_FROZEN_SETTINGS_PATH = "config/frozen_settings.json"
DEFAULT_FROZEN_RECORD_PATH = "reports/frozen-calibration.json"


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


def frozen_settings_path_from_env() -> Path | None:
    """The file chosen by FROZEN_SETTINGS_PATH, or None when it is unset or empty."""
    raw = os.environ.get("FROZEN_SETTINGS_PATH")
    return Path(raw) if raw else None


def frozen_record_path_from_env() -> Path:
    """The stored calibration record that holds the settings hash."""
    return Path(env_or_default("FROZEN_RECORD_PATH", DEFAULT_FROZEN_RECORD_PATH))


def require_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise ValueError(f"{name} is not set")
    return value


# One minimum top-1 score per chunk mode (ADR 5). Every value comes from the environment.
MIN_SCORE_VARIABLES = {
    "document": "MIN_SCORE_DOCUMENT",
    "paragraph": "MIN_SCORE_PARAGRAPH",
}
MIN_COVERAGE_VARIABLE = "MIN_TERM_COVERAGE"


def _float_from_env(name: str) -> float:
    """Read a required finite float. Unset, empty or unparsable raises and names the variable."""
    raw = require_env(name)
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"{name} must be a number, got {raw!r}") from None
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {raw!r}")
    return value


def abstention_settings_from_env(mode: str) -> tuple[float, float]:
    """Return (min_score, min_coverage) for a chunk mode, read from the environment.

    The min score is MIN_SCORE_DOCUMENT or MIN_SCORE_PARAGRAPH. The coverage is
    MIN_TERM_COVERAGE and must be between 0 and 1. There are no defaults.
    """
    if mode not in MIN_SCORE_VARIABLES:
        raise ValueError(
            f"unknown chunk mode {mode!r}, expected one of {sorted(MIN_SCORE_VARIABLES)}"
        )
    min_score = _float_from_env(MIN_SCORE_VARIABLES[mode])
    min_coverage = _float_from_env(MIN_COVERAGE_VARIABLE)
    if not 0.0 <= min_coverage <= 1.0:
        raise ValueError(
            f"{MIN_COVERAGE_VARIABLE} must be between 0 and 1, got {min_coverage}"
        )
    return min_score, min_coverage
