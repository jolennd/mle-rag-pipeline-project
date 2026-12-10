"""The frozen abstention settings: one JSON file, one hash.

`config/frozen_settings.json` holds the settings chosen on the calibration and probe sets
(ADR 5): a minimum top-1 score per chunk mode, the minimum term coverage, the chunk modes,
the embedding model and revision, and the case ids they were chosen on. `settings_hash` is
the sha256 of the canonical JSON (sorted keys, no spaces, ASCII). The stored calibration
record keeps that hash, so a change to the settings without a new record is caught by a test.

Every error is a ValueError that names the file.
"""

import hashlib
import json
import math
from pathlib import Path

REQUIRED_KEYS = (
    "min_score",
    "min_term_coverage",
    "chunk_modes",
    "embedding_model",
    "embedding_revision",
    "calibration_case_ids",
    "probe_case_ids",
)


def settings_hash(settings: dict) -> str:
    """sha256 (hex) of the canonical JSON of the settings. Key order does not matter."""
    canonical = json.dumps(
        settings, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _number(path: Path, name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(  # noqa: TRY004 - every error in this module is a ValueError
            f"{path}: {name} must be a number, got {value!r}"
        )
    if not math.isfinite(value):
        raise ValueError(f"{path}: {name} must be a finite number, got {value!r}")
    return float(value)


def load_frozen_settings(path: Path) -> dict:
    """Read and check the frozen settings file."""
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"Frozen settings file not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{path} is not valid JSON: {error}") from error
    if not isinstance(data, dict):
        raise ValueError(  # noqa: TRY004 - every error in this module is a ValueError
            f"{path} must hold a JSON object"
        )
    missing = [key for key in REQUIRED_KEYS if key not in data]
    if missing:
        raise ValueError(f"{path}: missing {', '.join(missing)}")
    modes = data["chunk_modes"]
    if not isinstance(modes, list) or not modes:
        raise ValueError(f"{path}: chunk_modes must be a non-empty list")
    scores = data["min_score"]
    if not isinstance(scores, dict) or set(scores) != set(modes):
        raise ValueError(f"{path}: min_score needs one value for each of {modes}")
    for mode, value in scores.items():
        _number(path, f"min_score.{mode}", value)
    coverage = _number(path, "min_term_coverage", data["min_term_coverage"])
    if not 0.0 <= coverage <= 1.0:
        raise ValueError(f"{path}: min_term_coverage must be between 0 and 1")
    return data


def abstention_settings(path: Path, mode: str) -> tuple[float, float]:
    """Return (min_score, min_coverage) for a chunk mode from the frozen file."""
    data = load_frozen_settings(path)
    if mode not in data["min_score"]:
        raise ValueError(
            f"{path}: no min_score for chunk mode {mode!r}, "
            f"expected one of {sorted(data['min_score'])}"
        )
    return float(data["min_score"][mode]), float(data["min_term_coverage"])
