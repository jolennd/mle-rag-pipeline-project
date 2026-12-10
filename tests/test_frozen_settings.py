"""Milestone 2, batch 10a: the frozen abstention settings (R23, R32).

Contract these tests fix:
- config/frozen_settings.json (JSON object) holds:
    "min_score": {"document": 0.631, "paragraph": 0.686}
    "min_term_coverage": 0.5
    "chunk_modes": ["document", "paragraph"]
    "embedding_model", "embedding_revision": the pinned pair from config.py
    "calibration_case_ids", "probe_case_ids": the ids in calibration.json and probe.json, in
      file order (the sets the values were chosen on)
  It holds no key, token, secret or password, neither as a name nor in a value.
- northstar_rag/frozen.py: load_frozen_settings(path) -> dict, and settings_hash(settings) ->
  sha256 hex of the canonical json (sort_keys, separators (",", ":"), ensure_ascii). The hash
  does not depend on key order and changes when any value changes.
- reports/frozen-calibration.json holds "settings_hash", the hash of config/frozen_settings.json.
  The test fails when they differ, so a settings change without a new calibration record is caught.
- pipeline.settings_from_env reads min score and min coverage for the chunk mode from the frozen
  file when FROZEN_SETTINGS_PATH is set (non-empty). The MIN_SCORE_* and MIN_TERM_COVERAGE
  variables are then ignored and need not be set. When it is unset the environment values are
  used as before, so calibration runs still work. A missing or malformed file raises ValueError.
- .env.example holds the frozen values for MIN_SCORE_DOCUMENT, MIN_SCORE_PARAGRAPH and
  MIN_TERM_COVERAGE, and lists FROZEN_SETTINGS_PATH.

No model, no network. The final question file is never named or read here.
"""

import copy
import hashlib
import importlib
import json
import re
from pathlib import Path

import pytest

from northstar_rag import config, pipeline
from northstar_rag.calibration import load_cases

REPO_ROOT = Path(__file__).resolve().parent.parent
FROZEN_PATH = REPO_ROOT / "config" / "frozen_settings.json"
RESULTS_PATH = REPO_ROOT / "reports" / "frozen-calibration.json"
ENV_EXAMPLE = REPO_ROOT / ".env.example"
CALIBRATION_PATH = REPO_ROOT / "data" / "evaluation" / "calibration.json"
PROBE_PATH = REPO_ROOT / "data" / "evaluation" / "probe.json"

FORBIDDEN_WORDS = ("key", "token", "secret", "password", "bearer", "credential")
KEY_SHAPES = (
    re.compile(r"sk-[A-Za-z0-9_-]{16,}"),
    re.compile(r"gsk_[A-Za-z0-9]{10,}"),
    re.compile(r"AIza[0-9A-Za-z_-]{20,}"),
    re.compile(r"[A-Za-z0-9+/_-]{40,}={0,2}"),
)


@pytest.fixture
def frozen():
    return importlib.import_module("northstar_rag.frozen")


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _strings(node):
    """Every key and every string value in a JSON structure."""
    if isinstance(node, dict):
        for key, value in node.items():
            yield key
            yield from _strings(value)
    elif isinstance(node, list):
        for item in node:
            yield from _strings(item)
    elif isinstance(node, str):
        yield node


def _mutations(node, path=()):
    """Yield (path, copy of node with exactly one leaf changed)."""
    if isinstance(node, dict):
        for key in node:
            for sub_path, sub in _mutations(node[key], (*path, key)):
                clone = copy.deepcopy(node)
                clone[key] = sub
                yield sub_path, clone
    elif isinstance(node, list):
        yield path + ("append",), [*node, "extra"]
        for index in range(len(node)):
            for sub_path, sub in _mutations(node[index], (*path, index)):
                clone = copy.deepcopy(node)
                clone[index] = sub
                yield sub_path, clone
    elif isinstance(node, bool):
        yield path, not node
    elif isinstance(node, int | float):
        yield path, node + 0.001
    else:
        yield path, f"{node}x"


# R32: the frozen file


def test_frozen_settings_hold_the_chosen_values():
    data = _load(FROZEN_PATH)
    assert data["min_score"] == {"document": 0.631, "paragraph": 0.686}
    assert data["min_term_coverage"] == 0.5
    assert sorted(data["chunk_modes"]) == ["document", "paragraph"]
    assert data["embedding_model"] == config.PINNED_EMBEDDING_MODEL
    assert data["embedding_revision"] == config.PINNED_EMBEDDING_REVISION
    assert data["calibration_case_ids"] == [
        case.id for case in load_cases(CALIBRATION_PATH)
    ]
    assert data["probe_case_ids"] == [case.id for case in load_cases(PROBE_PATH)]


def _key_like_problems(data) -> list[str]:
    """Words and shapes that look like a key. Only the exact pinned revision skips the long shape."""
    problems = []
    for text in _strings(data):
        lowered = text.lower()
        problems.extend(
            f"word {word!r} in {text!r}" for word in FORBIDDEN_WORDS if word in lowered
        )
        for shape in KEY_SHAPES:
            if shape.pattern.endswith("{40,}={0,2}") and (
                text == config.PINNED_EMBEDDING_REVISION
            ):
                continue
            if shape.search(text):
                problems.append(f"key-like string {text!r}")
    return problems


def test_frozen_settings_hold_no_key_like_strings():
    assert _key_like_problems(_load(FROZEN_PATH)) == []


def test_the_revision_exemption_is_exact():
    data = _load(FROZEN_PATH)
    assert len(config.PINNED_EMBEDDING_REVISION) == 40
    other = copy.deepcopy(data)
    other["embedding_revision"] = "a" * 40
    assert _key_like_problems(other) != []
    longer = copy.deepcopy(data)
    longer["embedding_revision"] = config.PINNED_EMBEDDING_REVISION + "0"
    assert _key_like_problems(longer) != []
    elsewhere = copy.deepcopy(data)
    elsewhere["note"] = config.PINNED_EMBEDDING_REVISION[:-1] + "0"
    assert _key_like_problems(elsewhere) != []


# R23: the hash


def test_settings_hash_is_stable_and_canonical(frozen):
    data = _load(FROZEN_PATH)
    expected = hashlib.sha256(
        json.dumps(
            data, sort_keys=True, separators=(",", ":"), ensure_ascii=True
        ).encode("utf-8")
    ).hexdigest()
    assert frozen.settings_hash(data) == expected
    assert frozen.settings_hash(data) == frozen.settings_hash(copy.deepcopy(data))
    reordered = dict(reversed(list(data.items())))
    assert frozen.settings_hash(reordered) == expected
    assert frozen.load_frozen_settings(FROZEN_PATH) == data


def test_settings_hash_changes_when_any_value_changes(frozen):
    data = _load(FROZEN_PATH)
    base = frozen.settings_hash(data)
    seen = 0
    for path, changed in _mutations(data):
        assert changed != data, path
        assert frozen.settings_hash(changed) != base, f"unchanged hash for {path}"
        seen += 1
    assert seen >= 15


def test_stored_calibration_results_hash_matches_the_frozen_settings(frozen):
    stored = _load(RESULTS_PATH)["settings_hash"]
    assert re.fullmatch(r"[0-9a-f]{64}", stored)
    assert stored == frozen.settings_hash(_load(FROZEN_PATH))


# R32: the loader


def _set_env(monkeypatch, **values):
    for name in (
        "FROZEN_SETTINGS_PATH",
        "MIN_SCORE_DOCUMENT",
        "MIN_SCORE_PARAGRAPH",
        "MIN_TERM_COVERAGE",
        "CHUNK_MODE",
        "TOP_K",
    ):
        monkeypatch.delenv(name, raising=False)
    for name, value in values.items():
        monkeypatch.setenv(name, value)


@pytest.mark.parametrize(
    ("mode", "expected"), [("document", 0.631), ("paragraph", 0.686)]
)
def test_frozen_values_are_used_when_the_file_is_selected(monkeypatch, mode, expected):
    _set_env(
        monkeypatch,
        CHUNK_MODE=mode,
        FROZEN_SETTINGS_PATH=str(FROZEN_PATH),
        MIN_SCORE_DOCUMENT="0.11",
        MIN_SCORE_PARAGRAPH="0.12",
        MIN_TERM_COVERAGE="0.9",
    )
    settings = pipeline.settings_from_env()
    assert settings.chunk_mode == mode
    assert settings.min_score == pytest.approx(expected)
    assert settings.min_coverage == pytest.approx(0.5)


def test_frozen_file_needs_no_threshold_variables(monkeypatch):
    _set_env(monkeypatch, CHUNK_MODE="document", FROZEN_SETTINGS_PATH=str(FROZEN_PATH))
    settings = pipeline.settings_from_env()
    assert settings.min_score == pytest.approx(0.631)


def test_environment_values_still_work_without_the_frozen_file(monkeypatch):
    _set_env(
        monkeypatch,
        CHUNK_MODE="document",
        MIN_SCORE_DOCUMENT="0.11",
        MIN_SCORE_PARAGRAPH="0.12",
        MIN_TERM_COVERAGE="0.9",
        FROZEN_SETTINGS_PATH="",
    )
    settings = pipeline.settings_from_env()
    assert settings.min_score == pytest.approx(0.11)
    assert settings.min_coverage == pytest.approx(0.9)


def test_a_missing_or_malformed_frozen_file_raises(monkeypatch, tmp_path):
    _set_env(monkeypatch, CHUNK_MODE="document")
    monkeypatch.setenv("FROZEN_SETTINGS_PATH", str(tmp_path / "absent.json"))
    with pytest.raises(ValueError, match="absent.json"):
        pipeline.settings_from_env()
    broken = tmp_path / "broken.json"
    broken.write_text('{"min_score": {"document": 0.5}}', encoding="utf-8")
    monkeypatch.setenv("FROZEN_SETTINGS_PATH", str(broken))
    with pytest.raises(ValueError, match="broken.json"):
        pipeline.settings_from_env()


# R32: .env.example


def _env_example_values() -> dict[str, str]:
    values = {}
    for line in ENV_EXAMPLE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            name, _, value = line.partition("=")
            values[name.strip()] = value.strip()
    return values


def test_env_example_placeholders_match_the_frozen_values():
    values = _env_example_values()
    data = _load(FROZEN_PATH)
    assert float(values["MIN_SCORE_DOCUMENT"]) == data["min_score"]["document"]
    assert float(values["MIN_SCORE_PARAGRAPH"]) == data["min_score"]["paragraph"]
    assert float(values["MIN_TERM_COVERAGE"]) == data["min_term_coverage"]
    assert "FROZEN_SETTINGS_PATH" in values
