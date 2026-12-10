"""Milestone 2, batch 7c: settings come from the environment (R28, R29).

R28 checks `.env.example` against the code. The environment variables the code reads are found by
scanning the source files in src/northstar_rag with the ast module, so a setting added later is
caught without editing this test. A name counts as read when it is
- the first string literal argument of os.getenv, os.environ.get, env.get, environ.get,
  env_or_default, require_env or _float_from_env,
- the key of os.environ[...], or
- a string in a module-level table or constant whose name ends in _VARIABLE or _VARIABLES
  (config.MIN_SCORE_VARIABLES, config.MIN_COVERAGE_VARIABLE, generation.PROVIDER_KEY_VARIABLES).
Names built at run time are found through those tables, so a new table must follow that naming.

R29 checks that changing a variable changes what the code returns, and that no numeric default
for the three abstention settings exists anywhere in the source.

No model, no network and no evaluation file is used. `.env.example` is read, never written.
"""

import ast
import json
import re
from pathlib import Path

from northstar_rag import config, generation, pipeline

REPO_ROOT = Path(__file__).resolve().parent.parent
SOURCE_DIR = REPO_ROOT / "src" / "northstar_rag"
ENV_EXAMPLE = REPO_ROOT / ".env.example"

ENV_NAME = re.compile(r"^[A-Z][A-Z0-9_]{2,}$")
READER_FUNCTIONS = {"getenv", "env_or_default", "require_env", "_float_from_env"}
ENV_MAPPINGS = {"os.environ", "environ", "env"}

# The settings named in the traceability row (R28), and the other settings the code reads.
NAMED_SETTINGS = (
    "CHUNK_MODE",
    "SOURCE_MANIFEST_PATH",
    "KNOWLEDGE_BASE_DIR",
    "INDEX_COLLECTION",
    "CALIBRATION_PATH",
    "TOP_K",
    "MIN_SCORE_DOCUMENT",
    "MIN_SCORE_PARAGRAPH",
    "MIN_TERM_COVERAGE",
    "GENERATOR",
)
OTHER_SETTINGS = (
    "EMBEDDING_MODEL",
    "EMBEDDING_REVISION",
    "LLM_PROVIDER",
    "VECTOR_STORAGE_PATH",
)

# Listed in .env.example for the real provider client, which is not written yet, so nothing reads
# them. The stale-entry test requires this list to shrink as soon as the code starts reading one.
LIVE_CLIENT_ONLY = (
    "GROQ_MODEL",
    "MISTRAL_MODEL",
    "OPENROUTER_MODEL",
    "OPENROUTER_FALLBACK_MODEL",
    "GOOGLE_MODEL",
    "OPENAI_MODEL",
    "OPENAI_REASONING_EFFORT",
)

ABSTENTION_SETTINGS = ("MIN_SCORE_DOCUMENT", "MIN_SCORE_PARAGRAPH", "MIN_TERM_COVERAGE")


# ---------------------------------------------------------------------------------------
# Reading the source and .env.example
# ---------------------------------------------------------------------------------------


def _source_trees():
    for path in sorted(SOURCE_DIR.glob("*.py")):
        yield path, ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _literal(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _call_name(func):
    return func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)


def _is_env_name(value):
    return value is not None and ENV_NAME.match(value) is not None


def _read_names_by_file() -> dict[str, set[str]]:
    """Environment variable names the code reads, per source file."""
    found: dict[str, set[str]] = {}
    for path, tree in _source_trees():
        names: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and node.args:
                name = _call_name(node.func)
                receiver = (
                    ast.unparse(node.func.value)
                    if isinstance(node.func, ast.Attribute)
                    else ""
                )
                is_reader = name in READER_FUNCTIONS or (
                    name == "get" and receiver in ENV_MAPPINGS
                )
                if is_reader and _is_env_name(_literal(node.args[0])):
                    names.add(_literal(node.args[0]))
            elif (
                isinstance(node, ast.Subscript)
                and ast.unparse(node.value) == "os.environ"
            ):
                if _is_env_name(_literal(node.slice)):
                    names.add(_literal(node.slice))
            elif isinstance(node, ast.Assign | ast.AnnAssign):
                targets = (
                    node.targets if isinstance(node, ast.Assign) else [node.target]
                )
                is_table = any(
                    isinstance(t, ast.Name)
                    and t.id.endswith(("_VARIABLE", "_VARIABLES"))
                    for t in targets
                )
                if is_table and node.value is not None:
                    names |= {
                        c.value
                        for c in ast.walk(node.value)
                        if isinstance(c, ast.Constant)
                        and isinstance(c.value, str)
                        and _is_env_name(c.value)
                    }
        if names:
            found[path.name] = names
    return found


def _names_read_by_the_code() -> set[str]:
    return set().union(*_read_names_by_file().values())


def _env_example_entries() -> dict[str, str]:
    """NAME=value lines of .env.example. Comments and blank lines are ignored."""
    entries: dict[str, str] = {}
    for line in ENV_EXAMPLE.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        match = re.match(r"^([A-Z][A-Z0-9_]*)=(.*)$", line)
        assert match, f"not a NAME=value line: {line!r}"
        name, value = match.groups()
        assert name not in entries, f"{name} is listed twice"
        entries[name] = value.strip()
    return entries


# ---------------------------------------------------------------------------------------
# R28: .env.example lists every setting and holds no keys
# ---------------------------------------------------------------------------------------


def test_env_example_lists_all_settings_without_keys():
    entries = _env_example_entries()
    read = _names_read_by_the_code()

    # The scan finds what it must, so a broken scanner cannot make this test pass by finding nothing.
    assert set(NAMED_SETTINGS + OTHER_SETTINGS) <= read, (
        "the scan misses settings: "
        + ", ".join(sorted(set(NAMED_SETTINGS + OTHER_SETTINGS) - read))
    )
    assert set(generation.PROVIDER_KEY_VARIABLES.values()) <= read

    # Every setting the code reads is listed.
    missing = sorted(read - set(entries))
    assert not missing, f"read by the code but not listed in .env.example: {missing}"
    for name in NAMED_SETTINGS + OTHER_SETTINGS:
        assert name in entries, name

    # Every key variable is empty, and no value looks like a key.
    key_variables = sorted(n for n in entries if n.endswith("_API_KEY"))
    assert set(key_variables) >= set(generation.PROVIDER_KEY_VARIABLES.values())
    for name in key_variables:
        assert entries[name] == "", f"{name} must be empty in .env.example"
    prefixes = (
        "s" + "k-",
        "gs" + "k_",
        "AI" + "za",
        "xo" + "xb",
        "hf" + "_",
        "pk" + "_",
    )
    for name, value in entries.items():
        assert not value.startswith(prefixes), f"{name} looks like a provider key"
        long_tokens = re.findall(r"[A-Za-z0-9_\-]{32,}", value)
        assert not long_tokens, f"{name} holds a long token that looks like a key"


def test_every_env_example_variable_is_read_by_the_code():
    """A stale entry is caught. Only the live-client settings are exempt, until the client reads them."""
    entries = set(_env_example_entries())
    read = _names_read_by_the_code()

    stale = sorted(entries - read - set(LIVE_CLIENT_ONLY))
    assert not stale, f"listed in .env.example but never read by the code: {stale}"

    # The exemption must not outlive its reason: once the code reads one, it leaves the list.
    now_read = sorted(set(LIVE_CLIENT_ONLY) & read)
    assert not now_read, (
        f"read by the code now, remove from LIVE_CLIENT_ONLY: {now_read}"
    )
    unlisted = sorted(set(LIVE_CLIENT_ONLY) - entries)
    assert not unlisted, f"in LIVE_CLIENT_ONLY but not in .env.example: {unlisted}"


# ---------------------------------------------------------------------------------------
# R29: settings come from the environment, and nothing is hard-coded
# ---------------------------------------------------------------------------------------


def test_settings_read_from_environment(project_dir, monkeypatch):
    """Changing a variable changes what the code returns."""
    monkeypatch.setenv("MIN_SCORE_DOCUMENT", "0.11")
    monkeypatch.setenv("MIN_SCORE_PARAGRAPH", "0.22")
    monkeypatch.setenv("MIN_TERM_COVERAGE", "0.33")
    base = pipeline.settings_from_env()
    assert (base.chunk_mode, base.top_k) == ("document", 3)
    assert (base.min_score, base.min_coverage) == (0.11, 0.33)

    monkeypatch.setenv("MIN_SCORE_DOCUMENT", "0.44")
    assert pipeline.settings_from_env().min_score == 0.44
    monkeypatch.setenv("MIN_TERM_COVERAGE", "0.77")
    assert pipeline.settings_from_env().min_coverage == 0.77
    monkeypatch.setenv("TOP_K", "6")
    assert pipeline.settings_from_env().top_k == 6

    monkeypatch.setenv("CHUNK_MODE", "paragraph")
    paragraph = pipeline.settings_from_env()
    assert paragraph.chunk_mode == "paragraph"
    assert paragraph.min_score == 0.22  # the paragraph variable, not the document one
    monkeypatch.setenv("MIN_SCORE_PARAGRAPH", "0.55")
    assert pipeline.settings_from_env().min_score == 0.55
    assert config.abstention_settings_from_env("document") == (0.44, 0.77)

    # Paths and the collection name, through the helper the commands use.
    for name, default in (
        ("KNOWLEDGE_BASE_DIR", config.DEFAULT_KNOWLEDGE_BASE_DIR),
        ("SOURCE_MANIFEST_PATH", config.DEFAULT_SOURCE_MANIFEST_PATH),
        ("INDEX_COLLECTION", config.DEFAULT_INDEX_COLLECTION),
        ("CALIBRATION_PATH", config.DEFAULT_CALIBRATION_PATH),
    ):
        assert config.env_or_default(name, default) == default
        monkeypatch.setenv(name, f"changed/{name.lower()}")
        assert config.env_or_default(name, default) == f"changed/{name.lower()}"
        monkeypatch.setenv(name, "")
        assert config.env_or_default(name, default) == default  # empty counts as unset

    # The generator.
    assert isinstance(generation.generator_from_env(), generation.ExtractiveGenerator)
    monkeypatch.setenv("GENERATOR", "live")
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "fake-" + "key-" + "123456")
    live = generation.generator_from_env(client=lambda prompt: "x [y]")
    assert isinstance(live, generation.LiveGenerator)
    monkeypatch.setenv("GENERATOR", "extractive")
    assert isinstance(generation.generator_from_env(), generation.ExtractiveGenerator)


def test_commands_read_the_paths_and_the_collection_from_the_environment(
    run, monkeypatch, tiny_kb
):
    """Through the CLI: KNOWLEDGE_BASE_DIR, INDEX_COLLECTION and SOURCE_MANIFEST_PATH take effect."""
    assert json.loads(run("summary", "--format", "json").stdout)["document_count"] == 10
    monkeypatch.setenv("KNOWLEDGE_BASE_DIR", str(tiny_kb))
    assert json.loads(run("summary", "--format", "json").stdout)["document_count"] == 2

    monkeypatch.undo()
    monkeypatch.setenv("INDEX_COLLECTION", "collection_from_the_environment")
    result = run("rebuild", "--format", "json")
    assert json.loads(result.stdout)["collection"] == "collection_from_the_environment"

    monkeypatch.setenv(
        "SOURCE_MANIFEST_PATH", "no/such/manifest-from-the-environment.json"
    )
    failed = run("rebuild", "--format", "json")
    assert failed.exit_code != 0
    assert "manifest-from-the-environment" in failed.stderr


def _numeric(node) -> bool:
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, int | float)
        and not isinstance(node.value, bool)
    )


def _threshold_default_violations() -> list[str]:
    """Places in the source where a threshold has a number in code."""
    threshold_params = {"min_score", "min_coverage", "min_term_coverage"}
    violations = []
    for path, tree in _source_trees():
        for node in ast.walk(tree):
            where = f"{path.name}:{getattr(node, 'lineno', '?')}"
            # Assignments such as DEFAULT_MIN_SCORE = 0.3 (the name tables hold names, not numbers).
            if isinstance(node, ast.Assign | ast.AnnAssign) and node.value is not None:
                targets = (
                    node.targets if isinstance(node, ast.Assign) else [node.target]
                )
                for target in targets:
                    name = ast.unparse(target).upper()
                    is_threshold = any(
                        key in name
                        for key in ("MIN_SCORE", "MIN_COVERAGE", "MIN_TERM_COVERAGE")
                    )
                    has_number = any(_numeric(c) for c in ast.walk(node.value))
                    if is_threshold and has_number:
                        violations.append(f"{where} assigns a number to {name}")
            # Function defaults such as def f(min_score=0.3).
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                a = node.args
                positional = a.posonlyargs + a.args
                pairs = list(
                    zip(
                        positional[len(positional) - len(a.defaults) :],
                        a.defaults,
                        strict=True,
                    )
                )
                pairs += [
                    (p, d)
                    for p, d in zip(a.kwonlyargs, a.kw_defaults, strict=True)
                    if d
                ]
                for param, default in pairs:
                    if param.arg in threshold_params and _numeric(default):
                        violations.append(
                            f"{where} gives {param.arg} a numeric default"
                        )
            if isinstance(node, ast.Call):
                # decide(..., min_score=0.3)
                for keyword in node.keywords:
                    if keyword.arg in threshold_params and _numeric(keyword.value):
                        violations.append(f"{where} passes a number as {keyword.arg}")
                # os.environ.get("MIN_SCORE_DOCUMENT", "0.3"), env_or_default("MIN_...", ...)
                names_a_threshold = (
                    bool(node.args) and _literal(node.args[0]) in ABSTENTION_SETTINGS
                )
                has_default = len(node.args) > 1 or any(
                    k.arg == "default" for k in node.keywords
                )
                if names_a_threshold and has_default:
                    violations.append(
                        f"{where} gives {_literal(node.args[0])} a default"
                    )
    return violations


def test_no_numeric_default_for_the_abstention_settings():
    """MIN_SCORE_DOCUMENT, MIN_SCORE_PARAGRAPH and MIN_TERM_COVERAGE come only from the environment."""
    assert _threshold_default_violations() == []
    # Nothing in config falls back to a value either: an unset variable is an error.
    for name in ABSTENTION_SETTINGS:
        assert name in _names_read_by_the_code()
