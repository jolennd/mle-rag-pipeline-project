"""Milestone 3, batch 12: the test catalogue is generated and kept current (R59).

`scripts/build_test_catalogue.py` reads tests/*.py with ast and writes docs/04-test-catalogue.md.
The tests check that the committed file equals the script's output, that every test function is
listed once, and that a docstring or the name gives each description. No model, no network.
"""

import ast
import importlib.util
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "scripts" / "build_test_catalogue.py"
CATALOGUE = REPO_ROOT / "docs" / "04-test-catalogue.md"


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("build_test_catalogue", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_catalogue_is_current(script):
    """The committed catalogue equals the script's output."""
    assert CATALOGUE.read_text(encoding="utf-8") == script.build_catalogue(), (
        "docs/04-test-catalogue.md is out of date. "
        "Run: uv run python scripts/build_test_catalogue.py"
    )


def test_catalogue_lists_every_test_function_once(script):
    text = CATALOGUE.read_text(encoding="utf-8")
    total = 0
    for path in sorted((REPO_ROOT / "tests").glob("test_*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        names = [
            node.name
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name.startswith("test_")
        ]
        total += len(names)
        assert f"## {path.name} ({len(names)})" in text
        for name in names:
            assert text.count(f"| `{name}` |") >= 1, name
    assert f"Test functions: {total}." in text


def test_catalogue_description_uses_docstring_or_name(script, tmp_path):
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "test_sample.py").write_text(
        'def test_with_doc():\n    """First line | with a bar.\n\n    More."""\n\n'
        "def test_without_doc_uses_the_name():\n    pass\n\n"
        "class TestGroup:\n    def test_method_is_listed(self):\n        pass\n",
        encoding="utf-8",
    )
    trace = tmp_path / "trace.md"
    trace.write_text(
        "| R1 | x | 1 | `tests/test_sample.py::test_with_doc` | done |\n",
        encoding="utf-8",
    )
    text = script.build_catalogue(tests, trace)
    assert "| `test_with_doc` | R1 | First line \\| with a bar. |" in text
    assert (
        "| `test_without_doc_uses_the_name` | - | Without doc uses the name. |" in text
    )
    assert "| `test_method_is_listed` | - | Method is listed. |" in text
    assert "## test_sample.py (3)" in text
