"""Milestone 3, batch 12: the report and the README (R14, R40, R41).

The report and the README are read as text. Every headline number in them is compared with the
saved final run, so a number cannot drift from `reports/final-run.json`. No model, no network.
"""

import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
REPORT = REPO_ROOT / "reports" / "evaluation_report.md"
README = REPO_ROOT / "README.md"
FINAL = REPO_ROOT / "reports" / "final-run.json"

QUESTION_HEADINGS = (
    "### 1. Which retrieval failures matter most to the support scenario, and why?",
    "### 2. How did you select your no-answer threshold?",
    "### 3. What evidence suggests an answer is faithful to retrieved context?",
    "### 4. What would you change before allowing live support colleagues to use the system?",
)


def _final():
    return json.loads(FINAL.read_text(encoding="utf-8"))


def test_report_has_required_sections():
    """R40: every item the brief lists, with the numbers taken from the saved final run."""
    report = REPORT.read_text(encoding="utf-8")
    final = _final()
    for heading in (
        "## 1. Summary",
        "## 2. Setup",
        "## 3. Method",
        "## 4. Results",
        "## 5. Failure analysis",
        "## 6. Post-hoc observation (not a result)",
        "## 7. The four submission questions",
        "## 8. Limitations",
        "## 9. Recommendation",
    ):
        assert heading in report, heading
    # retrieval configuration and generation mode
    for item in (
        "top_k 3",
        "extractive",
        "all-MiniLM-L6-v2",
        "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    ):
        assert item in report, item
    # frozen settings and the freeze commit
    for item in (
        "0.631",
        "0.686",
        "0.50",
        "514aa23",
        "freeze-2026-12-10",
        final["settings_hash"][:12],
    ):
        assert item in report, item
    # the metrics, per mode, as in the saved results
    for mode, block in final["modes"].items():
        agg = block["aggregates"]
        for key in (
            "recall_at_k",
            "mrr",
            "decision_accuracy",
            "faithfulness_rate",
            "relevance_rate",
        ):
            assert f"{agg[key]:.4f}" in report, (mode, key)
        # a per-question table with every case, and every wrong abstention in the failure analysis
        for case in block["cases"]:
            assert f"| {case['id']} |" in report
            if case["label"] == "supported" and case["decision"] == "abstained":
                assert f"| {case['id']} | {case['question']} |" in report, (
                    mode,
                    case["id"],
                )
    assert report.count("| q16 |") >= 2
    # rubrics, proxies and the honest limits
    for phrase in (
        "rule proxy",
        "close to true by construction",
        "Faithfulness (rule proxy, rubric)",
        "Relevance (rule proxy, rubric)",
    ):
        assert phrase in report, phrase
    assert "not tuned to separate the classes" in report
    assert "empty in both modes" in report
    # two failure analyses at least, and three prioritized recommendations
    assert report.count("### Document mode:") + report.count("### Paragraph mode:") >= 2
    recommendation = report.split("## 9. Recommendation")[1]
    assert len(re.findall(r"^[123]\. \*\*", recommendation, flags=re.MULTILINE)) == 3


def test_submission_questions_answered():
    """R41: all four questions have an answer in the report and in the README."""
    report = REPORT.read_text(encoding="utf-8")
    readme = README.read_text(encoding="utf-8")
    sections = report.split("## 7. The four submission questions")[1].split("## 8.")[0]
    for index, heading in enumerate(QUESTION_HEADINGS):
        assert heading in report, heading
        start = sections.index(heading) + len(heading)
        rest = sections[start:]
        next_heading = rest.find("\n### ")
        body = rest if next_heading == -1 else rest[:next_heading]
        assert len(body.split()) >= 60, f"answer {index + 1} is too short"
    assert "reports/evaluation_report.md" in readme
    for number in ("1.", "2.", "3.", "4."):
        assert f"\n{number} **" in readme.split("## The four submission questions")[1]


def test_readme_states_download_size():
    """R14: the README says the first run downloads about 90 MB."""
    assert "about 90 MB" in README.read_text(encoding="utf-8")


def test_report_and_readme_have_no_em_dash_or_emoji():
    for path in (REPORT, README):
        text = path.read_text(encoding="utf-8")
        assert "—" not in text, path.name
        assert not re.search("[\U0001f300-\U0001faff☀-➿]", text), path.name
