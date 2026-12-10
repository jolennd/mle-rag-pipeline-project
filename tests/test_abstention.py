"""Milestone 2, batch 4a: abstention layers 1 and 2 (R16 to R19) and their settings.

Contract these tests fix for src/northstar_rag/abstention.py (a pure function, no model,
no Qdrant, no file access):
- decide(question, chunks, *, min_score, min_coverage) -> Decision
  chunks is the list of RetrievedChunk from retrieve(), best first.
- Decision is a frozen dataclass with:
    abstain (bool),
    reason (None, "below_threshold" or "insufficient_term_coverage"),
    top_score (float, the FIRST chunk's score, None when chunks is empty),
    coverage (float, None when layer 1 already abstained),
    evidence (tuple of the chunks used, empty when abstaining).
- Layer 1 (per-chunk filter, ADR 5 note 2026-12-09): the kept chunks are those with a score at
  or above min_score (equal is kept), in the order given. Only they are evidence. Abstain with
  reason "below_threshold" when no chunk is kept, which includes no chunks at all.
- Layer 2: distinctive terms are the question's words, lowercased, minus a small fixed
  stopword list, minus words shorter than 3 characters. A term is covered when its stem
  equals the stem of a word in the evidence (the title and text of every KEPT chunk).
  coverage = covered / distinctive. Abstain with "insufficient_term_coverage" when coverage
  is below min_coverage. No distinctive terms means coverage 1.0.
- The stemmer is a small deterministic suffix stripper written in this repo. The tests below
  never assert an exact stem. They assert which word forms must match, so the stemmer may
  be built in any way that satisfies them.

Contract for src/northstar_rag/config.py:
- abstention_settings_from_env(mode) -> (min_score, min_coverage), reading MIN_SCORE_DOCUMENT
  or MIN_SCORE_PARAGRAPH (one per chunk mode) and MIN_TERM_COVERAGE. An unset, empty or
  unparsable value raises ValueError naming the variable. A coverage outside 0 to 1 raises.

Chunks here are built by hand, so no model is loaded. No evaluation file is read, and the
numbers used are test values, not the values chosen for the project.
"""

import dataclasses
import importlib

import pytest

from northstar_rag.retrieval import RetrievedChunk

HIGH = 0.9  # a score far above every min_score used in these tests
BILLING_TITLE = "Billing Refunds"


@pytest.fixture
def abstention():
    """Import inside the fixture so each test fails on its own while the module is missing."""
    return importlib.import_module("northstar_rag.abstention")


@pytest.fixture
def config():
    return importlib.import_module("northstar_rag.config")


def _chunk(
    text, *, title=BILLING_TITLE, score=HIGH, document_id="billing-refunds", index=0
):
    return RetrievedChunk(
        document_id=document_id,
        title=title,
        chunk_index=index,
        source_hash="0" * 64,
        text=text,
        score=score,
    )


def _decide(abstention, question, chunks, *, min_score=0.5, min_coverage=0.5):
    return abstention.decide(
        question, chunks, min_score=min_score, min_coverage=min_coverage
    )


# ---------------------------------------------------------------------------------------
# R16: layer 1, the score threshold
# ---------------------------------------------------------------------------------------


def test_low_score_abstains(abstention):
    """Top-1 below min_score abstains with below_threshold. Equal to min_score is accepted.

    No chunks at all also abstains with below_threshold and reports no top score.
    """
    # The text covers the question fully, so only the score can cause the abstention.
    text = "Refunds are paid back within 14 days."
    low = [_chunk(text, score=0.49), _chunk(text, score=0.2, index=1)]
    decision = _decide(abstention, "refunds paid", low)
    assert decision.abstain is True
    assert decision.reason == "below_threshold"
    assert decision.top_score == pytest.approx(0.49)
    assert decision.evidence == ()

    # Exactly equal to the threshold is accepted.
    equal = [_chunk(text, score=0.5)]
    decision = _decide(abstention, "refunds paid", equal, min_score=0.5)
    assert decision.abstain is False
    assert decision.reason is None
    assert decision.top_score == pytest.approx(0.5)

    # No chunks: abstain, no top score, no coverage, no evidence.
    decision = _decide(abstention, "refunds paid", [])
    assert decision.abstain is True
    assert decision.reason == "below_threshold"
    assert decision.top_score is None
    assert decision.coverage is None
    assert decision.evidence == ()


def test_layer_1_abstention_reports_no_coverage(abstention):
    """When layer 1 abstains, layer 2 is not evaluated, so coverage is None."""
    decision = _decide(
        abstention, "refunds paid", [_chunk("Unrelated words.", score=0.1)]
    )
    assert decision.reason == "below_threshold"
    assert decision.coverage is None


def test_layer_1_wins_when_both_layers_would_abstain(abstention):
    """A low score with no term coverage reports below_threshold, the first layer."""
    decision = _decide(
        abstention, "annual refund", [_chunk("Nothing relevant here.", score=0.1)]
    )
    assert decision.abstain is True
    assert decision.reason == "below_threshold"


def test_accepted_decision_carries_the_evidence(abstention):
    """An accepted decision has no reason, coverage 1.0 here, and all passed chunks as evidence."""
    chunks = [
        _chunk("Refunds are paid within 14 days.", score=0.8),
        _chunk("Duplicate payments are refunded.", score=0.7, index=1),
    ]
    decision = _decide(abstention, "refunds paid", chunks)
    assert decision.abstain is False
    assert decision.reason is None
    assert decision.top_score == pytest.approx(0.8)
    assert decision.coverage == pytest.approx(1.0)
    assert decision.evidence == tuple(chunks)
    assert isinstance(decision.evidence, tuple)


def test_decision_is_a_frozen_dataclass(abstention):
    decision = _decide(abstention, "refunds", [_chunk("Refunds are paid.")])
    assert dataclasses.is_dataclass(decision)
    with pytest.raises(dataclasses.FrozenInstanceError):
        decision.abstain = True


# ---------------------------------------------------------------------------------------
# R17: layer 2, a high score without term coverage abstains
# ---------------------------------------------------------------------------------------

CAL05_SHAPED = "Can I cancel my annual plan for a refund?"


def test_high_score_without_term_coverage_abstains(abstention):
    """A score far above the threshold is not enough: the evidence must cover the question.

    The question is shaped like cal05 (annual cancellation refund). The billing-style text
    has "refund", "cancel" and "plan" but not "annual", so the policy asked about is not in
    the evidence even though the score is high.
    """
    billing = [
        _chunk(
            "Refunds for a cancelled plan are paid within 14 days of the request.",
            score=HIGH,
        )
    ]
    decision = _decide(
        abstention, CAL05_SHAPED, billing, min_score=0.3, min_coverage=0.9
    )
    assert decision.top_score == pytest.approx(HIGH)
    assert decision.abstain is True
    assert decision.reason == "insufficient_term_coverage"
    assert decision.evidence == ()
    assert decision.coverage is not None
    assert 0.0 < decision.coverage < 0.9

    # Control: the same question and score are accepted once the evidence names "annual".
    covered = [
        _chunk("You can cancel an annual plan for a refund within 14 days.", score=HIGH)
    ]
    accepted = _decide(
        abstention, CAL05_SHAPED, covered, min_score=0.3, min_coverage=0.9
    )
    assert accepted.abstain is False
    assert accepted.coverage == pytest.approx(1.0)


def test_coverage_equal_to_the_minimum_is_accepted(abstention):
    """Layer 2 mirrors layer 1: coverage equal to min_coverage is accepted."""
    chunks = [_chunk("Refunds are paid within 14 days.")]
    decision = _decide(abstention, "refund cancellation", chunks, min_coverage=0.5)
    assert decision.coverage == pytest.approx(0.5)
    assert decision.abstain is False
    below = _decide(abstention, "refund cancellation", chunks, min_coverage=0.51)
    assert below.abstain is True
    assert below.reason == "insufficient_term_coverage"


def test_coverage_uses_title_and_all_chunks(abstention):
    """Evidence is the title and text of every chunk passed in, not only the top chunk."""
    chunks = [
        _chunk("Requests are handled in order.", title="Escalation Rules", score=0.8),
        _chunk("Payments are returned.", title="Billing Refunds", score=0.7, index=1),
    ]
    # "escalation" is only in a title, "returned" only in the second chunk's text.
    decision = _decide(abstention, "escalation returned", chunks, min_coverage=1.0)
    assert decision.coverage == pytest.approx(1.0)
    assert decision.abstain is False


# ---------------------------------------------------------------------------------------
# R18: tolerance for inflection
# ---------------------------------------------------------------------------------------


def test_term_coverage_tolerates_inflection(abstention):
    """Different word forms of the same word are covered, and the fraction is exact.

    "reporting charges" covers "reported charge". A plural, an -ing and an -ed form are
    each matched on their own. A half-covered question has coverage 0.5.
    """
    # The example from the design.
    chunks = [_chunk("Customers reported charge errors.", title="Billing")]
    decision = _decide(abstention, "reporting charges", chunks, min_coverage=1.0)
    assert decision.coverage == pytest.approx(1.0)
    assert decision.abstain is False

    # Each form on its own, in both directions (question form, evidence form).
    pairs = [
        ("refunds", "refund"),  # plural -s
        ("refund", "refunds"),
        ("reporting", "report"),  # -ing
        ("report", "reporting"),
        ("reported", "report"),  # -ed
        ("reported", "reporting"),  # two different suffixes, one stem
        ("charges", "charge"),  # -s after a final e
        ("charge", "charges"),
        ("boxes", "box"),  # -es
        ("studies", "study"),  # -ies
        ("quickly", "quick"),  # -ly
        ("payment", "pay"),  # -ment
        ("renewal", "renew"),  # -al
    ]
    for question_word, evidence_word in pairs:
        evidence = [_chunk(f"The note mentions {evidence_word} today.", title="Notes")]
        decision = _decide(abstention, question_word, evidence, min_coverage=1.0)
        assert decision.coverage == pytest.approx(1.0), (question_word, evidence_word)
        assert decision.abstain is False, (question_word, evidence_word)

    # A half-covered question: "refunds" is covered by "refund", "cancellation" is not.
    half = _decide(
        abstention,
        "refunds cancellation",
        [_chunk("A refund is paid within 14 days.", title="Billing")],
        min_coverage=0.5,
    )
    assert half.coverage == pytest.approx(0.5)


def test_different_words_are_not_matched_by_the_stemmer(abstention):
    """Stemming must not merge unrelated words: "report" does not cover "refund"."""
    decision = _decide(
        abstention,
        "refund",
        [_chunk("The report is ready.", title="Notes")],
        min_coverage=1.0,
    )
    assert decision.coverage == pytest.approx(0.0)
    assert decision.abstain is True
    assert decision.reason == "insufficient_term_coverage"


def test_terms_are_matched_case_insensitively(abstention):
    decision = _decide(
        abstention,
        "REFUNDS Policy",
        [_chunk("the refunds policy applies", title="notes")],
        min_coverage=1.0,
    )
    assert decision.coverage == pytest.approx(1.0)


# ---------------------------------------------------------------------------------------
# Distinctive terms: stopwords, short words, and no terms at all
# ---------------------------------------------------------------------------------------


def test_stopwords_and_short_words_are_not_distinctive_terms(abstention):
    """ "the", "and", "for" and words under 3 characters do not count against coverage.

    The evidence has "refund" and "plan" only. If the filler words were counted, coverage
    would fall below 1.0.
    """
    chunks = [_chunk("Refund plan details.", title="Notes")]
    question = "the refund and the plan for an ID to go"
    decision = _decide(abstention, question, chunks, min_coverage=1.0)
    assert decision.coverage == pytest.approx(1.0)
    assert decision.abstain is False


@pytest.mark.parametrize("question", ["the and for", "to do is it of an", ""])
def test_question_without_distinctive_terms_passes_layer_2(abstention, question):
    """Nothing to check means coverage 1.0, so only the score decides."""
    chunks = [_chunk("Refund plan details.", title="Notes")]
    decision = _decide(abstention, question, chunks, min_coverage=1.0)
    assert decision.coverage == pytest.approx(1.0)
    assert decision.abstain is False
    assert decision.reason is None


@pytest.mark.parametrize(
    "word",
    ["should", "must", "may", "might", "because", "about", "into", "than", "then"],
)
def test_general_function_words_are_not_distinctive_terms(abstention, word):
    """General function words never count as distinctive terms.

    These nine words were added to the stopword list on 2026-12-09, after the first coverage
    measurement on calibration.json. They are general function words, and no word was added
    for a specific question (the ADR 5 note is written in the implementation step).
    """
    assert abstention.distinctive_terms(f"{word} refund") == ["refund"]


# ---------------------------------------------------------------------------------------
# R19: the documented limitation of lexical coverage
# ---------------------------------------------------------------------------------------


def test_paraphrase_limitation_case_documented(abstention):
    """Documented limitation: term coverage is lexical, so a paraphrase is wrongly rejected.

    The knowledge base says "refund". A customer who writes "get my money back" asks about
    the same policy, so a good answer exists, and the retrieval score is high. The question
    shares no word with the source, so layer 2 abstains. This test asserts that wrong
    abstention on purpose. It is the limitation the report must show (ADR 5), and it is
    accepted because the rule is deterministic and works without a model or a key.

    The opposite hazard is the second assertion: a question that reuses source words but
    asks about something the source does not say (enterprise contracts) is wrongly
    accepted, because its words are covered. Coverage proves shared words, not applicability.
    """
    source = [
        _chunk(
            "Refunds are available within 14 days of purchase.", title="Billing Refunds"
        )
    ]

    # Supported by meaning, wrongly abstained on coverage.
    paraphrase = _decide(
        abstention,
        "How do I get my money back?",
        source,
        min_score=0.3,
        min_coverage=0.5,
    )
    assert paraphrase.top_score == pytest.approx(HIGH)
    assert paraphrase.abstain is True
    assert paraphrase.reason == "insufficient_term_coverage"
    assert paraphrase.coverage == pytest.approx(0.0)

    # Unsupported by meaning, wrongly accepted because it reuses source words.
    reuse = _decide(
        abstention,
        "Are refunds available within 14 days of purchase for enterprise contracts?",
        source,
        min_score=0.3,
        min_coverage=0.5,
    )
    assert reuse.abstain is False
    assert reuse.reason is None
    assert reuse.coverage >= 0.5


# ---------------------------------------------------------------------------------------
# Settings (config.abstention_settings_from_env)
# ---------------------------------------------------------------------------------------

ABSTENTION_VARS = ("MIN_SCORE_DOCUMENT", "MIN_SCORE_PARAGRAPH", "MIN_TERM_COVERAGE")


@pytest.fixture
def abstention_env(monkeypatch):
    """Set the three variables to distinct test values (not the project's chosen values)."""
    monkeypatch.setenv("MIN_SCORE_DOCUMENT", "0.41")
    monkeypatch.setenv("MIN_SCORE_PARAGRAPH", "0.27")
    monkeypatch.setenv("MIN_TERM_COVERAGE", "0.6")
    return monkeypatch


def test_settings_read_the_min_score_for_the_mode(config, abstention_env):
    assert config.abstention_settings_from_env("document") == pytest.approx((0.41, 0.6))
    assert config.abstention_settings_from_env("paragraph") == pytest.approx(
        (0.27, 0.6)
    )


@pytest.mark.parametrize(
    ("mode", "variable"),
    [
        ("document", "MIN_SCORE_DOCUMENT"),
        ("paragraph", "MIN_SCORE_PARAGRAPH"),
        ("document", "MIN_TERM_COVERAGE"),
        ("paragraph", "MIN_TERM_COVERAGE"),
    ],
)
@pytest.mark.parametrize("bad", [None, "", "abc", "0,5"])
def test_missing_or_unparsable_setting_raises_and_names_the_variable(
    config, abstention_env, mode, variable, bad
):
    """Unset, empty and non-numeric values fail loudly. There is no silent default."""
    if bad is None:
        abstention_env.delenv(variable)
    else:
        abstention_env.setenv(variable, bad)
    with pytest.raises(ValueError, match=variable):
        config.abstention_settings_from_env(mode)


@pytest.mark.parametrize("bad", ["1.5", "-0.1", "2"])
def test_coverage_outside_zero_to_one_raises(config, abstention_env, bad):
    abstention_env.setenv("MIN_TERM_COVERAGE", bad)
    with pytest.raises(ValueError, match="MIN_TERM_COVERAGE"):
        config.abstention_settings_from_env("document")


@pytest.mark.parametrize("edge", ["0", "1", "0.0", "1.0"])
def test_coverage_at_the_edges_is_allowed(config, abstention_env, edge):
    abstention_env.setenv("MIN_TERM_COVERAGE", edge)
    assert config.abstention_settings_from_env("document")[1] == pytest.approx(
        float(edge)
    )


def test_unknown_mode_raises_and_names_the_mode(config, abstention_env):
    with pytest.raises(ValueError, match="sentence"):
        config.abstention_settings_from_env("sentence")


# ---------------------------------------------------------------------------------------
# R57: per-chunk evidence filter (ADR 5 note 2026-12-09)
# ---------------------------------------------------------------------------------------

TEXT = "Refunds are paid within 14 days."


def test_chunks_below_the_threshold_are_not_evidence(abstention):
    """Only chunks at or above min_score are evidence. Equal is kept, just below is dropped."""
    first, second, third = (
        _chunk(TEXT, score=0.8, index=0),
        _chunk(TEXT, score=0.45, index=1),
        _chunk(TEXT, score=0.2, index=2),
    )
    decision = _decide(
        abstention, "refunds paid", [first, second, third], min_score=0.5
    )
    assert decision.abstain is False
    assert decision.reason is None
    assert decision.evidence == (first,)
    assert decision.top_score == pytest.approx(0.8)

    # Exactly equal is kept, just below is dropped, and the order is the order given.
    equal, just_below = (
        _chunk(TEXT, score=0.5, index=1),
        _chunk(TEXT, score=0.4999, index=2),
    )
    decision = _decide(
        abstention,
        "refunds paid",
        [_chunk(TEXT, score=0.6, index=0), equal, just_below],
    )
    assert [c.chunk_index for c in decision.evidence] == [0, 1]
    assert equal in decision.evidence
    assert just_below not in decision.evidence

    # Order is preserved even if the list is not sorted: the kept chunks keep their positions,
    # and top_score is still the first chunk's score.
    unsorted = [
        _chunk(TEXT, score=0.9, index=0),
        _chunk(TEXT, score=0.3, index=1),
        _chunk(TEXT, score=0.7, index=2),
    ]
    decision = _decide(abstention, "refunds paid", unsorted, min_score=0.5)
    assert [c.chunk_index for c in decision.evidence] == [0, 2]
    assert decision.top_score == pytest.approx(0.9)


def test_coverage_counts_only_kept_chunks(abstention):
    """Words that only a chunk below the threshold holds are not covered, although they were retrieved."""
    kept = _chunk(TEXT, score=0.8, index=0)
    weak_text = "Zebra quartz protocol applies to annual plans."
    weak = _chunk(weak_text, score=0.2, index=1, title="Other Page")
    question = "refund zebra quartz"

    decision = _decide(
        abstention, question, [kept, weak], min_score=0.5, min_coverage=0.9
    )
    assert decision.abstain is True
    assert decision.reason == "insufficient_term_coverage"
    assert decision.coverage == pytest.approx(1 / 3)
    assert decision.evidence == ()
    assert decision.top_score == pytest.approx(0.8)

    # Control: the same chunk above the threshold covers everything.
    strong = _chunk(weak_text, score=0.6, index=1, title="Other Page")
    decision = _decide(
        abstention, question, [kept, strong], min_score=0.5, min_coverage=0.9
    )
    assert decision.abstain is False
    assert decision.coverage == pytest.approx(1.0)
    assert decision.evidence == (kept, strong)


def test_no_chunk_reaching_the_threshold_abstains(abstention):
    chunks = [_chunk(TEXT, score=0.4, index=0), _chunk(TEXT, score=0.4999, index=1)]
    decision = _decide(abstention, "refunds paid", chunks, min_score=0.5)
    assert decision.abstain is True
    assert decision.reason == "below_threshold"
    assert decision.evidence == ()
    assert decision.coverage is None
    assert decision.top_score == pytest.approx(0.4)  # the first chunk's score
