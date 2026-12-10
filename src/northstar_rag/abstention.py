"""Abstention layers 1 and 2: a score threshold, then lexical term coverage.

A pure module: no model, no Qdrant, no file access. `decide` takes the question and the
chunks from `retrieval.retrieve` (best first) and returns a frozen `Decision`.

Layer 1: evidence is the chunks whose score is at or above `min_score` (equal is kept),
in the given order. A chunk below the threshold is not evidence: it does not count toward
term coverage and does not reach the generator. When no chunk is kept (or there are no
chunks) the decision abstains with reason "below_threshold". `Decision.top_score` is the
first chunk's score (None for no chunks), whatever was kept.

Layer 2: the distinctive terms of the question are its words, lowercased, minus the
stopwords below and minus words shorter than 3 characters. A term is covered when its stem
equals the stem of a word in the evidence, which is the title and text of every KEPT chunk. coverage = covered terms / distinctive terms. Abstain with reason
"insufficient_term_coverage" when coverage is below `min_coverage` (equal is accepted).
A question with no distinctive terms has coverage 1.0, so only the score decides.

Coverage is lexical. A paraphrase can be wrongly rejected and a question that reuses source
words can be wrongly accepted (documented in ADR 5 and tests R19).

Stopwords (STOPWORDS): the, and, for, how, do, does, did, can, could, are, is, was, were,
be, been, with, from, that, this, these, those, what, when, where, which, who, why, have,
has, had, you, your, my, our, not, but, any, its, they, them, there, their, will, would,
should, must, may, might, because, about, into, than, then.

Stemmer (`stem`), deterministic suffix stripping, no dependency. Every strip keeps a stem of
at least 3 characters, otherwise that rule is skipped. Words are lowercase letters and digits.
1. Plural. "-ies" becomes "-y" (studies to study). "-es" is stripped only after s, x, z, ch
   or sh (boxes to box, processes to process). Otherwise a final "-s" is stripped, except
   after another "s" (charges to charge, process stays).
2. Derivational endings, repeated until none applies: "-ment", "-ing", "-ed", "-ly", "-al"
   (payment to pay, reporting and reported to report, quickly to quick, renewal to renew).
3. A doubled final consonant is reduced to one (cancelled and cancelling to cancel, billed
   to bill to bil). This runs on every word, so a word and its inflected forms agree.
4. A final "e" is dropped (charge and charged both give charg).
The stems are only compared with each other. They are not meant to be real words.
"""

import re
from dataclasses import dataclass

from northstar_rag.retrieval import RetrievedChunk

STOPWORDS = (
    "the",
    "and",
    "for",
    "how",
    "do",
    "does",
    "did",
    "can",
    "could",
    "are",
    "is",
    "was",
    "were",
    "be",
    "been",
    "with",
    "from",
    "that",
    "this",
    "these",
    "those",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "have",
    "has",
    "had",
    "you",
    "your",
    "my",
    "our",
    "not",
    "but",
    "any",
    "its",
    "they",
    "them",
    "there",
    "their",
    "will",
    "would",
    "should",
    "must",
    "may",
    "might",
    "because",
    "about",
    "into",
    "than",
    "then",
)
MIN_STEM_LENGTH = 3
MIN_TERM_LENGTH = 3
_DERIVATIONAL = ("ment", "ing", "ed", "ly", "al")
_VOWELS = "aeiou"


@dataclass(frozen=True)
class Decision:
    """The outcome of the abstention rule.

    `reason` is None, "below_threshold" or "insufficient_term_coverage". `top_score` is None
    when there are no chunks. `coverage` is None when layer 1 already abstained. `evidence`
    holds the chunks used, and is empty when abstaining.
    """

    abstain: bool
    reason: str | None
    top_score: float | None
    coverage: float | None
    evidence: tuple[RetrievedChunk, ...]


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def stem(word: str) -> str:
    """Reduce a lowercase word to a comparison stem. Rules are in the module docstring."""
    w = word
    # 1. Plural.
    if w.endswith("ies") and len(w) - 2 >= MIN_STEM_LENGTH:
        w = w[:-3] + "y"
    elif w.endswith("es") and w[:-2].endswith(("s", "x", "z", "ch", "sh")):
        if len(w) - 2 >= MIN_STEM_LENGTH:
            w = w[:-2]
    elif w.endswith("s") and not w.endswith("ss") and len(w) - 1 >= MIN_STEM_LENGTH:
        w = w[:-1]
    # 2. Derivational endings, until none applies.
    changed = True
    while changed:
        changed = False
        for suffix in _DERIVATIONAL:
            if w.endswith(suffix) and len(w) - len(suffix) >= MIN_STEM_LENGTH:
                w = w[: -len(suffix)]
                changed = True
                break
    # 3. Doubled final consonant.
    if len(w) - 1 >= MIN_STEM_LENGTH and w[-1] == w[-2] and w[-1] not in _VOWELS:
        w = w[:-1]
    # 4. Final "e".
    if w.endswith("e") and len(w) - 1 >= MIN_STEM_LENGTH:
        w = w[:-1]
    return w


def distinctive_terms(question: str) -> list[str]:
    """The question's words, lowercased, without stopwords and words under 3 characters."""
    return [
        w for w in _words(question) if len(w) >= MIN_TERM_LENGTH and w not in STOPWORDS
    ]


def decide(
    question: str,
    chunks: list[RetrievedChunk],
    *,
    min_score: float,
    min_coverage: float,
) -> Decision:
    """Keep the chunks at or above `min_score` (layer 1), then check term coverage on them.

    Abstains with "below_threshold" when none is kept. `evidence` holds the kept chunks.
    See the module docstring.
    """
    if not chunks:
        return Decision(True, "below_threshold", None, None, ())
    top_score = chunks[0].score
    kept = [chunk for chunk in chunks if chunk.score >= min_score]
    if not kept:
        return Decision(True, "below_threshold", top_score, None, ())

    terms = distinctive_terms(question)
    if terms:
        evidence_stems = {
            stem(word)
            for chunk in kept
            for word in _words(f"{chunk.title} {chunk.text}")
        }
        covered = sum(1 for term in terms if stem(term) in evidence_stems)
        coverage = covered / len(terms)
    else:
        coverage = 1.0
    if coverage < min_coverage:
        return Decision(True, "insufficient_term_coverage", top_score, coverage, ())
    return Decision(False, None, top_score, coverage, tuple(kept))
