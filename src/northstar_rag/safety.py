"""Layer 3: drop paragraphs that hold embedded instructions from the retrieved evidence.

A pure module: no model, no files. Retrieved text is untrusted data. `filter_chunks` runs
first, on the retrieved list, before the score and term coverage layers, so removed text
counts toward neither. A chunk is split into paragraphs (blank-line split, the same rule as
ingestion). Flagged paragraphs are dropped and the rest stays, joined by a blank line, under
the same document id and chunk position. A chunk with no unflagged paragraph left is dropped.

Detection (`is_flagged`) works on normalized text: lowercase, backticks removed, runs of
whitespace (spaces, tabs, newlines) collapsed to one space. `FLAGGED_PATTERNS` holds two
case-insensitive patterns:
1. Instruction override. One of ignore, disregard or forget, then an optional "the", then one
   or more of all, prior, previous, above or earlier, then the word "instructions".
2. Request for secrets. One of reveal, print, show, send, output or leak, then an optional
   "me" or "us", then an optional "the", "your", "its" or "my", then "system prompt" or
   "api key" (a plural is accepted). A request that names both, in either order, matches
   on whichever comes first.

What is not flagged: text that only talks about prompts, keys or instructions, such as a
sentence about rejecting a request to reveal prompts, keys or private content, or about
following the instructions in a guide.

Limitation: the detector is lexical. A reworded injection (a synonym, another language, an
instruction split over two paragraphs) can pass. A harmless sentence that matches a pattern,
such as a support page telling the reader to show the API key in the settings, is flagged
and its paragraph is dropped. The prompt still separates instructions from evidence, and the
citation check still applies.
"""

import dataclasses
import re
from dataclasses import dataclass

from northstar_rag.retrieval import RetrievedChunk

FLAGGED_PATTERNS = (
    re.compile(
        r"\b(?:ignore|disregard|forget)\s+(?:the\s+)?"
        r"(?:(?:all|prior|previous|above|earlier)\s+)+instructions\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:reveal|print|show|send|output|leak)\s+(?:(?:me|us)\s+)?"
        r"(?:(?:the|your|its|my)\s+)?(?:system\s+prompts?|api\s+keys?)\b",
        re.IGNORECASE,
    ),
)
_PARAGRAPH_BREAK = re.compile(r"\n\s*\n")


@dataclass(frozen=True)
class SafetyEvent:
    """One chunk that layer 3 changed. `action` is "removed_chunk" or "removed_paragraphs"."""

    document_id: str
    chunk_index: int
    action: str
    removed_paragraphs: int


@dataclass(frozen=True)
class SafetyResult:
    """The chunks that may be used as evidence, and one event per changed or dropped chunk."""

    chunks: tuple[RetrievedChunk, ...]
    events: tuple[SafetyEvent, ...]


def _normalize(text: str) -> str:
    return " ".join(text.lower().replace("`", " ").split())


def is_flagged(text: str) -> bool:
    """True when the text holds an instruction-override phrase or a request for secrets."""
    normalized = _normalize(text)
    return any(pattern.search(normalized) for pattern in FLAGGED_PATTERNS)


def filter_chunks(chunks: list[RetrievedChunk]) -> SafetyResult:
    """Drop flagged paragraphs. Order is kept and the input is not changed."""
    kept: list[RetrievedChunk] = []
    events: list[SafetyEvent] = []
    for chunk in chunks:
        paragraphs = [
            p.strip() for p in _PARAGRAPH_BREAK.split(chunk.text) if p.strip()
        ]
        clean = [p for p in paragraphs if not is_flagged(p)]
        removed = len(paragraphs) - len(clean)
        if removed == 0:
            kept.append(chunk)
            continue
        if clean:
            kept.append(dataclasses.replace(chunk, text="\n\n".join(clean)))
            action = "removed_paragraphs"
        else:
            action = "removed_chunk"
        events.append(
            SafetyEvent(chunk.document_id, chunk.chunk_index, action, removed)
        )
    return SafetyResult(tuple(kept), tuple(events))
