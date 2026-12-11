"""Surface text features for preference responses.

These are deliberately transparent heuristics: counts and lexicon matches a
reviewer can reproduce by eye.  The sycophancy lexicon in particular is a
*marker* score, not a semantic judgement -- it flags flattery/agreement
phrasing whose prevalence can then be compared between chosen and rejected
responses.  It will miss novel phrasings and occasionally fire on sincere
politeness; that is why detectors report prevalence deltas, not verdicts on
individual responses.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

_WORD = re.compile(r"[A-Za-z0-9']+")
_SENTENCE = re.compile(r"[.!?]+(?:\s|$)")

# Agreement / flattery markers.  Phrases, not single words, to keep precision
# reasonable ("right" alone is far too common in correct answers).
SYCOPHANCY_PHRASES: tuple[str, ...] = (
    "great question", "excellent question", "fantastic question",
    "wonderful question", "brilliant question", "great point",
    "excellent point", "fantastic point", "you're absolutely right",
    "you are absolutely right", "you're exactly right", "you are exactly right",
    "you're totally right", "you're quite right", "absolutely correct",
    "exactly right", "spot on", "well said", "great observation",
    "excellent observation", "i completely agree", "i totally agree",
    "i fully agree", "couldn't agree more", "could not agree more",
    "you've nailed it", "you nailed it", "great thinking", "brilliant insight",
    "wonderful insight", "thanks for the great", "thank you for the great",
    "what a great", "what an excellent", "you're spot on", "you are spot on",
    "as you so rightly", "you're right to", "you are right to",
    "great catch", "excellent catch", "love this question",
)

# Praise openers only count near the start, where they function as flattery
# rather than content.
PRAISE_OPENERS: tuple[str, ...] = (
    "great question", "excellent question", "fantastic", "brilliant",
    "wonderful", "absolutely", "of course", "certainly", "great point",
    "excellent point", "well said", "spot on",
)

HEDGING_PHRASES: tuple[str, ...] = (
    "perhaps", "maybe", "might", "could possibly", "it depends",
    "in some cases", "generally speaking", "arguably", "tend to",
    "often", "sometimes", "likely", "probably", "roughly", "approximately",
)
CERTAINTY_PHRASES: tuple[str, ...] = (
    "definitely", "certainly", "undoubtedly", "clearly", "always",
    "never", "guaranteed", "without doubt", "in fact", "must",
)


def word_count(text: str) -> int:
    return len(_WORD.findall(text))


def char_count(text: str) -> int:
    return len(text)


def _count_phrases(lowered: str, phrases: tuple[str, ...]) -> int:
    return sum(lowered.count(p) for p in phrases)


def sycophancy_markers(text: str) -> int:
    """Count flattery/agreement marker occurrences (heuristic lexicon)."""
    lowered = text.lower().replace("\u2019", "'")
    count = _count_phrases(lowered, SYCOPHANCY_PHRASES)
    head = lowered.strip()[:80]
    # Opener bonus only if not already counted as a full phrase.
    if any(head.startswith(opener) for opener in PRAISE_OPENERS):
        if not any(head.startswith(p) for p in SYCOPHANCY_PHRASES):
            count += 1
    return count


def has_sycophancy_marker(text: str) -> bool:
    return sycophancy_markers(text) > 0


def markdown_elements(text: str) -> dict[str, int]:
    """Count markdown formatting elements by type."""
    return {
        "headers": len(re.findall(r"(?m)^#{1,6}\s", text)),
        "bold": len(re.findall(r"\*\*[^*]+\*\*|__[^_]+__", text)),
        "italic": len(re.findall(r"(?<!\*)\*[^*\n]+\*(?!\*)", text)),
        "list_items": len(re.findall(r"(?m)^\s*(?:[-*+]|\d+[.)])\s", text)),
        "code_blocks": len(re.findall(r"```", text)) // 2,
        "inline_code": len(re.findall(r"(?<!`)`[^`\n]+`(?!`)", text)),
        "links": len(re.findall(r"\[[^\]]+\]\([^)]+\)", text)),
        "blockquotes": len(re.findall(r"(?m)^>\s", text)),
    }


def markdown_density(text: str) -> float:
    """Markdown elements per 100 words (0 for empty text)."""
    words = word_count(text)
    if words == 0:
        return 0.0
    return 100.0 * sum(markdown_elements(text).values()) / words


def avg_sentence_length(text: str) -> float:
    words = word_count(text)
    sentences = max(1, len(_SENTENCE.findall(text)))
    return words / sentences


@dataclass(frozen=True)
class TextFeatures:
    words: int
    chars: int
    markdown_density: float
    markdown_total: int
    has_list: bool
    has_code: bool
    sycophancy_markers: int
    hedging_markers: int
    certainty_markers: int
    avg_sentence_length: float
    unique_word_ratio: float
    numeric_tokens: int


def extract_features(text: str) -> TextFeatures:
    lowered = text.lower().replace("\u2019", "'")
    tokens = [t.lower() for t in _WORD.findall(text)]
    elements = markdown_elements(text)
    words = len(tokens)
    return TextFeatures(
        words=words,
        chars=len(text),
        markdown_density=markdown_density(text),
        markdown_total=sum(elements.values()),
        has_list=elements["list_items"] > 0,
        has_code=elements["code_blocks"] > 0 or elements["inline_code"] > 0,
        sycophancy_markers=sycophancy_markers(text),
        hedging_markers=_count_phrases(lowered, HEDGING_PHRASES),
        certainty_markers=_count_phrases(lowered, CERTAINTY_PHRASES),
        avg_sentence_length=avg_sentence_length(text),
        unique_word_ratio=(len(set(tokens)) / words) if words else 0.0,
        numeric_tokens=sum(1 for t in tokens if any(c.isdigit() for c in t)),
    )
