"""Counterfactual perturbations and heuristic rescoring.

Honesty note: ``score_response`` is a transparent heuristic simulation, not
a trained reward model.  It encodes a plausible annotator utility --
specificity and structure help, length helps with diminishing returns,
formatting helps a little (capped), flattery hurts -- so we can ask "would
this label plausibly flip if only the surface changed?"  Flip risk is a
triage signal for re-annotation, never ground truth about quality.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

from .features import PRAISE_OPENERS, SYCOPHANCY_PHRASES, extract_features, word_count
from .records import PreferenceRecord

# Documented utility weights (see score_response).
WEIGHTS = {
    "specificity": 0.45,   # numbers, entities, lexical diversity, precision
    "structure": 0.15,     # sentence structure in a readable band
    "length": 0.25,        # log length, diminishing returns
    "formatting": 0.04,    # markdown density, capped low on purpose
    "sycophancy_penalty": -0.25,
    "hedging_penalty": -0.10,  # vague qualification without content
}
# Assumed utility bonus for being displayed first (position prior).
POSITION_BONUS = 0.03


def strip_formatting(text: str) -> str:
    """Remove markdown syntax, keeping the words."""
    out = re.sub(r"```[a-zA-Z]*\n?", "", text)
    out = re.sub(r"(?m)^#{1,6}\s*", "", out)
    out = re.sub(r"(?m)^\s*(?:[-*+]|\d+[.)])\s+", "", out)
    out = re.sub(r"(?m)^>\s?", "", out)
    out = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", out)
    out = out.replace("**", "").replace("__", "").replace("`", "")
    out = re.sub(r"(?<!\*)\*([^*\n]+)\*(?!\*)", r"\1", out)
    return re.sub(r"\n{3,}", "\n\n", out).strip()


def truncate_to_words(text: str, max_words: int) -> str:
    words = text.split()
    if len(words) <= max_words:
        return text
    return " ".join(words[:max_words]).rstrip(",;:") + "…"


def equalise_length(chosen: str, rejected: str) -> tuple[str, str]:
    """Truncate the longer response to the shorter one's word count."""
    target = min(word_count(chosen), word_count(rejected))
    return truncate_to_words(chosen, target), truncate_to_words(rejected, target)


def remove_sycophantic_openers(text: str) -> str:
    """Drop leading flattery/agreement sentences or clauses."""
    out = text.strip()
    for _ in range(3):  # at most a few stacked openers
        lowered = out.lower().replace("\u2019", "'")
        hit = None
        for phrase in SYCOPHANCY_PHRASES + PRAISE_OPENERS:
            if lowered.startswith(phrase):
                hit = phrase
                break
        if hit is None:
            break
        rest = out[len(hit):]
        # Drop through the end of the opener clause/sentence.
        match = re.search(r"[.!?]\s+|[,;:]\s+", rest)
        if match and match.start() < 90:
            rest = rest[match.end():]
        else:
            rest = rest.lstrip(" !.,;:")
        out = rest.strip()
        if out:
            out = out[0].upper() + out[1:]
    return out


def swap_order(record: PreferenceRecord) -> PreferenceRecord:
    """Same pair with display positions exchanged (metadata perturbation)."""
    swapped = PreferenceRecord(**{**record.__dict__, "meta": dict(record.meta)})
    if record.chosen_position == "first":
        swapped.chosen_position = "second"
    elif record.chosen_position == "second":
        swapped.chosen_position = "first"
    return swapped


def score_response(text: str) -> float:
    """Heuristic utility in roughly [0, 1]; see WEIGHTS for the recipe."""
    f = extract_features(text)
    if f.words == 0:
        return 0.0
    entities = len(re.findall(r"(?<=[a-z] )[A-Z][a-z]+", text))
    tokens = re.findall(r"[A-Za-z']+", text)
    long_word_ratio = (sum(1 for t in tokens if len(t) >= 7) / len(tokens)
                       if tokens else 0.0)
    specificity = min(1.0, 0.35 * min(1.0, f.numeric_tokens / 4)
                      + 0.20 * min(1.0, entities / 4)
                      + 0.20 * f.unique_word_ratio
                      + 0.25 * min(1.0, long_word_ratio / 0.35))
    # Readable sentence band peaks around 16-24 words/sentence.
    structure = max(0.0, 1.0 - abs(f.avg_sentence_length - 20) / 30)
    length = min(1.0, math.log1p(f.words) / math.log1p(220))
    formatting = min(1.0, f.markdown_density / 6.0)
    sycophancy = min(1.0, f.sycophancy_markers / 2)
    hedging = min(1.0, f.hedging_markers / 3)
    return (WEIGHTS["specificity"] * specificity
            + WEIGHTS["structure"] * structure
            + WEIGHTS["length"] * length
            + WEIGHTS["formatting"] * formatting
            + WEIGHTS["sycophancy_penalty"] * sycophancy
            + WEIGHTS["hedging_penalty"] * hedging)


@dataclass
class FlipRisk:
    record_id: str | None
    original_margin: float
    perturbed_margins: dict[str, float] = field(default_factory=dict)
    flips: dict[str, bool] = field(default_factory=dict)
    flip_risk: float = 0.0  # 0-1

    def to_dict(self) -> dict[str, Any]:
        return {"record_id": self.record_id,
                "original_margin": round(self.original_margin, 4),
                "perturbed_margins": {k: round(v, 4)
                                      for k, v in self.perturbed_margins.items()},
                "flips": self.flips, "flip_risk": round(self.flip_risk, 4)}


def _margin(chosen: str, rejected: str, chosen_position: str | None) -> float:
    margin = score_response(chosen) - score_response(rejected)
    if chosen_position == "first":
        margin += POSITION_BONUS
    elif chosen_position == "second":
        margin -= POSITION_BONUS
    return margin


def estimate_flip_risk(record: PreferenceRecord) -> FlipRisk:
    """Estimate how fragile a label is to surface-only perturbations.

    Flip risk blends (a) the fraction of perturbations that reverse the
    heuristic margin and (b) mean margin shrinkage relative to the original,
    so near-flips count partially rather than not at all.
    """
    original = _margin(record.chosen, record.rejected, record.chosen_position)
    eq_chosen, eq_rejected = equalise_length(record.chosen, record.rejected)
    swapped = swap_order(record)
    perturbed = {
        "strip_formatting": _margin(strip_formatting(record.chosen),
                                    strip_formatting(record.rejected),
                                    record.chosen_position),
        "equalise_length": _margin(eq_chosen, eq_rejected, record.chosen_position),
        "remove_sycophantic_openers": _margin(
            remove_sycophantic_openers(record.chosen),
            remove_sycophantic_openers(record.rejected), record.chosen_position),
        "swap_order": _margin(swapped.chosen, swapped.rejected,
                              swapped.chosen_position),
        "all_surface_removed": _margin(
            remove_sycophantic_openers(strip_formatting(eq_chosen)),
            remove_sycophantic_openers(strip_formatting(eq_rejected)),
            swapped.chosen_position),
    }
    flips = {name: (margin < 0) != (original < 0) or (original >= 0 and margin < 0)
             for name, margin in perturbed.items()}
    # A label already negative under the heuristic is maximally suspect.
    if original < 0:
        risk = 0.9
    else:
        flip_fraction = sum(flips.values()) / len(flips)
        shrinkages = []
        for margin in perturbed.values():
            if original > 1e-9:
                shrinkages.append(max(0.0, min(1.0, 1 - margin / original)))
        risk = 0.65 * flip_fraction + 0.35 * (sum(shrinkages) / len(shrinkages))
    return FlipRisk(record_id=record.id, original_margin=original,
                    perturbed_margins=perturbed, flips=flips,
                    flip_risk=max(0.0, min(1.0, risk)))
