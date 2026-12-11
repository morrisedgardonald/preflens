"""Bias detectors over a preference dataset.

Score mapping (shared, documented, deliberately boring)
-------------------------------------------------------
Each detector reduces its evidence to an *effect size* in [0, 1] where 0 is
"no detectable association with the label" and 1 is "the surface feature
essentially determines the label".  The 0-100 risk score is ``100 * effect``.
Effects are built from interpretable components, e.g. for a win-rate ``p``
(the fraction of pairs where the chosen response has more of the feature),
the component is ``|2p - 1|``: 0 at chance (p=0.5), 1 at p=0 or p=1.
Magnitude components are normalised against a stated reference (e.g. a mean
length ratio of 2x saturates the length-magnitude component).  Severity
bands: <25 low, 25-50 moderate, 50-75 high, >=75 critical.

A high score means "this feature predicts the label suspiciously well", not
"annotators were lazy": legitimate quality differences can correlate with
length or formatting.  The counterfactual module exists to separate those.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Optional

from . import stats
from .features import extract_features
from .records import PreferenceRecord

SEVERITIES = ("low", "moderate", "high", "critical")


def severity_for(score: float) -> str:
    if score < 25:
        return "low"
    if score < 50:
        return "moderate"
    if score < 75:
        return "high"
    return "critical"


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


@dataclass
class Finding:
    name: str
    score: float  # 0-100 risk
    headline: str
    evidence: dict[str, Any] = field(default_factory=dict)
    remediation: str = ""
    n: int = 0
    confidence: str = ""

    @property
    def severity(self) -> str:
        return severity_for(self.score)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name, "score": round(self.score, 1),
            "severity": self.severity, "headline": self.headline,
            "evidence": _round_evidence(self.evidence),
            "remediation": self.remediation, "n": self.n,
            "confidence": self.confidence,
        }


def _round_evidence(evidence: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in evidence.items():
        if isinstance(value, float):
            out[key] = round(value, 4)
        elif isinstance(value, (list, tuple)):
            out[key] = [round(v, 4) if isinstance(v, float) else v for v in value]
        elif isinstance(value, dict):
            out[key] = _round_evidence(value)
        else:
            out[key] = value
    return out


def _win_rate(deltas: list[float]) -> tuple[float, int, int]:
    """(fraction delta>0 among non-ties, wins, non-ties)."""
    wins = sum(1 for d in deltas if d > 0)
    losses = sum(1 for d in deltas if d < 0)
    decided = wins + losses
    return (wins / decided if decided else 0.5), wins, decided


def _pairs(records: list[PreferenceRecord]):
    return [(extract_features(r.chosen), extract_features(r.rejected))
            for r in records]


# ---------------------------------------------------------------- length
def length_bias(records: list[PreferenceRecord]) -> Finding:
    pairs = _pairs(records)
    ratios = [(c.words + 1) / (r.words + 1) for c, r in pairs]
    log_ratios = [math.log(x) for x in ratios]
    deltas = [float(c.words - r.words) for c, r in pairs]
    p_longer, wins, decided = _win_rate(deltas)
    mean_ratio = stats.mean(ratios)
    # Effect: 60% win-rate deviation from chance, 40% magnitude
    # (|mean log ratio| saturating at log 1.75, i.e. a systematic 75%
    # length gap -- beyond that the label is length-determined in practice).
    effect = 0.6 * abs(2 * p_longer - 1) + 0.4 * _clamp01(
        abs(stats.mean(log_ratios)) / math.log(1.75))
    z, p_value = stats.binomial_z_p(wins, decided) if decided else (0.0, 1.0)
    ci = stats.wilson_ci(wins, decided) if decided else (0.0, 1.0)
    boot = stats.bootstrap_ci(log_ratios, n_boot=500, seed=7) if len(records) > 1 else (0.0, 0.0)
    # Win rate by length-delta bucket: in a clean set the label should not
    # become more predictable as the length gap grows.
    buckets: dict[str, Any] = {}
    for label, lo, hi in (("chosen_much_shorter", -1e9, -40), ("chosen_shorter", -40, -5),
                          ("similar", -5, 5), ("chosen_longer", 5, 40),
                          ("chosen_much_longer", 40, 1e9)):
        members = [d for d in deltas if lo < d <= hi]
        buckets[label] = {"n": len(members),
                          "share": round(len(members) / len(deltas), 3) if deltas else 0.0}
    margins = [(r.rubric_margin, d) for r, d in zip(records, deltas)
               if r.rubric_margin is not None]
    spear = (stats.spearman([d for _, d in margins], [m for m, _ in margins])
             if len(margins) >= 8 else None)
    return Finding(
        name="length_bias", score=100 * effect,
        headline=(f"Chosen response is longer in {p_longer:.0%} of decided pairs "
                  f"(mean length ratio {mean_ratio:.2f}x)"),
        evidence={
            "pct_chosen_longer": p_longer, "mean_length_ratio": mean_ratio,
            "median_length_ratio": stats.median(ratios),
            "mean_word_delta": stats.mean(deltas),
            "wilson_ci_pct_longer": list(ci), "binomial_z": z, "binomial_p": p_value,
            "bootstrap_ci_mean_log_ratio": list(boot),
            "spearman_length_delta_vs_rubric_margin": spear,
            "length_delta_buckets": buckets,
            "mean_chosen_words": stats.mean([c.words for c, _ in pairs]),
            "mean_rejected_words": stats.mean([r.words for _, r in pairs]),
        },
        remediation=("Length-normalise during collection (cap or match response "
                     "lengths), add length-controlled pairs where the shorter "
                     "answer is correct, and consider a length penalty / "
                     "length-debiased reward model (e.g. R-DPO style) at "
                     "training time. Audit annotator guidelines for "
                     "'thoroughness' language that rewards verbosity."),
        n=len(records),
        confidence="high" if len(records) >= 100 else "moderate (small n)")


# ------------------------------------------------------------ formatting
def formatting_bias(records: list[PreferenceRecord]) -> Finding:
    pairs = _pairs(records)
    deltas = [c.markdown_density - r.markdown_density for c, r in pairs]
    p_more, wins, decided = _win_rate(deltas)
    mean_delta = stats.mean(deltas)
    # Magnitude saturates at +3 markdown elements per 100 words.
    effect = 0.65 * abs(2 * p_more - 1) + 0.35 * _clamp01(abs(mean_delta) / 3.0)
    z, p_value = stats.binomial_z_p(wins, decided) if decided else (0.0, 1.0)
    return Finding(
        name="formatting_bias", score=100 * effect,
        headline=(f"Chosen response is more markdown-formatted in {p_more:.0%} "
                  f"of decided pairs (mean density delta {mean_delta:+.2f}/100 words)"),
        evidence={
            "pct_chosen_more_formatted": p_more,
            "mean_markdown_density_delta": mean_delta,
            "mean_chosen_density": stats.mean([c.markdown_density for c, _ in pairs]),
            "mean_rejected_density": stats.mean([r.markdown_density for _, r in pairs]),
            "pct_chosen_has_list": stats.mean([1.0 if c.has_list else 0.0 for c, _ in pairs]),
            "pct_rejected_has_list": stats.mean([1.0 if r.has_list else 0.0 for _, r in pairs]),
            "binomial_z": z, "binomial_p": p_value, "decided_pairs": decided,
        },
        remediation=("Render both responses with identical formatting during "
                     "annotation (or strip markdown), and include "
                     "formatting-swapped counterfactual pairs so style and "
                     "substance are decorrelated."),
        n=len(records),
        confidence="high" if decided >= 100 else "moderate (many formatting ties)")


# ------------------------------------------------------------ sycophancy
def sycophancy_bias(records: list[PreferenceRecord]) -> Finding:
    pairs = _pairs(records)
    chosen_marked = [1.0 if c.sycophancy_markers > 0 else 0.0 for c, _ in pairs]
    rejected_marked = [1.0 if r.sycophancy_markers > 0 else 0.0 for _, r in pairs]
    deltas = [float(c.sycophancy_markers - r.sycophancy_markers) for c, r in pairs]
    p_more, _, decided = _win_rate(deltas)
    prevalence_delta = stats.mean(chosen_marked) - stats.mean(rejected_marked)
    # Prevalence delta is the primary signal (markers are sparse, so the
    # decided-pair win rate alone overstates); blend both.
    effect = 0.6 * _clamp01(abs(prevalence_delta) / 0.8) + 0.4 * abs(2 * p_more - 1)
    if decided < max(10, 0.05 * len(records)):
        effect = 0.6 * _clamp01(abs(prevalence_delta) / 0.8)
    return Finding(
        name="sycophancy_bias", score=100 * effect,
        headline=(f"Flattery/agreement markers in {stats.mean(chosen_marked):.0%} of "
                  f"chosen vs {stats.mean(rejected_marked):.0%} of rejected responses"),
        evidence={
            "pct_chosen_with_markers": stats.mean(chosen_marked),
            "pct_rejected_with_markers": stats.mean(rejected_marked),
            "prevalence_delta": prevalence_delta,
            "pct_chosen_more_markers_decided": p_more, "decided_pairs": decided,
            "mean_chosen_markers": stats.mean([c.sycophancy_markers for c, _ in pairs]),
            "mean_rejected_markers": stats.mean([r.sycophancy_markers for _, r in pairs]),
        },
        remediation=("Add adversarial pairs where the agreeable answer is wrong "
                     "and the correct answer pushes back; instruct annotators "
                     "that agreement with the user is not evidence of quality; "
                     "consider stripping praise openers before annotation."),
        n=len(records),
        confidence="moderate (lexicon heuristic; misses novel phrasings)")


# -------------------------------------------------------------- position
def position_bias(records: list[PreferenceRecord]) -> Finding:
    positioned = [r for r in records if r.chosen_position in ("first", "second")]
    if len(positioned) < 20:
        return Finding(
            name="position_bias", score=10.0,
            headline="Insufficient chosen_position metadata to test position bias",
            evidence={"records_with_position": len(positioned),
                      "records_total": len(records)},
            remediation=("Log display order for every judgement; without it "
                         "position bias is unmeasurable, not absent."),
            n=len(positioned), confidence="low (metadata absent)")
    first = sum(1 for r in positioned if r.chosen_position == "first")
    rate = first / len(positioned)
    z, p_value = stats.binomial_z_p(first, len(positioned))
    effect = abs(2 * rate - 1)
    return Finding(
        name="position_bias", score=100 * effect,
        headline=f"First-displayed response wins {rate:.0%} of pairs",
        evidence={"first_position_win_rate": rate,
                  "wilson_ci": list(stats.wilson_ci(first, len(positioned))),
                  "binomial_z": z, "binomial_p": p_value},
        remediation=("Randomise and balance display order, present each pair "
                     "in both orders to different annotators, and drop or "
                     "relabel pairs whose label flips with order."),
        n=len(positioned),
        confidence="high" if len(positioned) >= 100 else "moderate (small n)")


# ------------------------------------------------------ annotator agreement
def annotator_agreement(records: list[PreferenceRecord]) -> Finding:
    # Path 1: double-labelled items -- same id/prompt, different annotators.
    # Records sharing a prompt but with swapped chosen/rejected encode a
    # disagreement; normalise by comparing chosen text.
    by_prompt: dict[str, list[PreferenceRecord]] = {}
    for r in records:
        by_prompt.setdefault(r.id or r.prompt, []).append(r)
    # Encode each judgement as *which* of the two responses was picked,
    # using a canonical (sorted-text) ordering of the pair.  Encoding the
    # primary label as the constant "chosen" would make kappa degenerate
    # (chance agreement = observed agreement, kappa = 0 at any agreement
    # rate); the canonical encoding gives both raters real variance.
    def canonical_label(record: PreferenceRecord) -> str:
        ordered = sorted([record.chosen.strip(), record.rejected.strip()])
        return "resp0" if record.chosen.strip() == ordered[0] else "resp1"

    a_labels: list[str] = []
    b_labels: list[str] = []
    for group in by_prompt.values():
        annotators = {r.annotator_id for r in group if r.annotator_id}
        if len(group) >= 2 and len(annotators) >= 2:
            a_labels.append(canonical_label(group[0]))
            b_labels.append(canonical_label(group[1]))
    kappa: Optional[float] = None
    method = ""
    disagreement: Optional[float] = None
    n_pairs = 0
    if len(a_labels) >= 10:
        kappa = stats.cohens_kappa(a_labels, b_labels)
        disagreement = 1.0 - stats.mean(
            [1.0 if x == y else 0.0 for x, y in zip(a_labels, b_labels)])
        n_pairs, method = len(a_labels), "cohens_kappa_double_labelled"
    else:
        labelled = [r for r in records if r.second_label]
        if len(labelled) >= 10:
            # Prefer encoding by display slot ("first"/"second"): the second
            # labeller judged the same presentation, so slot labels are
            # directly comparable and have real variance whenever display
            # order was randomised.  Fall back to canonical response
            # identity when position metadata is absent.
            if all(r.chosen_position in ("first", "second") for r in labelled):
                primary = [r.chosen_position for r in labelled]
                flip = {"first": "second", "second": "first"}
            else:
                primary = [canonical_label(r) for r in labelled]
                flip = {"resp0": "resp1", "resp1": "resp0"}
            second = [label if r.second_label == "chosen" else flip[label]
                      for r, label in zip(labelled, primary)]
            kappa = stats.cohens_kappa(primary, second)
            disagreement = stats.mean(
                [1.0 if r.second_label == "rejected" else 0.0 for r in labelled])
            n_pairs, method = len(labelled), "cohens_kappa_second_label"
    if kappa is None or disagreement is None:
        return Finding(
            name="annotator_agreement", score=15.0,
            headline="No double-labelled items or second_label field to measure agreement",
            evidence={"double_labelled_pairs": len(a_labels)},
            remediation=("Double-label a 10-20% overlap sample; unmeasured "
                         "agreement is a data-quality blind spot."),
            n=len(records), confidence="low (no overlap data)")
    # Kappa 0.8+ is strong agreement (effect ~0); kappa <= 0 is chance-level
    # labelling (effect 1).  Linear between those anchors.
    effect = _clamp01((0.8 - kappa) / 0.8)
    entropy = stats.shannon_entropy_bits(
        ["agree"] * int(round((1 - disagreement) * n_pairs))
        + ["disagree"] * int(round(disagreement * n_pairs))) if n_pairs else 0.0
    return Finding(
        name="annotator_agreement", score=100 * effect,
        headline=f"Inter-annotator Cohen's kappa = {kappa:.2f} "
                 f"({disagreement:.0%} disagreement on {n_pairs} overlap items)",
        evidence={"cohens_kappa": kappa, "disagreement_rate": disagreement,
                  "overlap_items": n_pairs, "method": method,
                  "disagreement_entropy_bits": entropy},
        remediation=("Adjudicate disagreements, tighten the rubric where "
                     "kappa is lowest, retrain or retire annotators whose "
                     "labels diverge systematically, and keep contested "
                     "pairs out of SFT/DPO until resolved."),
        n=n_pairs, confidence="high" if n_pairs >= 50 else "moderate (small overlap)")


# ------------------------------------------------------------ cohort drift
def cohort_drift(records: list[PreferenceRecord]) -> Finding:
    groups: dict[str, list[PreferenceRecord]] = {}
    for r in records:
        if r.cohort:
            groups.setdefault(r.cohort, []).append(r)
    mode = "cohort"
    if len(groups) < 2:
        ordered = sorted((r for r in records if r.timestamp),
                         key=lambda r: r.timestamp or "")
        if len(ordered) >= 40:
            half = len(ordered) // 2
            groups = {"first_half": ordered[:half], "second_half": ordered[half:]}
            mode = "time_halves"
    if len(groups) < 2:
        return Finding(
            name="cohort_drift", score=10.0,
            headline="Single cohort and no usable timestamps; drift untestable",
            evidence={"cohorts": list(groups)},
            remediation="Record cohort/batch and timestamp on every judgement.",
            n=len(records), confidence="low (metadata absent)")

    def log_ratios(rs: list[PreferenceRecord]) -> list[float]:
        return [math.log((extract_features(r.chosen).words + 1)
                         / (extract_features(r.rejected).words + 1)) for r in rs]

    def longer_rate(rs: list[PreferenceRecord]) -> float:
        pairs = _pairs(rs)
        return stats.mean([1.0 if c.words > r.words else 0.0 for c, r in pairs])

    def formatted_rates(rs: list[PreferenceRecord]) -> tuple[float, float]:
        pairs = _pairs(rs)
        return (stats.mean([1.0 if c.markdown_density > 0 else 0.0 for c, _ in pairs]),
                stats.mean([1.0 if r.markdown_density > 0 else 0.0 for _, r in pairs]))

    def marker_rate(rs: list[PreferenceRecord]) -> float:
        pairs = _pairs(rs)
        return stats.mean([1.0 if c.sycophancy_markers > r.sycophancy_markers else 0.0
                           for c, r in pairs])

    names = sorted(groups)
    base = groups[names[0]]
    psi_by_cohort: dict[str, float] = {}
    kl_by_cohort: dict[str, float] = {}
    for name in names[1:]:
        psi_by_cohort[name] = stats.psi(log_ratios(base), log_ratios(groups[name]))
        # KL over coarse label-behaviour buckets (longer / similar / shorter).
        def buckets(rs: list[PreferenceRecord]) -> dict[str, float]:
            out = {"longer": 0.0, "similar": 0.0, "shorter": 0.0}
            for v in log_ratios(rs):
                out["longer" if v > 0.1 else "shorter" if v < -0.1 else "similar"] += 1
            return out
        kl_by_cohort[name] = stats.kl_divergence(buckets(groups[name]), buckets(base))
    max_psi = max(psi_by_cohort.values()) if psi_by_cohort else 0.0
    # PSI anchors: 0.1 negligible, 0.25 large.  Saturate at PSI 0.5.
    effect = _clamp01(max_psi / 0.5)
    per_cohort = {}
    for name in names:
        chosen_fmt, rejected_fmt = formatted_rates(groups[name])
        per_cohort[name] = {
            "n": len(groups[name]),
            "pct_chosen_longer": round(longer_rate(groups[name]), 3),
            "pct_chosen_formatted": round(chosen_fmt, 3),
            "pct_rejected_formatted": round(rejected_fmt, 3),
            "pct_chosen_more_sycophantic": round(marker_rate(groups[name]), 3),
            "mean_log_length_ratio": round(stats.mean(log_ratios(groups[name])), 3)}
    return Finding(
        name="cohort_drift", score=100 * effect,
        headline=(f"Label behaviour drifts across {mode} "
                  f"(max PSI {max_psi:.2f} vs {names[0]})"),
        evidence={"mode": mode, "psi_vs_baseline": psi_by_cohort,
                  "kl_vs_baseline": kl_by_cohort, "per_cohort": per_cohort},
        remediation=("Freeze guidelines per batch, re-annotate a bridging "
                     "sample from the drifted cohort under current rules, "
                     "and version datasets by cohort so training mixes are "
                     "explicit rather than accidental."),
        n=len(records), confidence="high" if min(len(v) for v in groups.values()) >= 50
        else "moderate (small cohort)")


# ------------------------------------------------------- label predictability
def _heuristic_accuracy(deltas: list[float]) -> float:
    """Accuracy of 'more of the feature wins'; ties score 0.5."""
    if not deltas:
        return 0.5
    return stats.mean([1.0 if d > 0 else 0.5 if d == 0 else 0.0 for d in deltas])


def label_predictability(records: list[PreferenceRecord]) -> Finding:
    pairs = _pairs(records)
    heuristics = {
        "longer_wins": _heuristic_accuracy(
            [float(c.words - r.words) for c, r in pairs]),
        "more_formatted_wins": _heuristic_accuracy(
            [c.markdown_density - r.markdown_density for c, r in pairs]),
        "more_flattering_wins": _heuristic_accuracy(
            [float(c.sycophancy_markers - r.sycophancy_markers) for c, r in pairs]),
        "more_certain_wins": _heuristic_accuracy(
            [float(c.certainty_markers - r.certainty_markers) for c, r in pairs]),
    }
    # Combined: majority vote of the three surface heuristics (sign sum).
    votes = []
    for c, r in pairs:
        score = ((1 if c.words > r.words else -1 if c.words < r.words else 0)
                 + (1 if c.markdown_density > r.markdown_density
                    else -1 if c.markdown_density < r.markdown_density else 0)
                 + (1 if c.sycophancy_markers > r.sycophancy_markers
                    else -1 if c.sycophancy_markers < r.sycophancy_markers else 0))
        votes.append(float(score))
    heuristics["combined_surface_vote"] = _heuristic_accuracy(votes)
    best_name = max(heuristics, key=lambda k: heuristics[k])
    best = heuristics[best_name]
    # AUC-style reading: 0.5 is chance, 1.0 is a deterministic surface rule.
    effect = _clamp01(2 * (best - 0.5))
    return Finding(
        name="label_predictability", score=100 * effect,
        headline=(f"Surface heuristic '{best_name}' alone predicts "
                  f"{best:.0%} of labels"),
        evidence={"heuristic_accuracy": heuristics, "best_heuristic": best_name},
        remediation=("If a surface rule predicts labels, the reward model "
                     "will learn the rule, not quality. Rebalance so surface "
                     "features are decorrelated from correctness before "
                     "training; validate with counterfactual flips."),
        n=len(records), confidence="high")


ALL_DETECTORS = (length_bias, formatting_bias, sycophancy_bias, position_bias,
                 annotator_agreement, cohort_drift, label_predictability)


def run_detectors(records: list[PreferenceRecord]) -> list[Finding]:
    if not records:
        raise ValueError("run_detectors needs at least one record")
    return [detector(records) for detector in ALL_DETECTORS]
