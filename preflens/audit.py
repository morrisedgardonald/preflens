"""Audit orchestration: findings -> overall risk, report, cleaned export.

Overall risk = 0.6 * weighted mean of detector scores + 0.4 * worst
detector score.  The max term exists because a single severe bias (say,
labels determined by length) should not be diluted to "moderate" by six
healthy detectors -- in RLHF, one exploitable surface rule is enough for
the policy to find it.  Grades: A <18, B <32, C <48, D <65, F >=65
(A = clean enough to train on, F = fix the data first).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Union

from . import stats
from .counterfactual import estimate_flip_risk
from .detectors import Finding, run_detectors, severity_for
from .features import extract_features
from .records import PreferenceRecord

DETECTOR_WEIGHTS = {
    "length_bias": 0.22, "formatting_bias": 0.12, "sycophancy_bias": 0.18,
    "position_bias": 0.12, "annotator_agreement": 0.12,
    "cohort_drift": 0.10, "label_predictability": 0.14,
}


def grade_for(score: float) -> str:
    for limit, grade in ((18, "A"), (32, "B"), (48, "C"), (65, "D")):
        if score < limit:
            return grade
    return "F"


@dataclass
class AuditReport:
    n_records: int
    findings: list[Finding]
    overall_risk: float
    summary: dict[str, Any] = field(default_factory=dict)
    suspect_pair_ids: list[str] = field(default_factory=list)
    flip_risk: dict[str, Any] = field(default_factory=dict)

    @property
    def grade(self) -> str:
        return grade_for(self.overall_risk)

    @property
    def severity(self) -> str:
        return severity_for(self.overall_risk)

    @property
    def top_finding(self) -> Optional[Finding]:
        return max(self.findings, key=lambda f: f.score) if self.findings else None

    def finding(self, name: str) -> Optional[Finding]:
        return next((f for f in self.findings if f.name == name), None)

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_records": self.n_records,
            "overall_risk": round(self.overall_risk, 1),
            "grade": self.grade, "severity": self.severity,
            "summary": self.summary,
            "findings": [f.to_dict() for f in
                         sorted(self.findings, key=lambda f: -f.score)],
            "suspect_pair_ids": self.suspect_pair_ids,
            "flip_risk": self.flip_risk,
            "method_note": ("Scores are effect-size based (0=no association, "
                            "100=surface feature determines the label). "
                            "Counterfactual flip risk is a heuristic "
                            "simulation, not a trained reward model."),
        }

    def to_markdown(self) -> str:
        lines = [
            "# PrefLens preference-data audit",
            "",
            f"**Records:** {self.n_records}  |  **Overall risk:** "
            f"{self.overall_risk:.1f}/100 ({self.severity})  |  "
            f"**Grade:** {self.grade}",
            "",
            "## Summary",
            "",
        ]
        for key, value in self.summary.items():
            lines.append(f"- **{key}:** {value}")
        lines += ["", "## Findings", "",
                  "| Detector | Risk | Severity | Headline |",
                  "|---|---:|---|---|"]
        for f in sorted(self.findings, key=lambda f: -f.score):
            lines.append(f"| {f.name} | {f.score:.1f} | {f.severity} | {f.headline} |")
        lines += ["", "## Evidence and remediation", ""]
        for f in sorted(self.findings, key=lambda f: -f.score):
            lines.append(f"### {f.name} — {f.score:.1f}/100 ({f.severity}, "
                         f"n={f.n}, confidence: {f.confidence})")
            lines.append("")
            lines.append(f.headline + ".")
            lines.append("")
            for key, value in f.to_dict()["evidence"].items():
                lines.append(f"- `{key}`: {value}")
            lines += ["", f"**Remediation:** {f.remediation}", ""]
        lines += ["## Counterfactual flip risk", "",
                  f"- mean flip risk: {self.flip_risk.get('mean', 'n/a')}",
                  f"- pairs with flip risk >= 0.5: "
                  f"{self.flip_risk.get('pairs_at_risk', 'n/a')}",
                  f"- suspect pairs flagged: {len(self.suspect_pair_ids)}",
                  "",
                  "> Flip risk comes from a transparent heuristic rescoring "
                  "under surface-only perturbations (strip formatting, "
                  "equalise length, remove flattery openers, swap order). "
                  "It is a triage signal for re-annotation, not a trained "
                  "reward model and not ground truth about quality.",
                  ""]
        return "\n".join(lines)


def _is_suspect(record: PreferenceRecord, flip_risk: float) -> bool:
    """Length/formatting/flattery-explained wins and fragile labels."""
    chosen, rejected = extract_features(record.chosen), extract_features(record.rejected)
    length_explained = (chosen.words > 1.5 * max(1, rejected.words)
                        and chosen.unique_word_ratio <= rejected.unique_word_ratio + 0.05)
    flattery_explained = (chosen.sycophancy_markers > 0
                          and rejected.sycophancy_markers == 0
                          and chosen.words <= rejected.words * 1.1)
    return bool(length_explained or flattery_explained or flip_risk >= 0.6)


def run_audit(records: list[PreferenceRecord],
              include_flip_risk: bool = True) -> AuditReport:
    if not records:
        raise ValueError("run_audit needs at least one record")
    findings = run_detectors(records)
    weighted = sum(DETECTOR_WEIGHTS.get(f.name, 0.1) * f.score for f in findings)
    weighted /= sum(DETECTOR_WEIGHTS.get(f.name, 0.1) for f in findings)
    overall = 0.6 * weighted + 0.4 * max(f.score for f in findings)

    flip_risks = [estimate_flip_risk(r) for r in records] if include_flip_risk else []
    suspects = [r.id or f"index-{i}" for i, (r, fr) in enumerate(
        zip(records, flip_risks or [None] * len(records)))
        if _is_suspect(r, fr.flip_risk if fr else 0.0)]

    chosen_words = [extract_features(r.chosen).words for r in records]
    rejected_words = [extract_features(r.rejected).words for r in records]
    wins: dict[tuple[str, str], float] = {}
    for r in records:
        if r.model_chosen and r.model_rejected and r.model_chosen != r.model_rejected:
            wins[(r.model_chosen, r.model_rejected)] = \
                wins.get((r.model_chosen, r.model_rejected), 0.0) + 1.0
    summary: dict[str, Any] = {
        "mean_chosen_words": round(stats.mean(chosen_words), 1),
        "mean_rejected_words": round(stats.mean(rejected_words), 1),
        "annotators": len({r.annotator_id for r in records if r.annotator_id}),
        "cohorts": sorted({r.cohort for r in records if r.cohort}),
        "models": sorted({m for r in records
                          for m in (r.model_chosen, r.model_rejected) if m}),
    }
    if len({m for pair in wins for m in pair}) >= 2:
        summary["bradley_terry_strengths"] = {
            k: round(v, 3) for k, v in stats.bradley_terry(wins).items()}
    flip_summary = {}
    if flip_risks:
        flip_summary = {
            "mean": round(stats.mean([f.flip_risk for f in flip_risks]), 3),
            "pairs_at_risk": sum(1 for f in flip_risks if f.flip_risk >= 0.5),
            "max": round(max(f.flip_risk for f in flip_risks), 3),
        }
    return AuditReport(n_records=len(records), findings=findings,
                       overall_risk=overall, summary=summary,
                       suspect_pair_ids=suspects, flip_risk=flip_summary)


def clean_records(records: list[PreferenceRecord], report: AuditReport,
                  suspect_weight: float = 0.25,
                  drop_threshold: Optional[float] = None) -> list[PreferenceRecord]:
    """Copy records with suspect pairs down-weighted (or dropped).

    Down-weighting rather than deleting preserves coverage while reducing
    the gradient contribution of pairs whose label a surface rule explains.
    ``drop_threshold`` (flip-risk) optionally removes the worst pairs.
    """
    suspect_ids = set(report.suspect_pair_ids)
    cleaned: list[PreferenceRecord] = []
    for i, record in enumerate(records):
        flip = estimate_flip_risk(record).flip_risk
        if drop_threshold is not None and flip >= drop_threshold:
            continue
        copy = PreferenceRecord(**{**record.__dict__, "meta": dict(record.meta)})
        if (record.id or f"index-{i}") in suspect_ids:
            copy.weight = suspect_weight
            copy.meta = {**copy.meta, "preflens_suspect": True,
                         "preflens_flip_risk": round(flip, 3)}
        else:
            copy.weight = record.weight if record.weight is not None else 1.0
        cleaned.append(copy)
    return cleaned


def export_dpo_jsonl(records: list[PreferenceRecord],
                     path: Optional[Union[str, Path]] = None) -> str:
    """Serialise as DPO-style JSONL: prompt/chosen/rejected (+weight, meta)."""
    lines = []
    for record in records:
        row: dict[str, Any] = {"prompt": record.prompt, "chosen": record.chosen,
                               "rejected": record.rejected}
        if record.weight is not None:
            row["weight"] = record.weight
        meta = {k: v for k, v in {
            "id": record.id, "annotator_id": record.annotator_id,
            "cohort": record.cohort, "chosen_position": record.chosen_position,
            "model_chosen": record.model_chosen,
            "model_rejected": record.model_rejected,
            **record.meta}.items() if v is not None}
        if meta:
            row["meta"] = meta
        lines.append(json.dumps(row, ensure_ascii=False))
    text = "\n".join(lines) + ("\n" if lines else "")
    if path is not None:
        Path(path).write_text(text, encoding="utf-8")
    return text
