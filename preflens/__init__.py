"""PrefLens — Preference Data Forensics Studio.

Find the biases your RLHF data is teaching your model — before training does.
"""
from .audit import AuditReport, clean_records, export_dpo_jsonl, run_audit
from .counterfactual import FlipRisk, estimate_flip_risk, score_response
from .detectors import Finding, run_detectors
from .records import PreferenceRecord, RecordError, load_jsonl

__version__ = "0.1.0"

__all__ = [
    "AuditReport", "Finding", "FlipRisk", "PreferenceRecord", "RecordError",
    "__version__", "clean_records", "estimate_flip_risk", "export_dpo_jsonl",
    "load_jsonl", "run_audit", "run_detectors", "score_response",
]
