#!/usr/bin/env python3
"""Audit all four synthetic datasets and print contrasting scorecards."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from preflens import load_jsonl, run_audit  # noqa: E402
from preflens.cli import _scorecard  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "data"


def main() -> int:
    for name in ("clean", "length_biased", "sycophancy_biased", "cohort_drift"):
        report = run_audit(load_jsonl(DATA / f"{name}.jsonl"))
        print(_scorecard(report, f"data/{name}.jsonl"))
        print()
    print("Reading: clean should grade A/B; each biased set should surface "
          "its planted bias as the top finding.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
