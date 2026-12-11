"""Command-line interface: ``python -m preflens audit|compare ...``"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

from .audit import AuditReport, clean_records, export_dpo_jsonl, run_audit
from .records import RecordError, load_jsonl

_BAR = "█"


def _scorecard(report: AuditReport, title: str) -> str:
    lines = [f"PrefLens audit — {title}",
             f"records={report.n_records}  overall risk="
             f"{report.overall_risk:.1f}/100 ({report.severity})  "
             f"grade={report.grade}", ""]
    for f in sorted(report.findings, key=lambda f: -f.score):
        bar = _BAR * int(round(f.score / 5))
        lines.append(f"  {f.name:<24} {f.score:5.1f} {f.severity:<8} {bar}")
        lines.append(f"  {'':<24} {f.headline}")
    if report.flip_risk:
        lines += ["", f"  mean counterfactual flip risk: "
                      f"{report.flip_risk['mean']:.3f}  "
                      f"({report.flip_risk['pairs_at_risk']} pairs >= 0.5, "
                      f"{len(report.suspect_pair_ids)} suspect)"]
    return "\n".join(lines)


def _audit_one(path: str) -> AuditReport:
    return run_audit(load_jsonl(path))


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="preflens",
        description="Find the biases your RLHF data is teaching your model "
                    "— before training does.")
    sub = parser.add_subparsers(dest="command", required=True)

    audit_parser = sub.add_parser("audit", help="audit one JSONL dataset")
    audit_parser.add_argument("path")
    audit_parser.add_argument("--report", help="write Markdown report here")
    audit_parser.add_argument("--json", help="write JSON report here")
    audit_parser.add_argument("--cleaned", help="write cleaned DPO JSONL here")

    compare_parser = sub.add_parser("compare", help="compare two datasets")
    compare_parser.add_argument("paths", nargs=2)

    args = parser.parse_args(argv)
    try:
        if args.command == "audit":
            records = load_jsonl(args.path)
            report = run_audit(records)
            print(_scorecard(report, args.path))
            if args.report:
                Path(args.report).write_text(report.to_markdown(), encoding="utf-8")
                print(f"\nMarkdown report: {args.report}")
            if args.json:
                Path(args.json).write_text(
                    json.dumps(report.to_dict(), indent=2), encoding="utf-8")
                print(f"JSON report: {args.json}")
            if args.cleaned:
                export_dpo_jsonl(clean_records(records, report), args.cleaned)
                print(f"Cleaned DPO JSONL: {args.cleaned}")
            return 0
        reports = [_audit_one(p) for p in args.paths]
        for path, report in zip(args.paths, reports):
            print(_scorecard(report, path))
            print()
        delta = reports[1].overall_risk - reports[0].overall_risk
        print(f"Overall risk delta ({args.paths[1]} - {args.paths[0]}): "
              f"{delta:+.1f} points "
              f"({reports[0].grade} -> {reports[1].grade})")
        return 0
    except (RecordError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
