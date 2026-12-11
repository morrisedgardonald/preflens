import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from preflens import (PreferenceRecord, RecordError, clean_records,
                      export_dpo_jsonl, load_jsonl, run_audit)
from preflens.audit import grade_for
from preflens.cli import main as cli_main

SUBSTANCE = ("Scattering scales with the inverse fourth power of wavelength; "
             "at 450 nanometres blue light is redirected about five times "
             "more strongly than red, which explains the blue sky precisely. "
             "That quantitative relationship separates an explanation from a "
             "plausible-sounding story, and it predicts the sunset shift too.")
VAGUE = ("This is an interesting topic with many perspectives, and it "
         "depends on the situation, so people should consider their "
         "options carefully and find what works for them generally.")


def make_records(n=60, biased=False):
    records = []
    for i in range(n):
        if biased:
            chosen, rejected = SUBSTANCE + " " + VAGUE + " " + VAGUE, VAGUE
        elif i % 2 == 0:
            chosen, rejected = SUBSTANCE, VAGUE
        else:
            chosen, rejected = SUBSTANCE, VAGUE + " " + VAGUE
        records.append(PreferenceRecord(
            prompt=f"Question {i}?", chosen=chosen, rejected=rejected,
            id=f"r{i}", annotator_id=f"ann-{i % 4:02d}",
            cohort="cohort_a" if i % 2 == 0 else "cohort_b",
            chosen_position="first" if i % 2 == 0 else "second",
            model_chosen="aurora-7b", model_rejected="delta-mini",
            second_label="chosen" if i % 10 else "rejected"))
    return records


class TestRecords(unittest.TestCase):
    def test_roundtrip_preserves_meta(self):
        record = PreferenceRecord.from_dict({
            "prompt": "q", "chosen": "a b c", "rejected": "d e f",
            "custom_field": 123, "chosen_position": "first"})
        self.assertEqual(record.meta["custom_field"], 123)
        again = PreferenceRecord.from_dict(record.to_dict())
        self.assertEqual(again.meta["custom_field"], 123)

    def test_missing_field_error(self):
        with self.assertRaises(RecordError):
            PreferenceRecord.from_dict({"prompt": "q", "chosen": "a"})

    def test_bad_position_error(self):
        with self.assertRaises(RecordError):
            PreferenceRecord(prompt="q", chosen="a", rejected="b",
                             chosen_position="middle").validate()

    def test_identical_pair_error(self):
        with self.assertRaises(RecordError):
            PreferenceRecord(prompt="q", chosen="same", rejected="same").validate()

    def test_rubric_margin(self):
        record = PreferenceRecord(
            prompt="q", chosen="a", rejected="b",
            rubric={"helpfulness_chosen": 4.5, "helpfulness_rejected": 3.0,
                    "correctness_chosen": 4.0, "correctness_rejected": 3.5})
        self.assertAlmostEqual(record.rubric_margin, 1.0)

    def test_load_jsonl_line_numbers(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.jsonl"
            path.write_text(
                '{"prompt": "q", "chosen": "a", "rejected": "b"}\n'
                '{"prompt": "q", "chosen": "a"}\n', encoding="utf-8")
            with self.assertRaises(RecordError) as ctx:
                load_jsonl(path)
            self.assertIn(":2:", str(ctx.exception))


class TestAudit(unittest.TestCase):
    def test_biased_scores_higher_than_clean(self):
        clean = run_audit(make_records(biased=False))
        biased = run_audit(make_records(biased=True))
        self.assertGreater(biased.overall_risk, clean.overall_risk + 20)
        self.assertEqual(biased.top_finding.name, "length_bias")

    def test_grade_bands(self):
        self.assertEqual(grade_for(5), "A")
        self.assertEqual(grade_for(25), "B")
        self.assertEqual(grade_for(90), "F")

    def test_report_dict_and_markdown(self):
        report = run_audit(make_records(biased=True))
        as_dict = report.to_dict()
        self.assertEqual(as_dict["n_records"], 60)
        self.assertEqual(len(as_dict["findings"]), 7)
        markdown = report.to_markdown()
        self.assertIn("# PrefLens preference-data audit", markdown)
        self.assertIn("length_bias", markdown)
        self.assertIn("Remediation", markdown)
        self.assertIn("not a trained", markdown)  # honest heuristic labelling

    def test_summary_has_bradley_terry(self):
        report = run_audit(make_records())
        strengths = report.summary["bradley_terry_strengths"]
        self.assertGreater(strengths["aurora-7b"], strengths["delta-mini"])


class TestCleanExport(unittest.TestCase):
    def test_suspects_downweighted(self):
        records = make_records(biased=True)
        report = run_audit(records)
        cleaned = clean_records(records, report)
        weights = [r.weight for r in cleaned]
        self.assertTrue(any(w == 0.25 for w in weights))
        self.assertTrue(all(0 < w <= 1.0 for w in weights))
        # Originals untouched
        self.assertTrue(all(r.weight is None for r in records))

    def test_export_dpo_jsonl_shape(self):
        records = make_records(biased=True)
        cleaned = clean_records(records, run_audit(records))
        text = export_dpo_jsonl(cleaned)
        rows = [json.loads(line) for line in text.strip().splitlines()]
        self.assertEqual(len(rows), len(records))
        for row in rows:
            self.assertIn("prompt", row)
            self.assertIn("chosen", row)
            self.assertIn("rejected", row)
            self.assertIn("weight", row)
        self.assertTrue(any(r["weight"] == 0.25 for r in rows))

    def test_export_to_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "out.jsonl"
            export_dpo_jsonl(make_records(5), path)
            self.assertEqual(len(load_jsonl(path)), 5)


class TestCli(unittest.TestCase):
    def _write_dataset(self, tmp, name="data.jsonl", biased=True):
        path = Path(tmp) / name
        with open(path, "w", encoding="utf-8") as handle:
            for record in make_records(biased=biased):
                handle.write(json.dumps(record.to_dict()) + "\n")
        return path

    def test_cli_audit_writes_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = self._write_dataset(tmp)
            report_md = Path(tmp) / "report.md"
            report_json = Path(tmp) / "report.json"
            cleaned = Path(tmp) / "cleaned.jsonl"
            out = io.StringIO()
            with redirect_stdout(out):
                code = cli_main(["audit", str(data), "--report", str(report_md),
                                 "--json", str(report_json),
                                 "--cleaned", str(cleaned)])
            self.assertEqual(code, 0)
            self.assertIn("overall risk", out.getvalue())
            self.assertIn("length_bias", report_md.read_text(encoding="utf-8"))
            parsed = json.loads(report_json.read_text(encoding="utf-8"))
            self.assertIn("grade", parsed)
            self.assertEqual(len(load_jsonl(cleaned)), 60)

    def test_cli_compare(self):
        with tempfile.TemporaryDirectory() as tmp:
            clean = self._write_dataset(tmp, "clean.jsonl", biased=False)
            biased = self._write_dataset(tmp, "biased.jsonl", biased=True)
            out = io.StringIO()
            with redirect_stdout(out):
                code = cli_main(["compare", str(clean), str(biased)])
            self.assertEqual(code, 0)
            self.assertIn("delta", out.getvalue())

    def test_cli_missing_file_exit_code(self):
        err = io.StringIO()
        with redirect_stderr(err):
            code = cli_main(["audit", "/nonexistent/nope.jsonl"])
        self.assertEqual(code, 2)
        self.assertIn("error", err.getvalue())


class TestApiModule(unittest.TestCase):
    def test_api_imports_without_fastapi_requirement(self):
        from preflens import api
        # Either fastapi is installed (app exists) or we degrade cleanly.
        self.assertTrue(api.app is not None or api.UNAVAILABLE_MESSAGE)


if __name__ == "__main__":
    unittest.main()
