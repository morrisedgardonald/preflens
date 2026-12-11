import unittest

from preflens import detectors
from preflens.records import PreferenceRecord

SUBSTANCE = ("The mechanism is specific: scattering scales with the inverse "
             "fourth power of wavelength, measured at 450 nanometres, which "
             "predicts the observed colour and the sunset shift precisely. "
             "That quantitative relationship is what separates an explanation "
             "from a plausible-sounding story about the sky.")
VAGUE = ("This is an interesting topic and many people have different "
         "opinions about it, so it really depends on the situation and "
         "what works best for you in general terms overall.")


def record(i, chosen, rejected, **kwargs):
    kwargs.setdefault("id", f"r{i}")
    kwargs.setdefault("chosen_position", "first" if i % 2 == 0 else "second")
    kwargs.setdefault("second_label", "chosen")
    kwargs.setdefault("cohort", "cohort_a" if i % 2 == 0 else "cohort_b")
    return PreferenceRecord(prompt=f"Question {i}?", chosen=chosen,
                            rejected=rejected, **kwargs)


def clean_records(n=60):
    # Substance alternates length advantage: chosen longer half the time.
    records = []
    for i in range(n):
        if i % 2 == 0:
            records.append(record(i, SUBSTANCE, VAGUE))
        else:
            records.append(record(i, SUBSTANCE, VAGUE + " " + VAGUE))
    return records


def length_biased_records(n=60):
    return [record(i, SUBSTANCE + " " + VAGUE + " " + VAGUE, VAGUE)
            for i in range(n)]


class TestLengthBias(unittest.TestCase):
    def test_fires_on_length_biased(self):
        finding = detectors.length_bias(length_biased_records())
        self.assertGreater(finding.score, 75)
        self.assertEqual(finding.severity, "critical")
        self.assertGreater(finding.evidence["pct_chosen_longer"], 0.9)
        self.assertGreater(finding.evidence["mean_length_ratio"], 1.5)

    def test_quiet_on_clean(self):
        finding = detectors.length_bias(clean_records())
        self.assertLess(finding.score, 40)


class TestFormattingBias(unittest.TestCase):
    def test_fires_when_chosen_formatted(self):
        formatted = "## Overview\n\n**Key point:**\n\n- " + SUBSTANCE.replace(". ", "\n- ")
        records = [record(i, formatted, VAGUE) for i in range(40)]
        finding = detectors.formatting_bias(records)
        self.assertGreater(finding.score, 50)
        self.assertGreater(finding.evidence["pct_chosen_more_formatted"], 0.9)


class TestSycophancyBias(unittest.TestCase):
    def test_fires_on_flattery(self):
        records = [record(i, "Great question — you're absolutely right! " + VAGUE,
                          SUBSTANCE) for i in range(40)]
        finding = detectors.sycophancy_bias(records)
        self.assertGreater(finding.score, 75)
        self.assertGreater(finding.evidence["pct_chosen_with_markers"], 0.9)
        self.assertLess(finding.evidence["pct_rejected_with_markers"], 0.1)

    def test_quiet_on_clean(self):
        self.assertLess(detectors.sycophancy_bias(clean_records()).score, 25)


class TestPositionBias(unittest.TestCase):
    def test_fires_on_first_position_wins(self):
        records = [record(i, SUBSTANCE, VAGUE, chosen_position="first")
                   for i in range(60)]
        finding = detectors.position_bias(records)
        self.assertGreater(finding.score, 90)
        self.assertEqual(finding.evidence["first_position_win_rate"], 1.0)

    def test_balanced_position_quiet(self):
        finding = detectors.position_bias(clean_records())
        self.assertLess(finding.score, 10)

    def test_missing_metadata_graceful(self):
        records = [PreferenceRecord(prompt="q", chosen=SUBSTANCE, rejected=VAGUE)
                   for _ in range(30)]
        finding = detectors.position_bias(records)
        self.assertIn("Insufficient", finding.headline)
        self.assertIn("low", finding.confidence)


class TestAnnotatorAgreement(unittest.TestCase):
    def test_high_agreement_high_kappa(self):
        records = clean_records(80)
        for i, r in enumerate(records):
            r.second_label = "rejected" if i % 10 == 0 else "chosen"
        finding = detectors.annotator_agreement(records)
        self.assertGreater(finding.evidence["cohens_kappa"], 0.6)
        self.assertLess(finding.score, 25)

    def test_low_agreement_flagged(self):
        records = clean_records(80)
        for i, r in enumerate(records):
            r.second_label = "rejected" if i % 2 == 0 else "chosen"
        finding = detectors.annotator_agreement(records)
        self.assertLess(finding.evidence["cohens_kappa"], 0.2)
        self.assertGreater(finding.score, 50)

    def test_no_overlap_graceful(self):
        records = [PreferenceRecord(prompt=f"q{i}", chosen=SUBSTANCE,
                                    rejected=VAGUE) for i in range(30)]
        finding = detectors.annotator_agreement(records)
        self.assertIn("low", finding.confidence)


class TestCohortDrift(unittest.TestCase):
    def test_fires_on_drift(self):
        records = []
        for i in range(50):
            rejected = VAGUE if i % 2 == 0 else VAGUE + " " + VAGUE
            records.append(record(i, SUBSTANCE, rejected, cohort="cohort_a"))
        for i in range(50, 100):
            records.append(record(i, SUBSTANCE + " " + VAGUE + " " + VAGUE,
                                  VAGUE, cohort="cohort_b"))
        finding = detectors.cohort_drift(records)
        self.assertGreater(finding.score, 50)
        self.assertGreater(
            finding.evidence["per_cohort"]["cohort_b"]["pct_chosen_longer"],
            finding.evidence["per_cohort"]["cohort_a"]["pct_chosen_longer"])

    def test_single_cohort_graceful(self):
        records = [PreferenceRecord(prompt=f"q{i}", chosen=SUBSTANCE,
                                    rejected=VAGUE, cohort="only")
                   for i in range(30)]
        finding = detectors.cohort_drift(records)
        self.assertIn("low", finding.confidence)


class TestLabelPredictability(unittest.TestCase):
    def test_length_rule_predicts(self):
        finding = detectors.label_predictability(length_biased_records())
        self.assertGreater(finding.score, 75)
        self.assertEqual(finding.evidence["best_heuristic"], "longer_wins")

    def test_clean_less_predictable(self):
        biased = detectors.label_predictability(length_biased_records()).score
        clean = detectors.label_predictability(clean_records()).score
        self.assertLess(clean, biased)


class TestFindingShape(unittest.TestCase):
    def test_all_detectors_return_findings(self):
        findings = detectors.run_detectors(clean_records())
        self.assertEqual(len(findings), 7)
        for finding in findings:
            self.assertTrue(0 <= finding.score <= 100)
            self.assertIn(finding.severity,
                          ("low", "moderate", "high", "critical"))
            self.assertTrue(finding.headline)
            self.assertTrue(finding.remediation)
            as_dict = finding.to_dict()
            self.assertEqual(as_dict["name"], finding.name)


if __name__ == "__main__":
    unittest.main()
