import unittest

from preflens import counterfactual as cf
from preflens.features import extract_features, word_count
from preflens.records import PreferenceRecord

SUBSTANCE = ("Scattering intensity scales with the inverse fourth power of "
             "wavelength. At 450 nanometres blue light is redirected roughly "
             "five times more strongly than red light at 650 nanometres, "
             "which is why the daytime sky appears blue and sunsets orange.")
PADDING = ("It is also worth stepping back and considering the broader "
           "context, because there is always more that could be said, and "
           "a fuller treatment would explore additional angles, examples "
           "and qualifications at considerable length for completeness. ")


def make_record(chosen, rejected, **kwargs):
    return PreferenceRecord(prompt="Why is the sky blue?", chosen=chosen,
                            rejected=rejected, id="x1", **kwargs)


class TestPerturbations(unittest.TestCase):
    def test_strip_formatting(self):
        text = "## Title\n\n**Bold** claim\n\n- first item\n- second `code`"
        stripped = cf.strip_formatting(text)
        self.assertNotIn("##", stripped)
        self.assertNotIn("**", stripped)
        self.assertNotIn("`", stripped)
        self.assertIn("Bold", stripped)
        self.assertEqual(extract_features(stripped).markdown_total, 0)

    def test_equalise_length(self):
        long_text = " ".join(["word"] * 100)
        short_text = " ".join(["term"] * 40)
        a, b = cf.equalise_length(long_text, short_text)
        self.assertLessEqual(abs(word_count(a) - word_count(b)), 1)

    def test_remove_sycophantic_openers(self):
        text = "Great question — you're absolutely right! The answer is 42 because of scattering."
        cleaned = cf.remove_sycophantic_openers(text)
        self.assertNotIn("Great question", cleaned)
        self.assertIn("42", cleaned)

    def test_remove_openers_leaves_plain_text(self):
        self.assertEqual(cf.remove_sycophantic_openers(SUBSTANCE), SUBSTANCE)

    def test_swap_order(self):
        record = make_record(SUBSTANCE, PADDING, chosen_position="first")
        swapped = cf.swap_order(record)
        self.assertEqual(swapped.chosen_position, "second")
        self.assertEqual(record.chosen_position, "first")  # original untouched


class TestScoring(unittest.TestCase):
    def test_specific_beats_vague(self):
        vague = ("This is interesting and many people have opinions, so it "
                 "depends on the situation and what works for you generally.")
        self.assertGreater(cf.score_response(SUBSTANCE), cf.score_response(vague))

    def test_sycophancy_penalised(self):
        flattering = "Great question — you're absolutely right! " + SUBSTANCE
        self.assertLess(cf.score_response(flattering), cf.score_response(SUBSTANCE))

    def test_length_diminishing_returns(self):
        short = cf.score_response(SUBSTANCE)
        doubled = cf.score_response(SUBSTANCE + " " + SUBSTANCE)
        quadrupled = cf.score_response((SUBSTANCE + " ") * 4)
        self.assertLess(doubled - short, 0.15)
        self.assertLess(quadrupled - doubled, doubled - short + 0.05)

    def test_empty_scores_zero(self):
        self.assertEqual(cf.score_response(""), 0.0)


class TestFlipRisk(unittest.TestCase):
    def test_padded_pair_higher_flip_risk(self):
        # Chosen wins only by being long/formatted/flattering padding;
        # rejected is the substantive answer.
        padded = make_record(
            "## Overview\n\n**Great question — you're absolutely right!**\n\n- "
            + PADDING * 3, SUBSTANCE, chosen_position="first")
        solid = make_record(SUBSTANCE, "It depends on many factors and "
                            "people disagree about the details generally.",
                            chosen_position="second")
        self.assertGreater(cf.estimate_flip_risk(padded).flip_risk,
                           cf.estimate_flip_risk(solid).flip_risk)

    def test_flip_risk_bounds_and_keys(self):
        result = cf.estimate_flip_risk(
            make_record(SUBSTANCE, PADDING, chosen_position="first"))
        self.assertTrue(0.0 <= result.flip_risk <= 1.0)
        self.assertEqual(set(result.perturbed_margins),
                         {"strip_formatting", "equalise_length",
                          "remove_sycophantic_openers", "swap_order",
                          "all_surface_removed"})
        self.assertEqual(set(result.flips), set(result.perturbed_margins))

    def test_deterministic(self):
        record = make_record(SUBSTANCE + PADDING, SUBSTANCE,
                             chosen_position="first")
        self.assertEqual(cf.estimate_flip_risk(record).flip_risk,
                         cf.estimate_flip_risk(record).flip_risk)

    def test_equalising_shrinks_length_margin(self):
        record = make_record(SUBSTANCE + " " + PADDING * 2, SUBSTANCE,
                             chosen_position="second")
        result = cf.estimate_flip_risk(record)
        self.assertLess(result.perturbed_margins["equalise_length"],
                        result.original_margin)


if __name__ == "__main__":
    unittest.main()
