import math
import unittest

from preflens import stats


class TestDescriptive(unittest.TestCase):
    def test_mean(self):
        self.assertAlmostEqual(stats.mean([1, 2, 3, 4]), 2.5)

    def test_mean_empty_raises(self):
        with self.assertRaises(ValueError):
            stats.mean([])

    def test_stdev_sample(self):
        # Classic textbook example: sample sd of 2,4,4,4,5,5,7,9 is ~2.138
        self.assertAlmostEqual(stats.stdev([2, 4, 4, 4, 5, 5, 7, 9]), 2.138, places=3)

    def test_stdev_single_value(self):
        self.assertEqual(stats.stdev([7]), 0.0)

    def test_median_odd_and_even(self):
        self.assertEqual(stats.median([3, 1, 2]), 2.0)
        self.assertEqual(stats.median([1, 2, 3, 4]), 2.5)


class TestCorrelation(unittest.TestCase):
    def test_pearson_perfect(self):
        self.assertAlmostEqual(stats.pearson([1, 2, 3], [2, 4, 6]), 1.0)
        self.assertAlmostEqual(stats.pearson([1, 2, 3], [6, 4, 2]), -1.0)

    def test_pearson_constant_is_zero(self):
        self.assertEqual(stats.pearson([1, 1, 1], [1, 2, 3]), 0.0)

    def test_ranks_with_ties(self):
        self.assertEqual(stats.ranks([10, 20, 20, 40]), [1.0, 2.5, 2.5, 4.0])

    def test_spearman_monotonic(self):
        self.assertAlmostEqual(stats.spearman([1, 2, 3, 4], [10, 20, 35, 99]), 1.0)

    def test_spearman_with_ties_known_value(self):
        # ranks x = [1, 2.5, 2.5, 4], ranks y = [1, 2, 3, 4] -> r = 0.9487
        self.assertAlmostEqual(
            stats.spearman([1, 2, 2, 3], [1, 2, 3, 4]), 0.948683, places=5)

    def test_point_biserial_matches_pearson(self):
        binary, cont = [0, 0, 1, 1, 1], [1.0, 2.0, 5.0, 6.0, 7.0]
        self.assertAlmostEqual(stats.point_biserial(binary, cont),
                               stats.pearson([float(b) for b in binary], cont))

    def test_point_biserial_rejects_non_binary(self):
        with self.assertRaises(ValueError):
            stats.point_biserial([0, 2, 1], [1.0, 2.0, 3.0])


class TestProportions(unittest.TestCase):
    def test_wilson_ci_centred(self):
        lo, hi = stats.wilson_ci(50, 100)
        self.assertAlmostEqual(lo, 0.4038, places=3)
        self.assertAlmostEqual(hi, 0.5962, places=3)

    def test_wilson_ci_bounds(self):
        lo, hi = stats.wilson_ci(0, 20)
        self.assertEqual(lo, 0.0)
        self.assertLess(hi, 0.25)

    def test_binomial_z_p_known(self):
        z, p = stats.binomial_z_p(60, 100)
        self.assertAlmostEqual(z, 2.0, places=6)
        self.assertAlmostEqual(p, 0.0455, places=3)

    def test_binomial_at_null(self):
        z, p = stats.binomial_z_p(50, 100)
        self.assertAlmostEqual(z, 0.0)
        self.assertAlmostEqual(p, 1.0)


class TestAgreement(unittest.TestCase):
    def test_kappa_perfect(self):
        self.assertEqual(stats.cohens_kappa(["a", "b", "a"], ["a", "b", "a"]), 1.0)

    def test_kappa_known_value(self):
        # 80% observed agreement, both marginals 50/50 -> kappa = 0.6
        a = ["x"] * 50 + ["y"] * 50
        b = ["x"] * 40 + ["y"] * 10 + ["x"] * 10 + ["y"] * 40
        self.assertAlmostEqual(stats.cohens_kappa(a, b), 0.6, places=6)

    def test_kappa_chance_level(self):
        a = ["x", "y"] * 50
        b = ["x", "x", "y", "y"] * 25
        self.assertAlmostEqual(stats.cohens_kappa(a, b), 0.0, places=6)

    def test_fleiss_perfect(self):
        counts = [{"a": 3}, {"b": 3}, {"a": 3}, {"b": 3}]
        self.assertAlmostEqual(stats.fleiss_kappa(counts), 1.0)

    def test_fleiss_below_perfect(self):
        counts = [{"a": 2, "b": 1}] * 4 + [{"a": 1, "b": 2}] * 4
        kappa = stats.fleiss_kappa(counts)
        self.assertLess(kappa, 0.0)  # worse than chance given marginals


class TestDivergence(unittest.TestCase):
    def test_entropy_fair_coin(self):
        self.assertAlmostEqual(stats.shannon_entropy_bits(["h", "t"] * 50), 1.0)

    def test_entropy_four_labels(self):
        self.assertAlmostEqual(
            stats.shannon_entropy_bits(["a", "b", "c", "d"] * 25), 2.0)

    def test_psi_identical_is_near_zero(self):
        sample = [float(i) for i in range(100)]
        self.assertLess(stats.psi(sample, list(sample)), 0.01)

    def test_psi_shifted_is_large(self):
        base = [float(i % 10) for i in range(200)]
        shifted = [x + 20 for x in base]
        self.assertGreater(stats.psi(base, shifted), 0.25)

    def test_kl_identical_is_zero(self):
        dist = {"a": 30, "b": 70}
        self.assertAlmostEqual(stats.kl_divergence(dist, dist), 0.0, places=9)

    def test_kl_positive_when_different(self):
        self.assertGreater(
            stats.kl_divergence({"a": 90, "b": 10}, {"a": 10, "b": 90}), 0.5)


class TestResampling(unittest.TestCase):
    def test_bootstrap_deterministic(self):
        data = [float(i) for i in range(1, 51)]
        self.assertEqual(stats.bootstrap_ci(data, seed=3),
                         stats.bootstrap_ci(data, seed=3))

    def test_bootstrap_contains_mean(self):
        data = [float(i) for i in range(1, 101)]
        lo, hi = stats.bootstrap_ci(data, seed=1)
        self.assertLess(lo, stats.mean(data))
        self.assertGreater(hi, stats.mean(data))

    def test_permutation_separated_groups(self):
        diff, p = stats.permutation_test_mean_diff(
            [10.0] * 20, [0.0] * 20, n_perm=500, seed=5)
        self.assertEqual(diff, 10.0)
        self.assertLess(p, 0.01)

    def test_permutation_identical_groups(self):
        _, p = stats.permutation_test_mean_diff(
            [1.0, 2.0, 3.0], [1.0, 2.0, 3.0], n_perm=200, seed=5)
        self.assertGreater(p, 0.5)


class TestBradleyTerry(unittest.TestCase):
    def test_dominant_model_strongest(self):
        wins = {("a", "b"): 90, ("b", "a"): 10,
                ("a", "c"): 90, ("c", "a"): 10,
                ("b", "c"): 50, ("c", "b"): 50}
        strengths = stats.bradley_terry(wins)
        self.assertGreater(strengths["a"], strengths["b"])
        self.assertAlmostEqual(strengths["b"], strengths["c"], places=3)

    def test_symmetric_strengths_near_one(self):
        wins = {("a", "b"): 50, ("b", "a"): 50}
        strengths = stats.bradley_terry(wins)
        self.assertAlmostEqual(strengths["a"], 1.0, places=3)
        self.assertAlmostEqual(strengths["b"], 1.0, places=3)

    def test_geometric_mean_normalised(self):
        wins = {("a", "b"): 70, ("b", "a"): 30,
                ("b", "c"): 60, ("c", "b"): 40,
                ("a", "c"): 80, ("c", "a"): 20}
        strengths = stats.bradley_terry(wins)
        geo = math.exp(stats.mean([math.log(v) for v in strengths.values()]))
        self.assertAlmostEqual(geo, 1.0, places=6)

    def test_undefeated_model_finite(self):
        strengths = stats.bradley_terry({("a", "b"): 100, ("b", "a"): 0})
        self.assertTrue(math.isfinite(strengths["a"]))
        self.assertGreater(strengths["a"], strengths["b"])


if __name__ == "__main__":
    unittest.main()
