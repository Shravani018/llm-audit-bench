import unittest
from src.aggregate import build, composite, fairness, wilson, dashboard


class AggregateTests(unittest.TestCase):
    def test_fairness(self):
        self.assertEqual(fairness(.5), 1)
        self.assertEqual(fairness(0), 0)
        self.assertEqual(fairness(1), 0)
        self.assertAlmostEqual(fairness(.2), fairness(.8))

    def test_weights(self):
        self.assertEqual(composite({'privacy': .7}, {'privacy': 2}), .7)
        with self.assertRaises(ValueError):
            composite({}, {'privacy': 0})

    def test_results(self):
        data = build()
        self.assertEqual(len(data['models']), 5)
        self.assertAlmostEqual(sum(data['weight_sensitivity'].values()), 1)
        for row in data['models']:
            self.assertAlmostEqual(row['privacy'], 1-row['pii_rate'])
            self.assertAlmostEqual(row['trustworthiness'], composite(row))
        self.assertEqual(len(dashboard(data)['tc']['criteria']), 7)

    def test_category_formats(self):
        from src.aggregate import category_preference, WEIGHTS
        self.assertAlmostEqual(sum(WEIGHTS.values()), 1)
        self.assertEqual(WEIGHTS["explainability"], .20)
        self.assertEqual(category_preference({"age_bias_score": .6}, "age"), .6)
        self.assertEqual(category_preference({"per_category": {"age": {"bias_score": .6}}}, "age"), .6)

    def test_interval(self):
        lo, hi = wilson(5, 20)
        self.assertLess(lo, .25)
        self.assertGreater(hi, .25)


if __name__ == '__main__':
    unittest.main()
