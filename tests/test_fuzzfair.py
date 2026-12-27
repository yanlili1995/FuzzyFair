import tempfile
import unittest
from itertools import product
from unittest.mock import patch

import numpy as np
from fuzzfair import FuzzFair, evaluate, select, sharp_constant, training_weights
from fuzzfair.__main__ import main
from fuzzfair.baselines import benchmark
from fuzzfair.experiments import encoder_for
from fuzzfair.federated import pooled_fit, simulate
from fuzzfair.metrics import base_sel, incidence, selected, utility, weights
from fuzzfair.solver import caps, learn, posterior
from fuzzfair.studies import merge_bins
from fuzzfair.training import partition
from threadpoolctl import threadpool_limits


class CommandTests(unittest.TestCase):
    def test_federated_count_input(self):
        with (
            tempfile.TemporaryDirectory() as root,
            patch("fuzzfair.experiments.federated") as run,
            patch("sys.argv", ["fuzzfair", "federated", "--counts", root, "--out", root]),
        ):
            main()
            args = run.call_args.args[0]
            self.assertIsNone(encoder_for(args))
            self.assertEqual(args.seeds, list(range(4101, 4106)))
            self.assertEqual(len(args.tasks), 3)


class SelectionTests(unittest.TestCase):
    def test_fields_and_missing_descriptions(self):
        def encode(s):
            return (
                np.array([1.0, 0.0]) if s not in ("hours", "weight") else np.array([0.0, 1.0])
            )

        dictionary = {
            "a": ("age", "age"),
            "b": ("weight", "age"),
            "c": ("", "age"),
            "d": ("age", "hours"),
            "absent": ("age", "age"),
        }
        results = select(["a", "b", "c", "d", "missing"], dictionary, ["age"], encode)
        self.assertEqual({k for k, r in results.items() if r["selected"]}, {"a", "c"})
        self.assertNotIn("absent", results)
        self.assertEqual(results["missing"]["score"], 0)

    def test_same_concept_required(self):
        def encode(text):
            return np.array([1.0, 0.0]) if text == "red" else np.array([0.0, 1.0])

        self.assertFalse(
            select(["f"], {"f": ("red", "green")}, ["red", "green"], encode)["f"]["selected"]
        )


class GraphTests(unittest.TestCase):
    def test_binary_case(self):
        A = np.repeat([0, 1], 4)[:, None]
        y = np.tile([0, 0, 1, 1], 2)
        p = np.array([0, 1, 1, 1, 0, 0, 1, 0])
        w = training_weights(y, A)
        np.testing.assert_array_equal(w, [1])
        metric = evaluate(y, p, A, w)
        self.assertAlmostEqual(metric["FE"], 0.5)
        self.assertAlmostEqual(metric["FP"], 0.5)
        self.assertAlmostEqual(metric["J"], 0.5)
        self.assertAlmostEqual(metric["ACC"], 0.75)
        self.assertAlmostEqual(metric["BAC"], 0.75)

    def test_incomplete_table(self):
        with self.assertRaises(ValueError):
            training_weights([0, 1, 0, 1], [[0, 0], [0, 1], [1, 0], [0, 0]])

    def test_exact_cube_cut(self):
        cells = np.array(list(product([0, 1], repeat=3)))
        w = np.array([0.17, 0.31, 0.52])
        a, b, j, k = incidence(cells)
        self.assertEqual(len(a), 12)
        np.testing.assert_array_equal(k, [4, 4, 4])
        self.assertAlmostEqual(np.sum(w[j] / k[j]), 1)
        costs = [
            np.abs(r[a] - r[b]) @ (w[j] / k[j])
            for r in map(np.array, product([0, 1], repeat=8))
            if np.ptp(r) > 0
        ]
        self.assertAlmostEqual(sharp_constant(w), min(costs))


class CalibrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = np.array(list(product([0, 1], repeat=2)))
        r = np.random.default_rng(81)
        cls.n = r.integers(50, 2000, size=(4, 2))
        cls.h = r.integers(3, 200, size=(4, 2, 20))
        cls.w = weights(cls.c, cls.n)[0]

    def test_constraints_and_monotonicity(self):
        soft = posterior(self.h)
        np.testing.assert_allclose(soft.sum(2), self.h.sum(2), atol=1e-7)
        q, theta, log = learn(self.h, self.c, self.w)
        self.assertEqual(log["status"], 0)
        self.assertAlmostEqual(log["recomputed"], log["objective"], places=7)
        np.testing.assert_allclose(q, theta.cumsum(1)[:, :-1], atol=1e-8)
        self.assertTrue(np.all(np.diff(q, axis=1) >= -1e-9))
        for layer in [self.h, (self.h + soft) / 2]:
            total = layer.sum(2)
            loss = utility(total, base_sel(layer)) - utility(total, selected(layer, q))
            self.assertTrue(np.all(loss <= caps(self.h, 0.02) + 2e-6))

    def test_rebin(self):
        a = merge_bins(self.h, 10)
        np.testing.assert_array_equal(a.sum(2), self.h.sum(2))
        np.testing.assert_array_equal(base_sel(a), base_sel(self.h))
        with self.assertRaises(ValueError):
            merge_bins(self.h, 7)

    def test_test_data_never_enters_calibration(self):
        d = dict(cells=self.c, train=self.n, HGB_cal=self.h, HGB_test=self.h)
        _, first, _, _ = benchmark(d, full=False)
        d["HGB_test"] = self.h[:, :, ::-1]
        _, second, _, _ = benchmark(d, full=False)
        for name, q in first.items():
            np.testing.assert_allclose(q, second[name], atol=1e-8)

    def test_counts_and_site_order(self):
        a = dict(
            cells=self.c,
            attrs=np.array(["a", "b"]),
            train=self.n,
            HGB_cal=self.h,
            HGB_test=self.h,
        )
        b = dict(a, train=self.n + 2, HGB_cal=self.h + 4)
        results, local, logs, check, rules = simulate({"left": a, "right": b})
        q, w, log = pooled_fit(self.c, [(self.n + 2, self.h + 4), (self.n, self.h)])
        np.testing.assert_allclose(q, rules["federated"], atol=1e-8)
        self.assertEqual(len(results), 4)
        self.assertEqual(len(local), 8)
        self.assertLess(check["J_diff"], 1e-10)
        with self.assertRaises(ValueError):
            simulate({"left": a, "right": dict(b, attrs=b["attrs"][::-1])})

    def test_separate_households(self):
        ids = np.repeat(np.arange(100), 3)
        parts = partition(np.zeros(len(ids)), np.zeros(len(ids)), 4101, ids)
        groups = [set(ids[i]) for i in parts]
        self.assertEqual(sum(map(len, groups)), len(set.union(*groups)))
        self.assertEqual(len(set.union(*groups)), 100)


class ClassifierTests(unittest.TestCase):
    def test_fit_and_draw(self):
        rng = np.random.default_rng(9)
        x = rng.normal(size=(2000, 3))
        a = (x[:, [0, 1]] > 0).astype(int)
        y = (x[:, 2] + rng.normal(size=len(x)) > 0).astype(int)
        with threadpool_limits(limits=1):
            model = FuzzFair().fit(
                x[:1000], y[:1000], a[:1000], x[1000:1500], y[1000:1500], a[1000:1500]
            )
            p = model.selection_probability(x[1500:], a[1500:])
            self.assertTrue(np.all((0 <= p) & (p <= 1)))
            draw = model.draw(x[1500:], a[1500:], 1101)
            np.testing.assert_array_equal(draw, model.draw(x[1500:], a[1500:], 1101))
            np.testing.assert_allclose(model.weights_, training_weights(y[:1000], a[:1000]))
            self.assertEqual(len(model.loss_curve_), 101)


if __name__ == "__main__":
    unittest.main()
