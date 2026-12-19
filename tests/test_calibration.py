"""Numerical contracts for the public MC + AG + SR protocol."""
import unittest

import numpy as np
import torch

from fedclip.analysis import groups
from fedclip.evaluation import summarize
from fedclip.federated_moments import aggregate, component_weights, gate, keep, reference_plan
from fedclip.fedyoyo import effective_counts, local_objective
from fedclip.report import component_statistics


class CalibrationTests(unittest.TestCase):
    def test_opposite_client_responses_cancel_before_squaring(self):
        plan = reference_plan([[0, 1], [], [2, 3]], 0)
        q = np.array([[.9, .1], [.8, .2], [.5, .5], [.2, .8]])
        gm = np.array([[.99, .01], [.97, .03], [.81, .19], [.52, .48]])
        means = np.zeros((3, 2, 36))
        means[0, :, :] = np.array([[.5], [-.5]])
        means[2] = -means[0]
        energy = np.ones((3, 36))
        fit, traffic = aggregate(plan, q, gm, means, energy)
        np.testing.assert_array_equal(fit["b"], 0.)
        np.testing.assert_array_equal(fit["weights"], 1.)
        self.assertGreater(fit["gate"], 0.)
        self.assertFalse(np.allclose(fit["local_weights"], 1.))
        self.assertEqual([r["client"] for r in traffic], [0, 2])
        for row in traffic:
            self.assertEqual(row["numeric_total"], 4 * (3 * 2 + 1 + 2 * 36 + 36))

    def test_semantic_weighting_changes_only_the_gate_input(self):
        plan = reference_plan([[0, 1, 2], [3]], 2)
        q = np.array([[.97, .03], [.99, .01], [.98, .02], [.05, .95]])
        gm = np.array([[.95, .05], [.93, .07], [.97, .03], [.15, .85]])
        means = np.ones((2, 2, 36)) * .2
        means[:, 1] *= -1
        means[1] *= 2
        energy = np.ones((2, 36))
        a, _ = aggregate(plan, q, gm, means, energy)
        b, _ = aggregate(plan, np.full_like(q, .5), gm, means, energy)
        for key in ("M", "b", "e", "raw_gate"):
            np.testing.assert_array_equal(a[key], b[key])
        rho = (q / q.mean(0)).mean(1)
        expected = (rho[:, None] * gm).sum(0) / rho.sum()
        np.testing.assert_allclose(a["pQ"], expected, atol=1e-7, rtol=0)
        self.assertLess(a["gate"], b["gate"])
        self.assertTrue(np.all(a["weights"] > b["weights"]))
        np.testing.assert_allclose(a["b"], np.full(36, .125), atol=1e-7)
        self.assertAlmostEqual(float(a["raw_gate"]), gate(gm.mean(0)), places=6)

    def test_gate_direction_and_degenerate_energies(self):
        p = np.array([.93, .05, .02])
        self.assertAlmostEqual(gate(p), 2 * sum(np.log((1 / 3) / p)) / 3)
        self.assertEqual(gate(np.full(4, .25)), 0.)
        self.assertTrue(np.isfinite(gate(np.array([1., 0.]))))
        np.testing.assert_array_equal(keep([0., 2.], [0., 2.], 0.), [1., 1.])
        np.testing.assert_array_equal(keep([0., 2.], [0., 2.], 1.), [1., 0.])
        np.testing.assert_array_equal(keep([1. + 1e-7], [1.], 2.), [0.])
        with self.assertRaises(ValueError):
            keep([2.], [1.], 1.)
        with self.assertRaises(ValueError):
            gate(np.array([.9, -.1]))

    def test_tied_objective_is_not_an_average_of_module_weights(self):
        weights = component_weights(dict(b=np.array([0., 2.]), e=np.array([1., 4.]),
                                         gate=3., raw_gate=2.))
        np.testing.assert_allclose(weights["A1"], .6)
        np.testing.assert_allclose(weights["A2"], 3 / 7)
        np.testing.assert_allclose(weights["B1"], [1., .5])
        np.testing.assert_allclose(weights["B2"], [1., 1 / 3])
        np.testing.assert_allclose(weights["B3"], [1., .25])

    def test_table_three_keeps_draws_and_training_seeds_distinct(self):
        rows = []
        for dataset, seeds in (("cifar100", [42, 43, 44]), ("places", [42])):
            for seed in seeds:
                for variant in ("GM", "A1", "A2", "B1", "B2", "B3"):
                    for draw in ([""] if variant == "GM" else list(range(5))):
                        score = seed + (0 if draw == "" else (draw - 2) * 5) + (variant == "B3")
                        rows.append(dict(dataset=dataset, seed=seed, variant=variant, draw=draw,
                                         All=score, Head=score, Middle=score, Tail=score))
        _, summary, paired = component_statistics(rows)
        self.assertEqual(len(summary), 12)
        self.assertEqual(next(r["All_std"] for r in summary if r["dataset"] == "cifar100"), 1.)
        self.assertIsNone(next(r["All_std"] for r in summary if r["dataset"] == "places"))
        self.assertEqual(next(r["All_mean_pp"] for r in paired if r["difference"] == "B3 minus B2"), 1.)
        with self.assertRaises(ValueError):
            component_statistics(rows[:-1])
        with self.assertRaises(ValueError):
            component_statistics(rows + [rows[-1]])

    def test_frequency_boundaries_and_draw_means(self):
        counts = groups(dict(class_counts=[101, 100, 20, 19], groups={}))
        self.assertEqual((counts["Many"], counts["Medium"], counts["Few"]), ([0], [1, 2], [3]))
        scores = [dict(backbone="FedAvg", deployment="G1-P+", draw=j, All=v)
                  for j, v in enumerate((0, 100, 100, 100, 0))]
        row, = summarize(scores)
        self.assertEqual(row["All"], 60.)
        self.assertEqual(row["reference_draws"], 5)

    def test_fedyoyo_singleton_and_masked_distillation(self):
        x = torch.tensor([[1., 0.], [0., 1.], [1., 1.]])
        torch.testing.assert_close(effective_counts(x, torch.tensor([0, 0, 1]), 3),
                                   torch.tensor([2., 1., 0.]))
        logits = torch.tensor([[0., 5.], [1., 4.]], requires_grad=True)
        loss, prior = local_objective(logits, torch.tensor([0]), torch.tensor([.5, .5]),
                                      torch.tensor([1., 0.]), 2)
        torch.testing.assert_close(prior, torch.tensor([.55, .45]))
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())


if __name__ == "__main__":
    unittest.main()
