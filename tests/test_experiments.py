"""Protocol regression checks for the supplementary experiment runners."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from fedclip.ablation_weights import energy, fit, match, source_positions
from fedclip.analysis import diagnostics, prediction_states, spearman
from fedclip.federated_moments import reference_plan
from fedclip.io import sha256, write_json, write_rows
from fedclip.lambda_weights import lambda_weights
from fedclip.moments import CachedVisual
from fedclip.architecture import updates
from fedclip.partition import make_split, participation
from fedclip.report import ablation_statistics, collect
from fedclip.reproduce import commands
from fedclip.run import parser
from fedclip.studies import evaluate_vectors, intervention_vectors, pareto_vectors
from fedclip.training import train
from fedclip.training_controls import ExactBudgetBatches, disable_deep_v
from test_reproduction import TinyExperiment, tiny_model


class ExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_declared_if_counts_and_fixed_membership(self):
        labels = np.repeat(np.arange(100), 500)
        for imbalance, expected in ((1, 10800), (20, 15907), (50, 12608), (100, 10847), (200, 9502), (500, 8155)):
            split = make_split(labels, .5, 42, imbalance)
            self.assertEqual(sum(split["class_counts"]), expected)
            np.testing.assert_array_equal(np.bincount(labels[split["train_indices"]], minlength=100), split["class_counts"])
            self.assertEqual(split["participants"], participation(42))
            if imbalance == 200:
                self.assertEqual(max(split["class_counts"]) / min(split["class_counts"]), 250)
        fixed = make_split(labels, .5, 42)
        for seed in (43, 44):
            paired = make_split(labels, .5, 42)
            paired["participants"] = participation(seed)
            self.assertEqual(paired["clients"], fixed["clients"])
            self.assertNotEqual(paired["participants"], fixed["participants"])

    def test_ablation_budget_and_projection_preserving_permutations(self):
        rng = np.random.RandomState(3)
        samples = rng.randn(80, 36, 100)
        M = samples.mean(0).T
        S = np.einsum("bsc,btc->st", samples, samples) / len(samples)
        frozen = lambda_weights(M, S, 2.)
        vectors, _, audit = fit(42, M, S, frozen)
        self.assertEqual(len(vectors), 25)
        target = energy(np.diag(S), frozen)
        for row in audit:
            self.assertTrue(row["feasible"])
            if row["role"] == "matched":
                self.assertLess(abs(energy(np.diag(S), vectors[row["condition"]]) - target) / target, 1e-8)
        for j in range(20):
            positions = source_positions(j)
            np.testing.assert_array_equal(positions % 3, np.arange(36) % 3)
            np.testing.assert_array_equal(np.sort(positions), np.arange(36))
        self.assertTrue(match(np.ones(36), np.zeros(36), 1.)[3])
        np.testing.assert_array_equal(match(np.ones(36), np.zeros(36), 0.)[0], np.ones(36))

    def test_lambda_formula_is_variance_over_variance_plus_scaled_mean_energy(self):
        M = np.zeros((100, 36))
        M[0] = 2
        S = np.eye(36) * 10
        for strength in (0., .25, .5, 1., 2., 4.):
            expected = 1. if strength == 0 else 6 / (6 + strength * 4)
            np.testing.assert_allclose(lambda_weights(M, S, strength), expected)
        np.testing.assert_allclose(lambda_weights(M, S, 1.), 1 - (M * M).sum(0) / np.diag(S))

    def test_budget_repeats_are_independent_and_nested(self):
        clients = [list(range(600)), list(range(600, 700)), []]
        large = reference_plan(clients, 1, 512)
        small = reference_plan(clients, 1, 16)
        for k in (0, 1):
            np.testing.assert_array_equal(small["indices"][small["owners"] == k], large["indices"][large["owners"] == k][:16])
        self.assertNotEqual(large["indices"].tolist(), reference_plan(clients, 2, 512)["indices"].tolist())
        self.assertAlmostEqual(small["q"].sum(), 1.)
        for k in (0, 1):
            self.assertAlmostEqual(small["q"][small["owners"] == k].sum(), len(clients[k]) / 700)

    def test_deep_v_control_skips_forward_and_gradients(self):
        model = tiny_model()
        state = model.snapshot()
        for layer in range(8, 12):
            state[f"{layer}.v.B"].fill_(.1)
        model.broadcast(state)
        disable_deep_v(model)
        images = torch.randn(2, 3, 8, 8)
        delta = updates(state)
        for layer in range(8, 12):
            delta[f"{layer}.v"].zero_()
        encoder = CachedVisual(model.visual, model.text_features, delta)
        model.eval()
        with torch.no_grad():
            _, expected = model(model.prefix(images))
            f, _ = encoder.forward(images)
            actual = torch.nn.functional.normalize(f, dim=-1) @ encoder.text.T
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
        model.train()
        logits, _ = model(model.prefix(images))
        logits.square().mean().backward()
        self.assertTrue(all(p.grad is None and not p.requires_grad for l in range(8, 12) for p in model.adapters[l]["v"].parameters()))

    def test_central_and_disabled_training_execute_with_correct_budgets(self):
        for mode, disabled in (("central", False), ("federated", True)):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as root:
                exp = TinyExperiment(root, "FedAvg")
                exp.args.mode, exp.args.disable_deep_v = mode, disabled
                with contextlib.redirect_stdout(io.StringIO()):
                    saved = torch.load(train(exp), weights_only=False)
                self.assertEqual(saved["history"][0]["images"], 6)
                self.assertEqual(saved["history"][0]["steps"], 2)
                if disabled:
                    self.assertTrue(all(torch.count_nonzero(saved["state"][f"{l}.v.B"]) == 0 for l in range(8, 12)))
                else:
                    self.assertEqual(saved["history"][0]["upload_bytes"], 0)
        sampler = ExactBudgetBatches(list(range(10)), [3, 1, 4, 2], 77)
        batches = list(sampler)
        self.assertEqual(list(map(len, batches)), [3, 1, 4, 2])
        self.assertEqual(sorted(sum(batches, [])), list(range(10)))

    def test_gain_identity_and_tied_correlations(self):
        labels = np.array([0, 0, 0, 1, 1, 2])
        zero = np.array([0, 1, 0, 1, 0, 0])
        original = np.array([1, 0, 0, 0, 1, 0])
        pred = np.array([0, 0, 1, 1, 0, 2])
        split = dict(classes=list("abc"), class_counts=[120, 50, 10], groups=dict(Head=[0], Middle=[1], Tail=[2]))
        states, gains = prediction_states(zero, original, pred, labels, split)
        self.assertEqual(len(states), 56)
        actual = diagnostics(pred, labels, zero, original, split)
        for row in gains:
            self.assertAlmostEqual(row["net_delta_pp"], actual[row["group"] + "_delta_pp"])
        self.assertEqual(spearman([1, 1, 2], [3, 3, 4]), 1.)
        self.assertIsNone(spearman([1, 1], [2, 3]))

    def test_ablation_sd_uses_training_seeds_not_permutations(self):
        rows = []
        for seed in (42, 43, 44):
            for method in ("GM", "UNI", "LYR", "MAG", "SHF", "Ours"):
                for j in (range(20) if method == "SHF" else [None]):
                    value = 50 + seed - 42 + (j - 9.5 if j is not None else 0)
                    rows.append(dict(seed=seed, method=method, condition=f"SHF_{j:02}" if j is not None else method,
                                     permutation=j, **{key: value for key in ("All", "Head", "Middle", "Tail")}))
        per, summary, paired = ablation_statistics(rows)
        self.assertEqual((len(per), len(summary), len(paired)), (18, 6, 5))
        self.assertAlmostEqual(next(r for r in summary if r["method"] == "SHF")["All_std"], 1.)
        with self.assertRaises(ValueError):
            ablation_statistics(rows[:-1])

    def test_recipe_commands_parse_and_have_expected_training_counts(self):
        root = Path(__file__).resolve().parents[1]
        args = SimpleNamespace(output="runs/reproduction", data="data/cifar", places_data="data/places",
                 dataset=None, imagenet_data="data/imagenet", imagenet_class_map="classes.json",
                 imagenet_train_list="train.txt", imagenet_test_list="test.txt", fedyoyo_dir="cache/fedyoyo",
                 places_train_list="data/places/train.txt", places_test_list="data/places/test.txt",
                 model_cache="cache/models", device="cpu", workers=0, download=False, stage="all")
        expected = dict(main=18, heterogeneity=12, ablation=4, imbalance=18, lambda_=4, interventions=3, pareto=3,
                        training_deployment=4, centralized=2, reference_budget=21, matched_budget=3, post_training=6,
                        suppression=2)
        for name, count in expected.items():
            filename = "lambda" if name == "lambda_" else name
            plan = commands(json.loads((root / f"experiments/{filename}.json").read_text()), args)
            self.assertEqual(sum(cmd[3] == "train" for cmd in plan), count)
            for cmd in plan:
                parser().parse_args(cmd[3:])
        self.assertEqual(len(pareto_vectors(np.ones(36), True)[0]), 46)
        self.assertEqual(len(pareto_vectors(np.ones(36), False)[0]), 36)
        self.assertEqual(sum(k.startswith("Drop-") for k in intervention_vectors(np.ones(36))), 36)

    def test_variant_evaluation_and_cache_replay(self):
        with tempfile.TemporaryDirectory() as root:
            exp = TinyExperiment(root, "FedAvg")
            exp.args.dataset = "cifar100"
            exp.split.update(classes=list("abc"), groups=dict(Head=[0], Middle=[1], Tail=[2]))
            exp.test_dataset = lambda: exp.data
            enc = CachedVisual(exp.model.visual, exp.model.text_features, updates(exp.initial))
            out = Path(root) / "study"
            out.mkdir()
            write_json(out / "protocol.json", {"synthetic": True})
            vectors = {"Zero-Shot": np.zeros(36), "GM": np.ones(36), "Ours": np.full(36, .5), "UNI": np.full(36, .5)}
            with contextlib.redirect_stdout(io.StringIO()):
                rows = evaluate_vectors(exp, enc, vectors, out)
                repeated = evaluate_vectors(exp, enc, vectors, out)
            self.assertEqual(rows, repeated)
            self.assertTrue((out / "gain_decomposition.csv").exists())
            write_json(out / "protocol.json", {"synthetic": "changed"})
            with self.assertRaises(ValueError):
                evaluate_vectors(exp, enc, vectors, out)

    def test_report_requires_complete_study_and_checks_its_conditions(self):
        with tempfile.TemporaryDirectory() as root:
            run = Path(root) / "synthetic"
            write_json(run / "split.json", {})
            write_json(run / "protocol.json", dict(protocol={"calibration": "MC + AG + SR"}, dataset="cifar100", seed=42))
            base = run / "FedAvg/studies/lambda"
            write_json(base / "protocol.json", {"synthetic": True})
            (run / "FedAvg/round_100.pt").write_text("Synthetic file-presence fixture, not a checkpoint.")
            write_rows(base / "results.csv", [dict(condition="lambda_0", All=0.)])
            self.assertFalse(collect(Path(root))[0])
            receipt = dict(complete=True, conditions=["lambda_0"], protocol_sha256=sha256(base / "protocol.json"))
            write_json(base / "complete.json", receipt)
            self.assertEqual(len(collect(Path(root))[0]["lambda"]), 1)
            receipt["conditions"].append("lambda_1")
            write_json(base / "complete.json", receipt)
            with self.assertRaises(ValueError):
                collect(Path(root))


if __name__ == "__main__":
    unittest.main()
