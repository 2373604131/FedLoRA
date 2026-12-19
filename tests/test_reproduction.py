"""Small deterministic checks; no pretrained weights or benchmark results needed."""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.utils.data import TensorDataset

from fedclip.architecture import ARCH, BudgetCLIP, updates
from fedclip.baselines import adam_initial, fedadam, monosoup, weighted_factors
from fedclip.evaluation import metrics
from fedclip.federated_moments import aggregate, reference_plan
from fedclip.moments import CachedVisual, PlacesImagesOnly
from fedclip.partition import make_split, partition_existing
from fedclip.randomness import seed_all
from fedclip.runtime import METHODS
from fedclip.suppression import analyze, match_rms, measure
from fedclip.training import train


def tiny_model():
    seed_all(42)
    visual = nn.Module()
    visual.conv1 = nn.Conv2d(3, 8, 4, stride=4, bias=False)
    visual.class_embedding = nn.Parameter(torch.randn(8))
    visual.positional_embedding = nn.Parameter(torch.randn(5, 8))
    visual.ln_pre = nn.LayerNorm(8)
    visual.ln_post = nn.LayerNorm(8)
    visual.proj = nn.Parameter(torch.randn(8, 6))
    visual.transformer = nn.Module()
    blocks = []
    for _ in range(12):
        block = nn.Module()
        block.ln_1, block.ln_2 = nn.LayerNorm(8), nn.LayerNorm(8)
        block.attn = nn.MultiheadAttention(8, 2)
        block.mlp = nn.Sequential(nn.Linear(8, 16), nn.GELU(), nn.Linear(16, 8))
        blocks.append(block)
    visual.transformer.resblocks = nn.ModuleList(blocks)
    text = F.normalize(torch.randn(3, 6), dim=-1)
    return BudgetCLIP(visual, text, torch.tensor(2.), ARCH, 1)


class TinyExperiment:
    def __init__(self, root, method, stop_round=1, resume=False):
        self.root = Path(root)
        self.args = SimpleNamespace(method=method, seed=42, workers=0,
                                    stop_round=stop_round, resume=resume)
        self.model = tiny_model()
        self.initial = self.model.snapshot(cpu=True)
        self.device = torch.device("cpu")
        self.classes = ["a", "b", "c"]
        self.data = TensorDataset(torch.randn(6, 3, 8, 8), torch.tensor([0, 1, 2, 0, 1, 2]))
        self.data.targets = [0, 1, 2, 0, 1, 2]
        self.reference_data = self.data
        self.args.dataset, self.args.fedyoyo_dir = "cifar100", None
        self.split = dict(clients=[[0, 1, 2], [3, 4, 5]], participants=[[0, 1]] * 100,
                          client_class_counts=[[1, 1, 1], [1, 1, 1]], class_counts=[2, 2, 2])

    def folder(self, method):
        folder = self.root / method
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def signature(self, method):
        return dict(method=method, synthetic_protocol=1)

    def synchronize(self):
        pass


class ReproductionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_client_moments_match_direct_weighted_moments(self):
        clients = [list(range(9)), list(range(9, 12)), []]
        plan = reference_plan(clients, draw=0, cap=4)
        rng = np.random.RandomState(5)
        a = rng.randn(len(plan["indices"]), 36, 3)
        means, energies = np.zeros((3, 3, 36)), np.zeros((3, 36))
        for k in np.unique(plan["owners"]):
            local = a[plan["owners"] == k]
            means[k] = local.mean(0).T
            energies[k] = np.square(local).sum(2).mean(0)
        probs = rng.dirichlet(np.ones(3), size=len(a))
        moments, _ = aggregate(plan, probs, probs, means, energies)
        # Local values cross a float32 packet boundary before the server reduction.
        np.testing.assert_allclose(moments["M"], np.einsum("b,bsc->cs", plan["q"], a), atol=1e-7)
        np.testing.assert_allclose(moments["e"], np.einsum("b,bsc,bsc->s", plan["q"], a, a), atol=3e-7)

    def test_reference_loader_cannot_access_labels(self):
        class Sample:
            def __getitem__(self, key):
                if key != 0:
                    raise AssertionError("A reference loader read a label")
                return "image.png"
        class Dataset:
            @property
            def targets(self):
                raise AssertionError("A reference loader read targets")
        with tempfile.TemporaryDirectory() as directory:
            data = Dataset()
            data.root, data.samples, data.transform = Path(directory), [Sample()], np.asarray
            Image.new("RGB", (4, 4)).save(data.root / "image.png")
            pixels, index = PlacesImagesOnly(data, [0])[0]
            self.assertEqual((pixels.shape, index), ((4, 4, 3), 0))

    def test_dense_merge_and_cached_leave_one_out(self):
        model = tiny_model().eval()
        state = model.snapshot(cpu=True)
        for key in state:
            if key.endswith(".B"):
                state[key] = .01 * torch.randn_like(state[key])
        model.broadcast(state)
        encoder = CachedVisual(model.visual, model.text_features, updates(state))
        images = torch.randn(2, 3, 8, 8)
        with torch.no_grad():
            _, factor_cosine = model(model.prefix(images))
            full, prefixes = encoder.forward(images, cache=True)
            torch.testing.assert_close(F.normalize(full, dim=-1) @ encoder.text.T, factor_cosine, atol=1e-6, rtol=1e-5)
            for site in (0, 16, 35):
                weights = np.ones(36)
                weights[site] = 0
                direct, _ = encoder.forward(images, encoder.merge(weights))
                cached = encoder.suffix(prefixes[site // 3], site)
                torch.testing.assert_close(cached, direct, atol=1e-6, rtol=1e-5)
            contrasts, scores = measure(encoder, images)
            weights = np.ones(36)
            weights[26::3] = 0.
            joint, _ = encoder.forward(images, encoder.merge(weights))
            diff = scores - (F.normalize(joint, dim=-1) @ encoder.text.T).numpy()
            np.testing.assert_allclose(contrasts[:, -1], diff - diff.mean(1, keepdims=True), atol=1e-6)

    def test_suppression_uses_equal_reference_rms_and_averages_per_image(self):
        ref = np.random.RandomState(7).normal(size=(4, 5, 3))
        q = np.array([.1, .2, .3, .4])
        fit = match_rms(ref, q)
        mean, shared, varying, a, b = fit
        np.testing.assert_allclose(shared * a, np.minimum(shared, varying))
        np.testing.assert_allclose(varying * b, shared * a)
        np.testing.assert_allclose(np.einsum("n,nsc->sc", q, ref - mean), 0., atol=1e-15)
        z = np.array([[2., 1., 0.], [0., 1., 2.]])
        fits = [fit] + [match_rms(ref * 0., q)] * 4
        rows, images = analyze(fits, z, ref[:2], np.array([0, 2]), dict(Head=[0], Tail=[2]))
        self.assertEqual(len(rows), 82)
        self.assertEqual([r["image_index"] for r in images], [1])
        adjusted = z[1] - a[-1] * mean[-1]
        self.assertAlmostEqual(images[0]["Shared"], (adjusted[2] - max(adjusted[:2]) - 1.) / 5)
        with self.assertRaises(ValueError):
            match_rms(ref, 2 * q)

    def test_partitions_are_train_only_reproducible_and_cover_images(self):
        labels = np.repeat(np.arange(100), 500)
        split = make_split(labels, .5, 42)
        self.assertEqual(split, make_split(labels, .5, 42))
        self.assertEqual(sum(split["class_counts"]), 10847)
        flat = sum(split["clients"], [])
        self.assertEqual(len(flat), len(set(flat)))
        self.assertEqual(set(flat), set(split["train_indices"]))
        self.assertEqual([len(x) for x in split["participants"]], [20] + [8] * 99)
        places = partition_existing(np.array([0] * 120 + [1] * 70 + [2] * 30), .5, 42)
        self.assertEqual(sorted(sum(places["clients"], [])), list(range(220)))

    def test_frozen_a_aggregation_equals_dense_update_average(self):
        torch.manual_seed(17)
        a = torch.randn(2, 5)
        states = [{"0.q.A": a.clone(), "0.q.B": torch.randn(4, 2)} for _ in range(3)]
        weights = [.2, .3, .5]
        result = weighted_factors(states, weights, states[0])
        torch.testing.assert_close(result["0.q.B"] @ a, sum(w * s["0.q.B"] @ a for s, w in zip(states, weights)))
        self.assertTrue(torch.equal(result["0.q.A"], a))

    def test_fedadam_and_monosoup_boundary_cases(self):
        state = {"x": torch.zeros(2, 3)}
        new, server = fedadam(state, [{"x": torch.ones(2, 3)}], [1.], adam_initial(state))
        expected = .01 * .1 / ((.99 * 1e-6 + .01) ** .5 + .001)
        torch.testing.assert_close(new["x"], torch.full((2, 3), expected))
        edited, record = monosoup(torch.randn(2, 5), torch.zeros(4, 2), 1.)
        self.assertEqual(record["positive_rank"], 0)
        torch.testing.assert_close(edited, torch.zeros(4, 5))

    def test_all_training_methods_keep_backbone_frozen(self):
        for method in METHODS:
            with self.subTest(method=method), tempfile.TemporaryDirectory() as root:
                run = TinyExperiment(root, method)
                frozen = {k: v.clone() for k, v in run.model.visual.state_dict().items()}
                # The tiny fixture has tensor inputs. Supply two views without fetching the image policy.
                def views(data, ids, *args):
                    x, y = data.tensors
                    return TensorDataset(x[ids], x[ids].flip(-1), y[ids])
                with contextlib.redirect_stdout(io.StringIO()), patch("fedclip.fedyoyo.TwoViews", views):
                    checkpoint = train(run)
                saved = torch.load(checkpoint, weights_only=False)
                self.assertEqual(saved["round"], 1)
                self.assertTrue(all(torch.isfinite(v).all() for v in saved["state"].values()))
                self.assertTrue(any(not torch.equal(v, run.initial[k]) for k, v in saved["state"].items()))
                self.assertTrue(all(torch.equal(v, frozen[k]) for k, v in run.model.visual.state_dict().items()))
                if method == "FFA-LoRA":
                    self.assertTrue(all(torch.equal(v, run.initial[k]) for k, v in saved["state"].items() if k.endswith(".A")))

    def test_round_boundary_resume_matches_uninterrupted_training(self):
        for method in ("FedAvg", "FedAdam", "Fed-GraB"):
            with self.subTest(method=method), tempfile.TemporaryDirectory() as direct, tempfile.TemporaryDirectory() as resumed:
                with contextlib.redirect_stdout(io.StringIO()):
                    expected = train(TinyExperiment(direct, method, stop_round=2))
                    train(TinyExperiment(resumed, method, stop_round=1))
                    actual = train(TinyExperiment(resumed, method, stop_round=2, resume=True))
                lhs, rhs = [torch.load(path, weights_only=False) for path in (expected, actual)]
                for key in lhs["state"]:
                    self.assertTrue(torch.equal(lhs["state"][key], rhs["state"][key]), key)
                for group in lhs["server"]:
                    for key in lhs["server"][group]:
                        self.assertTrue(torch.equal(lhs["server"][group][key], rhs["server"][group][key]))
                self.assertEqual(lhs["history"][-1]["loss"], rhs["history"][-1]["loss"])

    def test_grouped_accuracy_is_macro(self):
        split = dict(classes=["a", "b", "c"], groups=dict(Head=[0], Middle=[1], Tail=[2]), class_counts=[120, 70, 10])
        result = metrics(np.array([0, 0, 1, 1, 0]), np.array([0, 0, 0, 1, 2]), split)
        self.assertAlmostEqual(result["All"], 100 * 5 / 9)
        self.assertAlmostEqual(result["All_micro"], 60)


if __name__ == "__main__":
    unittest.main()
