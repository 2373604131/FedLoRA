"""Fit module G1-P on unlabeled local training images and save merged weights."""
import numpy as np
import torch
from torch.utils.data import DataLoader

from .architecture import updates
from .io import save_arrays, save_checkpoint, sha256, write_json, write_rows
from .moments import (CachedVisual, ImagesOnly, MomentAccumulator, PlacesImagesOnly,
                      SITE_NAMES, aggregate_moments, g1_weights, sample_reference)
from .responses import reference_responses


def load_final(experiment):
    checkpoint = experiment.folder(experiment.args.method) / "round_100.pt"
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if saved["round"] != 100 or saved["signature"] != experiment.signature(experiment.args.method):
        raise ValueError("Expected a completed round-100 checkpoint from this protocol and source.")
    return checkpoint, saved["state"]


@torch.no_grad()
def calibrate(experiment):
    checkpoint, state = load_final(experiment)
    out = experiment.folder(experiment.args.method) / "calibration"
    out.mkdir(exist_ok=True)
    experiment.model.eval()
    delta = {k: v.to(experiment.device) for k, v in updates(state).items()}
    encoder = CachedVisual(experiment.model.visual, experiment.model.text_features, delta)
    plan = sample_reference(experiment.split["clients"], cap=256, seed=42)
    wrapper = ImagesOnly if experiment.args.dataset == "cifar100" else PlacesImagesOnly
    loader = DataLoader(wrapper(experiment.reference_data, plan["indices"]), batch_size=64,
                        shuffle=False, num_workers=experiment.args.workers)
    accumulator = MomentAccumulator(len(plan["n"]), len(experiment.classes))
    offset = 0
    for images, ids in loader:
        size = len(ids)
        np.testing.assert_array_equal(ids.numpy(), plan["indices"][offset:offset + size])
        a, d = reference_responses(encoder, images.to(experiment.device), len(experiment.classes))
        accumulator.add(a, d, plan["owners"][offset:offset + size])
        offset += size
        print(f"G1-P reference images: {offset}/{len(plan['indices'])}", flush=True)
    Mk, muk, Sk = accumulator.local_means(plan["m"])
    moments = aggregate_moments(Mk, muk, Sk, plan["p"])
    weights = g1_weights(moments["M"], moments["S"])
    save_arrays(out / "weights.npz", weights=weights, sites=np.asarray(SITE_NAMES))
    write_rows(out / "weights.csv", [dict(site=s, weight=float(w)) for s, w in zip(SITE_NAMES, weights)])
    save_arrays(out / "moments.npz", M=moments["M"], mu=moments["mu"], S=moments["S"])
    save_checkpoint(out / "merged_projections.pt", [w.detach().cpu() for w in encoder.merge(weights)])
    write_json(out / "protocol.json", dict(method="G1-P", lambda_=1., reference_seed=42,
               reference_per_client=256, reference_images=offset, training_checkpoint=sha256(checkpoint),
               labels_used=False, test_data_used=False, split=sha256(experiment.split_path),
               signature=experiment.signature(experiment.args.method)))
    return weights
