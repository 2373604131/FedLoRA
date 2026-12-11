"""Fit module G1-P on unlabeled local training images and save merged weights."""
import numpy as np
import torch
import time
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
def collect_moments(experiment, state, plan=None):
    """Fresh reference forwards; no access to test images or reference targets."""
    experiment.synchronize()
    began = time.perf_counter()
    experiment.model.eval()
    delta = {k: v.to(experiment.device) for k, v in updates(state).items()}
    encoder = CachedVisual(experiment.model.visual, experiment.model.text_features, delta)
    if plan is None:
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
    experiment.synchronize()
    seconds = time.perf_counter() - began
    return encoder, moments, plan, (Mk, muk, Sk), seconds


@torch.no_grad()
def calibrate(experiment):
    checkpoint, state = load_final(experiment)
    out = experiment.folder(experiment.args.method) / "calibration"
    out.mkdir(exist_ok=True)
    encoder, moments, plan, local, collect_seconds = collect_moments(experiment, state)
    started = time.perf_counter()
    weights = g1_weights(moments["M"], moments["S"])
    fit_seconds = time.perf_counter() - started
    save_arrays(out / "reference_plan.npz", **plan)
    save_arrays(out / "weights.npz", weights=weights, sites=np.asarray(SITE_NAMES))
    write_rows(out / "weights.csv", [dict(site=s, weight=float(w)) for s, w in zip(SITE_NAMES, weights)])
    save_arrays(out / "moments.npz", M=moments["M"], mu=moments["mu"], S=moments["S"])
    Mk, muk, Sk = local
    communication = []
    payload_root = out / "client_payloads"
    payload_root.mkdir(exist_ok=True)
    for client, n in enumerate(plan["n"]):
        if not n:
            continue
        payload = dict(M=Mk[client], mu=muk[client], S_upper=Sk[client][np.triu_indices(36)])
        path = payload_root / f"client_{client:02d}.npz"
        save_arrays(path, **payload)
        communication.append(dict(client=client, numeric_bytes=sum(v.nbytes for v in payload.values()),
                                  file_bytes=path.stat().st_size, dtype="float64", network_simulated=True))
    started = time.perf_counter()
    merged = encoder.merge(weights)
    experiment.synchronize()
    merge_seconds = time.perf_counter() - started
    save_checkpoint(out / "merged_projections.pt", [w.detach().cpu() for w in merged])
    write_rows(out / "communication.csv", communication)
    write_rows(out / "timing.csv", [dict(phase=phase, seconds=seconds) for phase, seconds in
               (("collect_reference", collect_seconds), ("fit", fit_seconds), ("merge", merge_seconds))])
    write_json(out / "protocol.json", dict(method="G1-P", lambda_=1., reference_seed=42,
               reference_per_client=256, reference_images=len(plan["indices"]), training_checkpoint=sha256(checkpoint),
               labels_used=False, test_data_used=False, split=sha256(experiment.split_path),
               signature=experiment.signature(experiment.args.method)))
    return weights
