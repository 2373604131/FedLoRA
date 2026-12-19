"""Unlabeled post-training calibration of a frozen global LoRA checkpoint."""
import json
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from .architecture import updates
from .federated_moments import CAP, DRAWS, aggregate, gate, keep, reference_plan
from .io import save_arrays, save_checkpoint, sha256, write_json, write_rows
from .moments import CachedVisual, ImagesOnly, PlacesImagesOnly, SITE_NAMES
from .responses import reference_responses


def load_final(experiment):
    checkpoint = experiment.folder(experiment.args.method) / "round_100.pt"
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if saved["round"] != 100 or saved["signature"] != experiment.signature(experiment.args.method):
        raise ValueError("Expected a completed round-100 checkpoint from this protocol and source.")
    return checkpoint, saved["state"]


def encoder_for(experiment, state):
    experiment.model.eval()
    return CachedVisual(experiment.model.visual, experiment.model.text_features,
                        {key: value.to(experiment.device) for key, value in updates(state).items()})


@torch.no_grad()
def collect_moments(experiment, encoder, plan):
    """Read the reference images once. Accumulate unweighted local responses."""
    wrapper = ImagesOnly if experiment.args.dataset == "cifar100" else PlacesImagesOnly
    loader = DataLoader(wrapper(experiment.reference_data, plan["indices"]), batch_size=64,
                        shuffle=False, num_workers=experiment.args.workers,
                        pin_memory=experiment.device.type == "cuda")
    classes = len(experiment.classes)
    means = np.zeros((len(plan["n"]), classes, 36), dtype=np.float64)
    energies = np.zeros((len(plan["n"]), 36), dtype=np.float64)
    q0, gm = [], []
    offset = 0
    scale = float(experiment.model.scale)
    for images, ids in loader:
        end = offset + len(ids)
        np.testing.assert_array_equal(ids.numpy(), plan["indices"][offset:end])
        owners = plan["owners"][offset:end]
        a, zero, full = reference_responses(encoder, images.to(experiment.device), classes, scale)
        q0.append(zero)
        gm.append(full)
        a = a.astype(np.float64)
        for k in np.unique(owners):
            local = a[owners == k]
            means[k] += local.sum(0).T
            energies[k] += np.einsum("bsc,bsc->s", local, local)
        offset = end
    if offset != len(plan["indices"]):
        raise ValueError("The reference loader skipped images.")
    m = np.maximum(plan["m"], 1)
    return np.concatenate(q0), np.concatenate(gm), means / m[:, None, None], energies / m[:, None]


@torch.no_grad()
def fit_draw(experiment, encoder, draw, cap):
    plan = reference_plan(experiment.split["clients"], draw, cap)
    experiment.synchronize()
    started = time.perf_counter()
    observations = collect_moments(experiment, encoder, plan)
    experiment.synchronize()
    collected = time.perf_counter()
    fit, traffic = aggregate(plan, *observations)
    fitted = time.perf_counter()
    merged = encoder.merge(fit["weights"])
    experiment.synchronize()
    finished = time.perf_counter()
    timing = dict(reference_seconds=collected - started, fit_seconds=fitted - collected,
                  merge_seconds=finished - fitted, calibration_seconds=finished - started)
    return plan, fit, merged, traffic, timing


def load_calibration(experiment, checkpoint):
    path = experiment.folder(experiment.args.method) / "calibration"
    protocol = json.loads((path / "protocol.json").read_text(encoding="utf-8"))
    if (protocol["training_checkpoint"] != sha256(checkpoint)
            or protocol["signature"] != experiment.signature(experiment.args.method)
            or protocol["draws"] != list(DRAWS) or protocol["reference_per_client"] != CAP):
        raise ValueError("Run calibration for this checkpoint and protocol first.")
    fits = []
    for draw in DRAWS:
        folder = path / f"draw_{draw}"
        for name in ("fit.npz", "reference_plan.npz"):
            if sha256(folder / name) != protocol["artifacts"][f"draw_{draw}/{name}"]:
                raise ValueError(f"Changed calibration artifact in {folder}.")
        with np.load(folder / "fit.npz") as fields:
            fit = {key: fields[key] for key in fields.files}
        np.testing.assert_array_equal(np.square(fit["M"]).sum(0), fit["b"])
        np.testing.assert_array_equal(gate(fit["pQ"]), fit["gate"])
        np.testing.assert_array_equal(keep(fit["b"], fit["e"], fit["gate"]), fit["weights"])
        fits.append(fit)
    return fits


@torch.no_grad()
def calibrate(experiment):
    checkpoint, state = load_final(experiment)
    out = experiment.folder(experiment.args.method) / "calibration"
    out.mkdir(exist_ok=True)
    encoder = encoder_for(experiment, state)
    artifacts, weights, timing, communication = {}, [], [], []
    for draw in DRAWS:
        plan, fit, merged, traffic, seconds = fit_draw(experiment, encoder, draw, CAP)
        folder = out / f"draw_{draw}"
        save_arrays(folder / "reference_plan.npz", **plan)
        save_arrays(folder / "fit.npz", **fit)
        for name in ("fit.npz", "reference_plan.npz"):
            artifacts[f"draw_{draw}/{name}"] = sha256(folder / name)
        if draw == 0:
            save_checkpoint(out / "merged_projections.pt", [w.detach().cpu() for w in merged])
        del merged
        for j, site in enumerate(SITE_NAMES):
            weights.append(dict(draw=draw, site=site, weight=float(fit["weights"][j]),
                                b=fit["b"][j], e=fit["e"][j], gate=fit["gate"], raw_gate=fit["raw_gate"]))
        timing.append(dict(draw=draw, reference_images=len(plan["indices"]), **seconds))
        communication.extend(dict(draw=draw, dtype="float32", **row) for row in traffic)
        print(f"Calibrated draw {draw} with {len(plan['indices'])} reference images", flush=True)
    write_rows(out / "weights.csv", weights)
    write_rows(out / "communication.csv", communication)
    write_rows(out / "timing.csv", timing)
    write_json(out / "protocol.json", dict(method="G1-P+", components=["MC", "AG", "SR"],
               draws=list(DRAWS), reference_per_client=CAP, merged_draw=0, artifacts=artifacts,
               training_checkpoint=sha256(checkpoint), signature=experiment.signature(experiment.args.method),
               labels_used=False, test_data_used=False, payload_dtype="float32", aggregation_dtype="float64"))
