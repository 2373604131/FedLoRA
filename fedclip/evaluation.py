"""Evaluate merged models individually, then average metrics across reference draws."""
import json
from collections import defaultdict

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .analysis import diagnostics, groups, per_class
from .baselines import monosoup
from .calibration import encoder_for, load_calibration, load_final
from .federated_moments import component_weights
from .io import read_rows, save_arrays, sha256, write_json, write_rows

COMPONENTS = {"A1": "Shared-Fixed", "A2": "Shared-AG", "B1": "G1-P",
              "B2": "No-SR", "B3": "G1-P+"}


def read_evaluation(folder):
    path = folder / "evaluation"
    receipt = json.loads((path / "complete.json").read_text(encoding="utf-8"))
    files = {"calibration": folder / "calibration/protocol.json", "checkpoint": folder / "round_100.pt",
             "metrics": path / "metrics.csv", "details": path / "draw_metrics.csv"}
    if any(sha256(file) != receipt[key] for key, file in files.items()):
        raise ValueError(f"Evaluation artifacts changed in {folder}. Run evaluation again.")
    rows = read_rows(files["details"])
    if len(rows) != receipt["models"]:
        raise ValueError("Incomplete evaluation.")
    return read_rows(files["metrics"]), rows


def metrics(prediction, labels, split):
    counts = np.bincount(labels, minlength=len(split["classes"]))
    correct = np.bincount(labels, weights=prediction == labels, minlength=len(counts))
    out = {"All_micro": float(100 * np.mean(prediction == labels))}
    for name, classes in groups(split).items():
        valid = [c for c in classes if counts[c] > 0]
        out[name] = float(100 * np.mean(correct[valid] / counts[valid])) if valid else None
    return out


def variants_for(experiment, fits):
    """Unedited and fixed deployments run once. Each reference draw is a new model."""
    variants = {("Zero-Shot", None): np.zeros(36), ("Unedited-GM", None): np.ones(36),
                ("WiSE-FT", None): np.full(36, .5),
                ("LiNeS", None): np.repeat(np.linspace(.5, 1., 12), 3),
                ("LiNeS-0to1", None): np.repeat(np.linspace(0., 1., 12), 3)}
    drop = np.ones(36)
    drop[26::3] = 0
    variants["Drop9-12V", None] = drop
    for draw, fit in enumerate(fits):
        for key, weights in component_weights(fit).items():
            if key.startswith("A") and experiment.args.method != "FedAvg":
                continue
            variants[COMPONENTS[key], draw] = weights
        variants["ClientLocal", draw] = fit["local_weights"]
    return variants


def monosoup_projections(encoder, state):
    edited, ranks = [], []
    for layer, base in enumerate(encoder.base):
        width = base.shape[1]
        changes = []
        for j, p in enumerate("qkv"):
            key = f"{layer}.{p}"
            change, record = monosoup(state[key + ".A"], state[key + ".B"],
                                     float(base[j * width:(j + 1) * width].norm()))
            changes.append(change.to(base.device))
            ranks.append(dict(site=f"{layer+1:02d}{p.upper()}", **record))
        edited.append(base + torch.cat(changes))
    return edited, ranks


def summarize(rows):
    by_name = defaultdict(list)
    for row in rows:
        by_name[row["deployment"]].append(row)
    summary = []
    for name, model_rows in by_name.items():
        first = model_rows[0]
        result = dict(backbone=first["backbone"], deployment=name,
                      reference_draws=sum(r["draw"] is not None for r in model_rows))
        for key, val in first.items():
            if key in ("draw", "backbone", "deployment"):
                continue
            if val is None or isinstance(val, str):
                result[key] = val
            else:
                values = [r[key] for r in model_rows]
                result[key] = float(np.mean(values))
                if key in ("All", "Head", "Middle", "Tail") and len(values) > 1:
                    result[key + "_draw_std"] = float(np.std(values, ddof=1))
        summary.append(result)
    return summary


def diagnostic_tables(predictions, labels, split, fits):
    """Prediction frequency, reference endpoint groups and deep-V direction."""
    zero, gm = (predictions[name, None] for name in ("Zero-Shot", "Unedited-GM"))
    head, tail = split["groups"]["Head"], split["groups"]["Tail"]
    true_tail = np.isin(labels, tail)
    order = np.argsort(-np.asarray(split["class_counts"]), kind="stable")
    bins, endpoints, direction = [], [], []
    for (name, draw), pred in predictions.items():
        if name not in ("Zero-Shot", "Unedited-GM", "WiSE-FT", "LiNeS", "MonoSoup", "G1-P+"):
            continue
        for j, ids in enumerate(np.array_split(order, min(10, len(order)))):
            counts = int(np.isin(labels, ids).sum())
            predicted = int(np.isin(pred, ids).sum())
            bins.append(dict(deployment=name, draw=draw, bin=j + 1, actual=counts,
                             predicted=predicted, ratio=predicted / counts))
        if name in ("Zero-Shot", "Unedited-GM"):
            continue
        for z, g in ((True, True), (True, False), (False, True), (False, False)):
            mask = true_tail & ((zero == labels) == z) & ((gm == labels) == g)
            n = int(mask.sum())
            correct = int((pred[mask] == labels[mask]).sum())
            endpoints.append(dict(deployment=name, draw=draw, zero_correct=z, gm_correct=g,
                                  images=n, correct=correct, accuracy=100 * correct / n if n else None))
    if head and tail:
        def tail_to_head(pred):
            return float(100 * np.isin(pred[true_tail], head).mean())
        shift = tail_to_head(gm) - tail_to_head(predictions["Drop9-12V", None])
        for draw, fit in enumerate(fits):
            b, e, M = fit["b"], fit["e"], fit["M"]
            ratio = np.divide(b, e, out=np.zeros_like(b), where=e > 0)
            signed = np.sqrt(len(order)) * (M[head].mean(0) - M[tail].mean(0))
            direction.append(dict(draw=draw, deep_v_shared_ratio=float(ratio[26::3].mean()),
                                  signed_head_tail=float(signed[26::3].mean()), tail_to_head_delta_pp=shift))
    return {"prediction_bins": bins, "tail_endpoints": endpoints, "deep_v_direction": direction}


@torch.no_grad()
def evaluate(experiment):
    checkpoint, state = load_final(experiment)
    folder = experiment.folder(experiment.args.method)
    fits = load_calibration(experiment, checkpoint)
    encoder = encoder_for(experiment, state)
    vectors = variants_for(experiment, fits)
    models = {key: encoder.merge(w) for key, w in vectors.items()}
    models["MonoSoup", None], ranks = monosoup_projections(encoder, state)
    out = folder / "evaluation"
    out.mkdir(exist_ok=True)
    (out / "complete.json").unlink(missing_ok=True)
    dataset = experiment.test_dataset()
    labels = np.asarray(dataset.targets, dtype=np.int64)
    loader = DataLoader(dataset, batch_size=64, shuffle=False, num_workers=experiment.args.workers,
                        pin_memory=experiment.device.type == "cuda")
    predictions = {key: np.empty(len(labels), dtype=np.int64) for key in models}
    offset = 0
    for images, targets in loader:
        end = offset + len(images)
        np.testing.assert_array_equal(targets.numpy(), labels[offset:end])
        images = images.to(experiment.device)
        for key, projections in models.items():
            features, _ = encoder.forward(images, projections)
            pred = (F.normalize(features, dim=-1) @ encoder.text.T).argmax(1)
            predictions[key][offset:end] = pred.cpu().numpy()
        offset = end
    if offset != len(labels):
        raise ValueError("Incomplete test data.")
    rows, class_rows = [], []
    for (name, draw), pred in predictions.items():
        key = name if draw is None else f"{name}_r{draw}"
        save_arrays(out / f"{key}.npz", labels=labels, prediction=pred)
        rows.append(dict(backbone=experiment.args.method, deployment=name, draw=draw,
                         **metrics(pred, labels, experiment.split),
                         **diagnostics(pred, labels, predictions["Zero-Shot", None],
                                       predictions["Unedited-GM", None], experiment.split)))
        class_rows.extend(dict(deployment=name, draw=draw, class_id=i, accuracy=float(value * 100))
                          for i, value in enumerate(per_class(pred, labels, len(experiment.classes))))
    for name, records in diagnostic_tables(predictions, labels, experiment.split, fits).items():
        if records:
            write_rows(out / f"{name}.csv", records)
    summary = summarize(rows)
    write_rows(out / "metrics.csv", summary)
    write_rows(out / "draw_metrics.csv", rows)
    write_rows(out / "per_class.csv", class_rows)
    write_rows(out / "monosoup_ranks.csv", ranks)
    write_json(out / "complete.json", dict(calibration=sha256(folder / "calibration/protocol.json"),
               checkpoint=sha256(checkpoint), models=len(rows), images=len(labels),
               draws=len(fits), metrics=sha256(out / "metrics.csv"), details=sha256(out / "draw_metrics.csv")))
    return summary
