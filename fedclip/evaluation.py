"""Evaluate fixed deployment variants after training and calibration."""
import json

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .architecture import updates
from .baselines import monosoup
from .calibration import load_final
from .io import save_arrays, sha256, write_rows
from .moments import CachedVisual
from .analysis import diagnostics, per_class


def metrics(prediction, labels, split):
    counts = np.bincount(labels, minlength=len(split["classes"]))
    correct = np.bincount(labels, weights=prediction == labels, minlength=len(counts))
    train_counts = np.asarray(split["class_counts"])
    groups = dict(All=list(range(len(counts))), **split["groups"],
                  Many=np.flatnonzero(train_counts > 100),
                  Medium=np.flatnonzero((train_counts > 20) & (train_counts <= 100)),
                  Few=np.flatnonzero(train_counts <= 20))
    out = {"All_micro": float(100 * np.mean(prediction == labels))}
    for name, classes in groups.items():
        valid = [c for c in classes if counts[c] > 0]
        out[name] = float(100 * np.mean(correct[valid] / counts[valid])) if valid else None
    return out


@torch.no_grad()
def evaluate(experiment):
    checkpoint, state = load_final(experiment)
    folder = experiment.folder(experiment.args.method)
    calibration = folder / "calibration"
    protocol = json.loads((calibration / "protocol.json").read_text(encoding="utf-8"))
    if (protocol["training_checkpoint"] != sha256(checkpoint)
            or protocol["signature"] != experiment.signature(experiment.args.method)):
        raise ValueError("Calibration does not match this training checkpoint.")
    with np.load(calibration / "weights.npz") as z:
        weights = z["weights"]
    experiment.model.eval()
    delta = {k: v.to(experiment.device) for k, v in updates(state).items()}
    encoder = CachedVisual(experiment.model.visual, experiment.model.text_features, delta)
    variants = {
        "Zero-Shot": encoder.base,
        "Unedited-GM": encoder.full,
        "G1-P": encoder.merge(weights),
        "WiSE-FT": encoder.merge(np.full(36, .5)),
        "LiNeS": encoder.merge(np.repeat(np.linspace(.5, 1., 12), 3)),
        "LiNeS-0to1": encoder.merge(np.repeat(np.linspace(0., 1., 12), 3)),
    }
    edited, ranks = [], []
    for layer, base in enumerate(encoder.base):
        width = base.shape[1]
        changes = []
        for j, p in enumerate("qkv"):
            key = f"{layer}.{p}"
            change, record = monosoup(state[key + ".A"].to(experiment.device), state[key + ".B"].to(experiment.device),
                                     float(base[j * width:(j + 1) * width].norm()))
            changes.append(change)
            ranks.append(dict(site=f"{layer+1:02d}{p.upper()}", **record))
        edited.append(base + torch.cat(changes))
    variants["MonoSoup"] = edited
    # This is the first access to test data in the public pipeline.
    dataset = experiment.test_dataset()
    labels = np.asarray(dataset.targets)
    loader = DataLoader(dataset, batch_size=64, shuffle=False, num_workers=experiment.args.workers)
    scores = {name: [] for name in variants}
    for images, _ in loader:
        images = images.to(experiment.device)
        for name, projections in variants.items():
            features, _ = encoder.forward(images, projections)
            scores[name].append((F.normalize(features, dim=-1) @ encoder.text.T).cpu().numpy())
    out = folder / "evaluation"
    out.mkdir(exist_ok=True)
    rows = []
    predictions = {}
    class_rows = []
    for name, chunks in scores.items():
        cosine = np.concatenate(chunks)
        prediction = cosine.argmax(1)
        predictions[name] = prediction
        save_arrays(out / f"{name}.npz", cosine=cosine, labels=labels, prediction=prediction)
        rows.append(dict(backbone=experiment.args.method, deployment=name,
                         **metrics(prediction, labels, experiment.split)))
        class_rows.extend(dict(deployment=name, class_id=i, accuracy=float(value * 100))
                          for i, value in enumerate(per_class(prediction, labels, len(experiment.classes))))
    for row in rows:
        row.update(diagnostics(predictions[row["deployment"]], labels, predictions["Zero-Shot"],
                               predictions["Unedited-GM"], experiment.split))
    write_rows(out / "metrics.csv", rows)
    write_rows(out / "per_class.csv", class_rows)
    write_rows(out / "monosoup_ranks.csv", ranks)
    return rows
