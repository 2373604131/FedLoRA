"""Matched suppression of shared and image-varying score changes in deep V."""
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .federated_moments import DRAWS, reference_plan
from .io import write_rows
from .moments import ImagesOnly

SITES = (26, 29, 32, 35)
NAMES = ("09V", "10V", "11V", "12V", "Joint")


@torch.no_grad()
def measure(encoder, images):
    """Compute the joint removal by replaying the last four blocks together."""
    features, prefixes = encoder.forward(images, cache=True)
    h = F.normalize(features, dim=-1)
    removed = [encoder.suffix(prefixes[s // 3], s) for s in SITES]
    x = prefixes[8]
    for s in SITES:
        x = encoder.block(x, s // 3, encoder.removed[s])
    removed.append(encoder.feature(x))
    scores = torch.stack([(h - F.normalize(f, dim=-1)) @ encoder.text.T for f in removed], dim=1)
    return (scores - scores.mean(-1, keepdim=True)).cpu().numpy(), (h @ encoder.text.T).cpu().numpy()


def match_rms(reference, mass):
    """Match both components to the smaller RMS using only reference images."""
    ref = np.asarray(reference, dtype=np.float64)
    q = np.asarray(mass, dtype=np.float64)
    if (ref.ndim != 3 or q.shape != (len(ref),) or not np.isfinite(ref).all()
            or np.any(q < 0) or not np.isclose(q.sum(), 1., rtol=0, atol=1e-12)):
        raise ValueError("Expected finite score changes and normalized reference masses.")
    mean = np.einsum("n,nsc->sc", q, ref)
    shared = np.sqrt(np.mean(mean ** 2, axis=1))
    varying = np.sqrt(q @ np.mean((ref - mean) ** 2, axis=2))
    target = np.minimum(shared, varying)
    scales = [np.divide(target, rms, out=np.zeros_like(rms), where=rms > 0) for rms in (shared, varying)]
    return mean, shared, varying, *scales


def margin(scores, labels):
    idx = np.arange(len(labels))
    other = scores.copy()
    other[idx, labels] = -np.inf
    return scores[idx, labels] - other.max(axis=1)


def analyze(fits, scores, response, labels, groups):
    """Test labels enter only after the reference coefficients are frozen."""
    scores, response = np.asarray(scores, dtype=np.float64), np.asarray(response, dtype=np.float64)
    tail = np.isin(labels, groups["Tail"])
    if not tail.any() or len(fits) != len(DRAWS):
        raise ValueError("Expected tail test images and all five paired fits.")
    base = margin(scores, labels)
    changes = {"Shared": [], "Varying": []}
    rows = []

    def record(z, condition, site="Joint", draw=None, dose=1.):
        pred = z.argmax(1)
        delta = margin(z, labels) - base
        rows.append(dict(condition=condition, site=site, draw=draw, dose=dose,
                         All=100 * np.mean(pred == labels), Tail=100 * np.mean(pred[tail] == labels[tail]),
                         tail_to_head=100 * np.isin(pred[tail], groups["Head"]).mean(),
                         tail_margin_change=delta[tail].mean()))
        if condition in changes and site == "Joint" and dose == 1.:
            changes[condition].append(delta[tail])

    record(scores, "Original", dose=0.)
    record(scores - response[:, -1], "Joint removal")
    for draw, (mean, _, _, a, b) in enumerate(fits):
        for j, site in enumerate(NAMES):
            components = {"Shared": a[j] * mean[j], "Varying": b[j] * (response[:, j] - mean[j])}
            for tag, part in components.items():
                for dose in ((.25, .5, .75, 1.) if site == "Joint" else (1.,)):
                    record(scores - dose * part, tag, site, draw, dose)
    averages = {k: np.mean(v, axis=0) for k, v in changes.items()}
    images = [dict(image_index=i, original_margin=base[i], **{k: v[j] for k, v in averages.items()})
              for j, i in enumerate(np.flatnonzero(tail))]
    return rows, images


@torch.no_grad()
def run(experiment, encoder, out):
    plans = [reference_plan(experiment.split["clients"], r) for r in DRAWS]
    ids = np.unique(np.concatenate([p["indices"] for p in plans]))
    kwargs = dict(batch_size=64, shuffle=False, num_workers=experiment.args.workers,
                  pin_memory=experiment.device.type == "cuda")
    reference = ImagesOnly(experiment.reference_data, ids)
    parts = []
    offset = 0
    for x, indices in DataLoader(reference, **kwargs):
        np.testing.assert_array_equal(indices.numpy(), ids[offset:offset + len(x)])
        offset += len(x)
        parts.append(measure(encoder, x.to(experiment.device))[0])
    responses = np.concatenate(parts)
    fits, matches = [], []
    for r, plan in enumerate(plans):
        fit = match_rms(responses[np.searchsorted(ids, plan["indices"])], plan["q"])
        fits.append(fit)
        for j, name in enumerate(NAMES):
            matches.append(dict(draw=r, site=name, shared_rms=fit[1][j], varying_rms=fit[2][j],
                                shared_coefficient=fit[3][j], varying_coefficient=fit[4][j]))
    write_rows(out / "rms_matching.csv", matches)
    scores, changes, labels = [], [], []
    for x, y in DataLoader(experiment.test_dataset(), **kwargs):
        response, z = measure(encoder, x.to(experiment.device))
        scores.append(z)
        changes.append(response)
        labels.append(y.numpy())
    rows, images = analyze(fits, np.concatenate(scores), np.concatenate(changes),
                           np.concatenate(labels), experiment.split["groups"])
    write_rows(out / "tail_margin_changes.csv", images)
    write_rows(out / "results.csv", rows)
    return rows
