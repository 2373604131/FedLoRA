"""Public experiment runners using newly generated checkpoints and moments."""
import json
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .ablation_weights import energy, fit, match
from .analysis import associations, diagnostics, prediction_states
from .architecture import updates
from .calibration import collect_moments, load_final
from .evaluation import metrics
from .io import save_arrays, sha256, write_json, write_rows
from .lambda_weights import LAMBDAS, lambda_weights
from .moments import CachedVisual, SITE_NAMES, g1_weights, sample_reference


def calibrated_inputs(experiment):
    checkpoint, state = load_final(experiment)
    path = experiment.folder(experiment.args.method) / "calibration"
    protocol = json.loads((path / "protocol.json").read_text(encoding="utf-8"))
    if (protocol["training_checkpoint"] != sha256(checkpoint)
            or protocol["signature"] != experiment.signature(experiment.args.method)):
        raise ValueError("Run calibration for this checkpoint and source first.")
    with np.load(path / "moments.npz") as source, np.load(path / "weights.npz") as frozen:
        moments = {key: source[key].copy() for key in ("M", "mu", "S")}
        weights = frozen["weights"].copy()
    np.testing.assert_array_equal(g1_weights(moments["M"], moments["S"]), weights)
    return checkpoint, state, moments, weights


def prepare_output(experiment, study, checkpoint, settings):
    out = experiment.folder(experiment.args.method) / "studies" / study
    out.mkdir(parents=True, exist_ok=True)
    signature = dict(study=study, training_checkpoint=sha256(checkpoint),
                     signature=experiment.signature(experiment.args.method), settings=settings)
    path = out / "protocol.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != signature:
        raise ValueError("Study settings or inputs changed; use another output directory.")
    write_json(path, signature)
    return out


def encoder_for(experiment, state):
    experiment.model.eval()
    return CachedVisual(experiment.model.visual, experiment.model.text_features,
                        {key: value.to(experiment.device) for key, value in updates(state).items()})


@torch.no_grad()
def evaluate_vectors(experiment, encoder, vectors, out, metadata=None):
    """Persist every coefficient before opening test data; evaluate real merged models."""
    if any(w.shape != (36,) or not np.isfinite(w).all() or np.any((w < 0) | (w > 1)) for w in vectors.values()):
        raise ValueError("Invalid module coefficients.")
    save_arrays(out / "deployment_weights.npz", **vectors)
    write_rows(out / "weights.csv", [dict(condition=key, site=site, weight=float(weight))
               for key, weights in vectors.items() for site, weight in zip(SITE_NAMES, weights)])
    dataset = experiment.test_dataset()
    labels = np.asarray(dataset.targets, dtype=np.int64)
    loader = DataLoader(dataset, batch_size=64, shuffle=False, num_workers=experiment.args.workers,
                        pin_memory=experiment.device.type == "cuda")
    predictions = {}
    rows = []
    dest = out / "predictions"
    dest.mkdir(exist_ok=True)
    protocol_hash = sha256(out / "protocol.json")
    for condition, weights in vectors.items():
        path = dest / f"{condition}.npz"
        if path.exists():
            with np.load(path) as cached:
                np.testing.assert_array_equal(cached["labels"], labels)
                np.testing.assert_array_equal(cached["weights"], weights)
                if str(cached["protocol_sha256"]) != protocol_hash:
                    raise ValueError("Cached predictions belong to a different study.")
                pred = cached["prediction"].copy()
                elapsed = float(cached["evaluation_seconds"])
        else:
            experiment.synchronize()
            start = time.perf_counter()
            merged = encoder.merge(weights)
            parts = []
            offset = 0
            for images, targets in loader:
                np.testing.assert_array_equal(targets.numpy(), labels[offset:offset + len(targets)])
                features, _ = encoder.forward(images.to(experiment.device), merged)
                parts.append((F.normalize(features, dim=-1) @ encoder.text.T).argmax(1).cpu().numpy())
                offset += len(targets)
            pred = np.concatenate(parts)
            experiment.synchronize()
            elapsed = time.perf_counter() - start
            save_arrays(path, prediction=pred, labels=labels, weights=weights,
                        protocol_sha256=np.array(protocol_hash), evaluation_seconds=np.array(elapsed))
        predictions[condition] = pred
        rows.append(dict(condition=condition, seed=experiment.args.seed, dataset=experiment.args.dataset,
                         backbone=experiment.args.method, **(metadata or {}).get(condition, {}),
                         evaluation_seconds=elapsed, **metrics(pred, labels, experiment.split)))
        print(f"{out.name}: {condition}", flush=True)
        write_rows(out / "results.csv", rows)
    original, zero = predictions["GM"], predictions["Zero-Shot"]
    states, gains = [], []
    for row in rows:
        pred = predictions[row["condition"]]
        row.update(diagnostics(pred, labels, zero, original, experiment.split))
        if row["condition"] in ("UNI", "Ours"):
            a, b = prediction_states(zero, original, pred, labels, experiment.split)
            states.extend(dict(condition=row["condition"], **r) for r in a)
            gains.extend(dict(condition=row["condition"], **r) for r in b)
    write_rows(out / "results.csv", rows)
    if states:
        write_rows(out / "prediction_states.csv", states)
        write_rows(out / "gain_decomposition.csv", gains)
    return rows


def ablation(experiment, checkpoint, state, moments, frozen):
    out = prepare_output(experiment, "ablation", checkpoint, dict(seeds=[42, 43, 44], data_seed=42, permutations=20))
    vectors, sites, audits = fit(experiment.args.seed, moments["M"], moments["S"], frozen)
    write_rows(out / "budget_audit.csv", audits)
    write_rows(out / "ablation_sites.csv", sites)
    # Feasibility failures stay in the audit and cannot silently produce a complete table.
    write_json(out / "feasibility.json", dict(complete=all(r["feasible"] for r in audits),
               failed=[r["condition"] for r in audits if not r["feasible"]]))
    vectors = {"Zero-Shot": np.zeros(36), **vectors}
    metadata = {r["condition"]: dict(method=r["method"], permutation=r["permutation"]) for r in audits}
    return evaluate_vectors(experiment, encoder_for(experiment, state), vectors, out, metadata)


def sensitivity(experiment, checkpoint, state, moments, frozen):
    out = prepare_output(experiment, "lambda", checkpoint, dict(lambdas=list(LAMBDAS)))
    vectors = {"Zero-Shot": np.zeros(36), "GM": np.ones(36)}
    metadata = {}
    for strength in LAMBDAS:
        name = f"lambda_{strength:g}"
        vectors[name] = lambda_weights(moments["M"], moments["S"], strength)
        metadata[name] = {"lambda": strength}
    np.testing.assert_allclose(vectors["lambda_1"], frozen, rtol=0, atol=1e-14)
    return evaluate_vectors(experiment, encoder_for(experiment, state), vectors, out, metadata)


def intervention_vectors(frozen):
    vectors = {"Zero-Shot": np.zeros(36), "GM": np.ones(36), "Ours": frozen}
    for index, site in enumerate(SITE_NAMES):
        w = np.ones(36)
        w[index] = 0
        vectors["Drop-" + site] = w
    for first, last in ((1, 4), (5, 8), (9, 12), *[(first, 12) for first in range(1, 13)]):
        w = np.ones(36)
        w[[3 * layer + 2 for layer in range(first - 1, last)]] = 0
        vectors[f"Drop{first}-{last}V"] = w
    return vectors


def depth(experiment, checkpoint, state, moments, frozen):
    out = prepare_output(experiment, "depth", checkpoint, dict(bands=[[1, 4], [5, 8], [9, 12]], scales=[0., .5, 1.], boundaries=list(range(1, 13))))
    vectors = {k: v for k, v in intervention_vectors(frozen).items() if not k.startswith("Drop-")}
    for first, last in ((1, 4), (5, 8), (9, 12)):
        w = np.ones(36)
        w[[3 * layer + 2 for layer in range(first - 1, last)]] = .5
        vectors[f"Half{first}-{last}V"] = w
    return evaluate_vectors(experiment, encoder_for(experiment, state), vectors, out)


def interventions(experiment, checkpoint, state, moments, frozen):
    out = prepare_output(experiment, "interventions", checkpoint, dict(single_modules=36, depth_bands=True, v_boundaries=list(range(1, 13))))
    vectors = intervention_vectors(frozen)
    e = np.diag(moments["S"])
    uniform, _, _, reason = match(e, np.ones(36), energy(e, frozen))
    if reason:
        raise ValueError(reason)
    vectors["UNI"] = uniform
    rows = evaluate_vectors(experiment, encoder_for(experiment, state), vectors, out)
    lookup = {r["condition"]: r for r in rows}
    b = np.sum(moments["M"] ** 2, axis=0)
    ratio = np.divide(b, e, out=np.zeros(36), where=e > 0)
    delta = updates(state)
    scores = []
    head, tail = experiment.split["groups"]["Head"], experiment.split["groups"]["Tail"]
    for index, site in enumerate(SITE_NAMES):
        layer, projection = index // 3, "qkv"[index % 3]
        signed = (float(np.sqrt(len(experiment.classes)) * (moments["M"][head, index].mean() - moments["M"][tail, index].mean()))
                  if head and tail else None)
        scores.append(dict(site=site, layer=layer + 1, projection=projection.upper(),
                           common_ratio=float(ratio[index]), response_energy=float(e[index]),
                           update_norm=float(delta[f"{layer}.{projection}"].norm()), signed_head_tail=signed,
                           **{key: lookup["Drop-" + site][key] for key in ("All_delta_pp", "Head_delta_pp", "Tail_delta_pp")}))
    write_rows(out / "module_interventions.csv", scores)
    write_rows(out / "score_associations.csv", associations(scores))
    return rows


def pareto_vectors(frozen, full_lines_zero=False):
    ramp = np.repeat(np.linspace(0., 1., 12), 3)
    directions = {"WiSE-FT": np.ones(36), "WiSE-LiNeS": .5 + .5 * ramp,
                  "WiSE-G1-P": frozen, "WiSE-LiNeS-zero": ramp}
    vectors = {"Zero-Shot": np.zeros(36), "GM": np.ones(36)}
    metadata = {}
    for family, direction in directions.items():
        steps = range(11) if family != "WiSE-LiNeS-zero" or full_lines_zero else (10,)
        for step in steps:
            name = f"{family}_{step:02d}"
            vectors[name] = (step / 10) * direction
            metadata[name] = dict(family=family, beta=step / 10)
    return vectors, metadata


def pareto(experiment, checkpoint, state, moments, frozen):
    full = (experiment.args.dataset == "cifar100" and experiment.args.method == "FedAvg") or experiment.args.study_variant == "extended"
    vectors, meta = pareto_vectors(frozen, full)
    out = prepare_output(experiment, "pareto", checkpoint, dict(beta_steps=11, full_lines_zero=full))
    return evaluate_vectors(experiment, encoder_for(experiment, state), vectors, out, meta)


def nested_plan(clients, cap, seed, maximum=256):
    pool = sample_reference(clients, maximum, seed)
    indices, owners, q, m = [], [], [], []
    for k, n in enumerate(pool["n"]):
        chosen = pool["indices"][pool["owners"] == k][:cap]
        indices.extend(chosen.tolist())
        owners.extend([k] * len(chosen))
        m.append(len(chosen))
        if len(chosen):
            q.extend([pool["p"][k] / len(chosen)] * len(chosen))
    return dict(indices=np.asarray(indices, dtype=np.int64), owners=np.asarray(owners, dtype=np.int64),
                q=np.asarray(q), n=pool["n"], m=np.asarray(m, dtype=np.int64), p=pool["p"])


def reference_budget(experiment, checkpoint, state, moments, frozen):
    caps, seeds = [16, 32, 64, 128, 256], [1001, 1002, 1003, 1004, 1005]
    out = prepare_output(experiment, "reference-budget", checkpoint, dict(caps=caps, reference_seeds=seeds,
                         sampling="independent per repeat, nested within repeat", response_reuse=False))
    vectors = {"Zero-Shot": np.zeros(36), "GM": np.ones(36)}
    metadata, costs = {}, []
    for seed in seeds:
        for cap in caps:
            key = f"cap{cap}_reference{seed}"
            dest = out / key
            dest.mkdir(exist_ok=True)
            plan = nested_plan(experiment.split["clients"], cap, seed)
            save_arrays(dest / "reference_plan.npz", **plan)
            enc, local_moments, _, local, seconds = collect_moments(experiment, state, plan)
            tick = time.perf_counter()
            weights = g1_weights(local_moments["M"], local_moments["S"])
            merged = enc.merge(weights)
            experiment.synchronize()
            fit_merge = time.perf_counter() - tick
            del merged, enc
            save_arrays(dest / "moments.npz", **local_moments)
            vectors[key] = weights
            metadata[key] = dict(cap=cap, reference_seed=seed)
            Mk, muk, Sk = local
            payload = sum(Mk[k].nbytes + muk[k].nbytes + Sk[k][np.triu_indices(36)].nbytes
                          for k, n in enumerate(plan["n"]) if n)
            costs.append(dict(condition=key, cap=cap, reference_seed=seed, reference_images=len(plan["indices"]),
                              reference_seconds=seconds, fit_merge_seconds=fit_merge,
                              calibration_seconds=seconds + fit_merge, numeric_upload_bytes=payload,
                              timing_scope="resident model; fresh image read, preprocessing, responses, moments, fit and merge; test excluded"))
            write_rows(out / "calibration_cost.csv", costs)
    rows = evaluate_vectors(experiment, encoder_for(experiment, state), vectors, out, metadata)
    summary = []
    for cap in caps:
        cases = [r for r in rows if r.get("cap") == cap]
        result = dict(cap=cap, repeats=len(cases), statistical_unit="reference draw, fixed checkpoint",
                      calibration_median_seconds=float(np.median([r["calibration_seconds"] for r in costs if r["cap"] == cap])))
        for group in ("All", "Head", "Middle", "Tail"):
            result[group + "_mean"] = float(np.mean([r[group] for r in cases])) if cases[0][group] is not None else None
            result[group + "_std"] = float(np.std([r[group] for r in cases], ddof=1)) if cases[0][group] is not None else None
        summary.append(result)
    write_rows(out / "reference_budget.csv", summary)
    return rows


def execute(experiment, action):
    inputs = calibrated_inputs(experiment)
    functions = {"ablation": ablation, "lambda": sensitivity, "interventions": interventions, "depth": depth,
                 "pareto": pareto, "reference-budget": reference_budget}
    out = experiment.folder(experiment.args.method) / "studies" / action
    (out / "complete.json").unlink(missing_ok=True)
    with torch.no_grad():
        rows = functions[action](experiment, *inputs)
    write_json(out / "complete.json", dict(complete=True, conditions=[r["condition"] for r in rows],
               protocol_sha256=sha256(out / "protocol.json")))
    return rows
