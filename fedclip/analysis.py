"""Prediction-level diagnostics and descriptive module associations."""
import numpy as np


def groups(split):
    counts = np.asarray(split["class_counts"])
    return dict(All=list(range(len(counts))), **split["groups"],
                Many=np.flatnonzero(counts > 100).tolist(),
                Medium=np.flatnonzero((counts > 20) & (counts <= 100)).tolist(),
                Few=np.flatnonzero(counts <= 20).tolist())


def per_class(pred, labels, classes):
    total = np.bincount(labels, minlength=classes)
    if len(total) != classes or np.any(total == 0):
        raise ValueError("Full evaluation must contain every declared class.")
    correct = np.bincount(labels, weights=np.asarray(pred) == labels, minlength=classes)
    return correct / total


def diagnostics(pred, labels, zero, original, split):
    pred, labels, zero, original = map(np.asarray, (pred, labels, zero, original))
    if pred.shape != labels.shape or zero.shape != labels.shape or original.shape != labels.shape:
        raise ValueError("Predictions must have identical sample ordering and length.")
    classes = len(split["classes"])
    a, base = per_class(pred, labels, classes), per_class(original, labels, classes)
    result = {}
    for name, ids in groups(split).items():
        mask = np.isin(labels, ids)
        result[name + "_delta_pp"] = float(100 * (a[ids] - base[ids]).mean()) if ids else None
        result[name + "_forgotten"] = int(np.sum(mask & (zero == labels) & (pred != labels)))
        result[name + "_corrected"] = int(np.sum(mask & (zero != labels) & (pred == labels)))
        result[name + "_lost_vs_GM"] = int(np.sum(mask & (original == labels) & (pred != labels)))
        result[name + "_gained_vs_GM"] = int(np.sum(mask & (original != labels) & (pred == labels)))
    beta = float(np.exp(-np.square(a[:, None] - a[None, :]) / .01).mean())
    result.update(Balancedness=beta, Balancedness_percent=100 * beta,
                  Balancedness_sigma=.01, Balancedness_accuracy_units="fraction_[0,1]")
    for source, target in (("Tail", "Head"), ("Head", "Tail")):
        mask = np.isin(labels, split["groups"][source])
        result[f"{source}_to_{target}_percent"] = (float(100 * np.isin(pred[mask], split["groups"][target]).mean())
                                                     if mask.any() else None)
    return result


def prediction_states(zero, original, pred, labels, split):
    """All eight correctness states with class-balanced group denominators."""
    zero, original, pred, labels = map(np.asarray, (zero, original, pred, labels))
    state = 4 * (zero == labels).astype(int) + 2 * (original == labels).astype(int) + (pred == labels)
    totals = np.bincount(labels, minlength=len(split["classes"]))
    if np.any(totals == 0):
        raise ValueError("State decomposition requires full evaluation.")
    rows, gains = [], []
    for group, ids in groups(split).items():
        if not ids:
            continue
        fractions = {}
        for value in range(8):
            by_class = np.bincount(labels, weights=state == value, minlength=len(totals)) / totals
            fraction = float(by_class[ids].mean())
            fractions[value] = fraction
            rows.append(dict(group=group, state=f"{value:03b}", fraction=fraction,
                             count=int(np.sum(np.isin(labels, ids) & (state == value)))))
        delta = 100 * (fractions[5] + fractions[1] - fractions[6] - fractions[2])
        observed = 100 * (per_class(pred, labels, len(totals))[ids] - per_class(original, labels, len(totals))[ids]).mean()
        if not np.isclose(delta, observed, atol=1e-10):
            raise ValueError("Gain decomposition does not reproduce macro accuracy change.")
        denominator = fractions[2] + fractions[3]
        gains.append(dict(group=group, recovered_pp=100 * fractions[5], new_correct_pp=100 * fractions[1],
                          lost_zero_shot_pp=-100 * fractions[6], lost_finetuning_pp=-100 * fractions[2],
                          net_delta_pp=delta, retained_finetuning_fraction=fractions[3] / denominator if denominator else None))
    return rows, gains


def ranks(values):
    values = np.asarray(values)
    order = np.argsort(values, kind="stable")
    ranked = np.empty(len(values), dtype=float)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[order[end]] == values[order[start]]:
            end += 1
        ranked[order[start:end]] = (start + end - 1) / 2
        start = end
    return ranked


def spearman(x, y):
    x, y = ranks(x), ranks(y)
    if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def associations(rows):
    output = []
    for subset in ("all", "V-only", "without-12V"):
        selected = [r for r in rows if subset == "all" or
                    (subset == "V-only" and r["projection"] == "V") or
                    (subset == "without-12V" and r["site"] != "12V")]
        for predictor in ("common_ratio", "response_energy", "update_norm", "layer"):
            for target in ("All_delta_pp", "Head_delta_pp", "Tail_delta_pp"):
                finite = [r for r in selected if r[predictor] is not None and r[target] is not None]
                output.append(dict(subset=subset, predictor=predictor, target=target, modules=len(finite),
                                   spearman=spearman([r[predictor] for r in finite], [r[target] for r in finite])))
    return output
