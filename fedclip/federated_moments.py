"""MC + AG + SR. Only the marginal uses semantic weights.

The local simulator serializes the same two uplinks and single broadcast as
the federated protocol. All server reductions use float64.
"""
import numpy as np

CAP = 32
DRAWS = tuple(range(5))
POOL = 512
FLOOR = 1e-12


def reference_plan(clients, draw, cap=CAP):
    """Draw a common maximum pool, then take a prefix for the requested budget."""
    if draw < 0 or cap < 1 or cap > POOL:
        raise ValueError("Expected a nonnegative draw and a reference cap in [1, 512].")
    n = np.asarray(list(map(len, clients)), dtype=np.int64)
    if not n.sum():
        raise ValueError("Empty reference population.")
    p, m = n / n.sum(), np.minimum(n, cap)
    ids = [np.random.RandomState(1000 * draw + k).choice(
        np.asarray(client, dtype=np.int64), min(POOL, len(client)), replace=False)[:m[k]]
        for k, client in enumerate(clients)]
    indices = np.concatenate(ids)
    if np.unique(indices).size != len(indices):
        raise ValueError("Duplicate reference image in the client partition.")
    owners = np.repeat(np.arange(len(n)), m)
    return dict(n=n, p=p, m=m, indices=indices, owners=owners, q=p[owners] / m[owners])


def keep(b, e, strength, *, tied=False):
    """Closed-form retention, either per module or with a shared coefficient."""
    b, e = np.asarray(b, dtype=np.float64), np.asarray(e, dtype=np.float64)
    if b.shape != e.shape or not np.isfinite(strength) or strength < 0:
        raise ValueError("Invalid gate or moment dimensions.")
    if (not np.isfinite(b).all() or not np.isfinite(e).all() or np.any(b < 0)
            or np.any(e < 0) or np.any(b - e > 2e-6 * np.maximum(b, e))):
        raise ValueError("Inconsistent response energies.")
    v = np.maximum(0., e - b)
    denominator = v + strength * b
    if tied:
        total = denominator.sum()
        return np.full_like(v, v.sum() / total if total > 0 else 1.)
    return np.clip(np.divide(v, denominator, out=np.ones_like(v), where=denominator > 0), 0., 1.)


def gate(marginal):
    """Twice KL(uniform || marginal), with a floor only inside the logarithm."""
    marginal = np.asarray(marginal, dtype=np.float64)
    if (marginal.ndim != 1 or not np.isfinite(marginal).all() or np.any(marginal < 0)
            or abs(marginal.sum() - 1.) > 2e-6):
        raise ValueError("Invalid prediction marginal.")
    return max(0., float(2 * np.mean(np.log((1. / len(marginal)) / np.maximum(marginal, FLOOR)))))


def packet(values):
    buffer = np.ascontiguousarray(values, dtype="<f4").tobytes()
    return np.frombuffer(buffer, dtype="<f4").astype(np.float64), len(buffer)


def aggregate(plan, q0, gm, means, energies):
    """Aggregate client moments and soft predictions. Inputs contain no targets."""
    p, owners = plan["p"], plan["owners"]
    active = np.flatnonzero(p > 0)
    mass = p[active]
    classes, sites = means.shape[1:]
    if (means.shape != (len(p), classes, 36) or energies.shape != (len(p), sites)
            or q0.shape != gm.shape or q0.shape != (len(owners), classes)
            or np.any(p < 0) or abs(mass.sum() - 1.) > 2e-15):
        raise ValueError("Invalid client plan or reference tensor dimensions.")
    for probs in (q0, gm):
        if np.any(probs < 0) or not np.allclose(probs.sum(1), 1., rtol=0, atol=2e-13):
            raise ValueError("Expected normalized FP64 probabilities.")
    splits = [np.flatnonzero(owners == k) for k in active]
    if (sum(map(len, splits)) != len(owners) or
            any(not len(ids) or len(ids) != plan["m"][k] for k, ids in zip(active, splits))):
        raise ValueError("Client reference counts do not match the plan.")

    # First uplink and broadcast. Preserve FP32 rounding at both boundaries.
    first = [packet(q0[ids].mean(0)) for ids in splits]
    prior, down = packet(mass @ np.stack([v for v, _ in first]))
    nums, dens, mu, second, audit = [], [], [], [], []
    raw, local = [], []
    for k, ids, (_, up) in zip(active, splits, first):
        ref, prob = q0[ids], gm[ids]
        rho = (ref / np.maximum(prior, FLOOR)).mean(1)
        # The response mean and diagonal energy have no rho factor.
        values = np.concatenate([(rho[:, None] * prob).mean(0), [rho.mean()],
                                 means[k].ravel(), energies[k]])
        decoded, size = packet(values)
        nums.append(decoded[:classes])
        dens.append(decoded[classes])
        mu.append(decoded[classes + 1:-sites].reshape(classes, sites))
        second.append(decoded[-sites:])
        audit.append(dict(client=int(k), phase1_upload=up, phase1_download=down,
                          phase2_upload=size, numeric_uplink=up + size,
                          numeric_total=up + down + size))

        # Separate controls. Neither local retention nor raw predictions enter Full.
        raw.append(packet(prob.mean(0))[0])
        local_rho = (ref / np.maximum(ref.mean(0), FLOOR)).mean(1)
        local_gate = gate((local_rho[:, None] * prob).mean(0) / local_rho.mean())
        local.append(keep(np.square(means[k]).sum(0), energies[k], local_gate))

    marginal = mass @ np.stack(nums) / (mass @ np.asarray(dens))
    folded = np.einsum("k,kcs->cs", mass, np.stack(mu))
    e = mass @ np.stack(second)
    b = np.square(folded).sum(0)
    strength = gate(marginal)
    raw_gate = gate(mass @ np.stack(raw))
    return dict(M=folded, e=e, b=b, pi=prior, pQ=marginal, gate=strength,
                weights=keep(b, e, strength), raw_gate=raw_gate,
                local_weights=mass @ np.stack(local)), audit


def component_weights(fit):
    b, e = fit["b"], fit["e"]
    return {"A1": keep(b, e, 1., tied=True),
            "A2": keep(b, e, fit["raw_gate"], tied=True),
            "B1": keep(b, e, 1.),
            "B2": keep(b, e, fit["raw_gate"]),
            "B3": keep(b, e, fit["gate"])}
