"""Deterministic training-only partitions; no dataset download on import."""
import numpy as np


def make_split(labels, alpha, seed, imbalance=100):
    """Fixed class-ID long tail, then train-only classwise Dirichlet allocation."""
    rng = np.random.RandomState(seed)
    if imbalance not in (1, 20, 50, 100, 200, 500):
        raise ValueError("Use one of the declared IF settings: 1, 20, 50, 100, 200, 500")
    # The balanced control matches the LT sample budget: 108 per class.
    class_counts = ([108] * 100 if imbalance == 1 else
                    [int(500 * (1. / imbalance) ** (c / 99)) for c in range(100)])
    selected = [rng.permutation(np.flatnonzero(labels == c))[:n] for c, n in enumerate(class_counts)]
    clients = [[] for _ in range(20)]
    for ids in selected:
        proportions = rng.dirichlet(np.full(20, alpha))
        boundaries = (np.cumsum(proportions)[:-1] * len(ids)).astype(int)
        for k, part in enumerate(np.split(ids, boundaries)):
            clients[k].extend(part.tolist())
    counts = [np.bincount(labels[ids], minlength=100).tolist() for ids in clients]
    participant_rng = np.random.RandomState(seed + 100000)
    participants = [list(range(20))] + [participant_rng.choice(20, 8, replace=False).tolist() for _ in range(99)]
    return dict(seed=seed, concentration=alpha, class_counts=class_counts,
                train_indices=np.concatenate(selected).tolist(), clients=clients,
                client_class_counts=counts, participants=participants,
                groups=dict(Head=list(range(30)), Middle=list(range(30, 70)), Tail=list(range(70, 100))))


def participation(seed):
    rng = np.random.RandomState(seed + 100000)
    return [list(range(20))] + [rng.choice(20, 8, replace=False).tolist() for _ in range(99)]


def partition_existing(labels, alpha=1., seed=42):
    rng = np.random.RandomState(seed)
    nc = int(labels.max()) + 1
    counts = np.bincount(labels, minlength=nc)
    clients = [[] for _ in range(20)]
    for c in range(nc):
        ids = rng.permutation(np.flatnonzero(labels == c))
        proportions = rng.dirichlet(np.full(20, alpha))
        for k, chunk in enumerate(np.split(ids, (np.cumsum(proportions)[:-1] * len(ids)).astype(int))):
            clients[k].extend(chunk.tolist())
    ranking = np.argsort(-counts, kind='stable')
    head_end, middle_end = int(.3 * nc), int(.7 * nc)
    participants = np.random.RandomState(seed + 100000)
    return dict(seed=seed, concentration=alpha, class_counts=counts.tolist(),
                train_indices=list(range(len(labels))), clients=clients,
                client_class_counts=[np.bincount(labels[ids], minlength=nc).tolist() for ids in clients],
                participants=[list(range(20))] + [participants.choice(20, 8, replace=False).tolist() for _ in range(99)],
                groups=dict(Head=ranking[:head_end].tolist(), Middle=ranking[head_end:middle_end].tolist(), Tail=ranking[middle_end:].tolist()))
