"""Unlabeled reference sampling, client moments, and module G1-P weights."""
import numpy as np

SITES = [(layer, projection) for layer in range(12) for projection in "qkv"]
SITE_NAMES = [f"{layer + 1:02d}{projection.upper()}" for layer, projection in SITES]


def sample_reference(clients, cap=256, seed=42):
    """No labels, class counts, predictions or test data are inputs."""
    ids, owners, probabilities, populations, sampled = [], [], [], [], []
    total = sum(map(len, clients))
    if total == 0 or cap < 1:
        raise ValueError("Reference requires nonempty clients and a positive cap")
    for k, client in enumerate(clients):
        n = len(client)
        m = min(n, cap)
        # Independent RNG for each client: adding an empty client cannot change others.
        chosen = np.random.RandomState(seed + k).choice(np.asarray(client, dtype=np.int64), m, replace=False)
        ids.extend(chosen.tolist())
        owners.extend([k] * m)
        probabilities.extend([n / total / m] * m if m else [])
        populations.append(n)
        sampled.append(m)
    if len(set(ids)) != len(ids):
        raise ValueError("Original client partition contains duplicate image indices")
    return dict(indices=np.asarray(ids, dtype=np.int64), owners=np.asarray(owners, dtype=np.int64),
                q=np.asarray(probabilities), n=np.asarray(populations, dtype=np.int64),
                m=np.asarray(sampled, dtype=np.int64), p=np.asarray(populations) / total)


class MomentAccumulator:
    """Client-local unnormalized sums. No labels accepted by this interface."""
    def __init__(self, clients, classes, sites=36):
        self.M = np.zeros((clients, classes, sites), dtype=np.float64)
        self.mu = np.zeros((clients, classes), dtype=np.float64)
        self.S = np.zeros((clients, sites, sites), dtype=np.float64)

    def add(self, a, d, owners, rho=None):
        # Cache layout is B x sites x classes; mathematical M is classes x sites.
        a, d = np.asarray(a, dtype=np.float64), np.asarray(d, dtype=np.float64)
        rho = np.ones(len(a)) if rho is None else np.asarray(rho, dtype=np.float64)
        for k in np.unique(owners):
            mask = owners == k
            ak, dk, r = a[mask], d[mask], rho[mask]
            self.M[k] += np.einsum("b,bsc->cs", r, ak)
            self.mu[k] += np.einsum("b,bc->c", r, dk)
            self.S[k] += np.einsum("b,bsc,btc->st", r, ak, ak, optimize=True)

    def local_means(self, counts):
        denominator = np.maximum(counts, 1)
        return (self.M / denominator[:, None, None], self.mu / denominator[:, None],
                self.S / denominator[:, None, None])


def aggregate_moments(Mk, muk, Sk, p):
    """Only linear sums here. b=M.T@mu is formed AFTER this aggregation."""
    return dict(M=np.einsum("k,kcs->cs", p, Mk), mu=np.einsum("k,kc->c", p, muk),
                S=np.einsum("k,kst->st", p, Sk))


class ImagesOnly:
    """Read CIFAR pixel arrays directly; __getitem__ never retrieves a label."""
    def __init__(self, data, indices):
        self.data, self.indices = data, np.asarray(indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, pos):
        from PIL import Image
        index = int(self.indices[pos])
        return self.data.transform(Image.fromarray(self.data.data[index])), index


class CachedVisual:
    """Exact merged visual inference, with batch-local full-model prefix caches."""
    def __init__(self, visual, text, updates):
        import torch
        from .model import attention
        self.attention, self.visual, self.text = attention, visual, text
        self.base = [b.attn.in_proj_weight.detach() for b in visual.transformer.resblocks]
        self.updates = updates
        self.full = self.merge(np.ones(36))
        self.removed = []
        for s, (layer, projection) in enumerate(SITES):
            weight = self.full[layer].clone()
            width = weight.shape[1]
            j = "qkv".index(projection)
            weight[j*width:(j+1)*width] = self.base[layer][j*width:(j+1)*width]
            self.removed.append(weight)

    def merge(self, gates):
        import torch
        return [base + torch.cat([self.updates[f"{l}.{p}"] * float(gates[3*l+j])
                                 for j, p in enumerate("qkv")]) for l, base in enumerate(self.base)]

    def embed(self, images):
        import torch
        v = self.visual
        x = v.conv1(images).flatten(2).transpose(1, 2)
        cls = v.class_embedding.reshape(1, 1, -1).expand(x.shape[0], 1, -1)
        return v.ln_pre(torch.cat((cls, x), 1) + v.positional_embedding)

    def block(self, x, layer, weight):
        b = self.visual.transformer.resblocks[layer]
        x = x + self.attention(b.ln_1(x), b.attn, projection_weight=weight)
        return x + b.mlp(b.ln_2(x))

    def feature(self, x):
        return self.visual.ln_post(x[:, 0]) @ self.visual.proj

    def forward(self, images, weights=None, cache=False):
        x, prefixes = self.embed(images), []
        for layer, weight in enumerate(self.full if weights is None else weights):
            if cache:
                prefixes.append(x)
            x = self.block(x, layer, weight)
        return self.feature(x), prefixes

    def suffix(self, prefix, site):
        layer = SITES[site][0]
        x = self.block(prefix, layer, self.removed[site])
        for l in range(layer + 1, 12):
            x = self.block(x, l, self.full[l])
        return self.feature(x)


def g1_weights(M,S):
    """Exact frozen CIFAR expression: no epsilon, tau, rescaling or new fitting."""
    diagonal=np.diag(S)
    return np.clip(1-np.divide(np.sum(M*M,axis=0),diagonal,
                              out=np.zeros(36),where=diagonal>0),0,1)


class PlacesImagesOnly:
    """Use image paths only; never retrieve a sample target from __getitem__."""
    def __init__(self,dataset,indices):
        self.dataset,self.indices=dataset,np.asarray(indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self,pos):
        from PIL import Image
        index=int(self.indices[pos])
        relative=self.dataset.samples[index][0]
        with Image.open(self.dataset.root/relative.lstrip("/")) as image:
            return self.dataset.transform(image.convert("RGB")),index
