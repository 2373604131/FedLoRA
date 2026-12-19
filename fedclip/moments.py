"""Label-free image access and merged CLIP inference with cached prefixes."""
import numpy as np

SITES = [(layer, projection) for layer in range(12) for projection in "qkv"]
SITE_NAMES = [f"{layer + 1:02d}{projection.upper()}" for layer, projection in SITES]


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
