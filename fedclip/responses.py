"""Centered leave-one-module-out responses on unlabeled reference images."""
import math
import torch
from torch.nn import functional as F
from .moments import SITES


@torch.no_grad()
def reference_responses(encoder, images, classes):
    full_f, prefixes = encoder.forward(images, cache=True)
    zero_f, _ = encoder.forward(images, encoder.base)
    full_h, zero_h = F.normalize(full_f, dim=-1), F.normalize(zero_f, dim=-1)
    columns = []
    for site, (layer, _) in enumerate(SITES):
        removed_h = F.normalize(encoder.suffix(prefixes[layer], site), dim=-1)
        ds = (full_h - removed_h) @ encoder.text.T
        columns.append((ds - ds.mean(-1, keepdim=True)) / math.sqrt(classes))
    d = (full_h - zero_h) @ encoder.text.T
    d = (d - d.mean(-1, keepdim=True)) / math.sqrt(classes)
    return torch.stack(columns, 1).cpu().numpy(), d.cpu().numpy()
