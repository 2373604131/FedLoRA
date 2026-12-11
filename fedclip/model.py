"""CLIP visual encoder and independent client LoRA factors."""
import math
import torch
from torch import nn
from torch.nn import functional as F


def attention(x, attn, q_delta=None, v_delta=None, projection_weight=None, k_delta=None):
    weight = attn.in_proj_weight if projection_weight is None else projection_weight
    q, k, v = F.linear(x, weight, attn.in_proj_bias).chunk(3, dim=-1)
    if q_delta is not None:
        q = q + q_delta
        v = v + v_delta
    if k_delta is not None:
        k = k + k_delta
    batch, tokens, width = q.shape
    heads = attn.num_heads
    q, k, v = [t.view(batch, tokens, heads, width // heads).transpose(1, 2)
               for t in (q, k, v)]
    x = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
    x = x.transpose(1, 2).reshape(batch, tokens, width)
    return F.linear(x, attn.out_proj.weight, attn.out_proj.bias)


def frozen_block(x, block):
    x = x + attention(block.ln_1(x), block.attn)
    return x + block.mlp(block.ln_2(x))


class ClientLoRA(nn.Module):
    """Separate client parameters; shared frozen projection computation."""

    def __init__(self, width, rank, alpha, slots):
        super().__init__()
        self.scale = alpha / rank
        self.A = nn.ParameterList([nn.Parameter(torch.empty(rank, width))
                                   for _ in range(slots)])
        self.B = nn.ParameterList([nn.Parameter(torch.zeros(width, rank))
                                   for _ in range(slots)])
        for a in self.A:
            nn.init.kaiming_uniform_(a, a=math.sqrt(5))

    def forward(self, x, clients):
        # Each contiguous batch segment belongs to one independent client.
        x = x.reshape(clients, -1, x.shape[-1])
        a = torch.stack(list(self.A)[:clients])
        b = torch.stack(list(self.B)[:clients])
        z = torch.bmm(x, a.transpose(1, 2))
        return (torch.bmm(z, b.transpose(1, 2)) * self.scale)


class FederatedCLIP(nn.Module):
    def __init__(self, visual, text_features, logit_scale, layers, rank, alpha, slots):
        super().__init__()
        self.visual = visual
        self.visual.requires_grad_(False)
        self.register_buffer("text_features", text_features.float())
        self.register_buffer("scale", logit_scale.float())
        self.start = len(visual.transformer.resblocks) - layers
        width = visual.conv1.out_channels
        self.adapters = nn.ModuleList([
            nn.ModuleDict({name: ClientLoRA(width, rank, alpha, slots)
                           for name in ("q", "v")}) for _ in range(layers)
        ])
        self.slots = slots
        self.cls_value_mask_layers = ()

    @torch.no_grad()
    def prefix(self, images):
        v = self.visual
        x = v.conv1(images)
        x = x.flatten(2).transpose(1, 2)
        cls = v.class_embedding.to(x.dtype).view(1, 1, -1).expand(x.shape[0], 1, -1)
        x = torch.cat((cls, x), dim=1) + v.positional_embedding.to(x.dtype)
        x = v.ln_pre(x)
        for block in v.transformer.resblocks[:self.start]:
            x = frozen_block(x, block)
        return x

    def forward(self, x, clients=1):
        for layer, (block, adapters) in enumerate(zip(
                self.visual.transformer.resblocks[self.start:], self.adapters)):
            h = block.ln_1(x)
            dq = adapters["q"](h, clients).reshape_as(h)
            dv = adapters["v"](h, clients).reshape_as(h)
            if layer in self.cls_value_mask_layers:
                dv = torch.cat((torch.zeros_like(dv[:, :1]), dv[:, 1:]), dim=1)
            x = x + attention(h, block.attn, dq, dv)
            x = x + block.mlp(block.ln_2(x))
        x = self.visual.ln_post(x[:, 0]) @ self.visual.proj
        with torch.autocast("cuda", enabled=False):
            features = F.normalize(x.float(), dim=-1)
            cosine = features @ self.text_features.T
            return cosine * self.scale, cosine

    def factors(self):
        for layer, adapters in enumerate(self.adapters):
            for projection, adapter in adapters.items():
                for factor in ("A", "B"):
                    yield f"{layer}.{projection}.{factor}", getattr(adapter, factor)

    @torch.no_grad()
    def snapshot(self, slot=0, cpu=False):
        return {name: params[slot].detach().to("cpu" if cpu else params[slot].device).clone()
                for name, params in self.factors()}

    @torch.no_grad()
    def broadcast(self, state):
        for name, params in self.factors():
            for param in params:
                param.copy_(state[name])

    def train_factors(self, mode):
        for name, params in self.factors():
            enabled = mode == "joint" or name.endswith("." + mode)
            for param in params:
                param.requires_grad_(enabled)
                param.grad = None

    def client_parameters(self, slot):
        return [params[slot] for _, params in self.factors() if params[slot].requires_grad]
