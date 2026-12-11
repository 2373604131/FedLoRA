"""Full-depth Q/K/V LoRA architecture used by the training protocol."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .model import ClientLoRA, FederatedCLIP, attention

ARCH = dict(layers=12, rq=8, rk=8, rp=8, rc=0, scale=2., dropout=.25)


class DroppedLoRA(ClientLoRA):
    def __init__(self, width, rank, scale, slots, dropout):
        super().__init__(width, rank, scale * rank, slots)
        self.input_dropout = nn.Dropout(dropout)

    def forward(self, x, clients):
        return super().forward(self.input_dropout(x), clients)


class SplitValue(nn.Module):
    def __init__(self, width, ranks, scale, slots, dropout):
        super().__init__()
        self.scale = scale
        self.input_dropout = nn.Dropout(dropout)
        for branch, rank in zip(("patch", "cls"), ranks):
            aa = nn.ParameterList([nn.Parameter(torch.empty(rank, width)) for _ in range(slots)])
            bb = nn.ParameterList([nn.Parameter(torch.zeros(width, rank)) for _ in range(slots)])
            for a in aa:
                nn.init.kaiming_uniform_(a, a=math.sqrt(5))
            setattr(self, "A_" + branch, aa)
            setattr(self, "B_" + branch, bb)

    def branch(self, x, clients, branch):
        a = torch.stack(list(getattr(self, "A_" + branch))[:clients])
        b = torch.stack(list(getattr(self, "B_" + branch))[:clients])
        z = torch.bmm(x.reshape(clients, -1, x.shape[-1]), a.transpose(1, 2))
        return (torch.bmm(z, b.transpose(1, 2)) * self.scale).reshape_as(x)

    def forward(self, x, clients):
        x = self.input_dropout(x)
        return torch.cat((self.branch(x[:, :1], clients, "cls"),
                          self.branch(x[:, 1:], clients, "patch")), dim=1)


class BudgetCLIP(FederatedCLIP):
    def __init__(self, visual, text, logit_scale, case, slots):
        super().__init__(visual, text, logit_scale, case["layers"], case["rq"],
                         case["scale"] * case["rq"], slots)
        width = visual.conv1.out_channels
        self.split_value = case["rc"] > 0
        self.checkpoint_layers = case["layers"] == 12
        self.adapters = nn.ModuleList()
        for _ in range(case["layers"]):
            projections = nn.ModuleDict({"q": DroppedLoRA(width, case["rq"], case["scale"], slots, case["dropout"])})
            if case["rk"]:
                projections["k"] = DroppedLoRA(width, case["rk"], case["scale"], slots, case["dropout"])
            projections["v"] = (SplitValue(width, (case["rp"], case["rc"]), case["scale"], slots, case["dropout"])
                                if self.split_value else
                                DroppedLoRA(width, case["rp"], case["scale"], slots, case["dropout"]))
            self.adapters.append(projections)

    def factors(self):
        for layer, projections in enumerate(self.adapters):
            for projection, adapter in projections.items():
                factors = ("A_patch", "A_cls", "B_patch", "B_cls") if projection == "v" and self.split_value else ("A", "B")
                for factor in factors:
                    yield f"{layer}.{projection}.{factor}", getattr(adapter, factor)

    def gradient_groups(self, clients):
        groups = []
        for slot in range(clients):
            for projections in self.adapters:
                for projection, adapter in projections.items():
                    if projection == "v" and self.split_value:
                        groups += [[adapter.A_patch[slot], adapter.A_cls[slot]],
                                   [adapter.B_patch[slot], adapter.B_cls[slot]]]
                    else:
                        groups += [[adapter.A[slot]], [adapter.B[slot]]]
        return groups

    @staticmethod
    def layer_forward(x, block, adapters, clients):
        h = block.ln_1(x)
        dq = adapters["q"](h, clients).reshape_as(h)
        dv = adapters["v"](h, clients).reshape_as(h)
        dk = adapters["k"](h, clients).reshape_as(h) if "k" in adapters else None
        x = x + attention(h, block.attn, dq, dv, k_delta=dk)
        return x + block.mlp(block.ln_2(x))

    def forward(self, x, clients=1):
        for block, adapters in zip(self.visual.transformer.resblocks[self.start:], self.adapters):
            if self.training and self.checkpoint_layers:
                x = checkpoint(self.layer_forward, x, block, adapters, clients, use_reentrant=False)
            else:
                x = self.layer_forward(x, block, adapters, clients)
        x = self.visual.ln_post(x[:, 0]) @ self.visual.proj
        with torch.autocast("cuda", enabled=False):
            cosine = F.normalize(x.float(), dim=-1) @ self.text_features.T
            return cosine * self.scale, cosine


def updates(state):
    return {f'{l}.{p}': ARCH['scale'] * (state[f'{l}.{p}.B'].float() @ state[f'{l}.{p}.A'].float())
            for l in range(12) for p in ('q', 'k', 'v')}
