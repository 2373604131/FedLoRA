"""Controls matching the federated sample and minibatch budget."""
import torch
from types import MethodType


class ExactBudgetBatches:
    """One shuffled image union sliced by the original ordered batch sizes."""
    def __init__(self, indices, sizes, seed):
        self.indices = list(indices)
        self.sizes = list(sizes)
        self.seed = seed
        if sum(self.sizes) != len(self.indices) or len(set(self.indices)) != len(self.indices):
            raise ValueError('Invalid centralized round budget')

    def __len__(self):
        return len(self.sizes)

    def __iter__(self):
        order = torch.randperm(len(self.indices), generator=torch.Generator().manual_seed(self.seed)).tolist()
        offset = 0
        for size in self.sizes:
            yield [self.indices[i] for i in order[offset:offset + size]]
            offset += size


def disabled_value(self, x, clients):
    # This bypasses both the adapter and its dropout, as physical V deletion does.
    return torch.zeros_like(x)


def disable_deep_v(model):
    for layer in range(8, 12):
        adapter = model.adapters[layer]["v"]
        adapter.requires_grad_(False)
        adapter.forward = MethodType(disabled_value, adapter)
