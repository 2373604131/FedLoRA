"""Fed-GraB* with a global training-frequency prior (not the original DPA).

PID/BCE conventions follow ZackZikaiXiao/FedGraB@7394da67.
The adaptation explicitly uses training class histograms; see the protocol.
"""
import random
import torch
from torch.nn import functional as F


class SGBLoss:
    def __init__(self, prior, seed):
        self.prior = prior.detach().clone()
        self.classes = len(prior)
        self.rng = random.Random(seed)
        self.positive = torch.zeros_like(prior)
        self.negative = torch.zeros_like(prior)
        self.error1 = torch.zeros_like(prior)
        self.error2 = torch.zeros_like(prior)
        self.control = torch.zeros_like(prior)
        self.steps = 0

    def __call__(self, logits, labels):
        # Same incremental PID algebra and sign as PID.PID_calc in the pinned source.
        error = self.negative - self.positive
        self.control += 10 * (error - self.error1) + .01 * error + .1 * (error - 2 * self.error1 + self.error2)
        self.error2, self.error1 = self.error1.clone(), error.clone()
        pos = (10 / 9) / ((1 / 9) + torch.exp(-.5 * self.control))
        neg = (10 / 9) / ((1 / 9) + torch.exp(.5 * self.control))
        target = F.one_hot(labels, self.classes).to(logits.dtype)
        weights = target * pos + (1 - target) * neg
        bypass = torch.tensor([self.rng.random() <= float(p) for p in self.prior.cpu()], device=logits.device)
        weights[:, bypass] = 1.
        weights = weights.detach()

        def balance(gradient):
            adjusted = gradient * weights
            collected = adjusted.detach().abs().clone()
            collected[:, bypass] = 0.
            self.positive += (collected * target).sum(0)
            self.negative += (collected * (1 - target)).sum(0)
            self.steps += 1
            return adjusted

        logits.register_hook(balance)
        return F.binary_cross_entropy_with_logits(logits, target, reduction='sum') / len(labels)

    def state_dict(self):
        names = ['prior', 'positive', 'negative', 'error1', 'error2', 'control']
        return {**{k: getattr(self, k).detach().cpu().clone() for k in names},
                'rng': self.rng.getstate(), 'steps': self.steps}

    def load_state_dict(self, state):
        for key in ['prior', 'positive', 'negative', 'error1', 'error2', 'control']:
            setattr(self, key, state[key].to(self.prior.device).clone())
        self.rng.setstate(state['rng'])
        self.steps = state['steps']


class ClientControllers:
    def __init__(self, split, seed, model):
        # Sum locally available training histograms once. No test labels or examples enter this path.
        counts = torch.tensor(split['client_class_counts'], dtype=torch.float64)
        total = counts.sum(0)
        assert torch.equal(total, torch.tensor(split['class_counts'], dtype=torch.float64))
        self.prior = total / total.sum()
        prior = self.prior.to(device=model.text_features.device, dtype=torch.float32)
        self.clients = [SGBLoss(prior, seed + 700000 + k) for k in range(len(split['clients']))]
        self.numeric_bytes = counts.numel() * 8

    def loss(self, client, logits, labels):
        return self.clients[client](logits, labels)

    def state_dict(self):
        return [client.state_dict() for client in self.clients]

    def load_state_dict(self, state):
        assert len(state) == len(self.clients)
        for client, value in zip(self.clients, state):
            client.load_state_dict(value)
