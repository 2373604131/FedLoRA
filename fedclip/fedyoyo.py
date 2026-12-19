"""FedYoYo adaptation for the shared CLIP/LoRA training protocol."""
import copy
import importlib.util
import random

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, Subset

from .assets import yoyo_policy
from .randomness import seed_all

EPS = 1e-6


def unchanged(image):
    return image


def strong_transform(dataset, directory):
    from torchvision import transforms as T
    path = yoyo_policy(directory)
    spec = importlib.util.spec_from_file_location("fedyoyo_autoaug", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    policy = mod.CIFAR10Policy() if dataset == "cifar100" else mod.ImageNetPolicy()
    return T.Compose([T.RandomResizedCrop(224, scale=(.08, 1.), interpolation=T.InterpolationMode.BICUBIC),
                      T.RandomHorizontalFlip(), policy, T.ToTensor(), mod.Cutout(n_holes=1, length=112),
                      T.Normalize((.48145466, .4578275, .40821073), (.26862954, .26130258, .27577711))])


class TwoViews(Dataset):
    def __init__(self, data, ids, seed, dataset, directory):
        self.raw = copy.copy(data)
        self.weak = data.transform
        self.raw.transform = unchanged
        self.ids, self.seed = ids, seed
        self.dataset, self.directory = dataset, directory
        # Build the policy inside each worker so it also works with spawn.
        self.strong = None

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, position):
        index = self.ids[position]
        image, label = self.raw[index]
        weak = self.weak(image)
        if self.strong is None:
            self.strong = strong_transform(self.dataset, self.directory)
        states = random.getstate(), np.random.get_state(), torch.get_rng_state()
        try:
            seed = (self.seed + 1000003 * (int(index) + 1)) % (2 ** 32)
            random.seed(seed)
            np.random.seed(seed)
            torch.random.default_generator.manual_seed(seed)
            strong = self.strong(image)
        finally:
            random.setstate(states[0])
            np.random.set_state(states[1])
            torch.set_rng_state(states[2])
        return weak, strong, label


def representations(model, images):
    x = model.prefix(images)
    for block, adapters in zip(model.visual.transformer.resblocks[model.start:], model.adapters):
        x = model.layer_forward(x, block, adapters, 1)
    return model.visual.ln_post(x[:, 0]) @ model.visual.proj


def effective_counts(centered, labels, classes):
    counts = centered.new_zeros(classes)
    for label in torch.unique(labels):
        x = centered[labels == label]
        n = len(x)
        if n == 1:
            counts[label] = 1.
            continue
        norms = torch.sqrt(torch.sum(x ** 2, dim=1)).unsqueeze(1)
        denom = norms @ norms.T
        denom[denom == 0] = EPS
        similarities = (x @ x.T) / denom
        mean = x.new_ones(1, n) / n
        concentration = mean @ similarities @ mean.T
        counts[label] = 1. / concentration.clamp_min(EPS).squeeze()
    return counts


@torch.no_grad()
def round_prior(experiment, state, selected, round_id, previous):
    """Estimate local feature means, then effective counts on a second shuffle."""
    model, device, args = experiment.model, experiment.device, experiment.args
    model.broadcast(state)
    model.eval()
    classes = len(experiment.classes)
    current = torch.ones(classes, device=device)
    for client in selected:
        indices = experiment.split["clients"][client]
        counts = experiment.split["client_class_counts"][client]
        data = Subset(experiment.reference_data, indices)
        means = torch.zeros((classes, model.text_features.shape[1]), device=device)
        effective = torch.zeros(classes, device=device)
        for phase in (2, 3):
            seed_all(phase * 1_000_000 + args.seed + 1000 * round_id + client)
            loader = DataLoader(data, batch_size=32, shuffle=True, num_workers=args.workers,
                                pin_memory=device.type == "cuda")
            for images, y in loader:
                h = representations(model, images.to(device))
                y = y.to(device)
                if phase == 2:
                    for feature, label in zip(h, y):
                        means[label] += feature
                else:
                    effective += effective_counts(h - means[y], y, classes)
            if phase == 2:
                means /= torch.as_tensor(counts, device=device).clamp_min(1)[:, None]
        current += effective
    if round_id == 1:
        high = current > 1e4
        if high.all():
            raise ValueError("No finite-scale class for the first-round FedYoYo prior.")
        current[high] = current[~high].mean()
    else:
        previous = previous.to(device)
        current = previous * .9 + current * .1
        excessive = ((current - previous) / (previous + 1e-8)).abs() > 100
        current[excessive] = previous[excessive]
    if not current.isfinite().all() or torch.any(current <= 0):
        raise ValueError("Invalid FedYoYo effective counts.")
    return current.cpu(), current / current.sum()


def local_objective(logits, y, prior, frequency, round_id):
    # The prior evolves through a client's minibatches, resetting at the next client.
    prior = .9 * prior + .1 * frequency
    adjusted = logits + torch.log(prior.pow(1.5) + 1e-9)
    teacher, student = adjusted.split(len(y))
    soft = (teacher / 1.5).softmax(1).detach()
    mask = teacher.detach().softmax(1).argmax(1) == y
    kd = (F.kl_div((student / 1.5).log_softmax(1)[mask], soft[mask], reduction="batchmean")
          if mask.any() else student.new_zeros(()))
    loss = F.cross_entropy(adjusted, torch.cat([y, y])) + 4. * kd * min(round_id / 50, 1.)
    return loss, prior
