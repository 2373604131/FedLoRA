"""Seed and round-learning-rate conventions."""
import math
import random
import numpy as np
import torch


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def cpu_factors(state):
    return {k: v.detach().cpu().clone() for k, v in state.items()}


def learning_rate(round_id):
    return 1e-5 if round_id == 1 else .001 * (1 + math.cos(math.pi * (round_id - 2) / 99)) / 2
