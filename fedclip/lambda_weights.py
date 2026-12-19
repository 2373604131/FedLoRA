"""Absolute sensitivity grid for the fixed-strength control."""
import numpy as np

from .federated_moments import keep

LAMBDAS = (0., .25, .5, 1., 2., 4.)


def lambda_weights(M, S, strength):
    if strength not in LAMBDAS:
        raise ValueError("Choose a value from the declared lambda grid.")
    return keep(np.square(np.asarray(M, dtype=np.float64)).sum(0), np.diag(S), strength)
