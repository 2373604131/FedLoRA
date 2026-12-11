"""Declared sensitivity grid; lambda=1 is the main G1-P rule."""
import numpy as np

LAMBDAS = (0., .25, .5, 1., 2., 4.)


def lambda_weights(M, S, strength):
    if strength not in LAMBDAS:
        raise ValueError('Only the user-approved grid is allowed')
    diagonal = np.diag(S).astype(np.float64)
    common = np.sum(np.asarray(M, dtype=np.float64) ** 2, axis=0)
    variation = diagonal - common
    if diagonal.shape != (36,) or not np.isfinite(S).all() or not np.isfinite(M).all():
        raise ValueError('Invalid moments')
    if np.min(diagonal) < 0 or np.any(variation < -1e-12 * np.maximum(diagonal, 1e-20)):
        raise ValueError('Moments have materially negative variance')
    if strength == 0:
        return np.ones(36, dtype=np.float64)
    return np.clip(np.divide(variation, diagonal + (strength - 1.) * common,
                            out=np.ones(36), where=diagonal > 0), 0., 1.)
