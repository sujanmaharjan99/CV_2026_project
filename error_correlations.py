"""Pairwise complete-hour Pearson correlations for multiplicative errors."""
import numpy as np


def measured_correlations(error, left, right):
    x, y = error[:, left], error[:, right]
    valid = np.isfinite(x) & np.isfinite(y)
    count = valid.sum(0)
    x, y = np.where(valid, x, 0.), np.where(valid, y, 0.)
    x = np.where(valid, x - x.sum(0) / count.clip(1), 0.)
    y = np.where(valid, y - y.sum(0) / count.clip(1), 0.)
    denominator = np.linalg.norm(x, axis=0) * np.linalg.norm(y, axis=0)
    return np.divide((x*y).sum(0), denominator, where=(count>=8)&(denominator>0),
                     out=np.full(len(left), np.nan))
