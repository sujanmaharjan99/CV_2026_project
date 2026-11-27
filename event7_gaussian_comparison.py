"""Measure the final normalized ratios for the user's direct Gaussian construction."""
import numpy as np
import pandas as pd
from pathlib import Path
import sys
from error_correlations import measured_correlations

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "rainfall_cv_starter"))
SEEDS = (41, 42, 43)
TARGETS = (3., 7.)
EDGES = np.arange(0, 12, 2)
from raincv.evaluate import curve_table, fit_a, sample_pairs
from raincv.gaussian import correlation_factor


def main(output=ROOT / "event7_multiplicative_results", data=None):
    cells = pd.read_csv((data or output) / "cells.csv")
    ref = np.load(data / "rain.npy" if data else output / "idw.npy")
    total = ref.sum(1)
    i, j, d = sample_pairs(cells, 50000, 7)
    test = np.random.default_rng(9).permutation(len(d))[30000:]
    test = test[d[test] < 10]
    curves, metrics = [], []
    for target in TARGETS:
        factor, _ = correlation_factor(cells, target)
        for seed in SEEDS:
            z = np.random.default_rng(seed).standard_normal(ref.shape) @ factor.T
            raw = ref * np.exp(.5 * z - .5**2 / 2)
            bias = np.divide(raw.sum(1), total, where=total>0, out=np.full(len(total), np.nan))
            sample = np.divide(raw, bias[:,None], where=total[:,None]>0, out=np.zeros_like(raw))
            np.testing.assert_allclose(sample.sum(1), total, rtol=1.e-12, atol=1.e-12)
            error = np.divide(sample, ref, where=ref>0, out=np.full_like(ref, np.nan))
            r = measured_correlations(error, i[test], j[test])
            curve = curve_table(d[test], r, EDGES, target)
            a, _, _ = fit_a(d[test], r, EDGES)
            delta = curve.mean_r - curve.target_mean_r
            curves.append(curve.assign(seed=seed, latent_km=target, correlation_bias=delta))
            metrics.append(dict(seed=seed,latent_km=target,fitted_error_km=a,curve_rmse=np.sqrt((delta**2).mean())))
    pd.concat(curves).to_csv(output / "gaussian_curves.csv",index=False)
    pd.DataFrame(metrics).to_csv(output / "gaussian_metrics.csv",index=False)
    print(pd.DataFrame(metrics).groupby("latent_km").mean())


if __name__ == "__main__":
    main()
