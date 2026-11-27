"""Re-evaluate saved Event 7 samples under two possible hourly bias conventions."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root / "rainfall_cv_starter"))
from raincv.common import load_data
from raincv.evaluate import sample_pairs, fit_a, curve_table

rain, cells, index = load_data(root / "data/prepared")
ref = rain[index.event_id.eq("CV_20170726T1700")].astype(float)
wet = ref > 0
i, j, d = sample_pairs(cells, 50000, 7)
test = np.random.default_rng(9).permutation(len(d))[30000:]
i, j, d = i[test], j[test], d[test]
edges = np.arange(0, 12, 2)
out = []
for path in sorted((root / "event7_results").glob("*.npy")):
    method, seed, target = path.stem.split("_")
    sample = np.load(path)
    raw = np.divide(sample, ref, where=wet, out=np.full_like(ref, np.nan))
    for convention, numerator, denominator in (
        ("ratio_of_domain_totals", sample.sum(1), ref.sum(1)),
        ("mean_of_wet_cell_ratios", np.nansum(raw, axis=1), wet.sum(1)),
    ):
        bias = np.divide(numerator, denominator, where=denominator>0,
                         out=np.full(len(ref), np.nan))
        error = raw / bias[:, None]
        x, y = error[:, i], error[:, j]
        valid = np.isfinite(x) & np.isfinite(y)
        count = valid.sum(0)
        x = np.where(valid, x, 0.)
        y = np.where(valid, y, 0.)
        x = np.where(valid, x - x.sum(0) / count.clip(1), 0.)
        y = np.where(valid, y - y.sum(0) / count.clip(1), 0.)
        norm = np.linalg.norm(x, axis=0) * np.linalg.norm(y, axis=0)
        corr = np.divide((x*y).sum(0), norm, where=(norm>0)&(count>=8),
                         out=np.full(len(i), np.nan))
        a, _, _ = fit_a(d, corr, edges)
        for goal in ([3., 7.] if target == "None" else [float(target)]):
            curve = curve_table(d, corr, edges, goal)
            out.append(dict(method=method, seed=seed, target_km=goal, convention=convention,
                            fitted_error_km=a, rmse=np.sqrt(((curve.mean_r-curve.target_mean_r)**2).mean()),
                            valid_pairs=curve.pairs.sum(), min_bias=np.nanmin(bias), max_bias=np.nanmax(bias)))
table = pd.DataFrame(out)
table.to_csv(root / "event7_error_ratio_check.csv", index=False)
print(table.groupby(["convention","method","target_km"])[["fitted_error_km","rmse"]].mean().to_string())
