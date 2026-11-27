"""Check saved fields and compare fixed methods on the March 2025 test storm."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    root = Path(__file__).resolve().parent / "heldout_march2025"
    basins = {"millscreek": "Mills Creek", "indian_creek": "Indian Creek", "blueriver": "Blue River"}
    records = []
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.8), sharex=True, sharey=True, layout="constrained")
    for column, (basin, name) in enumerate(basins.items()):
        results = root / basin / "results"
        ref = np.load(results / "idw.npy")
        np.testing.assert_array_equal(ref, np.load(root / basin / "input/rain.npy"))
        assert len(ref) == 37 and len(list(results.glob("*.npz"))) == 9
        wet = ref > 0
        for path in results.glob("*.npz"):
            with np.load(path) as sample:
                rain, error = sample["rainfall"], sample["error"]
                np.testing.assert_allclose(rain.sum(1), ref.sum(1), rtol=1e-12, atol=1e-12)
                np.testing.assert_allclose(error[wet], rain[wet] / ref[wet], rtol=1e-12)
                np.testing.assert_allclose(error[wet], (sample["raw_multiplier"] / sample["hourly_bias"][:,None])[wet], rtol=1e-12)
                assert (rain[~wet] == 0).all() and np.isnan(error[~wet]).all()
        gaussian = root / basin / "gaussian"
        metrics = pd.concat([pd.read_csv(results/"metrics.csv"),
                             pd.read_csv(gaussian/"gaussian_metrics.csv").rename(columns={"latent_km":"target_km"}).assign(method="gaussian")])
        records.append(metrics.assign(basin=name))
        curves = pd.concat([pd.read_csv(results/"curves.csv"),
                            pd.read_csv(gaussian/"gaussian_curves.csv").rename(columns={"latent_km":"target_km"}).assign(method="gaussian")])
        for row, target in enumerate([3,7]):
            ax = axes[row,column]
            for method, label, color in [("unguided","Unguided (no target)","#555555"),
                                          ("gaussian","Gaussian","#bd7132"),("guided","Guided","#117272")]:
                avg = curves[(curves.target_km==target)&(curves.method==method)].groupby("distance_low_km").mean(numeric_only=True)
                ax.plot(avg.mean_distance_km, avg.mean_r, "o-", color=color, markersize=3, label=label)
            ax.plot(avg.mean_distance_km,avg.target_mean_r,"k--",label="Target")
            ax.set_title(f"{name} · {target} km")
            ax.grid(alpha=.2)
    axes[1,2].legend(fontsize=8)
    fig.supxlabel("Cell-pair distance (km)")
    fig.supylabel("Correlation of residual multiplicative errors")
    fig.savefig(root/"heldout_decay.png",dpi=180)
    all_runs = pd.concat(records)
    all_runs.to_csv(root/"all_runs.csv",index=False)
    averages = all_runs.groupby(["basin","target_km","method"])[["fitted_error_km","curve_rmse"]].mean()
    averages.to_csv(root/"summary.csv")
    pivot = all_runs.pivot(index=["basin","target_km","seed"],columns="method",values="curve_rmse")
    assert len(pivot)==18 and pivot.notna().all().all()
    print(averages.xs("guided",level="method"))
    print("Guided wins:",((pivot.guided<pivot.gaussian)&(pivot.guided<pivot.unguided)).sum(),
          "max sum difference:",all_runs.max_total_difference.max())


if __name__ == "__main__":
    main()
