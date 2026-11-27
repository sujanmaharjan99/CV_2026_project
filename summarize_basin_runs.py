"""Verify saved basin experiments and summarize comparable final-error metrics."""
from pathlib import Path
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent / "basin_runs"
BASINS = {"millscreek":"Mills Creek", "indian_creek":"Indian Creek", "blueriver":"Blue River"}
EVENTS = {"E4":30, "E7":20, "E8":25}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resumed", type=Path, help="Directory of resumed-checkpoint basin and event runs")
    args = parser.parse_args()
    output = args.resumed or ROOT
    summaries = []
    fig, axes = plt.subplots(3, 3, figsize=(11,9), sharex=True, sharey=True, layout="constrained")
    for row,(basin,label) in enumerate(BASINS.items()):
        for col,(event,hours) in enumerate(EVENTS.items()):
            directory = ROOT / basin / event
            results = args.resumed / f"{basin}_{event}_resumed" if args.resumed else directory / "results"
            ref = np.load(results / "idw.npy")
            np.testing.assert_array_equal(ref, np.load(directory / "input" / "rain.npy"))
            assert len(ref)==hours and np.isfinite(ref).all() and np.min(ref)>=0
            files = list(results.glob("*.npz"))
            assert len(files)==9
            wet = ref > 0
            for file in files:
                with np.load(file) as run:
                    rain, error = run["rainfall"], run["error"]
                    np.testing.assert_allclose(rain.sum(1), ref.sum(1), rtol=1e-12, atol=1e-12)
                    np.testing.assert_allclose(error[wet], rain[wet]/ref[wet], rtol=1e-12)
                    np.testing.assert_allclose(error[wet], (run["raw_multiplier"]/run["hourly_bias"][:,None])[wet], rtol=1e-12)
                    assert np.isfinite(error[wet]).all() and np.isnan(error[~wet]).all() and (rain[~wet]==0).all()
            maps = list((results/"field_maps_seed41").glob("*.png"))
            assert len(maps)==hours
            for file in maps:
                with Image.open(file) as im:
                    im.verify()
            metrics = pd.read_csv(results/"metrics.csv")
            gaussian = pd.read_csv(directory/"gaussian/gaussian_metrics.csv").rename(columns={"latent_km":"target_km"})
            all_methods = pd.concat([metrics,gaussian.assign(method="gaussian")])
            summaries.append(all_methods.assign(basin=label,event=event,hours=hours,cells=ref.shape[1]))
            curves = pd.read_csv(results/"curves.csv")
            ax = axes[row,col]
            for goal,color in ((3,"#267a80"),(7,"#a94437")):
                table = curves[(curves.method=="guided") & (curves.target_km==goal)]
                avg = table.groupby("distance_low_km").mean(numeric_only=True)
                ax.plot(avg.mean_distance_km,avg.mean_r,"o-",color=color,markersize=3,label=f"Guided {goal} km")
                ax.plot(avg.mean_distance_km,avg.target_mean_r,"--",color=color,label=f"Target {goal} km")
            base = curves[curves.method=="unguided"].groupby("distance_low_km").mean(numeric_only=True)
            ax.plot(base.mean_distance_km,base.mean_r,".-",color="#666666",label="Unguided")
            ax.set_title(f"{label} · {event}")
            ax.grid(alpha=.2)
    axes[0,2].legend(fontsize=7)
    fig.supylabel("Pearson correlation of residual multiplicative errors")
    fig.supxlabel("Distance between grid centers (km)")
    fig.savefig(output/"basin_error_decay.png",dpi=170)
    all_metrics = pd.concat(summaries)
    all_metrics.to_csv(output/"all_runs.csv",index=False)
    summary = all_metrics.groupby(["basin","event","method","target_km"])[["fitted_error_km","curve_rmse"]].mean()
    summary.to_csv(output/"summary.csv")
    print(summary.xs("guided",level="method").fitted_error_km.unstack().round(2))
    pivot = all_metrics.pivot(index=["basin","event","target_km","seed"],columns="method",values="curve_rmse")
    print("Guided lower RMSE vs unguided and Gaussian:",pivot.lt(pivot.guided,axis=0).sum().to_dict(),
          "comparisons",len(pivot),"max total error",all_metrics.max_total_difference.max())
    if args.resumed:
        original = pd.read_csv(ROOT/"all_runs.csv")
        keys = ["basin","event","target_km","seed","method"]
        paired = original.query("method != 'gaussian'").merge(all_metrics, on=keys,
                         suffixes=("_epoch3","_epoch29"),validate="one_to_one")
        assert len(paired)==108
        paired.to_csv(output/"paired_all_basins.csv",index=False)
        guided = paired.query("method=='guided'")
        print("New checkpoint improved", (guided.curve_rmse_epoch29 < guided.curve_rmse_epoch3).sum(),
              "of", len(guided))
        print(guided.groupby("target_km")[["fitted_error_km_epoch29","curve_rmse_epoch3","curve_rmse_epoch29"]].mean())


if __name__=="__main__":
    main()
