"""Map saved IDW, perturbed rainfall and multipliers for every prepared hour."""
from pathlib import Path
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.cm import ScalarMappable
import numpy as np
import pandas as pd

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--results", type=Path, default=Path(__file__).resolve().parent / "event7_multiplicative_results")
parser.add_argument("--label", default="Event 7")
args = parser.parse_args()
root = args.results
cells = pd.read_csv(root / "cells.csv")
hours = pd.to_datetime(pd.read_csv(root / "hours.csv").time_utc, utc=True)
idw = np.load(root / "idw.npy")
targets = (3, 7)
samples = [np.load(root / f"guided_41_{a}.0.npz") for a in targets]
output = root / "field_maps_seed41"
output.mkdir(exist_ok=True)
peak = idw.sum(1).argmax()
rain_norm = Normalize(0, max(idw.max(), *(s["rainfall"].max() for s in samples)))
limit = max(np.nanmax(np.abs(np.log2(s[key]))) for s in samples for key in ("error", "raw_multiplier"))
ratio_norm = Normalize(-limit,limit)
for t, stamp in enumerate(hours):
    fig, axes = plt.subplots(2,4,figsize=(12.2,6.5),layout="constrained")
    for row,(a,s) in enumerate(zip(targets,samples)):
        for col,(title,values) in enumerate(zip(("IDW before","Rainfall after","Raw multiplier M","Final multiplier E"),
                (idw[t],s["rainfall"][t],s["raw_multiplier"][t],s["error"][t]))):
            color, norm = ("viridis", rain_norm) if col<2 else ("RdBu_r", ratio_norm)
            canvas = np.full((max(48,cells.row.max()+1),max(48,cells.col.max()+1)), np.nan)
            canvas[cells.row,cells.col] = values if col<2 else np.log2(values)
            ax = axes[row,col]
            ax.imshow(canvas,cmap=color,norm=norm,interpolation="nearest")
            if row==0: ax.set_title(title)
            if col==0: ax.set_ylabel(f"a = {a} km")
            ax.set_xticks([]); ax.set_yticks([])
            if col==3 and not np.isfinite(values).any():
                ax.text(.5,.5,"Dry hour\nratio undefined",ha="center",va="center",transform=ax.transAxes)
    fig.colorbar(ScalarMappable(norm=rain_norm,cmap="viridis"),ax=axes[:,:2],location="bottom",
                 shrink=.72,label="Rainfall in prepared data units")
    bar = fig.colorbar(ScalarMappable(norm=ratio_norm,cmap="RdBu_r"),ax=axes[:,2:],location="bottom",
                       shrink=.72,label="Multiplier   ·   blue reduces rainfall, red increases it")
    ticks = np.arange(np.ceil(-limit),np.floor(limit)+1)
    bar.set_ticks(ticks,labels=[f"{2.**x:g}×" for x in ticks])
    fig.suptitle(f"{args.label}   ·   {stamp:%Y-%m-%d %H:%M} UTC   ·   seed 41",fontsize=15)
    path = output / f"{stamp:%Y%m%d_%H%M}.png"
    fig.savefig(path,dpi=130)
    plt.close(fig)
    if t==peak:
        print("Peak map:",path,"ratio 5/50/95:",[np.nanquantile(s["error"][t],[.05,.5,.95]) for s in samples])
