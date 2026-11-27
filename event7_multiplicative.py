"""Guide a frozen rainfall DDIM prior on bias-corrected multiplicative error decay."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from error_correlations import measured_correlations
from event7 import (ROOT, EVENT, EDGES, SEEDS, TARGETS, authors_model, curve_table,
                    fit_a, load_data, plt, sample_pairs, simulate)


def multipliers(encoded, gamma):
    # The frozen model produces rainfall-pattern scores, not calibrated errors.
    # Standardize the pattern on the selected cells before mapping to log multipliers.
    center = encoded.mean(1, keepdim=True)
    spread = encoded.std(1, keepdim=True, unbiased=False).clamp_min(.001)
    z = ((encoded - center) / spread).clamp(-4, 4)
    return torch.exp(gamma * z - gamma**2 / 2)


def guide_ratio(values, reference, gamma, pairs, target):
    left, right, mask, n, bins, counts, distances = pairs
    goal = torch.zeros_like(counts).scatter_add_(0, bins, (-distances / target).exp()) / counts
    adjusted = values.detach().clone().requires_grad_(True)
    optimizer = torch.optim.Adam([adjusted], lr=.012)
    total = reference.sum(1, keepdim=True)
    for _ in range(30):
        m = multipliers(adjusted, gamma)
        ratio = m * total / (reference * m).sum(1, keepdim=True).clamp_min(1.e-20)
        x, y = ratio[:, left], ratio[:, right]
        x = (x - (x * mask).sum(0) / n) * mask
        y = (y - (y * mask).sum(0) / n) * mask
        corr = (x*y).sum(0) / (x.norm(dim=0) * y.norm(dim=0)).clamp_min(1.e-12)
        curve = torch.zeros_like(counts).scatter_add_(0, bins, corr) / counts
        loss = (curve - goal).square().mean() + .05 * (adjusted - values).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            adjusted.clamp_(-1.5, 1)
    return adjusted.detach()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_folder", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "event7_multiplicative_results")
    parser.add_argument("--data", type=Path, default=ROOT / "data/prepared")
    parser.add_argument("--event", default=EVENT)
    args = parser.parse_args()
    rain, cells, index = load_data(args.data)
    keep = index.event_id.eq(args.event)
    ref = rain[keep].astype(float)
    wet = ref > 0
    total = ref.sum(1)
    run = json.loads((args.checkpoint_folder / "run.json").read_text())
    ckpt = torch.load(args.checkpoint_folder / "best.pt", weights_only=True, map_location="cpu")
    model, config = authors_model(ROOT, 48, 48, run["args"]["channels"])
    assert config == ckpt["model_config"] and ckpt["authors_commit"] == run["authors_commit"]
    model.load_state_dict(ckpt["model"], strict=True)
    del ckpt
    model = model.cuda().eval().requires_grad_(False)
    def gpu(x):
        return torch.as_tensor(x, device="cuda")
    reference_gpu = gpu(ref.astype("float32"))
    coords = [gpu(cells[k].to_numpy()) for k in ("row", "col")]
    schedule = torch.cumprod(1-torch.linspace(.0001, .02, 1000, device="cuda"), 0)
    i, j, d = sample_pairs(cells, 50000, 7)
    order = np.random.default_rng(9).permutation(len(d))
    train, test = order[:30000], order[30000:]
    train = train[(d[train]<10) & ((wet[:,i[train]] & wet[:,j[train]]).sum(0)>=8)]
    test = test[d[test]<10]
    mask = wet[:,i[train]] & wet[:,j[train]]
    bins = np.digitize(d[train], EDGES)-1
    pairs = tuple(gpu(x) for x in (i[train], j[train], mask, mask.sum(0), bins,
                                   np.bincount(bins).astype("float32"), d[train].astype("float32")))
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    index[keep].to_csv(out / "hours.csv", index=False)
    cells.to_csv(out / "cells.csv", index=False)
    np.save(out / "idw.npy", ref)
    curves, summary, hourly = [], [], []
    for seed in SEEDS:
        generator = torch.Generator(device="cuda").manual_seed(seed)
        height = max(48, 8 * (int(cells.row.max()) // 8 + 1))
        width = max(48, 8 * (int(cells.col.max()) // 8 + 1))
        noise = torch.randn((len(ref), 1, height, width), generator=generator, device="cuda")
        settings = (schedule, coords, reference_gpu, .5, pairs)
        prefix = simulate(model, noise, *settings, None, stop=20)
        for target in (None, *TARGETS):
            method = "unguided" if target is None else "guided"
            m = simulate(model, prefix, *settings, target, start=20,
                         guidance=guide_ratio, decode=multipliers).astype(float)
            raw = ref * m
            bias = np.divide(raw.sum(1), total, where=total>0, out=np.full(len(ref), np.nan))
            perturbed = np.divide(raw, bias[:,None], where=total[:,None]>0, out=np.zeros_like(raw))
            error = np.divide(perturbed, ref, where=wet, out=np.full_like(ref, np.nan))
            np.testing.assert_allclose(perturbed.sum(1), total, rtol=1.e-12, atol=1.e-12)
            assert np.all(perturbed[~wet]==0) and np.all(np.isfinite(error[wet])) and np.all(error[wet]>0)
            np.savez_compressed(out / f"{method}_{seed}_{target}.npz", rainfall=perturbed,
                                error=error, raw_multiplier=m, hourly_bias=bias)
            hourly.append(pd.DataFrame(dict(time_utc=index.loc[keep,"time_utc"].to_numpy(),
                        method=method, seed=seed, target_km=target, idw_total=total,
                        raw_total=raw.sum(1), raw_bias=bias, corrected_total=perturbed.sum(1))))
            r = measured_correlations(error, i[test], j[test])
            fitted, _, _ = fit_a(d[test], r, EDGES)
            for goal in TARGETS if target is None else (target,):
                curve = curve_table(d[test], r, EDGES, goal)
                delta = curve.mean_r - curve.target_mean_r
                curves.append(curve.assign(method=method, seed=seed, target_km=goal, correlation_bias=delta))
                rmse = np.sqrt((delta**2).mean())
                summary.append(dict(method=method,seed=seed,target_km=goal,fitted_error_km=fitted,
                    curve_rmse=rmse,valid_pairs=np.isfinite(r).sum(),excluded_pairs=np.isnan(r).sum(),
                    max_total_difference=np.abs(perturbed.sum(1)-total).max(),
                    error_q05=np.nanquantile(error,.05),error_q95=np.nanquantile(error,.95)))
                print(method, seed, goal, "achieved",round(fitted,3),"RMSE",round(rmse,4), flush=True)
            pd.concat(curves).to_csv(out / "curves.csv",index=False)
            pd.DataFrame(summary).to_csv(out / "metrics.csv",index=False)
            pd.concat(hourly).to_csv(out / "hourly_bias.csv",index=False)
    fig, axes = plt.subplots(1,2,figsize=(10,4),sharey=True,constrained_layout=True)
    for ax, target in zip(axes,TARGETS):
        table = pd.concat(curves)
        for method,color in (("unguided","darkorange"),("guided","teal")):
            subset = table[(table.target_km==target)&(table.method==method)]
            avg = subset.groupby("distance_low_km").mean(numeric_only=True)
            for _, seed_curve in subset.groupby("seed"):
                ax.plot(seed_curve.mean_distance_km, seed_curve.mean_r,color=color,alpha=.22)
            ax.plot(avg.mean_distance_km,avg.mean_r,"o-",color=color,label=method.title())
        ax.plot(avg.mean_distance_km,avg.target_mean_r,"k--",label="Target")
        ax.set(xlabel="Cell-pair distance (km)",title=f"Target a = {target:g} km")
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Correlation of multiplicative error")
    axes[1].legend()
    fig.savefig(out / "error_decay.png",dpi=180)


if __name__=="__main__":
    main()
