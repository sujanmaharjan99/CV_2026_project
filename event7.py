"""Paired, total-conserving DDIM pilot for Event 7 on a laptop GPU."""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "rainfall_cv_starter"))
from raincv.common import conserve_total, load_data
from raincv.evaluate import curve_table, describe_rain, fit_a, pair_correlations, sample_pairs
from raincv.train import authors_model

EVENT = "CV_20170726T1700"
EDGES = np.arange(0, 12, 2)
SEEDS = (41, 42, 43)
TARGETS = (3., 7.)


def weights(encoded, scale):
    # Smooth the zero-rain boundary for differentiation, cap the upper tail
    # at the training maximum before redistributing each hour's known total.
    return torch.expm1(F.softplus((encoded.clamp(max=1) + 1) * scale / 2, beta=15))


def guide(values, totals, scale, pairs, target):
    left, right, bins, count, distances = pairs
    target_curve = torch.zeros_like(count).scatter_add_(0, bins, (-distances / target).exp()) / count
    adjusted = values.detach().clone().requires_grad_(True)
    opt = torch.optim.Adam([adjusted], lr=.018)
    for _ in range(12):
        w = weights(adjusted, scale)
        rain = w * totals / w.sum(dim=1, keepdim=True).clamp_min(1.e-20)
        centered = rain - rain.mean(dim=0)
        unit = F.normalize(centered, dim=0, eps=1.e-10)
        corr = (unit[:, left] * unit[:, right]).sum(dim=0)
        curve = torch.zeros_like(count).scatter_add_(0, bins, corr) / count
        loss = (curve - target_curve).square().mean() + .15 * (adjusted - values).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return adjusted.detach().clamp(-1.5, 1)


def simulate(model, initial, schedule, cells, totals, scale, pairs, target, start=0, stop=32,
             guidance=guide, decode=weights):
    row, col = cells
    state = initial.clone()
    steps = np.linspace(999, 0, 32).round().astype(int)
    for k in range(start, stop):
        step = steps[k]
        alpha = schedule[step]
        with torch.no_grad():
            outputs = []
            for chunk in state.split(2):
                labels = torch.full((len(chunk),), float(step + 1), device=state.device)
                outputs.append(model(chunk, labels))
            eps = torch.cat(outputs)
            clean = ((state - (1 - alpha).sqrt() * eps) / alpha.sqrt()).clamp(-1.5, 1)
        if target is not None and k in (20, 24, 28, 30, 31):
            clean[:, 0, row, col] = guidance(clean[:, 0, row, col], totals, scale, pairs, target)
        if k + 1 < len(steps):
            nxt = schedule[steps[k + 1]]
            state = nxt.sqrt() * clean + (1 - nxt).sqrt() * eps
    if stop < len(steps):
        return state
    return decode(clean[:, 0, row, col], scale).cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("download_folder", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "event7_results")
    args = parser.parse_args()
    data = ROOT / "data" / "prepared"
    rain, cells, index = load_data(data)
    selected = index.event_id.eq(EVENT)
    reference = np.asarray(rain[selected], dtype=np.float64)
    totals = reference.sum(axis=1)
    meta = json.loads((data / "metadata.json").read_text())
    run = json.loads((args.download_folder / "run.json").read_text())
    state = torch.load(args.download_folder / "best.pt", map_location="cpu", weights_only=True)
    model, config = authors_model(ROOT, 48, 48, run["args"]["channels"])
    assert config == state["model_config"] and state["authors_commit"] == run["authors_commit"]
    model.load_state_dict(state["model"], strict=True)
    print("Loaded checkpoint epoch", state["epoch"], "on", torch.cuda.get_device_name(), flush=True)
    del state
    model = model.cuda().eval().requires_grad_(False)
    schedule = torch.cumprod(1 - torch.linspace(.0001, .02, 1000, device="cuda"), 0)
    coords = [torch.tensor(cells[key].to_numpy(), device="cuda") for key in ("row", "col")]
    gpu_totals = torch.tensor(totals[:, None], dtype=torch.float32, device="cuda")
    # A single random partition prevents overlap between optimization and evaluation pairs.
    left, right, dist = sample_pairs(cells, 50000, 7)
    order = np.random.default_rng(9).permutation(len(dist))
    train, test = order[:30000], order[30000:]
    train = train[dist[train] < EDGES[-1]]
    bins = np.digitize(dist[train], EDGES) - 1
    pairs = [torch.as_tensor(x, device="cuda") for x in
             (left[train], right[train], bins, np.bincount(bins).astype("float32"), dist[train].astype("float32"))]
    output = args.output
    output.mkdir(exist_ok=False, parents=True)
    index[selected].to_csv(output / "hours.csv", index=False)
    curves, metrics = [], []

    def evaluate(sample, name, seed, target):
        if not np.isfinite(sample).all() or sample.min() < 0:
            raise ValueError("Invalid generated rainfall")
        mismatch = np.max(np.abs(sample.sum(axis=1) - totals))
        assert mismatch < 1.e-8
        corr = pair_correlations(sample, left[test], right[test])
        table = curve_table(dist[test], corr, EDGES, target)
        bias = table.mean_r - table.target_mean_r
        table = table.assign(method=name, seed=seed, target_km=target, bias=bias)
        curves.append(table)
        fitted, _, boundary = fit_a(dist[test], corr, EDGES)
        metrics.append(dict(method=name, seed=seed, target_km=target, fitted_km=fitted,
                            boundary=boundary, bias=bias.mean(), curve_rmse=np.sqrt((bias**2).mean()),
                            max_sum_error=mismatch, undefined_pairs=int((~np.isfinite(corr) & (dist[test]<10)).sum()),
                            **describe_rain(sample, .1)))
        print(name, seed, target, "fitted", round(fitted, 3), "RMSE", round(metrics[-1]["curve_rmse"], 4), flush=True)

    for target in TARGETS:
        evaluate(reference, "observed", 0, target)
    for seed in SEEDS:
        gen = torch.Generator(device="cuda").manual_seed(seed)
        noise = torch.randn((len(reference), 1, 48, 48), generator=gen, device="cuda")
        prefix = simulate(model, noise, schedule, coords, gpu_totals, meta["log_scale"], pairs, None, stop=20)
        for target in (None, *TARGETS):
            name = "unguided" if target is None else "guided"
            w = simulate(model, prefix, schedule, coords, gpu_totals, meta["log_scale"], pairs, target, start=20)
            sample = conserve_total(w, totals)
            np.save(output / f"{name}_{seed}_{target}.npy", sample)
            for goal in TARGETS if target is None else (target,):
                evaluate(sample, name, seed, goal)
            pd.DataFrame(metrics).to_csv(output / "metrics.csv", index=False)
            pd.concat(curves).to_csv(output / "curves.csv", index=False)

    table = pd.concat(curves)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, constrained_layout=True)
    for ax, target in zip(axes, TARGETS):
        sub = table[table.target_km == target]
        for name, color in (("observed", "gray"), ("unguided", "darkorange"), ("guided", "teal")):
            avg = sub[sub.method == name].groupby("distance_low_km").mean(numeric_only=True)
            ax.plot(avg.mean_distance_km, avg.mean_r, "o-", color=color, label=name.capitalize())
        ax.plot(avg.mean_distance_km, avg.target_mean_r, "k--", label="Target")
        ax.set(title=f"Target a = {target:g} km", xlabel="Cell-pair distance (km)")
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Event-wise Pearson correlation")
    axes[1].legend()
    fig.savefig(output / "decay.png", dpi=170)
    plt.close(fig)
    peak = totals.argmax()
    fields = [reference[peak]]
    for label in ("unguided_41_None", "guided_41_3.0", "guided_41_7.0"):
        fields.append(np.load(output / f"{label}.npy")[peak])
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.5), constrained_layout=True)
    for ax, field, name in zip(axes, fields, ("Observed", "Unguided", "Guided · 3 km", "Guided · 7 km")):
        canvas = np.full((48, 48), np.nan)
        canvas[cells.row, cells.col] = field
        im = ax.imshow(canvas, vmin=0, vmax=np.max(fields), cmap="viridis", interpolation="nearest")
        ax.set_title(name)
        ax.set_axis_off()
    fig.suptitle(f"Event 7 · peak-total hour · {index[selected].iloc[peak].time_utc} · seed 41")
    fig.colorbar(im, ax=axes, shrink=.75, label="Prepared rainfall units")
    fig.savefig(output / "peak_hour.png", dpi=170)
    print("Peak allocated GPU MiB", torch.cuda.max_memory_allocated() / 2**20)


if __name__ == "__main__":
    main()
