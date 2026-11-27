"""Event-wise cell-pair Pearson correlations and final rainfall diagnostics."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from .common import load_data, save_json, xy_km


def sample_pairs(cells, max_pairs=20000, seed=7):
    rng = np.random.default_rng(seed)
    n = len(cells)
    if n > 10000:
        raise ValueError("Select a watershed before computing pairs (maximum 10,000 cells).")
    left, right = np.triu_indices(n, k=1)
    if len(left) > max_pairs:
        chosen = np.sort(rng.choice(len(left), max_pairs, replace=False))
        left, right = left[chosen], right[chosen]
    points = xy_km(cells)
    distances = np.linalg.norm(points[left] - points[right], axis=1)
    return left, right, distances


def pair_correlations(rain, left, right, min_hours=8, chunk_size=2048):
    """Correlate cell series over all event timestamps, retaining negative r."""
    result = np.full(len(left), np.nan)
    if len(rain) < min_hours:
        return result
    for start in range(0, len(left), chunk_size):
        stop = start + chunk_size
        x, y = rain[:, left[start:stop]].astype(float), rain[:, right[start:stop]].astype(float)
        x -= x.mean(axis=0)
        y -= y.mean(axis=0)
        denominator = np.sqrt((x * x).sum(axis=0) * (y * y).sum(axis=0))
        valid = denominator > 0
        values = np.full(len(denominator), np.nan)
        values[valid] = np.clip((x[:, valid] * y[:, valid]).sum(axis=0) / denominator[valid], -1, 1)
        result[start:stop] = values
    return result


def curve_table(distances, correlation, edges, target_a=None):
    rows = []
    for low, high in zip(edges[:-1], edges[1:]):
        keep = (distances >= low) & (distances < high) & np.isfinite(correlation)
        row = {"distance_low_km": float(low), "distance_high_km": float(high), "pairs": int(keep.sum()),
               "mean_distance_km": None, "mean_r": None, "target_mean_r": None}
        if keep.any():
            row["mean_distance_km"] = float(distances[keep].mean())
            row["mean_r"] = float(correlation[keep].mean())
            if target_a is not None:
                row["target_mean_r"] = float(np.exp(-distances[keep] / target_a).mean())
        rows.append(row)
    return pd.DataFrame(rows)


def fit_a(distances, correlation, edges):
    # Equal weighting of occupied distance bins, using each bin's actual pair distances.
    groups = [(distances >= low) & (distances < high) & np.isfinite(correlation)
              for low, high in zip(edges[:-1], edges[1:])]
    groups = [keep for keep in groups if keep.any()]
    if len(groups) < 2:
        return None, None, None
    def objective(log_a):
        a = np.exp(log_a)
        return float(np.mean([(correlation[k].mean() - np.exp(-distances[k] / a).mean()) ** 2 for k in groups]))
    result = minimize_scalar(objective, bounds=(np.log(0.01), np.log(10000)), method="bounded")
    a = float(np.exp(result.x))
    boundary = a < 0.011 or a > 9900
    return a, float(np.sqrt(result.fun)), bool(boundary)


def describe_rain(rain, wet_threshold):
    positive = rain[rain > 0]
    return {"wet_fraction": float((rain >= wet_threshold).mean()),
            "spatial_sd_mean_mm": float(rain.std(axis=1).mean()),
            "q95_mm": float(np.quantile(rain, 0.95)), "q99_mm": float(np.quantile(rain, 0.99)),
            "positive_q99_mm": float(np.quantile(positive, 0.99)) if len(positive) else None,
            "maximum_mm": float(rain.max())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--candidate", required=True, help="Prepared-format directory containing rain/index/cells.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--target-a", type=float, help="Desired FINAL rainfall a in km, independent of latent a_G.")
    parser.add_argument("--bin-width", type=float, default=2)
    parser.add_argument("--max-distance", type=float, default=10)
    parser.add_argument("--max-pairs", type=int, default=20000)
    parser.add_argument("--pair-seed", type=int, default=7)
    parser.add_argument("--wet-threshold", type=float, default=0.1)
    args = parser.parse_args()
    if args.bin_width <= 0 or args.max_distance <= 0 or (args.target_a is not None and args.target_a <= 0):
        parser.error("Distance parameters must be positive.")
    if args.wet_threshold <= 0:
        parser.error("Wet threshold must be positive.")
    reference, cells, index = load_data(args.reference)
    candidate, candidate_cells, candidate_index = load_data(args.candidate)
    if not cells.equals(candidate_cells) or not index.equals(candidate_index):
        raise ValueError("Candidate cells, their order, and timestamps must match reference exactly.")
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}.")
    left, right, distances = sample_pairs(cells, args.max_pairs, args.pair_seed)
    edges = np.arange(0, args.max_distance, args.bin_width)
    edges = np.append(edges, args.max_distance + 1e-9)
    selection = index["split"].eq(args.split)
    if not selection.any():
        raise ValueError(f"No rows for split {args.split}.")
    output.mkdir(parents=True)
    summaries, curves = [], []
    for event in index.loc[selection, "event_id"].unique():
        keep = (selection & index["event_id"].eq(event)).to_numpy()
        observed, generated = np.asarray(reference[keep], float), np.asarray(candidate[keep], float)
        if not np.isfinite(generated).all() or np.any(generated < 0):
            raise ValueError(f"Candidate event {event} contains negative or nonfinite rainfall.")
        row = {"event_id": str(event), "hours": int(keep.sum()),
               "max_hourly_total_mismatch": float(np.max(np.abs(generated.sum(axis=1) - observed.sum(axis=1)))),
               "mean_map_rmse_mm": float(np.sqrt(((generated - observed) ** 2).mean(axis=1)).mean())}
        for name, array in [("reference", observed), ("candidate", generated)]:
            r = pair_correlations(array, left, right)
            curve = curve_table(distances, r, edges, args.target_a)
            curve["event_id"], curve["method"] = str(event), name
            curves.append(curve)
            a, fit_rmse, boundary = fit_a(distances, r, edges)
            within_range = (distances >= 0) & (distances < args.max_distance)
            valid = np.isfinite(r) & within_range
            stats = describe_rain(array, args.wet_threshold)
            stats.update({"fitted_a_km": a, "fit_curve_rmse": fit_rmse, "fit_at_boundary": boundary,
                "valid_pair_count": int(valid.sum()), "undefined_pair_count": int((~np.isfinite(r) & within_range).sum()),
                "negative_pair_fraction": float((r[valid] < 0).mean()) if valid.any() else None})
            if args.target_a is not None:
                occupied = curve["pairs"] > 0
                delta = curve.loc[occupied, "mean_r"] - curve.loc[occupied, "target_mean_r"]
                stats["target_curve_rmse"] = float(np.sqrt(np.mean(delta ** 2))) if len(delta) else None
            row[name] = stats
        summaries.append(row)
        print("Event", event, "| total mismatch:", row["max_hourly_total_mismatch"],
              "| achieved rainfall a:", row["candidate"]["fitted_a_km"])
    pd.concat(curves, ignore_index=True).to_csv(output / "curves.csv", index=False)
    save_json(output / "summary.json", {"settings": vars(args), "events": summaries,
        "notes": ["Cell-pair Pearson correlations are calculated across timestamps separately for each event.",
                  "No temporal-lag correlation is targeted. Negative correlations are retained.",
                  "Fitted lengths much larger than the observed distance range are weakly constrained.",
                  "Map RMSE is a difference diagnostic, not a generation accuracy target."]})


if __name__ == "__main__":
    main()
