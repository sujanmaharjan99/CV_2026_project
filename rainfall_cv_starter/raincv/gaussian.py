"""Independent Gaussian spatial fields transformed to rainfall with fixed hourly totals."""
import argparse
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from .common import conserve_total, load_data, save_json, xy_km


def correlation_factor(cells, a_km, max_cells=3000):
    if a_km <= 0:
        raise ValueError("Latent correlation length must be positive.")
    if len(cells) > max_cells:
        raise ValueError(f"Dense Cholesky is limited to {max_cells} cells; select one watershed.")
    distance = cdist(xy_km(cells), xy_km(cells))
    covariance = np.exp(-distance / a_km)
    jitter = 1e-8
    factor = np.linalg.cholesky(covariance + jitter * np.eye(len(cells)))
    return factor, jitter


def generate(reference, factor, gamma, seed, output_path, chunk_size=128):
    if gamma <= 0:
        raise ValueError("gamma must be positive.")
    rng = np.random.default_rng(seed)
    output = np.lib.format.open_memmap(output_path, mode="w+", dtype="float64", shape=reference.shape)
    max_mismatch = 0.0
    for start in range(0, len(reference), chunk_size):
        stop = min(start + chunk_size, len(reference))
        z = rng.standard_normal((stop - start, reference.shape[1])) @ factor.T
        logits = gamma * z
        # Subtracting each maximum avoids overflow without changing normalized weights.
        weights = np.exp(logits - logits.max(axis=1, keepdims=True))
        totals = np.asarray(reference[start:stop], dtype=np.float64).sum(axis=1)
        rain = conserve_total(weights, totals)
        output[start:stop] = rain
        max_mismatch = max(max_mismatch, float(np.max(np.abs(rain.sum(axis=1) - totals))))
    output.flush()
    return max_mismatch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True, help="New result directory.")
    parser.add_argument("--latent-a", type=float, required=True, help="Gaussian a_G in km, not achieved rainfall a.")
    parser.add_argument("--gamma", type=float, default=0.5, help="Lognormal contrast; fixed across comparisons.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    rain, cells, index = load_data(args.data)
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}.")
    factor, jitter = correlation_factor(cells, args.latent_a)
    output.mkdir(parents=True)
    mismatch = generate(rain, factor, args.gamma, args.seed, output / "rain.npy")
    index.to_csv(output / "index.csv", index=False)
    cells.to_csv(output / "cells.csv", index=False)
    save_json(output / "generation.json", {"method": "Gaussian-lognormal with hourly total conservation",
        "source_data": str(Path(args.data).resolve()), "latent_a_km": args.latent_a,
        "gamma": args.gamma, "seed": args.seed, "cholesky_jitter": jitter,
        "max_total_mismatch": mismatch, "temporal_model": None,
        "warning": "Latent Gaussian a is not the achieved final-rainfall correlation length."})
    print("Generated:", output, "| maximum hourly sum mismatch:", mismatch)


if __name__ == "__main__":
    main()
