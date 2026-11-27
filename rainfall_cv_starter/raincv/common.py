"""Shared data contracts and conservation operations. Arrays are time x cell."""
from pathlib import Path
import json
import numpy as np
import pandas as pd


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def load_data(directory):
    root = Path(directory)
    rain = np.load(root / "rain.npy", mmap_mode="r")
    cells = pd.read_csv(root / "cells.csv", dtype={"id": str})
    index = pd.read_csv(root / "index.csv", dtype={"event_id": str})
    if rain.shape != (len(index), len(cells)):
        raise ValueError("Rainfall, timestamps, and cell coordinates have inconsistent sizes.")
    return rain, cells, index


def xy_km(cells):
    """Local equirectangular projection, appropriate for a small watershed."""
    lat = np.deg2rad(cells["Latitude"].to_numpy(float))
    lon = np.deg2rad(cells["Longitude"].to_numpy(float))
    return np.column_stack((6371.0088 * np.cos(lat.mean()) * (lon - lon.mean()),
                            6371.0088 * (lat - lat.mean())))


def conserve_total(weights, totals):
    """Enforce unweighted cell sums; intended for the fixed equal-cell grid."""
    weights = np.asarray(weights, dtype=np.float64)
    totals = np.asarray(totals, dtype=np.float64)
    if weights.ndim != 2 or totals.shape != (len(weights),):
        raise ValueError("Expected weights[time, cell] and totals[time].")
    if not np.isfinite(weights).all() or not np.isfinite(totals).all():
        raise ValueError("Weights and totals must be finite.")
    if np.any(weights < 0) or np.any(totals < 0):
        raise ValueError("Weights and totals must be nonnegative.")
    denominator = weights.sum(axis=1, keepdims=True)
    if np.any((denominator[:, 0] <= 0) & (totals > 0)):
        raise ValueError("Positive rainfall total with zero spatial weights.")
    result = weights * (totals[:, None] / np.where(denominator > 0, denominator, 1))
    # Correct floating-point summation residue at the largest cell.
    maximum = result.argmax(axis=1)
    result[np.arange(len(result)), maximum] += totals - result.sum(axis=1)
    return result
