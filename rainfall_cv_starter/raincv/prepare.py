"""Inspect a wide rainfall CSV, then prepare explicitly split time windows."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from .common import save_json

DEFAULT_RAIN = "/media/12TB/Sujan/ERAD_after/New_IDW/04_continuous_idw_corrected/continuous_idw_corrected_rainfall_2013_2025.csv"
DEFAULT_GRID = "/media/12TB/Sujan/spatial_correlation/dependent_files/grid_centers_wgs84.csv"


def read_cells(rainfall, grid, domain_ids=None):
    columns = list(pd.read_csv(rainfall, nrows=0).columns)
    if "time_utc" not in columns:
        raise ValueError("Rainfall CSV must contain time_utc and grid-ID columns.")
    cells = pd.read_csv(grid, dtype={"id": str})
    required = {"id", "Latitude", "Longitude"}
    if not required.issubset(cells.columns):
        raise ValueError(f"Grid CSV needs columns {sorted(required)}.")
    cells = cells[list(sorted(required))].copy()
    if cells["id"].duplicated().any():
        raise ValueError("Duplicate grid IDs.")
    if domain_ids:
        ids = pd.read_csv(domain_ids, dtype={"id": str})["id"]
        if ids.duplicated().any() or not set(ids).issubset(set(cells["id"])):
            raise ValueError("Domain IDs must be unique and present in the coordinate CSV.")
        cells = cells[cells["id"].isin(ids)].copy()
        missing = sorted(set(ids) - set(columns))
        if missing:
            raise ValueError(f"Domain cells absent from rainfall CSV: {missing[:10]}")
    else:
        cells = cells[cells["id"].isin(columns)].copy()
    if len(cells) < 2:
        raise ValueError("Fewer than two matched rainfall/grid IDs.")
    if not np.isfinite(cells[["Latitude", "Longitude"]].to_numpy(float)).all():
        raise ValueError("Nonfinite coordinates.")
    return cells.reset_index(drop=True), columns


def lattice_positions(values, tolerance=0.02):
    unique = np.sort(np.unique(np.asarray(values, dtype=float)))
    if len(unique) == 1:
        return np.zeros(len(values), dtype=int), None
    spacing = float(np.median(np.diff(unique)))
    position = (np.asarray(values, dtype=float) - unique[0]) / spacing
    if np.max(np.abs(position - np.rint(position))) > tolerance:
        raise ValueError("Coordinates do not form a regular lattice. Inspect grid spacing first.")
    return np.rint(position).astype(int), spacing


def map_layout(cells, max_pixels):
    columns, dx = lattice_positions(cells["Longitude"])
    south_rows, dy = lattice_positions(cells["Latitude"])
    rows = south_rows.max() - south_rows
    # Three U-Net downsampling operations require multiples of eight.
    height = max(8, int(np.ceil((rows.max() + 1) / 8) * 8))
    width = max(8, int(np.ceil((columns.max() + 1) / 8) * 8))
    if height * width > max_pixels:
        raise ValueError(f"Canvas is {height}x{width}; select one watershed with --domain-ids. No resizing is performed.")
    if len(set(zip(rows, columns))) != len(cells):
        raise ValueError("Multiple cells occupy one image pixel.")
    result = cells.copy()
    result["row"], result["col"] = rows, columns
    return result, {"height": height, "width": width, "longitude_step_deg": dx,
                    "latitude_step_deg": dy, "north_up": True}


def inspect(args):
    cells, columns = read_cells(args.rainfall, args.grid, args.domain_ids)
    sample = pd.read_csv(args.rainfall, nrows=100, usecols=["time_utc"] + cells["id"].tolist())
    values = sample[cells["id"]].to_numpy(float)
    print("Rainfall file:", args.rainfall)
    print("Grid file:", args.grid)
    print("Rainfall grid columns:", len(columns) - 1)
    print("Matched cells:", len(cells))
    print("Latitude range:", cells["Latitude"].min(), cells["Latitude"].max())
    print("Longitude range:", cells["Longitude"].min(), cells["Longitude"].max())
    print("First timestamps:", sample["time_utc"].head(3).tolist())
    print("First 100 rows: nonfinite values =", int((~np.isfinite(values)).sum()))
    print("First 100 rows: negative values =", int((values < 0).sum()))
    try:
        _, layout = map_layout(cells, args.max_pixels)
        print("Padded image layout:", layout)
    except ValueError as error:
        print("Layout needs attention:", error)
    print("This inspection reads only the first 100 rows; preparation scans the complete file.")


def read_windows(path):
    windows = pd.read_csv(path, dtype={"event_id": str})
    if not {"event_id", "start", "end", "split"}.issubset(windows.columns):
        raise ValueError("Windows CSV needs event_id,start,end,split.")
    if windows.empty or windows["event_id"].duplicated().any():
        raise ValueError("Provide nonempty windows with unique event IDs.")
    if set(windows["split"]) != {"train", "val", "test"}:
        raise ValueError("Windows must include train, val, and test, with no other split names.")
    for column in ["start", "end"]:
        windows[column] = pd.to_datetime(windows[column], utc=True, errors="raise")
    windows = windows.sort_values("start").reset_index(drop=True)
    if (windows["end"] <= windows["start"]).any():
        raise ValueError("Window end must be later than start (end is exclusive).")
    if (windows["start"].iloc[1:].to_numpy() < windows["end"].iloc[:-1].to_numpy()).any():
        raise ValueError("Time windows overlap. Assign each storm to one split.")
    return windows


def prepare(args):
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"Choose a new output directory; refusing to overwrite {output}.")
    cells, _ = read_cells(args.rainfall, args.grid, args.domain_ids)
    cells, layout = map_layout(cells, args.max_pixels)
    windows = read_windows(args.windows)
    ids = cells["id"].tolist()
    counts = {event: 0 for event in windows["event_id"]}
    audit = {"selected_rows": 0, "dropped_nonfinite_rows": 0, "dropped_negative_rows": 0}

    def batches(record_audit=False):
        last_timestamp = None
        for chunk in pd.read_csv(args.rainfall, usecols=["time_utc"] + ids, chunksize=args.chunk_size):
            time = pd.to_datetime(chunk["time_utc"], utc=True, errors="raise")
            if time.isna().any() or not time.is_monotonic_increasing or time.duplicated().any():
                raise ValueError("Timestamps must be valid, unique, and increasing.")
            if last_timestamp is not None and len(time) and time.iloc[0] <= last_timestamp:
                raise ValueError("Unsorted or duplicate timestamps across CSV chunks.")
            if len(time):
                last_timestamp = time.iloc[-1]
            for window in windows.itertuples(index=False):
                selected = (time >= window.start) & (time < window.end)
                if not selected.any():
                    continue
                rain = chunk.loc[selected, ids].to_numpy(np.float32)
                finite = np.isfinite(rain).all(axis=1)
                negative = (rain < 0).any(axis=1)
                valid = finite & ~negative
                if record_audit:
                    audit["selected_rows"] += len(rain)
                    audit["dropped_nonfinite_rows"] += int((~finite).sum())
                    audit["dropped_negative_rows"] += int((finite & negative).sum())
                selected_time = time[selected].iloc[np.flatnonzero(valid)]
                yield rain[valid], pd.DataFrame({"time_utc": selected_time.astype(str).to_numpy(),
                                                "event_id": window.event_id, "split": window.split})

    total = 0
    for rain, metadata in batches(record_audit=True):
        total += len(rain)
        if len(metadata):
            counts[metadata["event_id"].iloc[0]] += len(metadata)
    if any(count < args.min_hours for count in counts.values()):
        raise ValueError(f"Each event needs at least {args.min_hours} complete rows; counts: {counts}")
    output.mkdir(parents=True)
    array = np.lib.format.open_memmap(output / "rain.npy", mode="w+", dtype="float32", shape=(total, len(cells)))
    frames, position = [], 0
    train_max = 0.0
    train_wet_rows = 0
    for rain, metadata in batches():
        array[position:position + len(rain)] = rain
        position += len(rain)
        frames.append(metadata)
        if len(rain) and metadata["split"].iloc[0] == "train":
            train_max = max(train_max, float(rain.max()))
            train_wet_rows += int((rain.sum(axis=1) > 0).sum())
    if position != total or train_max <= 0:
        raise ValueError("Input changed during preparation, or training data contain no rain.")
    array.flush()
    index = pd.concat(frames, ignore_index=True)
    order = np.argsort(pd.to_datetime(index["time_utc"], utc=True).to_numpy())
    # CSV streaming orders windows within each chunk; sort metadata AND rainfall consistently.
    if not np.array_equal(order, np.arange(len(order))):
        raise ValueError("Unexpected timestamp order; use smaller nonoverlapping event windows.")
    index.to_csv(output / "index.csv", index=False)
    cells.to_csv(output / "cells.csv", index=False)
    windows.to_csv(output / "windows.csv", index=False)
    save_json(output / "metadata.json", {"rainfall_source": str(Path(args.rainfall).resolve()),
        "grid_source": str(Path(args.grid).resolve()), "units": "mm/hour (user must confirm)",
        "rows": total, "cells": len(cells), "layout": layout,
        "log_scale": float(np.log1p(train_max)), "train_max_mm": train_max,
        "train_wet_rows": train_wet_rows, "event_row_counts": counts,
        "audit": audit, "total_definition": "unweighted sum over selected grid cells"})
    print("Prepared:", output, "| shape:", array.shape)
    print("QC:", audit, "| wet training maps:", train_wet_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["inspect", "build"])
    parser.add_argument("--rainfall", default=DEFAULT_RAIN)
    parser.add_argument("--grid", default=DEFAULT_GRID)
    parser.add_argument("--domain-ids", help="Optional CSV with id column selecting a watershed.")
    parser.add_argument("--windows", help="Required for build: event_id,start,end,split CSV.")
    parser.add_argument("--output", default="data/prepared")
    parser.add_argument("--chunk-size", type=int, default=1024)
    parser.add_argument("--max-pixels", type=int, default=16384)
    parser.add_argument("--min-hours", type=int, default=8)
    args = parser.parse_args()
    if args.mode == "build" and not args.windows:
        parser.error("build requires --windows; split storms before training.")
    inspect(args) if args.mode == "inspect" else prepare(args)


if __name__ == "__main__":
    main()
