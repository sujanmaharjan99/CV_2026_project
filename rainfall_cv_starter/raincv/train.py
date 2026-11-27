"""Train the authors' U-Net as an unconditional prior on individual rainfall maps."""
import argparse
import importlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from .common import save_json


class RainMaps(Dataset):
    def __init__(self, directory, split):
        root = Path(directory)
        self.rain = np.load(root / "rain.npy", mmap_mode="r")
        cells = pd.read_csv(root / "cells.csv", dtype={"id": str})
        index = pd.read_csv(root / "index.csv", dtype={"event_id": str})
        metadata = json.loads((root / "metadata.json").read_text())
        layout = metadata["layout"]
        self.shape = (layout["height"], layout["width"])
        self.rows, self.cols = cells["row"].to_numpy(int), cells["col"].to_numpy(int)
        self.scale = metadata["log_scale"]
        candidates = np.flatnonzero(index["split"].eq(split).to_numpy())
        wet_indices = []
        for start in range(0, len(candidates), 512):
            chunk = candidates[start:start + 512]
            wet_indices.extend(chunk[np.asarray(self.rain[chunk]).sum(axis=1) > 0].tolist())
        self.indices = np.asarray(wet_indices, dtype=int)
        if not len(self.indices):
            raise ValueError(f"No wet maps for {split}.")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        values = np.asarray(self.rain[self.indices[item]], dtype=np.float32)
        image = np.full(self.shape, -1, dtype=np.float32)
        image[self.rows, self.cols] = 2 * np.log1p(values) / self.scale - 1
        return torch.from_numpy(image[None])


def authors_model(repository, height, width, channels):
    path = Path(repository).resolve() / "mnist"
    if not (path / "unet.py").is_file() or not (path / "nn.py").is_file():
        raise FileNotFoundError("--authors-repo must point to the cloned diffusion_priors repository.")
    sys.path.insert(0, str(path))
    unet = importlib.import_module("unet")
    config = {"image_size": max(height, width), "in_channels": 1, "out_channels": 1,
              "model_channels": channels, "num_res_blocks": 2, "channel_mult": (1, 2, 3, 4),
              "attention_resolutions": [8, 4], "num_heads": 4}
    return unet.UNetModel(**config), config


def noise_loss(model, images, alpha_bar, generator=None):
    # Author convention: timestep labels are 1..1000; schedule indexing is 0..999.
    timestep = torch.randint(0, len(alpha_bar), (len(images),), device=images.device, generator=generator)
    noise = torch.randn(images.shape, device=images.device, dtype=images.dtype, generator=generator)
    coefficient = alpha_bar[timestep, None, None, None]
    noisy = coefficient.sqrt() * images + (1 - coefficient).sqrt() * noise
    prediction = model(noisy, (timestep + 1).float())
    return F.mse_loss(prediction.float(), noise.float())


def atomic_checkpoint(path, state):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--authors-repo", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--channels", type=int, choices=[32, 64], default=64)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true", help="Resume last.pt in the existing output directory.")
    parser.add_argument("--amp", action="store_true", help="Enable CUDA mixed precision.")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.workers < 0:
        parser.error("epochs and batch-size must be positive; workers must be nonnegative.")
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU. Run training inside an allocated GPU job.")
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    train, validation = RainMaps(args.data, "train"), RainMaps(args.data, "val")
    output = Path(args.output)
    if output.exists() and not args.resume:
        raise FileExistsError("Output exists; use a new directory or --resume.")
    if args.resume and not (output / "last.pt").is_file():
        raise FileNotFoundError("--resume requires an existing last.pt checkpoint.")
    model, config = authors_model(args.authors_repo, *train.shape, args.channels)
    model = model.cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp)
    beta = torch.linspace(1e-4, 2e-2, 1000, device="cuda")
    alpha_bar = torch.cumprod(1 - beta, dim=0)
    try:
        commit = subprocess.check_output(["git", "-C", args.authors_repo, "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    start_epoch, best = 0, float("inf")
    if args.resume:
        checkpoint = torch.load(output / "last.pt", map_location="cuda", weights_only=False)
        previous = checkpoint["args"]
        for key in ["data", "authors_repo", "channels", "batch_size", "lr", "seed", "amp"]:
            if previous[key] != vars(args)[key]:
                raise ValueError(f"Resume setting changed: {key}.")
        if checkpoint["authors_commit"] != commit:
            raise ValueError("Authors' repository commit changed since checkpoint.")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scaler.load_state_dict(checkpoint["scaler"])
        start_epoch, best = checkpoint["epoch"], checkpoint["best_val"]
    output.mkdir(parents=True, exist_ok=True)
    save_json(output / "run.json", {"args": vars(args), "authors_commit": commit, "model": config,
        "torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
        "wet_train_maps": len(train), "wet_val_maps": len(validation),
        "note": "Unconditional spatial prior; no temporal inputs, no correlation guidance yet."})
    validation_loader = DataLoader(validation, batch_size=args.batch_size, shuffle=False,
                                   num_workers=args.workers, pin_memory=True)
    print("GPU:", torch.cuda.get_device_name(0), "| maps:", len(train), len(validation), flush=True)
    print("Canvas:", train.shape, "| parameters:", sum(p.numel() for p in model.parameters()), flush=True)
    for epoch in range(start_epoch, args.epochs):
        # Epoch-specific seeds make interrupted runs reproducible at epoch boundaries.
        torch.manual_seed(args.seed + epoch)
        loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                            pin_memory=True, generator=torch.Generator().manual_seed(args.seed + epoch))
        model.train()
        train_sum, train_count = 0.0, 0
        for images in loader:
            images = images.cuda(non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=args.amp):
                loss = noise_loss(model, images, alpha_bar)
            if not torch.isfinite(loss).item():
                raise RuntimeError("Nonfinite training loss; last completed epoch remains checkpointed.")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            scaler.step(optimizer)
            scaler.update()
            train_sum += loss.item() * len(images)
            train_count += len(images)
        model.eval()
        val_sum, val_count = 0.0, 0
        generator = torch.Generator(device="cuda").manual_seed(args.seed + 100000)
        with torch.no_grad():
            for images in validation_loader:
                images = images.cuda(non_blocking=True)
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=args.amp):
                    loss = noise_loss(model, images, alpha_bar, generator)
                val_sum += loss.item() * len(images)
                val_count += len(images)
        val_loss = val_sum / val_count
        if not np.isfinite(val_loss):
            raise RuntimeError("Nonfinite validation loss.")
        improved = val_loss < best
        best = min(best, val_loss)
        record = {"epoch": epoch + 1, "train_loss": train_sum / train_count, "val_loss": val_loss}
        state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "scaler": scaler.state_dict(), "epoch": epoch + 1, "best_val": best,
                 "args": vars(args), "model_config": config, "authors_commit": commit}
        atomic_checkpoint(output / "last.pt", state)
        if improved:
            atomic_checkpoint(output / "best.pt", state)
        with (output / "history.jsonl").open("a") as handle:
            handle.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)
    print("Prior training finished. Spatial guidance is a separate implementation stage.", flush=True)


if __name__ == "__main__":
    main()
