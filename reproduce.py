"""Run a reported experiment using its bundled inputs and weights."""
import argparse
from pathlib import Path
import subprocess
import sys
import pandas as pd
from event7_gaussian_comparison import main as gaussian

ROOT = Path(__file__).resolve().parent

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=["summary", "gaussian", "diffusion"])
    parser.add_argument("--basin", choices=["millscreek","indian_creek","blueriver"], default="millscreek")
    parser.add_argument("--event", choices=["E4","E7","E8","test"], default="test")
    parser.add_argument("--epoch", choices=[3,29], type=int, default=29)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.method == "summary":
        for folder in ["checkpoint_comparison","heldout_march2025"]:
            runs = pd.read_csv(ROOT/folder/"all_runs.csv")
            print(folder)
            print(runs.groupby(["method","target_km"])[["fitted_error_km","curve_rmse"]].mean())
        return
    if args.event == "test":
        event = "CV_20250304T1100"
        data = ROOT/"heldout_march2025"/args.basin/"input"
    else:
        event = args.event
        data = ROOT/"basin_runs"/args.basin/event/"input"
    out = args.output or ROOT/"outputs"/f"{args.basin}_{event}_{args.method}_{args.epoch}"
    if out.exists():
        parser.error("Choose a new destination with --output.")
    if args.method == "gaussian":
        out.mkdir(parents=True)
        gaussian(out,data)
    else:
        subprocess.run([sys.executable,str(ROOT/"event7_multiplicative.py"),str(ROOT/"checkpoints"/str(args.epoch)),
                        "--event",event,"--data",str(data),"--output",str(out)],check=True)

if __name__ == "__main__":
    main()
