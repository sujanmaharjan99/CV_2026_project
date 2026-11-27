"""Recompute fitted lengths at three stages of the 7 km held-out Gaussian runs."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from event7_gaussian_comparison import ROOT, SEEDS, EDGES, sample_pairs, correlation_factor, measured_correlations, fit_a

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    records = []
    for data in sorted((ROOT/"heldout_march2025").glob("*/input")):
        cells = pd.read_csv(data/"cells.csv")
        ref = np.load(data/"rain.npy")
        total = ref.sum(1)
        left, right, distances = sample_pairs(cells,50000,7)
        test = np.random.default_rng(9).permutation(len(left))[30000:]
        test = test[distances[test]<10]
        factor, _ = correlation_factor(cells,7)
        for seed in SEEDS:
            z = np.random.default_rng(seed).standard_normal(ref.shape) @ factor.T
            m = np.exp(.5*z-.125)
            bias = np.divide((ref*m).sum(1),total,where=total>0,out=np.full(len(ref),np.nan))
            for stage,field in [("Gaussian field",z),("Raw multiplier",m),("Normalized error",m/bias[:,None])]:
                r = measured_correlations(np.where(ref>0,field,np.nan),left[test],right[test])
                length,_,_ = fit_a(distances[test],r,EDGES)
                records.append(dict(basin=data.parent.name,seed=seed,stage=stage,fitted_km=length))
    pd.DataFrame(records).to_csv(args.output,index=False)

if __name__ == "__main__":
    main()
