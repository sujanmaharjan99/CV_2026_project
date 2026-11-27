"""Create a self-contained results brief from the verified epoch-29 comparison."""
import base64
from pathlib import Path

import pandas as pd


def main():
    root = Path(__file__).resolve().parent / "checkpoint_comparison"
    all_runs = pd.read_csv(root / "all_runs.csv")
    paired = pd.read_csv(root / "paired_all_basins.csv").query("method == 'guided'")
    by_target = paired.groupby("target_km")[["fitted_error_km_epoch29", "curve_rmse_epoch3", "curve_rmse_epoch29"]].mean()
    by_target.columns = ["Achieved length (km)", "Epoch 3 curve RMSE", "Epoch 29 curve RMSE"]
    by_target.index.name = "Target (km)"
    by_event = paired.pivot_table(index=["basin","event"], columns="target_km", values="fitted_error_km_epoch29")
    by_event.columns = ["3 km target", "7 km target"]
    by_event.index.names = ["Basin", "Event"]
    strongest = (paired.curve_rmse_epoch29 < paired.curve_rmse_epoch3).sum()
    compare = all_runs.pivot(index=["basin","event","target_km","seed"],columns="method",values="curve_rmse")
    wins = ((compare.guided < compare.unguided) & (compare.guided < compare.gaussian)).sum()
    def image(path, alt):
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        return f'<img src="data:image/png;base64,{encoded}" alt="{alt}">'
    decay = image(root/"basin_error_decay.png", "Mean residual-error decay by basin and event")
    example = image(root/"millscreek_E7_resumed/field_maps_seed41/20170727_0800.png",
                    "IDW, perturbed rainfall and multipliers for Mills Creek Event 7")
    report = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<title>Spatial control of multiplicative rainfall errors</title>
<style>body{{max-width:900px;margin:3rem auto;padding:0 1rem;font:17px/1.5 system-ui;color:#172e38}}
h1,h2{{line-height:1.2}}img{{width:100%}}table{{border-collapse:collapse;margin:1rem 0}}td,th{{padding:.4rem .8rem;border-bottom:1px solid #ccd4d5}}figcaption{{color:#3c545c;margin-bottom:1.5rem}}figure{{margin:1rem 0}}</style>
<h1>Spatial control of multiplicative rainfall errors</h1>
<p>The epoch-29 diffusion prior brought bias-corrected error correlations closer to their target curve than both unguided diffusion and the Gaussian baseline in <b>{wins} of {len(compare)}</b> basin, event, target and seed combinations. It improved on epoch 3 in {strongest} of {len(paired)} matched guided runs.</p>
<h2>Experiment</h2>
<p>A U-Net trained on 5,355 wet rainfall maps provided the frozen diffusion prior. The Hellbender run continued to epoch 30. Epoch 29 had the lowest validation noise-prediction loss. We adapted the plug-and-play prior approach by guiding sampling toward an exponential decay curve for the final residual-error ratios. <a href="https://arxiv.org/abs/2206.09012">Graikos et al., 2022</a>.</p>
<p>For each hour, multiply IDW rainfall by a positive multiplier, then divide by the hourly bias (sum of perturbed rainfall divided by sum of IDW). The residual error is corrected rainfall divided by IDW at positive-IDW cells. We measured Pearson correlation between cell error series over shared wet hours and compared its distance-binned mean with exp(−d/a). Lower curve RMSE means better agreement.</p>
<p>Events 4, 7 and 8 span 30, 20 and 25 hours respectively. Each method used seeds 41–43. The two targets were 3 km and 7 km. Evaluation used cell pairs excluded from guidance, at least eight jointly wet hours, and 2 km bins up to 10 km. Gaussian latent lengths matched the numerical targets. Both methods used multiplier strength 0.5.</p>
<h2>Results</h2>{by_target.round(3).to_html(border=0)}{by_event.round(2).to_html(border=0)}
<figure>{decay}<figcaption>Mean decay curves over three seeds. Dashed lines show the target in each distance bin.</figcaption></figure>
<figure>{example}<figcaption>Peak-total hour for Mills Creek Event 7, seed 41. The final multiplier expresses the local change relative to IDW after hourly bias correction.</figcaption></figure>
<h2>Interpretation</h2><p>Hourly basin cell sums were conserved to numerical precision. The largest absolute difference across diffusion runs was {all_runs.max_total_difference.max():.2g} in the input rainfall units. Each included grid center received equal weight. Indian Creek used a 48 × 56 canvas to preserve native spacing with the 48 × 48-trained model. All three event windows overlap prior training dates, so transfer to unseen storms and agreement with observed radar-error magnitudes remain open.</p></html>"""
    (root / "epoch29_results.html").write_text(report,encoding="utf-8")


if __name__ == "__main__":
    main()
