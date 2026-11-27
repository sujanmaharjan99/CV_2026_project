# Controlling the Spatial Correlation of Multiplicative Rainfall Errors

CS 5404 | Sujan Maharjan

## What is included

This repository contains the training, inference, evaluation and plotting source, upstream network license, run configuration and reported metrics. Run commands from the directory containing reproduce.py.

The summary command below works directly from this repository after dependency installation. To run sampling or retrain, obtain the companion rainfall-code.zip supplied with the course submission or the project release. Extract it to a separate directory and run the commands from its root. That standalone bundle includes both inference checkpoints, the prepared training arrays and all basin/event inputs. A GPU is required only for diffusion inference and training.

## Run on CPU

Use Python 3.11. On Windows:

    python -m venv .venv
    .venv\Scripts\activate
    python -m pip install -r requirements.txt
    python reproduce.py summary
    python reproduce.py gaussian --basin millscreek --event test

On Linux or macOS use "source .venv/bin/activate". Summary reads the original metrics; the Gaussian command generates new baseline results for all three seeds and both targets. To repeat the 7 km transformation diagnostic in Table 3:

    python gaussian_stages.py --output gaussian_stages_recomputed.csv

## Run the learned prior on GPU

The sampler requires a CUDA-capable NVIDIA GPU. The reported inference runs used PyTorch 2.5.1 with CUDA 12.1 on an RTX 3060 Laptop GPU with 6 GB VRAM. On a supported Windows or Linux installation:

    python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
    python reproduce.py diffusion --basin millscreek --event test --epoch 29

Each diffusion invocation runs seeds 41–43, one unguided realization per seed and two guided realizations per seed. Use --basin millscreek, indian_creek or blueriver. Select --event E4, E7, E8 or test. Select --epoch 3 for the checkpoint ablation. Run both methods for each basin and event to regenerate the full comparison. Choose a fresh --output directory to repeat a run. With the default directory, you can render the before-and-after maps using:

    python plot_event7_fields.py --results outputs/millscreek_CV_20250304T1100_diffusion_29 --label "Mills Creek held-out storm"

The supplied reference numbers come from the original runs. GPU reduction order and the optimization trajectory can produce small rerun differences across executions. A smoke test on the packaged Mills Creek E7 case reproduced the original guided lengths to within 0.01 km.

## Training and data contract

In the companion bundle, the data/prepared folder contains rain.npy (hours × cells), ordered grid cells, timestamps, split windows and the training log scale. The historical paths in its metadata record data provenance. The basin_runs/<basin>/<event>/input and heldout_march2025/<basin>/input folders are the exact local evaluation inputs. Each includes rain.npy, cells.csv and index.csv. Grid-center inclusion defines each basin and all included cells receive equal weight.

For a fresh training run from the archive root in PowerShell:

    $env:PYTHONPATH = (Resolve-Path rainfall_cv_starter).Path
    python -m raincv.train --data data/prepared --authors-repo . --output outputs/retrained --epochs 30 --batch-size 16 --channels 64 --seed 42

On Linux, set PYTHONPATH=rainfall_cv_starter for this command. Training used an A100. For inference on newly trained weights, pass the new output directory as the first argument to event7_multiplicative.py along with --data, --event and --output. Bundled inference weights omit Adam and scaler state. Fresh trainer outputs include these states for resuming. Training history accompanies epoch 29.

## Outputs and source

* Metrics include fitted residual-error length in km, binned curve RMSE, eligible and excluded pair counts, and hourly conservation checks. Curves contain pair distances, bin counts, achieved and target means. Diffusion NPZ files contain rainfall, raw_multiplier, hourly_bias and error. Rows follow hours.csv and columns follow cells.csv. Error ratios are NaN at dry cells.
* checkpoint_comparison/all_runs.csv contains development results; heldout_march2025/all_runs.csv contains test results. The main PDF reports epoch 29. basin_runs/all_runs.csv records epoch 3.
* event7.py supplies the shared DDIM sampler. event7_multiplicative.py implements the final error objective. event7_gaussian_comparison.py and gaussian_stages.py implement the Gaussian baseline and diagnostic. error_correlations.py performs wet-hour pairwise Pearson correlation.
* rainfall_cv_starter/raincv contains data preparation, DDPM training, pair sampling, fitting and helper functions. Its historical README documents the earlier project stage. Follow this top-level README for the final experiment.
* summarize_basin_runs.py, summarize_heldout.py and plot_event7_fields.py support full-series verification and plotting. Other historical analysis scripts are included for provenance and use their original output layouts. The reproduce.py entry point is independent of those historical results directories.
* mnist/unet.py and mnist/nn.py are from Graikos et al., Diffusion Models as Plug-and-Play Priors, https://github.com/AlexGraikos/diffusion_priors, revision 80e4ad86b9a75237acf7346d75ab2e8f0a625ebe. The folder name is inherited from the original example. The upstream MIT license is included in mnist/LICENSE.
