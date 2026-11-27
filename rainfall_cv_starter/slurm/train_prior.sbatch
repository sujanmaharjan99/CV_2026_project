#!/bin/bash -l
#SBATCH --job-name=rain_prior
#SBATCH --account=general
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:A100:1
#SBATCH --mem=40G
#SBATCH --time=04:00:00
#SBATCH --output=/mnt/pixstor/data/smncd/rainfall_cv/prior_%j.log

set -e
module load mamba/v2.4.0
eval "$(conda shell.bash hook)"
conda activate /mnt/pixstor/data/smncd/rainfall_cv/env
cd /mnt/pixstor/data/smncd/rainfall_cv/rainfall_cv_starter

# Start with a short run. Use a new --output for a separate experiment.
# Resume a timed-out run by adding --resume and increasing --epochs.
python -u -m raincv.train \
  --data /mnt/pixstor/data/smncd/rainfall_cv/data/prepared \
  --authors-repo /mnt/pixstor/data/smncd/rainfall_cv/diffusion_priors \
  --output /mnt/pixstor/data/smncd/rainfall_cv/runs/prior_01 \
  --epochs 3 --batch-size 16 --channels 64 --workers 2
