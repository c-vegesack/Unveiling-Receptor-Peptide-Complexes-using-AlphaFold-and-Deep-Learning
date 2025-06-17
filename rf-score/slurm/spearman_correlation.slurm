#!/bin/bash
#SBATCH --partition=cpu_jobs
#SBATCH --qos=cpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --output=../logs/%x_%j.out
#SBATCH --job-name=rf_score_715
#SBATCH --time=00:20:00

# Load necessary modules
module unload miniconda
module load miniconda/24.5.0
conda activate /home/mnq324/.conda/envs/spoc-carlo
python3 /projects/ilfgrid/data/carlo/thesis/rf-score/python-scripts/af_715/spearman_correlation.py
