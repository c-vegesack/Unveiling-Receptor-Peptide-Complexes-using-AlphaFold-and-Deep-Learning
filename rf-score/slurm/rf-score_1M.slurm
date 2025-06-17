#!/bin/bash
#SBATCH --partition=cpu_jobs
#SBATCH --qos=cpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --output=../logs/%x_%j.out
#SBATCH --job-name=rf_score_1M_forward
#SBATCH --time=08:00:00

# Load necessary modules
module unload miniconda
module load miniconda/24.5.0
conda activate /home/mnq324/.conda/envs/spoc-carlo
python3 /projects/ilfgrid/data/carlo/thesis/rf-score/python-scripts/1M/af_1M_rf_score_forward.py
