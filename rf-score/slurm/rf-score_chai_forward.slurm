#!/bin/bash
#SBATCH --partition=cpu_jobs
#SBATCH --qos=cpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=128G
#SBATCH --output=../logs/%x_%j.out
#SBATCH --job-name=rf_score_chai_strict_forward
#SBATCH --time=02:00:00

# Load necessary modules
module unload miniconda
module load miniconda/24.5.0
conda activate /home/mnq324/.conda/envs/spoc-carlo
export OMP_NUM_THREADS=1
python3 /projects/ilfgrid/data/carlo/thesis/rf-score/python-scripts/chai/chai_rf_score_strict_forward.py
