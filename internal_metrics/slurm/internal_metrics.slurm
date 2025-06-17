#!/bin/bash
#SBATCH --partition=cpu_jobs
#SBATCH --qos=cpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --output=../logs/%x_%j.out
#SBATCH --job-name=internal_metrics
#SBATCH --time=00:40:00

# Load necessary modules
module unload miniconda
module load miniconda/24.5.0
conda activate /home/mnq324/.conda/envs/spoc-carlo
python3 /projects/ilfgrid/data/carlo/thesis/internal_metrics/python-scripts/internal_metrics_chai-1.py
