#!/usr/bin/env bash
#SBATCH --job-name=SA_Tuning
#SBATCH --output=../output/tuning_log_%j.txt
#SBATCH --error=../output/tuning_err_%j.txt
#SBATCH --partition=earth-3
#SBATCH --time=00:30:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=16

# 1. Load Environment
source /cfs/earth/scratch/rimanmi1/exercises-2025/init_micromamba.sh
micromamba activate /cfs/earth/scratch/rimanmi1/exercises-2025/envs/solar_env

# 2. Set Matplotlib Cache (Crucial for the plot!)
export MPLCONFIGDIR=/cfs/earth/scratch/rimanmi1/exercises-2025/mpl_cache

# 3. Run Tuning
python hyperparam_tuning.py