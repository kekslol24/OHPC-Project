#!/usr/bin/env bash
#SBATCH --job-name=comp_tuning
#SBATCH --output=comparison_%j.out
#SBATCH --error=comparison_%j.err
#SBATCH --time=00:10:00
#SBATCH --partition=earth-3
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=16G

# 1. Load Environment
source /cfs/earth/scratch/rimanmi1/exercises-2025/init_micromamba.sh
micromamba activate /cfs/earth/scratch/rimanmi1/envs/envs/solar_env

# 2. Run the comparison script
python hyperparam_test.py