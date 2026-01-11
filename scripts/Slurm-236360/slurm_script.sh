#!/usr/bin/env bash
#SBATCH --job-name=Solar_Regression
#SBATCH --output=regression_log_%j.txt
#SBATCH --error=regression_err_%j.txt
#SBATCH --partition=earth-3
#SBATCH --time=00:10:00
#SBATCH --mem=2G
#SBATCH --cpus-per-task=1

# Load your environment
source /cfs/earth/scratch/rimanmi1/exercises-2025/init_micromamba.sh
micromamba activate /cfs/earth/scratch/rimanmi1/envs/envs/solar_env

# Run the python script
# Ensure regression_analysis.py is in the same folder where you submit this script
python regression_analysis.py