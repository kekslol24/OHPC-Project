#!/usr/bin/env bash
#SBATCH --job-name=Sunspot_Parallel
#SBATCH --output=parallel_log_%j.txt
#SBATCH --error=parallel_err_%j.txt
#SBATCH --partition=earth-3
#SBATCH --time=01:00:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=32

# Load your environment
source /cfs/earth/scratch/rimanmi1/exercises-2025/init_micromamba.sh
micromamba activate /cfs/earth/scratch/rimanmi1/envs/envs/solar_env

# Run the python script
python parallel_calibration.py