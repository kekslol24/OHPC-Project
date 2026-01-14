#!/bin/bash
#SBATCH --job-name=Task3_Scale
#SBATCH --output=scaling_%j.out
#SBATCH --error=scaling_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32         # Must be 32 to test 32 cores!
#SBATCH --partition=earth-3
#SBATCH --time=01:00:00

source /cfs/earth/scratch/rimanmi1/exercises-2025/init_micromamba.sh
micromamba activate /cfs/earth/scratch/rimanmi1/envs/envs/solar_env

python scaling_analysis.py