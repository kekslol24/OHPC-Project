#!/usr/bin/env bash
#SBATCH --job-name=bench_task2
#SBATCH --output=bench_task2_%j.out
#SBATCH --error=bench_task2_%j.err
#SBATCH --time=00:10:00
#SBATCH --partition=earth-3
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G

# Load Environment
source /cfs/earth/scratch/rimanmi1/exercises-2025/init_micromamba.sh
micromamba activate /cfs/earth/scratch/rimanmi1/envs/envs/solar_env

# Run the benchmark
python parameter_opt_test.py