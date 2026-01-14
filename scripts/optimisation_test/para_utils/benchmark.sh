#!/usr/bin/env bash
#SBATCH --job-name=bench_solar
#SBATCH --output=benchmark_results_%j.out
#SBATCH --error=benchmark_results_%j.err
#SBATCH --mail-type=fail,end
#SBATCH --time=00-00:10:00
#SBATCH --partition=earth-3
#SBATCH --constraint=rhel8
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G

# 1. Load Environment
source /cfs/earth/scratch/rimanmi1/exercises-2025/init_micromamba.sh
micromamba activate /cfs/earth/scratch/rimanmi1/envs/envs/solar_env

# 2. Run Benchmark
# Using scalene to profile.
# --cli: Text output to stdout (appears in your .out file)
# --cpu --memory: Profile both
echo "Starting Benchmark..."
scalene --outfile profile_report.html benchmark.py