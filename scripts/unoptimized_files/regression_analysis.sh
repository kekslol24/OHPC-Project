#!/usr/bin/env bash
#SBATCH --job-name=reg_analysis
#SBATCH --mail-type=fail,end
#SBATCH --time=00-02:00:00
#SBATCH --partition=earth-3
#SBATCH --constraint=rhel8
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
## SBATCH --gres=gpu:l40s:1

source /cfs/earth/scratch/rimanmi1/exercises-2025/init_micromamba.sh
micromamba activate /cfs/earth/scratch/rimanmi1/envs/envs/solar_env

python regression_analysis.py