# OHPC Project: Solar Cycle Analysis & Optimization

Welcome to the OHPC Project repository for Team 1. This project focuses on fitting a simulated annealing model to predict solar activity, comparing a baseline vs a optimized implementation using serial and parallel computing techniques.

Below is a detailed breakdown of the file structure to help navigate the repository.

---

## Directory Structure

The files are organized as follows:

### `data`
Contains the dataset for the analysis.
* `data_Team1.csv`: The raw input data (Solar Cycle Data).

### `literature`
Background literature and reference papers for the scientific basis of the project.
* `Hathaway_The_Solar_Cycle_2015.pdf`
* `Penza_et_al.pdf`

### `writing`
Contains all written documentation and reports related to the project.

### `scripts`
The main folder for all Python scripts and shell scripts for execution on the cluster. It is divided into three main sections:

#### 1. `unoptimized_files`
Contains the unoptimized, implementation of the code.
* **Analyses:** `regression_analysis.py` (initial regression), `hyperpara_tuning.py`, `parameter_optimization.py`.
* **Helper Modules:** `para_utils.py`.
* **Execution:** Corresponding `.sh` files (e.g., `regression_analysis.sh`) for job scheduling with SLURM.
* **Profiling:** `scalene-profile.json` contains profiling data to identify bottlenecks.

#### 2. `optimized_files`
Contains the optimized and parallelized version of the code.
* **Scripts:** `hyperpara_tuning_optimized.py`, `parameter_optimization_optimized.py`.
* **Scaling:** `scaling_analysis.py` for analyzing speedup and efficiency.
* **Execution:** Shell scripts for the optimized jobs (e.g., `run_hyperpara_tuning.sh`).

#### 3. `wall_time_measurement`
Used for the direct comparison of execution times (wall time).
* Compares `SERIAL` against `PARALLEL` executions.
* Contains scripts such as `parameter_walltime.sh` for measurement.
* Stores results in `.npy` files (`best_hyperpara.npy`, `final_params.npy`).