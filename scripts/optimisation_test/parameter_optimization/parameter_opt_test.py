import time
import numpy as np
import pandas as pd
import multiprocessing as mp
import os
import sys

# ------------------------------------------------------------------------------
# IMPORT CORE FUNCTIONS
# ------------------------------------------------------------------------------
# We import the core logic directly to measure PURE execution time 
# and avoid the "JIT Compilation Overhead" in the timing.
try:
    from para_utils import simulated_annealing
    from para_utils_optimized import simulated_annealing_numba
except ImportError as e:
    print(f"ERROR: Could not import helper modules. {e}")
    sys.exit(1)

# ------------------------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------------------------
DATA_PATH = '/cfs/earth/scratch/rimanmi1/OHPC-Project/data/data_Team1.csv'
ITERATIONS = 5000  # High enough to get stable timing, low enough to run quickly
NUM_TASKS = 16     # Saturate a node (16 cores)

# Dummy Parameters for Benchmarking
# We use fixed constants so we don't depend on external .npy files for the test
T0_VAL = 100.0
ALPHA_VAL = 0.99
NUM_CYCLES = 10

def load_data():
    if not os.path.exists(DATA_PATH):
        print(f"Error: Data not found at {DATA_PATH}")
        sys.exit(1)
        
    df = pd.read_csv(DATA_PATH)
    df = df.sort_values('Time').dropna(subset=['Time', 'SN'])
    
    # Standard arrays (Python lists/numpy)
    t_std = df["Time"].values
    y_std = df['SN'].values
    
    # Contiguous arrays (Optimized for Numba)
    t_opt = np.ascontiguousarray(df["Time"].values, dtype=np.float64)
    y_opt = np.ascontiguousarray(df['SN'].values, dtype=np.float64)
    
    return t_std, y_std, t_opt, y_opt

# ------------------------------------------------------------------------------
# WORKER 1: STANDARD (parameter_optimization.py Logic)
# ------------------------------------------------------------------------------
def worker_standard(args):
    t_data, y_data, init_params = args
    
    start_time = time.time()
    # Run the pure Python version
    _ = simulated_annealing(
        NUM_CYCLES, t_data, y_data, init_params, 
        initial_temp=T0_VAL, cooling_param=ALPHA_VAL, max_iter=ITERATIONS
    )
    duration = time.time() - start_time
    return duration

# ------------------------------------------------------------------------------
# WORKER 2: OPTIMIZED (parameter_optimization_optimized.py Logic)
# ------------------------------------------------------------------------------
def worker_optimized(args):
    t_data, y_data, init_params = args
    
    # 1. JIT WARMUP (Critical Step!)
    # We run a tiny dummy version to force Numba to compile.
    # We do NOT include this in the timing.
    _ = simulated_annealing_numba(
        NUM_CYCLES, t_data, y_data, init_params, 
        100.0, 0.8, max_iter=2
    )
    
    # 2. MEASURE PURE EXECUTION
    start_time = time.time()
    _ = simulated_annealing_numba(
        NUM_CYCLES, t_data, y_data, init_params, 
        T0_VAL, ALPHA_VAL, max_iter=ITERATIONS
    )
    duration = time.time() - start_time
    return duration

# ------------------------------------------------------------------------------
# MAIN BENCHMARK
# ------------------------------------------------------------------------------
if __name__ == "__main__":
    # 1. Setup
    t_std, y_std, t_opt, y_opt = load_data()
    print(f"Data loaded: {len(t_std)} points")
    
    # Generate dummy initial parameters (30 params)
    init_params = np.array([2000.0, 0.3, 5.0] * 10, dtype=np.float64)
    
    num_cores = int(os.environ.get('SLURM_CPUS_PER_TASK', mp.cpu_count()))
    print(f"Running on {num_cores} cores. Iterations per task: {ITERATIONS}")

    # Create Task Args
    tasks_std = [(t_std, y_std, init_params) for _ in range(NUM_TASKS)]
    tasks_opt = [(t_opt, y_opt, init_params) for _ in range(NUM_TASKS)]

    # --------------------------------------------------------------------------
    # 2. RUN STANDARD
    # --------------------------------------------------------------------------
    print(f"\n--- 1. BENCHMARKING STANDARD (Python) ---")
    
    # We time the whole pool to show "Throughput"
    pool_start = time.time()
    with mp.Pool(processes=num_cores) as pool:
        durations_std = pool.map(worker_standard, tasks_std)
    pool_end = time.time()
    
    avg_std = np.mean(durations_std)
    print(f"Avg Time per Task (Standard): {avg_std:.4f} s")

    # --------------------------------------------------------------------------
    # 3. RUN OPTIMIZED
    # --------------------------------------------------------------------------
    print(f"\n--- 2. BENCHMARKING OPTIMIZED (Numba) ---")
    
    pool_start = time.time()
    with mp.Pool(processes=num_cores) as pool:
        durations_opt = pool.map(worker_optimized, tasks_opt)
    pool_end = time.time()
    
    avg_opt = np.mean(durations_opt)
    print(f"Avg Time per Task (Optimized): {avg_opt:.4f} s")

    # --------------------------------------------------------------------------
    # 4. REPORT
    # --------------------------------------------------------------------------
    speedup = avg_std / avg_opt
    
    print("\n" + "="*60)
    print("TASK 2: CALIBRATION PERFORMANCE")
    print("="*60)
    print(f"Standard (Python):    {avg_std:.4f} s / run")
    print(f"Optimized (Numba):    {avg_opt:.4f} s / run")
    print(f"Speedup Factor:       {speedup:.2f}x")
    print("="*60)