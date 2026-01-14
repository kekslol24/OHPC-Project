import time
import pandas as pd
import numpy as np
import multiprocessing as mp
import os
import sys

# ------------------------------------------------------------------------------
# IMPORT YOUR ACTUAL FUNCTIONS
# ------------------------------------------------------------------------------
try:
    from hyperpara_tuning import run_optimization_task as worker_slow
    from hyperpara_tuning_optimized import run_optimization_task as worker_fast
    
    from hyperpara_tuning import get_initial_params as get_params_slow
    from hyperpara_tuning_optimized import get_initial_params as get_params_fast
except ImportError as e:
    print(f"ERROR: Could not import your scripts. {e}")
    sys.exit(1)

# ------------------------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------------------------
DATA_PATH = '/cfs/earth/scratch/rimanmi1/OHPC-Project/data/data_Team1.csv'
# We increase iterations slightly to make the Python run meaningful
ITERATIONS = 5000  
NUM_TASKS = 16    

def load_data():
    if not os.path.exists(DATA_PATH):
        print(f"Error: Data not found at {DATA_PATH}")
        sys.exit(1)
        
    df = pd.read_csv(DATA_PATH)
    df = df.sort_values('Time').dropna(subset=['Time', 'SN'])
    
    t_slow = df["Time"].values
    y_slow = df['SN'].values
    
    t_fast = np.ascontiguousarray(df["Time"].values, dtype=np.float64)
    y_fast = np.ascontiguousarray(df['SN'].values, dtype=np.float64)
    
    return t_slow, y_slow, t_fast, y_fast

if __name__ == "__main__":
    t_slow, y_slow, t_fast, y_fast = load_data()
    params_slow = get_params_slow()
    params_fast = get_params_fast()
    
    num_cores = int(os.environ.get('SLURM_CPUS_PER_TASK', mp.cpu_count()))
    print(f"Running on {num_cores} cores with {ITERATIONS} iterations per task.")

    # Prepare Tasks
    tasks_slow = [(t_slow, y_slow, params_slow, 100, 0.99, ITERATIONS, i) for i in range(NUM_TASKS)]
    tasks_fast = [(t_fast, y_fast, params_fast, 100, 0.99, ITERATIONS, i) for i in range(NUM_TASKS)]

    # --------------------------------------------------------------------------
    # 1. RUN ORIGINAL (SLOW)
    # --------------------------------------------------------------------------
    print(f"\n--- 1. BENCHMARKING ORIGINAL ---")
    with mp.Pool(processes=num_cores) as pool:
        results_slow = pool.map(worker_slow, tasks_slow)
    
    # Calculate average time reported BY THE WORKER (pure execution time)
    avg_slow = np.mean([r['duration'] for r in results_slow])
    print(f"Avg Pure Execution Time (Slow): {avg_slow:.4f} s")

    # --------------------------------------------------------------------------
    # 2. RUN OPTIMIZED (FAST)
    # --------------------------------------------------------------------------
    print(f"\n--- 2. BENCHMARKING OPTIMIZED ---")
    with mp.Pool(processes=num_cores) as pool:
        results_fast = pool.map(worker_fast, tasks_fast)
        
    # Calculate average time reported BY THE WORKER (excluding compilation)
    avg_fast = np.mean([r['duration'] for r in results_fast])
    print(f"Avg Pure Execution Time (Fast): {avg_fast:.4f} s")

    # --------------------------------------------------------------------------
    # 3. RESULTS
    # --------------------------------------------------------------------------
    speedup = avg_slow / avg_fast
    
    print("\n" + "="*60)
    print("TRUE ALGORITHMIC PERFORMANCE")
    print("="*60)
    print(f"Iterations:            {ITERATIONS}")
    print(f"Original (Python):     {avg_slow:.4f} s")
    print(f"Optimized (Numba):     {avg_fast:.4f} s")
    print(f"True Speedup Factor:   {speedup:.2f}x")
    print("="*60)