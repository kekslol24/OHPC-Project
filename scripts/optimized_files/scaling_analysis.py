import time
import numpy as np
import pandas as pd
import multiprocessing as mp
import matplotlib.pyplot as plt
import os

# Updated import to match your filename
from para_utils_optimized import simulated_annealing_numba 

# ------------------------------------------------------------------------------
# SETUP
# ------------------------------------------------------------------------------
# We use 32 tasks to ensure that when we test 32 cores, every core has work.
NUM_BENCHMARK_TASKS = 32  
ITERATIONS = 10000        # Kept high as requested

# Load data (Double check this path matches your cluster!)
DATA_PATH = '../../data/data_Team1.csv' 
try:
    df = pd.read_csv(DATA_PATH)
    df = df.sort_values('Time').dropna(subset=['Time', 'SN'])
    t_data = np.ascontiguousarray(df["Time"].values, dtype=np.float64)
    y_data = np.ascontiguousarray(df['SN'].values, dtype=np.float64)
except Exception as e:
    print(f"Error loading data: {e}")
    exit(1)

# Load best params from Task 1 (or use defaults if file not ready yet)
try:
    data = np.load('best_hyperpara.npy', allow_pickle=True).item()
    BEST_HYPER_TEMP = data['T0']
    BEST_HYPER_ALPHA = data['alpha']
    # Create a dummy starting param set based on the shape of loaded params
    # (We copy this for every worker anyway)
    START_PARAMS = data['opt_params']
except:
    print("Warning: best_hyperpara.npy not found. Using defaults for benchmarking.")
    BEST_HYPER_TEMP = 100.0
    BEST_HYPER_ALPHA = 0.99
    # Dummy params for 10 cycles (30 params)
    START_PARAMS = np.zeros(30) 

# ------------------------------------------------------------------------------
# WORKER FUNCTION
# ------------------------------------------------------------------------------
def benchmark_worker(args):
    """
    Standard worker function for the scaling test.
    """
    idx, params_copy = args
    
    # Unique seed per process to ensure legitimate calculation effort
    np.random.seed(idx + 5000)
    
    # Warmup (Crucial for Numba)
    _ = simulated_annealing_numba(
        10, t_data, y_data, params_copy, 100.0, 0.8, 2
    )
    
    # Run full optimization
    _, _, _ = simulated_annealing_numba(
        10, 
        t_data, 
        y_data, 
        params_copy, 
        BEST_HYPER_TEMP, 
        BEST_HYPER_ALPHA, 
        ITERATIONS
    )
    return True

# ------------------------------------------------------------------------------
# MAIN SCALING LOOP
# ------------------------------------------------------------------------------
if __name__ == "__main__":
    
    # Define core counts to test: 1 (Serial), then powers of 2 up to 32
    core_counts = [1, 2, 4, 8, 16, 32]
    wall_times = []
    
    print(f"Starting Scaling Analysis...")
    print(f"Total Tasks: {NUM_BENCHMARK_TASKS}")
    print(f"Iterations per Task: {ITERATIONS}")
    print("-" * 60)
    
    # Prepare task list
    tasks = [(i, START_PARAMS.copy()) for i in range(NUM_BENCHMARK_TASKS)]

    for n_cores in core_counts:
        print(f"Testing with {n_cores} cores...", end=" ", flush=True)
        
        start_time = time.time()
        
        # Create pool with specific number of processes
        with mp.Pool(processes=n_cores) as pool:
            pool.map(benchmark_worker, tasks)
            
        end_time = time.time()
        duration = end_time - start_time
        
        wall_times.append(duration)
        print(f"Done. Time: {duration:.2f}s")

    # --------------------------------------------------------------------------
    # PLOTTING
    # --------------------------------------------------------------------------
    print("-" * 60)
    print("Creating scaling plot...")
    
    plt.figure(figsize=(10, 6))
    
    # Plot Measured Time
    plt.plot(core_counts, wall_times, marker='o', linewidth=2, color='blue', label='Measured Time')
    
    # Plot Ideal Scaling (Reference)
    ideal_times = [wall_times[0] / n for n in core_counts]
    plt.plot(core_counts, ideal_times, linestyle='--', color='gray', alpha=0.7, label='Ideal Scaling (1/N)')

    plt.title(f"Strong Scaling Analysis (Tasks={NUM_BENCHMARK_TASKS}, Iter={ITERATIONS})")
    plt.xlabel("Number of Cores")
    plt.ylabel("Wall Time [s]")
    plt.grid(True, which="both", ls="-", alpha=0.3)
    plt.xticks(core_counts)
    plt.legend()
    
    plt.savefig('scaling_plot.png')
    print("Plot saved as 'scaling_plot.png'")
    
    # Save raw data for report
    results_df = pd.DataFrame({'Cores': core_counts, 'Time': wall_times})
    results_df.to_csv('scaling_results.csv', index=False)