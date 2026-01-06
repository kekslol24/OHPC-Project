import os

# --- 1. PRO MOVE: Pin Threads BEFORE importing numpy ---
# This prevents one core from trying to spawn 32 sub-threads
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import time
import numpy as np
import pandas as pd
import multiprocessing
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from solar_utils import SimulatedAnnealing, solar_cycle_model

# --- CONFIGURATION ---
DATA_FILE = "../data/data_Team1.csv"
OUTPUT_DIR = "../output/"
ITERATIONS = 20000 
# Best Hyperparams from Task 1
TEMP_START = 10     
SIGMA = 0.05
COOLING_RATE = 0.995

# --- Global Variables for Workers ---
# This allows workers to read data without pickling overhead
t_global = None
y_global = None
p0_global = None

def load_data():
    df = pd.read_csv(DATA_FILE)
    # Ensure float64 for Numba
    return df["Time"].values.astype(float), df["SN"].values.astype(float)

def get_initial_params():
    t0_guesses = [1913.6, 1923.6, 1933.8, 1944.2, 1954.3, 
                  1964.9, 1976.5, 1986.8, 1996.4, 2008.9]
    params = []
    for t0 in t0_guesses:
        params.extend([t0, 0.3, 5.0])
    return np.array(params)

def worker_init(t, y, p0):
    """Initializer to set globals in worker processes"""
    global t_global, y_global, p0_global
    t_global = t
    y_global = y
    p0_global = p0

def worker_task(seed):
    # Use global data
    np.random.seed(seed)
    
    # Perturb initial start
    p0_noisy = p0_global + np.random.normal(0, 0.05, size=p0_global.shape)
    
    sa = SimulatedAnnealing(t_global, y_global, p0_noisy, 
                            TEMP_START, COOLING_RATE, SIGMA)
    best_p, _ = sa.run(ITERATIONS)
    return best_p

if __name__ == "__main__":
    # Load data once in main process
    t_main, y_main = load_data()
    p0_main = get_initial_params()
    
    # Only verify the scaling on a few core counts to save time
    core_counts = [1, 2, 4, 8, 16, 32] 
    wall_times = []
    
    print(f"Starting Optimized Benchmark with Numba + Thread Pinning")
    print("-" * 35)

    total_tasks = 32 
    
    for n_cores in core_counts:
        # 2. PRO MOVE: Use 'initializer' to share memory efficiently
        with multiprocessing.Pool(processes=n_cores, 
                                  initializer=worker_init, 
                                  initargs=(t_main, y_main, p0_main)) as pool:
            
            start_time = time.time()
            seeds = range(total_tasks)
            results = pool.map(worker_task, seeds)
            end_time = time.time()
            
        elapsed = end_time - start_time
        wall_times.append(elapsed)
        speedup = wall_times[0] / elapsed
        print(f"{n_cores:<10} | {elapsed:<10.2f}s | {speedup:<10.2f}x")

    # Save results
    plt.figure(figsize=(8, 6))
    plt.plot(core_counts, wall_times, 'o-', linewidth=2)
    plt.xlabel("# Cores")
    plt.ylabel("Wall time (s)")
    plt.title("Scaling: Numba + Multiprocessing")
    plt.grid(True)
    plt.savefig(f"{OUTPUT_DIR}scaling_plot_optimized.png")
    
    final_params = np.mean(results, axis=0)
    np.save(f"{OUTPUT_DIR}best_parameters.npy", final_params)