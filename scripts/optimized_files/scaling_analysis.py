import time
import numpy as np
import pandas as pd
import multiprocessing as mp
import matplotlib.pyplot as plt
import os

# Import the exact same engine for Task 2
from para_utils_optimized import simulated_annealing_numba 


# SETUP
NUM_CALIBRATION_RUNS = 32  
ITERATIONS = 10000        

# Load Data 
DATA_PATH = '../../data/data_Team1.csv' 
try:
    df = pd.read_csv(DATA_PATH)
    df = df.sort_values('Time').dropna(subset=['Time', 'SN'])
    t_data = np.ascontiguousarray(df["Time"].values, dtype=np.float64)
    y_data = np.ascontiguousarray(df['SN'].values, dtype=np.float64)
except Exception as e:
    print(f"Error loading data: {e}")
    exit(1)

try:
    data = np.load('best_hyperpara.npy', allow_pickle=True).item()
    BEST_HYPER_TEMP = data['T0']
    BEST_HYPER_ALPHA = data['alpha']
    BEST_PARAMS_TASK1 = data['opt_params']
    print(f"Loaded Hyperparams: T0={BEST_HYPER_TEMP}, Alpha={BEST_HYPER_ALPHA}")
except:
    print("Warning: 'best_hyperpara.npy' not found. Using dummy defaults.")
    BEST_HYPER_TEMP = 100.0
    BEST_HYPER_ALPHA = 0.99
    BEST_PARAMS_TASK1 = np.ones(30) # Dummy


# HELPER: NOISE INJECTION 
def add_noise(params, noise_scale_t0=0.3, noise_scale_shape=0.1):
    params = np.array(params, dtype=float)
    noisy_params = params.copy()
    for i in range(len(params)):
        if i % 3 == 0: # T0
            noise = (np.random.rand() - 0.5) * 2 * noise_scale_t0 
        else: # Ts or Td
            val = params[i]
            noise = (np.random.rand() - 0.5) * 2 * noise_scale_shape * val
        noisy_params[i] += noise
    return noisy_params

# WORKER FUNCTION (Real Calibration Run)
def calibration_worker(args):
    """
    Runs a single calibration instance (Task 2 logic).
    """
    run_id, start_params = args
    
    # Unique seed so every run is scientifically distinct
    np.random.seed(run_id + 9999)
    
    # Warmup Numba (don't count this in timing)
    _ = simulated_annealing_numba(
        10, t_data, y_data, start_params, 100.0, 0.8, 2
    )
    
    # The actual work
    _, _, _ = simulated_annealing_numba(
        10, 
        t_data, 
        y_data, 
        start_params, 
        BEST_HYPER_TEMP, 
        BEST_HYPER_ALPHA, 
        ITERATIONS
    )
    return True


# MAIN SCALING LOOP
if __name__ == "__main__":
    
    # We test these core counts
    core_counts = [1, 2, 4, 8, 16, 32]
    wall_times = []
    
    print("=" * 60)
    print(f"STARTING SCALING ANALYSIS (Task 2 Logic)")
    print(f"Total Calibration Runs per Test: {NUM_CALIBRATION_RUNS}")
    print(f"Iterations per Run: {ITERATIONS}")
    print("=" * 60)
    

    tasks = []
    np.random.seed(42) # Fixed seed for reproducibility of start conditions
    for i in range(NUM_CALIBRATION_RUNS):
        noisy_p = add_noise(BEST_PARAMS_TASK1)
        tasks.append((i, noisy_p))
        
    # The Loop
    for n_cores in core_counts:
        print(f"Running on {n_cores} cores...", end=" ", flush=True)
        
        start_time = time.time()
        
        # This is the exact parallelization technique from Task 2
        with mp.Pool(processes=n_cores) as pool:
            pool.map(calibration_worker, tasks)
            
        duration = time.time() - start_time
        wall_times.append(duration)
        print(f"Done. Wall Time: {duration:.2f}s")

    # PLOTTING
    print("-" * 60)
    print("Generating Plot...")
    
    plt.figure(figsize=(10, 6))
    
    # Measured Data
    plt.plot(core_counts, wall_times, 'o-', linewidth=2, color='blue', label='Measured Wall Time')
    
    ideal_curve = [wall_times[0] / n for n in core_counts]
    plt.plot(core_counts, ideal_curve, '--', color='gray', alpha=0.7, label='Ideal Scaling (1/N)')

    plt.title(f"Model Calibration Scaling (Runs={NUM_CALIBRATION_RUNS})")
    plt.xlabel("Number of Cores")
    plt.ylabel("Wall Time [s]")
    plt.xticks(core_counts)
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    plt.savefig('scaling_plot.png')
    print("Saved 'scaling_plot.png'")
    
    # Save raw data CSV
    pd.DataFrame({'Cores': core_counts, 'Time': wall_times}).to_csv('scaling_data.csv', index=False)