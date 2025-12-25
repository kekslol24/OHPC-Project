import time
import numpy as np
import pandas as pd
import multiprocessing
import matplotlib.pyplot as plt
from solar_utils import SimulatedAnnealing, solar_cycle_model

# --- CONFIGURATION ---
DATA_FILE = "../data/data_Team1.csv"  # Check your path!
OUTPUT_DIR = "../output/"
# Use the best hyperparameters you found in Task 1 (or defaults for now)
TEMP_START = 100
COOLING_RATE = 0.995
SIGMA = 0.2
ITERATIONS = 10000 
REPEATS_PER_CORE_COUNT = 1 # How many times to repeat the timing experiment

def load_data():
    df = pd.read_csv(DATA_FILE)
    return df["Time"].values, df["SN"].values

def get_initial_params():
    # Hardcoded guesses for Cycles 15-24
    t0_guesses = [1913.6, 1923.6, 1933.8, 1944.2, 1954.3, 
                  1964.9, 1976.5, 1986.8, 1996.4, 2008.9]
    params = []
    for t0 in t0_guesses:
        params.extend([t0, 0.3, 5.0])
    return np.array(params)

# This is the function that one single core will execute
def worker_task(seed):
    # Re-load data inside worker to avoid shared memory issues in some setups
    t_data, y_data = load_data()
    p0 = get_initial_params()
    
    # Add random noise to initial condition as requested in PDF [cite: 208]
    np.random.seed(seed)
    p0_noisy = p0 + np.random.normal(0, 0.05, size=p0.shape)
    
    sa = SimulatedAnnealing(t_data, y_data, p0_noisy, 
                            TEMP_START, COOLING_RATE, SIGMA)
    best_p, _ = sa.run(ITERATIONS)
    return best_p

if __name__ == "__main__":
    t_data, y_data = load_data()
    
    # Define core counts to test for the scaling plot [cite: 291]
    # Ensure you don't ask for more cores than your Slurm job has!
    core_counts = [1, 2, 4, 8, 16, 32] 
    wall_times = []
    
    print(f"Starting Parallel Benchmark on dataset: {DATA_FILE}")
    print(f"{'Cores':<10} | {'Time (s)':<10} | {'Speedup':<10}")
    print("-" * 35)

    # We perform a fixed workload (e.g., 32 independent optimizations)
    # and see how fast we can finish it with N cores.
    total_tasks = 32 
    
    for n_cores in core_counts:
        # Create a pool of workers
        with multiprocessing.Pool(processes=n_cores) as pool:
            start_time = time.time()
            
            # Map the worker function to inputs (seeds)
            seeds = range(total_tasks)
            results = pool.map(worker_task, seeds)
            
            end_time = time.time()
            
        elapsed = end_time - start_time
        wall_times.append(elapsed)
        
        # Calculate speedup (reference is 1 core)
        speedup = wall_times[0] / elapsed
        print(f"{n_cores:<10} | {elapsed:<10.2f} | {speedup:<10.2f}")

    # --- PLOTTING RESULTS ---
    plt.figure(figsize=(8, 6))
    plt.plot(core_counts, wall_times, 'o-', linewidth=2)
    plt.xlabel("# Cores")
    plt.ylabel("Wall time (s)")
    plt.title("Parallel Scaling: Model Calibration")
    plt.grid(True)
    
    # UPDATE: Save to output directory
    plt.savefig(f"{OUTPUT_DIR}scaling_plot.png")
    print(f"\nPlot saved as {OUTPUT_DIR}scaling_plot.png")
    
    # UPDATE: Save .npy to output directory
    final_params = np.mean(results, axis=0)
    np.save(f"{OUTPUT_DIR}best_parameters.npy", final_params)
    print(f"Averaged parameters saved to {OUTPUT_DIR}best_parameters.npy")