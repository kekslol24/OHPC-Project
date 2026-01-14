import time
import numpy as np
import pandas as pd
import sys
import os

# Import your modules
import para_utils
import para_utils_optimized

# ------------------------------------------------------------------------------
# 1. LOAD REAL DATA
# ------------------------------------------------------------------------------
DATA_PATH = '/cfs/earth/scratch/rimanmi1/OHPC-Project/data/data_Team1.csv'
PARAM_FILE = 'best_hyperpara.npy' 

print(f"Loading data from: {DATA_PATH}")
if not os.path.exists(DATA_PATH):
    print(f"ERROR: Data file not found at {DATA_PATH}")
    sys.exit(1)

df = pd.read_csv(DATA_PATH)
df = df.sort_values('Time').dropna(subset=['Time', 'SN'])

# Ensure contiguous arrays for Numba performance
t_data = np.ascontiguousarray(df["Time"].values, dtype=np.float64)
y_data = np.ascontiguousarray(df['SN'].values, dtype=np.float64)

NUM_CYCLES = 10 
print(f"Data loaded: {len(t_data)} points.")

# ------------------------------------------------------------------------------
# 2. LOAD PARAMETERS (CORRECTED FOR DICTIONARY)
# ------------------------------------------------------------------------------
print(f"Loading parameters from: {PARAM_FILE}")
if not os.path.exists(PARAM_FILE):
    print(f"ERROR: {PARAM_FILE} not found in current directory.")
    sys.exit(1)

try:
    # Your .npy contains a dictionary {'T0':..., 'alpha':..., 'opt_params':...}
    # We must use allow_pickle=True to load the dictionary object
    loaded_data = np.load(PARAM_FILE, allow_pickle=True)
    
    # Extract the dictionary from the 0-d numpy array
    params_dict = loaded_data.item()
    
    # Extract the actual model parameters
    initial_params = params_dict['opt_params']
    
    # Ensure it's a float64 array
    initial_params = np.ascontiguousarray(initial_params, dtype=np.float64)
    
    print(f"Parameters loaded successfully. Shape: {initial_params.shape}")

except Exception as e:
    print(f"ERROR loading .npy file: {e}")
    sys.exit(1)

# SA Settings for the Benchmark
# We use the hyperparams from your file to be realistic, 
# though for timing purely the iteration count matters.
T0_bench = params_dict.get('T0', 100.0)
alpha_bench = params_dict.get('alpha', 0.99)
ITERATIONS = 2000  # High enough to get a very stable average time

# ------------------------------------------------------------------------------
# 3. BENCHMARK: Baseline (Standard Python)
# ------------------------------------------------------------------------------
print(f"\n--- Starting Baseline Run ({ITERATIONS} iterations) ---")
start_time = time.time()

# Run standard SA
_ = para_utils.simulated_annealing(
    NUM_CYCLES, t_data, y_data, initial_params, T0_bench, alpha_bench, max_iter=ITERATIONS
)

end_time = time.time()
duration_baseline = end_time - start_time
time_per_iter_base = duration_baseline / ITERATIONS

print(f"Baseline Total Time: {duration_baseline:.4f} s")
print(f"Baseline Time/Iter:  {time_per_iter_base:.6f} s")

# ------------------------------------------------------------------------------
# 4. BENCHMARK: Optimized (Numba)
# ------------------------------------------------------------------------------
print(f"\n--- Starting Optimized Run ({ITERATIONS} iterations) ---")

# Warmup to trigger JIT compilation
print("Compiling Numba functions (warmup)...")
para_utils_optimized.simulated_annealing_numba(
    NUM_CYCLES, t_data, y_data, initial_params, T0_bench, alpha_bench, max_iter=1
)

start_time = time.time()

# Run Numba SA
_ = para_utils_optimized.simulated_annealing_numba(
    NUM_CYCLES, t_data, y_data, initial_params, T0_bench, alpha_bench, max_iter=ITERATIONS
)

end_time = time.time()
duration_opt = end_time - start_time
time_per_iter_opt = duration_opt / ITERATIONS

print(f"Optimized Total Time: {duration_opt:.4f} s")
print(f"Optimized Time/Iter:  {time_per_iter_opt:.6f} s")

# ------------------------------------------------------------------------------
# 5. SUMMARY FOR REPORT
# ------------------------------------------------------------------------------
speedup = duration_baseline / duration_opt if duration_opt > 0 else 0
print("\n" + "="*40)
print(f"PERFORMANCE REPORT")
print("="*40)
print(f"Baseline (Python): {time_per_iter_base:.6f} s/iter")
print(f"Optimized (Numba): {time_per_iter_opt:.6f} s/iter")
print(f"Speedup Factor:    {speedup:.2f}x")
print("="*40)