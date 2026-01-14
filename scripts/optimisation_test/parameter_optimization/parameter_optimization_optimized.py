import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import multiprocessing as mp
import time

from para_utils_optimized import simulated_annealing_numba, solar_model_numba, mse_loss_numba

# ------------------------------------------------------------------------------
# SETUP & PARAMETERS
# ------------------------------------------------------------------------------

# Load best parameters from Task 1
data = np.load('best_hyperpara.npy', allow_pickle=True).item()
BEST_HYPER_TEMP = data['T0']
BEST_HYPER_ALPHA = data['alpha']
BEST_PARAMS_TASK1 = data['opt_params']
print(f"Loaded Task 1 Result: T0={BEST_HYPER_TEMP}, alpha={BEST_HYPER_ALPHA}")


START_CYCLE = 15 
NUM_CYCLES = 10
NUM_RUNS = 10       
ITERATIONS = 100000 

def add_noise(params, noise_scale_t0=0.3, noise_scale_shape=0.1):
    """
    Adds noise to start parameters to test robustness (Center of Mass).
    """
    params = np.array(params, dtype=float)
    noisy_params = params.copy()
    
    for i in range(len(params)):
        mod = i % 3
        if mod == 0: # T0 (Years)
            noise = (np.random.rand() - 0.5) * 2 * noise_scale_t0 
        else: # Ts or Td (Shape parameters)
            val = params[i]
            # Protection against negative values if noise is too large
            noise = (np.random.rand() - 0.5) * 2 * noise_scale_shape * val
            
        noisy_params[i] += noise
        
    return noisy_params

# ------------------------------------------------------------------------------
# WORKER FUNCTION (OPTIMIZED)
# ------------------------------------------------------------------------------

def run_calibration_run(args):
    """
    Runs single SA Task. Optimized for Multiprocessing & Numba.
    """
    t_data_loc, y_data_loc, init_p, run_id = args
    
    # <--- OPTIMIZATION 2: Unique Seeding
    # WICHTIG: Damit die Runs wirklich unabhängig "würfeln" (Metropolis Kriterium),
    # braucht jeder Prozess einen eigenen Seed.
    np.random.seed(1234 + run_id * 7) 
    
    # <--- OPTIMIZATION 3: Numba Warm-up
    # Ein kurzer Leerlauf, damit der Kompilierungs-Overhead nicht die Zeitmessung stört
    _ = simulated_annealing_numba(
        NUM_CYCLES, t_data_loc, y_data_loc, init_p, 
        initial_temp=100.0, cooling_param=0.8, max_iter=2
    )
    
    # Echte Berechnung
    opt_params, final_loss, _ = simulated_annealing_numba(
        NUM_CYCLES,
        t_data_loc, 
        y_data_loc, 
        initial_params=init_p,
        initial_temp=BEST_HYPER_TEMP,  
        cooling_param=BEST_HYPER_ALPHA, 
        max_iter=ITERATIONS
    )
    
    return {
        'run_id': run_id,
        'final_loss': final_loss,
        'opt_params': opt_params
    }

# ------------------------------------------------------------------------------
# MAIN BLOCK
# ------------------------------------------------------------------------------

if __name__ == "__main__":
    # Seed für die Noise-Erzeugung im Main-Prozess
    np.random.seed(1234) 
    
    print(f"Reading data...")
    df = pd.read_csv('/cfs/earth/scratch/rimanmi1/OHPC-Project/data/data_Team1.csv') 
    df = df.sort_values('Time').dropna(subset=['Time', 'SN'])
    
    # <--- OPTIMIZATION 4: Contiguous Arrays für Numba Speed
    t_data = np.ascontiguousarray(df["Time"].values, dtype=np.float64)
    y_data = np.ascontiguousarray(df['SN'].values, dtype=np.float64)
    print(f"Data loaded: {len(t_data)} points.")
    
    # 2. Noise Injection & Task Creation
    tasks = []
    print(f"Creating {NUM_RUNS} optimization runs with varying starting conditions.")
    
    for i in range(NUM_RUNS):
        # Add noise to the best parameters from Task 1
        noisy_start_params = add_noise(BEST_PARAMS_TASK1)
        # Wir übergeben die optimierten Arrays
        tasks.append((t_data, y_data, noisy_start_params, i+1))
        
    # 3. Parallel Execution
    num_cores = int(os.environ.get('SLURM_CPUS_PER_TASK', mp.cpu_count()))
    print(f"Starting pool with {num_cores} cores.")
    
    start_time = time.time()
    
    with mp.Pool(processes=num_cores) as pool:
        results_list = pool.map(run_calibration_run, tasks)
        
    end_time = time.time()
    
    print(f"-" * 60)
    print(f"Calibration finished in {end_time - start_time:.2f}s.")

    # 4. Center of Mass Calculation (Ensemble Averaging)
    all_opt_params = np.array([r['opt_params'] for r in results_list])
    losses = [r['final_loss'] for r in results_list]
    
    # Mean and Std Dev
    center_of_mass_params = np.mean(all_opt_params, axis=0)
    std_params = np.std(all_opt_params, axis=0)
    
    print("-" * 60)
    print(f"Statistics over {NUM_RUNS} Runs:")
    print(f"Min Loss:  {min(losses):.2f}")
    print(f"Max Loss:  {max(losses):.2f}")
    print(f"Mean Loss: {np.mean(losses):.2f}")
    print("-" * 60)
    
    # 5. Calculate Final Model (using Numba version for speed)
    y_fit = solar_model_numba(NUM_CYCLES, t_data, center_of_mass_params)
    final_mse = mse_loss_numba(y_data, y_fit)
    print(f"MSE of Center of Mass Model: {final_mse:.2f}")

    # 6. Plotting
    plt.figure(figsize=(14, 6))
    # s=3 ist gut, alpha=0.5 macht dichte Wolken lesbarer
    plt.scatter(t_data, y_data, s=3, color='orange', alpha=0.5, label='Sunspot Data')
    plt.plot(t_data, y_fit, color='blue', linewidth=2, label=f'Final Model (CoM) - MSE: {final_mse:.1f}')
    
    plt.title("Final Solar Cycle Fit (Task 2)")
    plt.xlabel("Year")
    plt.ylabel("Sunspot Number")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('task2_final_fit.png')
    print("Plot saved as: task2_final_fit.png")
    
    # 7. Save for Task 3
    # Speichere nur die reinen Parameterwerte (numpy array), das reicht für Task 3
    np.save('final_params.npy', center_of_mass_params) 
    print("Parameters saved as 'final_params.npy'.")
    
    print("\nFINAL PARAMETERS (Center of Mass):")
    print(f"{'Cycle':<6} | {'T0':^15} | {'Ts':^15} | {'Td':^15}")
    print("-" * 60)
    for i in range(NUM_CYCLES):
        idx = i*3
        p = center_of_mass_params[idx:idx+3]
        s = std_params[idx:idx+3]
        print(f"{START_CYCLE+i:<6} | {p[0]:7.2f} (+/-{s[0]:.2f}) | {p[1]:7.2f} (+/-{s[1]:.2f}) | {p[2]:7.2f} (+/-{s[2]:.2f})")