# import libraries
import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import multiprocessing as mp
import time
from para_utils import solar_model, mse_loss, simulated_annealing

# ------------------------------------------------------------------------------
# Read in of parameters from saved file from Task 1.
# ------------------------------------------------------------------------------

# In Task 2:
data = np.load('best_hyperpara.npy', allow_pickle=True).item()

# Create constants for values:
BEST_HYPER_TEMP = data['T0']
BEST_HYPER_ALPHA = data['alpha']
BEST_PARAMS_TASK1 = data['opt_params']

print(f"Loaded: T0={BEST_HYPER_TEMP}, alpha={BEST_HYPER_ALPHA}")

START_CYCLE = 15 
NUM_CYCLES = 10
NUM_RUNS = 10       # As suggested in the project instruction we do it 10 times
ITERATIONS = 100000 # same iteration number as in task 1

def add_noise(params, noise_scale_t0=0.3, noise_scale_shape=0.1):
    """
    Adds noise to start parameters
    T0 recieves constant noise, Ts/Td  recieve dynamic noise.
    """
    params = np.array(params, dtype=float)
    noisy_params = params.copy()
    
    for i in range(len(params)):
        mod = i % 3
        if mod == 0: # T0
            # Noise: +/- random up to 0.3 years
            noise = (np.random.rand() - 0.5) * 2 * noise_scale_t0 
        else: # Ts or Td 
            # Rnoise: +/- 10% of value
            val = params[i]
            noise = (np.random.rand() - 0.5) * 2 * noise_scale_shape * val
            
        noisy_params[i] += noise
        
    return noisy_params.tolist()

# ------------------------------------------------------------------------------
# Worker Func
# ------------------------------------------------------------------------------

def run_calibration_run(args):
    """
    Runs single SA Task. As mentioned in hyperpara_tuning.py -> good for parallelization
    """
    t_data_loc, y_data_loc, init_p, run_id = args
    
    opt_params, final_loss, _ = simulated_annealing(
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
    np.random.seed(1234) # to recieve similar data we set a seed, if true pseudo-randomness wants to be achieved use "*" instead of a number
    
    df = pd.read_csv('/cfs/earth/scratch/rimanmi1/OHPC-Project/data/data_Team1.csv') 

    df = df.sort_values('Time').dropna(subset=['Time', 'SN'])
    t_data = df["Time"].values
    y_data = df['SN'].values
    print(f"Data loaded: {len(t_data)}points.")
    
    # 2. Noise Injection
    tasks = []
    print(f"Creating {NUM_RUNS} optimization runs with varying starting conditions.")
    
    for i in range(NUM_RUNS):
        # Take best result from task 1 and add noise
        noisy_start_params = add_noise(BEST_PARAMS_TASK1)
        tasks.append((t_data, y_data, noisy_start_params, i+1))
        
    # 3. Parallelization
    num_cores = int(os.environ.get('SLURM_CPUS_PER_TASK', mp.cpu_count()))
    print(f"Starting pool with {num_cores} cores.")
    
    start_time = time.time()
    with mp.Pool(processes=num_cores) as pool:
        results_list = pool.map(run_calibration_run, tasks)
    end_time = time.time()
    
    print(f"-" * 60)
    print(f"Calibration finished in {end_time - start_time:.2f}s.")

    # 4. Center of Mass calc.
    all_opt_params = np.array([r['opt_params'] for r in results_list])
    losses = [r['final_loss'] for r in results_list]
    
    # Center of Mass
    center_of_mass_params = np.mean(all_opt_params, axis=0)
    std_params = np.std(all_opt_params, axis=0)
    
    print("-" * 60)
    print(f"Statistics of (over {NUM_RUNS} Runs):")
    print(f"Min Loss:  {min(losses):.2f}")
    print(f"Max Loss:  {max(losses):.2f}")
    print(f"Mean Loss: {np.mean(losses):.2f}")
    print("-" * 60)
    
    # 5. Final model calc with solar_model and mse_loss

    y_fit = solar_model(NUM_CYCLES, t_data, center_of_mass_params)
    final_mse = mse_loss(y_data, y_fit)
    print(f"MSE of mean model (Center of Mass): {final_mse:.2f}")

    # 6. Plotting
    plt.figure(figsize=(14, 6))
    plt.scatter(t_data, y_data, s=3, color='orange', alpha=0.5, label='Sunspot Data')
    plt.plot(t_data, y_fit, color='blue', linewidth=2, label=f'Final Model (CoM) - MSE: {final_mse:.1f}')
    
    plt.title("Final Solar Cycle Fit")
    plt.xlabel("Year")
    plt.ylabel("Sunspot Number")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('task2_final_fit.png')
    print("Plot saved as: task2_final_fit.png")
    
    # 7. Speichern für Task 3
    np.save('final_params.npy', center_of_mass_params) ## Save the final output for linear regression, for comparison of the slope to the literature (~0.02)
    print("Parameters saved as 'final_params.npy'.")
    
    print("\nFINAL PARAMETERS (Center of Mass):")
    for i in range(NUM_CYCLES):
        idx = i*3
        p = center_of_mass_params[idx:idx+3]
        s = std_params[idx:idx+3]
        print(f"Cycle {START_CYCLE+i}: T0={p[0]:.2f}(±{s[0]:.2f}), Ts={p[1]:.2f}(±{s[1]:.2f}), Td={p[2]:.2f}(±{s[2]:.2f})")