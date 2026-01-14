#Through our data exploration we found out that the exponential cooling schedule delivers the best results.
# Here we tune the hyperparameters for the exp cooldown.
#import libraries
import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import multiprocessing as mp
import time
from para_utils import simulated_annealing

# Constants of all of the cycle years.
HATHAWAY_MINIMA = {
    1: 1755.2, 2: 1766.5, 3: 1775.5, 4: 1784.7, 5: 1798.3,
    6: 1810.6, 7: 1823.3, 8: 1833.9, 9: 1843.5, 10: 1856.0,
    11: 1867.2, 12: 1878.9, 13: 1889.6, 14: 1901.7, 15: 1913.6,
    16: 1923.6, 17: 1933.8, 18: 1944.2, 19: 1954.3, 20: 1964.9,
    21: 1976.5, 22: 1986.75, 23: 1996.5, 24: 2008.9
}

#We are team 1, our data analysis has showed that we have the dates starting from cycle 15 for 10 cycles, meaning 15-24.
START_CYCLE = 15 
NUM_CYCLES = 10
CYCLES_TO_FIT = list(range(START_CYCLE, START_CYCLE + NUM_CYCLES))

#We have 30 Parameters we need to optimize, therefore we take the 10 initial guesses of HATHAWAY_MINIMA and add as suggested in the Final_project
#intro.pdf that we set Ts to 0.3 and Tk to 5

def get_initial_params():
    params = []
    for c in CYCLES_TO_FIT:
        t0 = HATHAWAY_MINIMA.get(c, 2008.9 + (c-24)*11) 
        params.extend([t0, 0.3, 5.0]) # T0, Ts, Td
    return params

# ------------------------------------------------------------------------------
# WORKER FUNKTION
# ------------------------------------------------------------------------------

# here we generate a func that runs one single SA task, this is useful for parallelisation.
def run_optimization_task(args):
    """
    Runs one SA task
    args: (t_data, y_data, init_params, t0_temp, alpha, iterations, task_id)
    """
    t_data_loc, y_data_loc, init_params, t0_val, alpha_val, max_iter, task_id = args
    # for time logging
    start_ts = time.time()
    
    opt_params, final_loss, history = simulated_annealing(
        NUM_CYCLES, # so it does it for 10 cycles
        t_data_loc, 
        y_data_loc, 
        initial_params=init_params,
        initial_temp=t0_val,
        cooling_param=alpha_val,
        max_iter=max_iter
    )
    
    duration = time.time() - start_ts
    
    return {
        'task_id': task_id,
        'T0': t0_val,
        'alpha': alpha_val,
        'final_loss': final_loss,
        'duration': duration,
        'opt_params': opt_params,
        'history': history
    }

# ------------------------------------------------------------------------------
# MAIN BLOCK
# ------------------------------------------------------------------------------

if __name__ == "__main__":
    np.random.seed(1234) # to recieve similar data we set a seed, if true pseudo-randomness wants to be achieved use "*" instead of a number

    print(f"Reading in data...")
    
    df = pd.read_csv('/cfs/earth/scratch/rimanmi1/OHPC-Project/data/data_Team1.csv') 
    df = df.sort_values('Time').dropna(subset=['Time', 'SN'])
    t_data = df["Time"].values
    y_data = df['SN'].values
    print(f"Data loaded: {len(t_data)} datapoints.")

    # 2. Parameter Setup
    init_params_setup = get_initial_params()
    
    # Hyperparameter combinations to test
    fine_tune_scenarios = {
        'T0_vals': [80, 100, 150, 200],      
        'alphas':  [0.99, 0.995, 0.999, 0.99995]     
    }
    
    ITERATIONS = 100000 
    
    # Create Tasks according to the combination of scenarios
    tasks = []
    task_counter = 0
    for t0_val in fine_tune_scenarios['T0_vals']:
        for alpha_val in fine_tune_scenarios['alphas']:
            task_counter += 1
            task_args = (t_data, y_data, init_params_setup, t0_val, alpha_val, ITERATIONS, task_counter)
            tasks.append(task_args)
            
    # 4. start multiprocessing pool
    num_cores = int(os.environ.get('SLURM_CPUS_PER_TASK', mp.cpu_count()))
    print(f"Starting with {num_cores} Cores for {len(tasks)} Tasks.")
    print("-" * 60)
    
    #log duration
    total_start = time.time()
    with mp.Pool(processes=num_cores) as pool:
        results_ft_list = pool.map(run_optimization_task, tasks)
    total_duration = time.time() - total_start
    
    print(f"-" * 60)
    print(f"All tasks processed in {total_duration:.2f}s.")
    
    # 5. find best result
    results_df = pd.DataFrame([{
        'T0': r['T0'],
        'alpha': r['alpha'],
        'final_loss': r['final_loss'],
        'duration': r['duration']
    } for r in results_ft_list])
    
    print("\nResult display:")
    print(results_df.sort_values('final_loss').head())
    
    best_result = min(results_ft_list, key=lambda x: x['final_loss'])
    print(f"\nBest fine-tune result: Loss {best_result['final_loss']:.2f}")
    
    # --------------------------------------------------------------------------
    # PLOT & Save
    # --------------------------------------------------------------------------
    
    # PLOT 1: All loss-curves 
    plt.figure(figsize=(14, 8))
    
    for res in results_ft_list:
        # Labels: Parameter + End-Loss
        lbl = f"T0={res['T0']}, a={res['alpha']} (L={res['final_loss']:.0f})"
        plt.plot(res['history'], linewidth=1.5, alpha=0.8, label=lbl)

    plt.title("All MSE Losses")
    plt.xlabel("Iteration")
    plt.ylabel("MSE Loss")
    plt.yscale('log')
    # plt.grid(True, which="both", alpha=0.3)
    
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0.)
    
    plt.tight_layout()
    plt.savefig('all_losses.png') 
    print("Plot gespeichert: all_losses.png")

    # PLOT 2: Best Loss-curve
    plt.figure(figsize=(10, 4))
    plt.plot(best_result['history'], color='darkblue', linewidth=1.5)
    plt.title(f"Konvergenz Bester Lauf (T0={best_result['T0']}, alpha={best_result['alpha']})")
    plt.xlabel("Iteration")
    plt.ylabel("MSE Loss")
    plt.yscale('log')
    # plt.grid(True, which="both", alpha=0.3)
    plt.savefig('best_loss.png')
    print("Plot gespeichert: best_loss.png")

    # --------------------------------------------------------------------------
    # Print PARAMS
    # --------------------------------------------------------------------------
    print("\n" + "="*60)
    print("Optimized Params (T0, Ts, Td)")
    print("="*60)
    
    best_params_array = best_result['opt_params']
    
    for i in range(NUM_CYCLES):
        base_idx = i * 3
        p_cyc = best_params_array[base_idx : base_idx+3]
        
        # Format output for better readability
        print(f"Zyklus {START_CYCLE + i}: "
              f"T0 = {p_cyc[0]:8.2f} | "
              f"Ts = {p_cyc[1]:6.2f} | "
              f"Td = {p_cyc[2]:6.2f}")
    print("="*60)


    # --------------------------------------------------------------------------
    # Save
    # --------------------------------------------------------------------------
    # Because we want to extract the best parameter combination and add some noise in Task 2,
    # we save the output as an array
    save_data = {
        'T0': best_result['T0'],       # Best Hyperparameter T0
        'alpha': best_result['alpha'], # Best Hyperparameter alpha
        'opt_params': best_result['opt_params'] # The 30 Parameters for Task 2
    }

    # save as .npy file
    np.save("best_hyperpara.npy", save_data)