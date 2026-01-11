import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import multiprocessing as mp
import time

# Importiere deine Numba-Funktion
# (Stelle sicher, dass para_utils_optimized.py im gleichen Ordner liegt)
from para_utils_optimized import simulated_annealing_numba

# --- KONSTANTEN & SETUP (Wie gehabt) ---
HATHAWAY_MINIMA = {
    1: 1755.2, 2: 1766.5, 3: 1775.5, 4: 1784.7, 5: 1798.3,
    6: 1810.6, 7: 1823.3, 8: 1833.9, 9: 1843.5, 10: 1856.0,
    11: 1867.2, 12: 1878.9, 13: 1889.6, 14: 1901.7, 15: 1913.6,
    16: 1923.6, 17: 1933.8, 18: 1944.2, 19: 1954.3, 20: 1964.9,
    21: 1976.5, 22: 1986.75, 23: 1996.5, 24: 2008.9
}
START_CYCLE = 15 
NUM_CYCLES = 10
CYCLES_TO_FIT = list(range(START_CYCLE, START_CYCLE + NUM_CYCLES))

def get_initial_params():
    params = []
    for c in CYCLES_TO_FIT:
        t0 = HATHAWAY_MINIMA.get(c, 2008.9 + (c-24)*11) 
        params.extend([t0, 0.3, 5.0]) 
    return np.array(params, dtype=np.float64) # <--- Direkt als NumPy Array für Numba

# ------------------------------------------------------------------------------
# WORKER FUNKTION (OPTIMIERT)
# ------------------------------------------------------------------------------

def run_optimization_task(args):
    """
    Runs one SA task
    """
    t_data_loc, y_data_loc, init_params, t0_val, alpha_val, max_iter, task_id = args
    
    # 1. SEEDING OPTIMIZATION
    # Jeder Prozess braucht einen eigenen Seed, sonst machen alle das Gleiche!
    process_seed = 1234 + task_id
    np.random.seed(process_seed)
    
    # 2. WARM-UP (JIT COMPILATION)
    # Wir rufen die Funktion einmal kurz auf, damit Numba kompiliert.
    # Das darf NICHT in die Zeitmessung eingehen.
    _ = simulated_annealing_numba(
        NUM_CYCLES, t_data_loc, y_data_loc, init_params, 
        initial_temp=100.0, cooling_param=0.8, max_iter=2
    )
    
    # Jetzt erst die echte Messung
    start_ts = time.time()
    
    opt_params, final_loss, history = simulated_annealing_numba(
        NUM_CYCLES, 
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
        'history': history # Achtung: Das ist ein numpy array
    }

# ------------------------------------------------------------------------------
# MAIN BLOCK
# ------------------------------------------------------------------------------

if __name__ == "__main__":
    # Hinweis: Dieser Seed gilt nur für den Main-Process (Task-Erstellung)
    np.random.seed(1234) 

    print(f"Reading in data...")
    # Pfad ggf. anpassen
    df = pd.read_csv('../../data/data_Team1.csv') 
    df = df.sort_values('Time').dropna(subset=['Time', 'SN'])
    
    # <--- Optimization: Contiguous Arrays erzwingen (mag Numba lieber)
    t_data = np.ascontiguousarray(df["Time"].values, dtype=np.float64)
    y_data = np.ascontiguousarray(df['SN'].values, dtype=np.float64)
    
    print(f"Data loaded: {len(t_data)} datapoints.")

    init_params_setup = get_initial_params()
    
    # Hyperparameter settings
    fine_tune_scenarios = {
        'T0_vals': [80, 100, 150, 200],      
        'alphas':  [0.99, 0.995, 0.999, 0.99995]     
    }
    
    ITERATIONS = 100000 
    
    tasks = []
    task_counter = 0
    for t0_val in fine_tune_scenarios['T0_vals']:
        for alpha_val in fine_tune_scenarios['alphas']:
            task_counter += 1
            # Wir übergeben die Daten. Da "fork" (unter Linux) Copy-on-Write nutzt, 
            # ist das speicherschonend, solange wir die Daten im Worker nicht ändern.
            task_args = (t_data, y_data, init_params_setup, t0_val, alpha_val, ITERATIONS, task_counter)
            tasks.append(task_args)
            
    num_cores = int(os.environ.get('SLURM_CPUS_PER_TASK', mp.cpu_count()))
    print(f"Starting with {num_cores} Cores for {len(tasks)} Tasks.")
    print("-" * 60)
    
    total_start = time.time()
    
    # Multiprocessing Pool
    with mp.Pool(processes=num_cores) as pool:
        results_ft_list = pool.map(run_optimization_task, tasks)
        
    total_duration = time.time() - total_start
    
    print(f"-" * 60)
    print(f"All tasks processed in {total_duration:.2f}s.")
    
    # Analyse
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
    # PLOTTING OPTIMIZATION
    # --------------------------------------------------------------------------
    
    # PLOT 1: All loss-curves 
    plt.figure(figsize=(14, 8))
    
    for res in results_ft_list:
        lbl = f"T0={res['T0']}, a={res['alpha']} (L={res['final_loss']:.0f})"
        
        # <--- OPTIMIZATION: Downsampling
        # Wir plotten nur jeden 100. Wert. 
        # Bei 100k Iterationen sind das immer noch 1000 Punkte pro Linie (genug fürs Auge).
        # Spart Speicher und macht plt.savefig() viel schneller.
        history_downsampled = res['history'][::100]
        x_axis = np.arange(0, len(res['history']), 100)
        
        plt.plot(x_axis, history_downsampled, linewidth=1.5, alpha=0.8, label=lbl)

    plt.title("All MSE Losses (Downsampled)")
    plt.xlabel("Iteration")
    plt.ylabel("MSE Loss")
    plt.yscale('log')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0.)
    plt.tight_layout()
    plt.savefig('all_losses.png') 
    print("Plot gespeichert: all_losses.png")

    # PLOT 2: Best Loss-curve
    plt.figure(figsize=(10, 4))
    # Auch hier downsampling
    plt.plot(best_result['history'][::50], color='darkblue', linewidth=1.5)
    plt.title(f"Konvergenz Bester Lauf (T0={best_result['T0']}, alpha={best_result['alpha']})")
    plt.xlabel("Iteration (x50)")
    plt.ylabel("MSE Loss")
    plt.yscale('log')
    plt.savefig('best_loss.png')
    print("Plot gespeichert: best_loss.png")

    # --------------------------------------------------------------------------
    # Output & Save
    # --------------------------------------------------------------------------
    print("\n" + "="*60)
    print("Optimized Params (T0, Ts, Td)")
    print("="*60)
    
    best_params_array = best_result['opt_params']
    
    for i in range(NUM_CYCLES):
        base_idx = i * 3
        p_cyc = best_params_array[base_idx : base_idx+3]
        print(f"Zyklus {START_CYCLE + i}: "
              f"T0 = {p_cyc[0]:8.2f} | "
              f"Ts = {p_cyc[1]:6.2f} | "
              f"Td = {p_cyc[2]:6.2f}")
    print("="*60)

    save_data = {
        'T0': best_result['T0'],       
        'alpha': best_result['alpha'], 
        'opt_params': best_result['opt_params'] 
    }
    np.save("best_hyperpara.npy", save_data)