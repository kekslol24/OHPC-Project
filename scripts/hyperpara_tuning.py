import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import multiprocessing as mp
import time

# Importiere deine Logik-Funktionen
# Stelle sicher, dass para_utils.py im selben Verzeichnis liegt
from para_utils import solar_model, mse_loss, simulated_annealing

# ------------------------------------------------------------------------------
# KONFIGURATION & DATEN
# ------------------------------------------------------------------------------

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

def get_initial_params_folie():
    params = []
    for c in CYCLES_TO_FIT:
        t0 = HATHAWAY_MINIMA.get(c, 2008.9 + (c-24)*11) 
        params.extend([t0, 0.5, 5.0]) # T0, Ts, Td
    return params

# ------------------------------------------------------------------------------
# WORKER FUNKTION
# ------------------------------------------------------------------------------

def run_optimization_task(args):
    """
    Führt EINEN Simulated Annealing Run aus.
    args: (t_data, y_data, init_params, t0_temp, alpha, iterations, task_id)
    """
    t_data_loc, y_data_loc, init_p, t0_val, alpha_val, max_iter, task_id = args
    
    start_ts = time.time()
    
    opt_params, final_loss, history = simulated_annealing(
        NUM_CYCLES,
        t_data_loc, 
        y_data_loc, 
        initial_params=init_p,
        schedule_type='exp',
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
    np.random.seed(1234)

    print(f"Initialisiere Daten und Prozesse...")
    
    df = pd.read_csv('../data/data_Team1.csv') 
    df = df.sort_values('Time').dropna(subset=['Time', 'SN'])
    t_data = df["Time"].values
    y_data = df['SN'].values
    print(f"Daten geladen: {len(t_data)} Datenpunkte.")

    # 2. Parameter Setup
    init_p_folie = get_initial_params_folie()
    
    # Szenarien für Fine-Tuning
    fine_tune_scenarios = {
        'T0_vals': [80, 100, 150, 200],      
        'alphas':  [0.99, 0.995, 0.999, 0.99995]     
    }
    
    ITERATIONS = 100000 
    
    # 3. Task-Liste erstellen
    tasks = []
    task_counter = 0
    for t0_val in fine_tune_scenarios['T0_vals']:
        for alpha_val in fine_tune_scenarios['alphas']:
            task_counter += 1
            task_args = (t_data, y_data, init_p_folie, t0_val, alpha_val, ITERATIONS, task_counter)
            tasks.append(task_args)
            
    # 4. Multiprocessing Pool starten
    num_cores = int(os.environ.get('SLURM_CPUS_PER_TASK', mp.cpu_count()))
    print(f"Starte Pool mit {num_cores} Kernen für {len(tasks)} Aufgaben...")
    print("-" * 60)
    
    total_start = time.time()
    with mp.Pool(processes=num_cores) as pool:
        results_ft_list = pool.map(run_optimization_task, tasks)
    total_duration = time.time() - total_start
    
    print(f"-" * 60)
    print(f"Alle Aufgaben beendet in {total_duration:.2f} Sekunden.")
    
    # 5. Bestes Ergebnis finden
    results_df = pd.DataFrame([{
        'T0': r['T0'],
        'alpha': r['alpha'],
        'final_loss': r['final_loss'],
        'duration': r['duration']
    } for r in results_ft_list])
    
    print("\nErgebnisse Übersicht:")
    print(results_df.sort_values('final_loss').head())
    
    best_result = min(results_ft_list, key=lambda x: x['final_loss'])
    print(f"\nBESTES Fine-Tuning Ergebnis: Loss {best_result['final_loss']:.2f}")
    
    # --------------------------------------------------------------------------
    # PLOTTING & SPEICHERN
    # --------------------------------------------------------------------------
    
    # PLOT 1: Alle Loss-Kurven mit Legende
    # Wir machen den Plot etwas breiter, damit die Legende Platz hat
    plt.figure(figsize=(14, 8))
    
    for res in results_ft_list:
        # Label erstellen: Parameter + End-Loss
        lbl = f"T0={res['T0']}, a={res['alpha']} (L={res['final_loss']:.0f})"
        plt.plot(res['history'], linewidth=1.5, alpha=0.8, label=lbl)

    plt.title("Konvergenz aller SA-Starts (Fine-Tuning)")
    plt.xlabel("Iteration")
    plt.ylabel("MSE Loss")
    plt.yscale('log')
    plt.grid(True, which="both", alpha=0.3)
    
    # Legende außerhalb des Plots platzieren (rechts oben)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0.)
    
    # Layout anpassen, damit Legende nicht abgeschnitten wird
    plt.tight_layout()
    plt.savefig('all_losses.png') 
    print("Plot gespeichert: all_losses.png")

    # PLOT 2: Beste Loss-Kurve (Einzeln)
    plt.figure(figsize=(10, 4))
    plt.plot(best_result['history'], color='darkblue', linewidth=1.5)
    plt.title(f"Konvergenz Bester Lauf (T0={best_result['T0']}, alpha={best_result['alpha']})")
    plt.xlabel("Iteration")
    plt.ylabel("MSE Loss")
    plt.yscale('log')
    plt.grid(True, which="both", alpha=0.3)
    plt.savefig('best_loss.png')
    print("Plot gespeichert: best_loss.png")

    # PLOT 3: Daten vs Initial vs Best Fit
    y_initial = solar_model(NUM_CYCLES, t_data, init_p_folie)
    y_best = solar_model(NUM_CYCLES, t_data, best_result['opt_params'])

    plt.figure(figsize=(15, 7))
    plt.plot(t_data, y_data, 'k.', markersize=2, alpha=0.3, label='Reale Daten')
    # plt.plot(t_data, y_initial, color='green', linestyle='--', linewidth=1.5, alpha=0.7, label='Initial Guess')
    plt.plot(t_data, y_best, color='red', linewidth=2, label=f'SA Optimiert (Loss: {best_result["final_loss"]:.1f})')
    
    plt.title("Ergebnis-Vergleich: Initialisierung vs. Optimierung")
    plt.xlabel("Jahr")
    plt.ylabel("Sunspot Number (SN)")
    plt.legend(loc='upper right', frameon=True, framealpha=0.9)
    plt.grid(True, alpha=0.3)
    plt.savefig('final_result_comparison.png')
    print("Plot gespeichert: final_result_comparison.png")

    # --------------------------------------------------------------------------
    # PARAMETER AUSGABE
    # --------------------------------------------------------------------------
    print("\n" + "="*60)
    print("OPTIMIERTE PARAMETER (T0, Ts, Td)")
    print("="*60)
    
    best_params_array = best_result['opt_params']
    
    for i in range(NUM_CYCLES):
        base_idx = i * 3
        p_cyc = best_params_array[base_idx : base_idx+3]
        
        # Formatierte Ausgabe
        print(f"Zyklus {START_CYCLE + i}: "
              f"T0 = {p_cyc[0]:8.2f} | "
              f"Ts = {p_cyc[1]:6.2f} | "
              f"Td = {p_cyc[2]:6.2f}")
    
    print("="*60)