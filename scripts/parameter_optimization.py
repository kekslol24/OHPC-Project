import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import multiprocessing as mp
import time

# ------------------------------------------------------------------------------
# IMPORT DEINER FUNKTIONEN
# ------------------------------------------------------------------------------
# Stelle sicher, dass deine Funktionen (solar_model, mse_loss, simulated_annealing)
# in der Datei 'para_utils.py' im gleichen Ordner gespeichert sind.
from para_utils import solar_model, mse_loss, simulated_annealing

# ------------------------------------------------------------------------------
# KONFIGURATION & WERTE AUS TASK 1
# ------------------------------------------------------------------------------

# Deine besten Hyperparameter aus Task 1 (laut deinem Log)
BEST_HYPER_TEMP = 80.0       # T0 (Initial Temp)
BEST_HYPER_ALPHA = 0.99995   # Alpha

# Deine optimierten Parameter aus Task 1 (aus deinem Log kopiert)
# Diese dienen als "Center" für die Variationen (Noise Injection)
BEST_PARAMS_TASK1 = [
    # Zyklus 15
    1913.51, 2.12, 4.24,
    # Zyklus 16
    1923.13, 2.38, 4.48,
    # Zyklus 17
    1933.84, 1.94, 4.39,
    # Zyklus 18
    1943.99, 1.76, 4.27,
    # Zyklus 19
    1954.31, 1.40, 3.89,
    # Zyklus 20
    1964.00, 2.61, 5.38,
    # Zyklus 21
    1976.29, 1.65, 4.17,
    # Zyklus 22
    1986.43, 1.62, 3.98,
    # Zyklus 23
    1996.22, 2.15, 4.75,
    # Zyklus 24
    2008.90, 2.70, 4.50
]

START_CYCLE = 15 
NUM_CYCLES = 10
NUM_RUNS = 10       # Anzahl der unabhängigen Läufe (Task Requirement)
ITERATIONS = 100000 # Gleiche Iterationszahl wie in Task 1

def add_noise(params, noise_scale_t0=0.3, noise_scale_shape=0.1):
    """
    Fügt Rauschen zu den Startparametern hinzu.
    T0 (Jahre) bekommt absolutes Rauschen, Ts/Td (Form) relatives Rauschen.
    """
    params = np.array(params, dtype=float)
    noisy_params = params.copy()
    
    for i in range(len(params)):
        mod = i % 3
        if mod == 0: # T0 (Zeitpunkt)
            # Rauschen: +/- zufällig bis zu 0.3 Jahre (ca. 4 Monate)
            noise = (np.random.rand() - 0.5) * 2 * noise_scale_t0 
        else: # Ts oder Td (Formparameter)
            # Rauschen: +/- 10% des Wertes
            val = params[i]
            noise = (np.random.rand() - 0.5) * 2 * noise_scale_shape * val
            
        noisy_params[i] += noise
        
    return noisy_params.tolist()

# ------------------------------------------------------------------------------
# WORKER FUNKTION (Angepasst an deine Signaturen)
# ------------------------------------------------------------------------------

def run_calibration_run(args):
    """
    Führt EINEN Calibration Run durch.
    """
    t_data_loc, y_data_loc, init_p, run_id = args
    
    # Aufruf deiner simulated_annealing Funktion
    # Signatur: (NUM_CYCLES, t_data, y_data, initial_params, schedule_type, initial_temp, cooling_param, max_iter)
    opt_params, final_loss, _ = simulated_annealing(
        NUM_CYCLES,
        t_data_loc, 
        y_data_loc, 
        initial_params=init_p,
        schedule_type='exp',         # Fixiert auf 'exp'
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
    np.random.seed(1234) 
    

    df = pd.read_csv('../data/data_Team1.csv') 

    df = df.sort_values('Time').dropna(subset=['Time', 'SN'])
    t_data = df["Time"].values
    y_data = df['SN'].values
    print(f"Daten geladen: {len(t_data)} Punkte.")
    
    # 2. Tasks erstellen (Noise Injection)
    tasks = []
    print(f"Erstelle {NUM_RUNS} Optimierungs-Läufe mit variierten Startbedingungen...")
    
    for i in range(NUM_RUNS):
        # Wir nehmen das beste Ergebnis aus Task 1 und verrauschen es leicht
        noisy_start_params = add_noise(BEST_PARAMS_TASK1)
        tasks.append((t_data, y_data, noisy_start_params, i+1))
        
    # 3. Parallelisierung
    num_cores = int(os.environ.get('SLURM_CPUS_PER_TASK', mp.cpu_count()))
    print(f"Starte Pool mit {num_cores} Kernen...")
    
    start_time = time.time()
    with mp.Pool(processes=num_cores) as pool:
        results_list = pool.map(run_calibration_run, tasks)
    end_time = time.time()
    
    print(f"-" * 60)
    print(f"Calibration fertig in {end_time - start_time:.2f} Sekunden.")

    # 4. Center of Mass Berechnung
    all_opt_params = np.array([r['opt_params'] for r in results_list])
    losses = [r['final_loss'] for r in results_list]
    
    # Mittelwert (Center of Mass)
    center_of_mass_params = np.mean(all_opt_params, axis=0)
    std_params = np.std(all_opt_params, axis=0)
    
    print("-" * 60)
    print(f"Statistik (über {NUM_RUNS} Runs):")
    print(f"Min Loss:  {min(losses):.2f}")
    print(f"Max Loss:  {max(losses):.2f}")
    print(f"Mean Loss: {np.mean(losses):.2f}")
    print("-" * 60)
    
    # 5. Finales Modell berechnen
    # Aufruf deiner solar_model Funktion mit NUM_CYCLES
    y_fit = solar_model(NUM_CYCLES, t_data, center_of_mass_params)
    
    # Aufruf deiner mse_loss Funktion mit NUM_CYCLES zur Kontrolle
    final_mse = mse_loss(NUM_CYCLES, center_of_mass_params, t_data, y_data)
    print(f"MSE des gemittelten Modells (Center of Mass): {final_mse:.2f}")

    # 6. Plotting
    plt.figure(figsize=(14, 6))
    plt.scatter(t_data, y_data, s=3, color='orange', alpha=0.5, label='Sunspot Data')
    plt.plot(t_data, y_fit, color='blue', linewidth=2, label=f'Final Model (CoM) - MSE: {final_mse:.1f}')
    
    plt.title("Final Solar Cycle Fit (Task 2: Calibration)")
    plt.xlabel("Year")
    plt.ylabel("Sunspot Number")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('task2_final_fit.png')
    print("Plot gespeichert: task2_final_fit.png")
    
    # 7. Speichern für Task 3
    np.save('final_params.npy', center_of_mass_params)
    print("Parameter gespeichert als 'final_params.npy'.")
    
    print("\nFINAL PARAMETERS (Center of Mass):")
    for i in range(NUM_CYCLES):
        idx = i*3
        p = center_of_mass_params[idx:idx+3]
        s = std_params[idx:idx+3]
        print(f"Cycle {START_CYCLE+i}: T0={p[0]:.2f}(±{s[0]:.2f}), Ts={p[1]:.2f}(±{s[1]:.2f}), Td={p[2]:.2f}(±{s[2]:.2f})")