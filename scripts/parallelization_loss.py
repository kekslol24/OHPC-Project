import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import multiprocessing as mp
# Stellen Sie sicher, dass diese Funktionen in Ihrer para_utils.py vorhanden sind
from para_utils import solar_cycle, mse_loss, simulated_annealing_exp_dec

# 1. Daten laden
# Pfad an Ihre Umgebung anpassen
df = pd.read_csv("../data/data_Team1.csv")

def objective_func(params, time_data, sn_data):
    """Zielfunktion mit physikalischen Schranken."""
    # Penalty: Ts und Td müssen positiv sein
    if np.any(params[1::3] <= 0) or np.any(params[2::3] <= 0):
        return 1e10
    
    T0_list = params[0::3]
    Ts_list = params[1::3]
    Td_list = params[2::3]
    
    y_pred = solar_cycle(time_data, T0_list, Ts_list, Td_list)
    return mse_loss(sn_data, y_pred)

def run_single_sa_task(args):
    """Worker-Funktion für den HPC-Einsatz."""
    s, tf, gamma, initial_params, initial_loss, n_iter, burn_in = args
    time_data = df["Time"].values
    sn_data = df["SN"].values
    
    def local_objective(p):
        return objective_func(p, time_data, sn_data)

    # Vektorbasiertes Sigma: T0, Ts und Td brauchen unterschiedliche Skalen
    n_params = len(initial_params)
    sigma_vec = np.zeros(n_params)
    sigma_vec[0::3] = s * 0.5   # T0: Jahre (eher kleine Sprünge)
    sigma_vec[1::3] = s * 10.0  # Ts: Amplitude (darf gross springen)
    sigma_vec[2::3] = s * 0.5   # Td: Formfaktor
    
    current_T0_temp = initial_loss * tf
    
    # SA Modell ausführen
    v_matrix = simulated_annealing_exp_dec(
        initial_params, current_T0_temp, sigma_vec, gamma, local_objective, 
        n_iter=int(n_iter), burn_in=int(burn_in)
    )
    
    # Besten Punkt aus diesem Lauf finden
    curve = np.apply_along_axis(local_objective, 1, v_matrix)
    best_idx = np.argmin(curve)
    
    return {
        "sigma": s,
        "tf": tf,
        "gamma": gamma,
        "final_loss": curve[best_idx],
        "best_params": v_matrix[best_idx]
    }

if __name__ == "__main__":
    # --- Initialisierung ---
    t0_guesses = [1913.6, 1923.6, 1933.8, 1944.2, 1954.3, 1964.9, 1976.5, 1986.8, 1996.4, 2008.9]
    
    # Startwerte mit höherem Ts (50 statt 0.3) für bessere Konvergenz
    initial_params = []
    for t0 in t0_guesses:
        initial_params.extend([t0, 0.3, 5.0])
    initial_params = np.array(initial_params)

    # Initialen Guess berechnen für den Plot
    y_init = solar_cycle(df["Time"], initial_params[0::3], initial_params[1::3], initial_params[2::3])

 # Grosse Sprünge und viel "Hitze" am Anfang
    sigmas = [1.0, 2.0, 5.0]              # Grosse Sprünge, um Täler zu überspringen
    t0_factors = [0.5, 1.0, 2.0, 5.0]     # Hohe Energie erlaubt schlechte Schritte
    gammas = [0.999, 0.9995, 0.9998]      # Schnellere Abkühlung zum Scannen
    n_iter = 50000
    burn_in = 10000
    
    tasks = [(s, tf, g, initial_params, 10000, n_iter, burn_in) 
             for s in sigmas for tf in t0_factors for g in gammas]
            
    print(f"Starte {len(tasks)} SA-Läufe...")
    with mp.Pool(processes=mp.cpu_count()) as pool:
        all_results = pool.map(run_single_sa_task, tasks)
    
    # --- Auswertung & Plotting ---
    best_run = min(all_results, key=lambda x: x["final_loss"])
    opt_p = best_run['best_params']
    y_opt = solar_cycle(df["Time"], opt_p[0::3], opt_p[1::3], opt_p[2::3])

    plt.figure(figsize=(15, 8))
    
    # 1. Reale Daten
    plt.plot(df["Time"], df["SN"], label="Reale Daten ($SN$)", color='black', alpha=0.2, linewidth=1)
    
    # 2. Initial Guess
    plt.plot(df["Time"], y_init, label="Initial Guess (MSE: ~4000+)", color='red', linestyle='--', alpha=0.7)
    
    # 3. Optimiertes Modell
    plt.plot(df["Time"], y_opt, label=f"SA Optimiert (MSE: {best_run['final_loss']:.2f})", color='blue', linewidth=2)

    plt.title(f"Solar Cycle Fit: Vergleich Initial vs. Optimiert (HPC-Lauf)")
    plt.xlabel("Jahr")
    plt.ylabel("Sonnenfleckenzahl")
    plt.legend(loc='upper right')
    plt.grid(True, which='both', linestyle=':', alpha=0.5)
    
    # Speichern des Plots
    plt.savefig("final_sa_comparison_plot.png", dpi=300)
    print(f"Bester Loss erreicht: {best_run['final_loss']:.2f}")
    
    # Parameter für die Korrelationsanalyse (Penza et al.) speichern
    np.save("optimized_params_best.npy", opt_p)