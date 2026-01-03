import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from para_utils import solar_cycle, mse_loss, simulated_annealing_lin_dec, simulated_annealing_log_dec, simulated_annealing_exp_dec
import multiprocessing as mp

df = pd.read_csv("../data/data_Team1.csv")
df = df.copy()


def objective_func(params):
    # Parameter aus dem 30er-Array extrahieren
    T0_list = params[0::3]
    Ts_list = params[1::3]
    Td_list = params[2::3]
    
    # Vorhersage berechnen
    y_pred = solar_cycle(df["Time"], T0_list, Ts_list, Td_list)
    
    # Fehler berechnen
    return mse_loss(df["SN"], y_pred)

def run_single_sa_task(args):
    """ Worker-Funktion für einen einzelnen SA-Lauf. """
    s, tf, initial_params, initial_loss, n_iter, burn_in = args
    
    # Hyperparameter berechnen
    current_T0 = initial_loss * tf
    
    # SA Modell ausführen

    v_matrix = simulated_annealing_exp_dec(
        initial_params, current_T0, s, objective_func, 
        n_iter=int(n_iter), burn_in=int(burn_in)
    )
    
    # Loss-Kurve berechnen
    curve = np.apply_along_axis(objective_func, 1, v_matrix)
    final_loss = curve[-1]
    
    return {
        "sigma": s,
        "tf": tf,
        "curve": curve,
        "final_loss": final_loss,
        "best_params": v_matrix[np.argmin(curve)] # Parameter mit dem absolut tiefsten Loss
    }



t0_guesses = [
    1913.6,  # Cycle 15
    1923.6,  # Cycle 16
    1933.8,  # Cycle 17
    1944.2,  # Cycle 18
    1954.3,  # Cycle 19
    1964.9,  # Cycle 20
    1976.5,  # Cycle 21
    1986.8,  # Cycle 22 (Sep 1986)
    1996.4,  # Cycle 23 (May 1996)
    2008.9   # Cycle 24 (Dec 2008)
]

initial_params = []
for t0 in t0_guesses:
    initial_params.append(t0)   # T0
    initial_params.append(0.3)  # Ts (Start small, ~0.3)
    initial_params.append(5.0)  # Td (Start large, ~5.0)

initial_params = np.array(initial_params)
print("Initial Params shape:", initial_params.shape)

time_col = df["Time"]
sn_col = df["SN"]

# Aufteilen der 30 Parameter in die 3 logischen Gruppen
t0_list = initial_params[0::3]
ts_list = initial_params[1::3]
td_list = initial_params[2::3]


initial_loss = objective_func(initial_params)

plt.figure(figsize=(12, 7))

if __name__ == "__main__":
    # Erweitertes Gitter für mehr Kombinationen
    # sigmas = [0.1, 0.5, 1.0, 1.5, 2.0, 3.0]
    sigmas = [0.5, 1.0, 2.0]
    # t0_factors = [0.01, 0.1, 0.3, 0.5, 0.8, 1.0]
    t0_factors = [0.1, 0.5, 1.0]
    
    gamma = []

    n_iter = 30000  # Höhere Iterationszahl für bessere Konvergenz
    burn_in = 3000
    
    tasks = []
    for s in sigmas:
        for tf in t0_factors:
            tasks.append((s, tf, initial_params, initial_loss, n_iter, burn_in))
            
    print(f"Starte {len(tasks)} Kombinationen auf dem HPC...")
    
    # Multiprocessing Pool
    num_cores = min(len(tasks), mp.cpu_count())
    with mp.Pool(processes=num_cores) as pool:
        all_results = pool.map(run_single_sa_task, tasks)
    
    # --- Auswertung ---
    
    # Den absolut besten Lauf finden (niedrigster final_loss)
    best_run = min(all_results, key=lambda x: x["final_loss"])
    
    print("\n" + "="*30)
    print("BESTE KOMBINATION GEFUNDEN:")
    print(f"Sigma: {best_run['sigma']}")
    print(f"T0-Faktor: {best_run['tf']}")
    print(f"Niedrigster MSE Loss: {best_run['final_loss']:.4f}")
    print("="*30 + "\n")

    # --- Plotting ---
    plt.figure(figsize=(14, 8))
    
    # Alle Kurven plotten (leicht transparent)
    for res in all_results:
        label_str = f"s={res['sigma']}, tf={res['tf']}"
        plt.plot(res['curve'], alpha=0.3, linewidth=1)
    
    # Die beste Kurve hervorheben
    plt.plot(best_run['curve'], color='red', linewidth=2.5, 
             label=f"BEST: s={best_run['sigma']}, tf={best_run['tf']} (Loss: {best_run['final_loss']:.2f})")

    plt.xlabel("Iteration (nach Burn-in)")
    plt.ylabel("MSE Loss")
    plt.yscale('log')
    plt.title(f"Vergleich von {len(tasks)} SA-Läufen (HPC Parallel)")
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize='small')
    plt.grid(True, which="both", ls="-", alpha=0.5)
    plt.tight_layout()
    plt.show()
    plt.savefig("MSE-Plot")
    
    # Optional: Speichern der besten Parameter für später
    np.save("best_solar_params.npy", best_run['best_params'])