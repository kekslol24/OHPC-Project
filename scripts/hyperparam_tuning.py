import numpy as np
import pandas as pd
import multiprocessing
import matplotlib
matplotlib.use('Agg') # Fix for cluster
import matplotlib.pyplot as plt
from solar_utils import SimulatedAnnealing

# --- CONFIGURATION ---
DATA_FILE = "../data/data_Team1.csv"
OUTPUT_DIR = "../output/"
ITERATIONS = 15000  # Give it enough time to converge
COOLING_RATE = 0.995 # Fixed for now, or you can tune this too

def load_data():
    df = pd.read_csv(DATA_FILE)
    return df["Time"].values, df["SN"].values

def get_initial_params():
    # Cycles 15-24 (1913 - 2008)
    t0_guesses = [1913.6, 1923.6, 1933.8, 1944.2, 1954.3, 
                  1964.9, 1976.5, 1986.8, 1996.4, 2008.9]
    params = []
    for t0 in t0_guesses:
        params.extend([t0, 0.3, 5.0])
    return np.array(params)

def worker_tuning(args):
    """
    Runs SA for a specific set of hyperparameters.
    args: (temp_start, sigma, run_id)
    """
    temp, sigma, run_id = args
    t_data, y_data = load_data()
    p0 = get_initial_params()
    
    # Run SA
    sa = SimulatedAnnealing(t_data, y_data, p0, temp, COOLING_RATE, sigma)
    best_p, history = sa.run(ITERATIONS)
    
    final_loss = history[-1]
    return (temp, sigma, history, final_loss)

if __name__ == "__main__":
    print("Starting Hyperparameter Tuning...")
    
    # 1. Define the Grid Search
    # We test combinations of T0 and Sigma
    temps = [10, 100, 500, 1000]
    sigmas = [0.05, 0.2, 0.5, 1.0]
    
    # Create a list of all combinations
    tasks = []
    for t in temps:
        for s in sigmas:
            tasks.append((t, s, 0)) # The '0' is just a placeholder ID
            
    print(f"Testing {len(tasks)} combinations on {multiprocessing.cpu_count()} cores.")

    # 2. Run in Parallel
    with multiprocessing.Pool(processes=len(tasks)) as pool:
        results = pool.map(worker_tuning, tasks)

    # 3. Analyze & Plot Results
    plt.figure(figsize=(12, 8))
    
    best_combo = None
    min_loss = float('inf')
    
    for res in results:
        temp, sigma, history, final_loss = res
        label = f"T0={temp}, $\sigma$={sigma} (Loss={final_loss:.1f})"
        
        # Plot the history
        plt.plot(history, label=label, linewidth=1.5, alpha=0.8)
        
        # Track the winner
        if final_loss < min_loss:
            min_loss = final_loss
            best_combo = (temp, sigma)
            
    print(f"\nWINNER: T0={best_combo[0]}, Sigma={best_combo[1]} with Loss={min_loss:.2f}")

    # Formatting the plot
    plt.yscale('log') # Log scale helps see the convergence better
    plt.xlabel("Iterations")
    plt.ylabel("MSE Loss (Log Scale)")
    plt.title("Hyperparameter Optimization: Loss History")
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left') # Move legend outside
    plt.grid(True, which="both", ls="-", alpha=0.2)
    plt.tight_layout()
    
    # Save results
    plt.savefig(f"{OUTPUT_DIR}hyperparam_tuning.png")
    print(f"Plot saved to {OUTPUT_DIR}hyperparam_tuning.png")
    
    # Save the best params to a text file for reference
    with open(f"{OUTPUT_DIR}best_hyperparams.txt", "w") as f:
        f.write(f"T0={best_combo[0]}\nSigma={best_combo[1]}\nFinal_MSE={min_loss}")