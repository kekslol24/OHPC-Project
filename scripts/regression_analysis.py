import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import pandas as pd
import os

# INPUT DATA HANDLING
# Fallback data 
FALLBACK_PARAMS = [
    1913.58, 2.08, 4.18, 1923.13, 2.45, 4.56, 1933.81, 1.93, 4.38,
    1943.89, 1.80, 4.34, 1954.26, 1.40, 3.90, 1964.09, 2.54, 5.25,
    1976.29, 1.68, 4.21, 1986.37, 1.67, 4.05, 1996.32, 2.13, 4.69,
    2009.16, 2.48, 4.24
]

def load_optimized_parameters(filename='final_params.npy'):
    """
    Attempts to load parameters from the Task 2 output file.
    Falls back to hardcoded data if file is missing.
    """
    if os.path.exists(filename):
        print(f"SUCCESS: Found '{filename}'. Loading optimized parameters...")
        return np.load(filename)
    else:
        print(f"WARNING: '{filename}' not found.")
        print("Using FALLBACK hardcoded parameters for testing.")
        return np.array(FALLBACK_PARAMS)

START_CYCLE = 15
NUM_CYCLES = 10

# CALCULATION LOGIC
def calculate_max_amplitude(Ts, Td):
    """
    Derives the Amplitude from Ts and Td.
    Formula: A = (Td/Ts)^2 * exp(-1) * 100
    """
    val_at_max = (Td / Ts)**2 * np.exp(-1)
    return val_at_max * 100 

def prepare_regression_data(params, num_cycles, start_cycle):
    data_list = []
    
    for i in range(num_cycles):
        idx = i * 3
        T0 = params[idx]
        Ts = params[idx+1]
        Td = params[idx+2]
        
        amp = calculate_max_amplitude(Ts, Td)
        
        data_list.append({
            'Cycle': start_cycle + i,
            'T0': T0,
            'Ts': Ts, 
            'Td': Td, 
            'Amplitude': amp
        })
        
    return pd.DataFrame(data_list)

# REGRESSION & PLOTTING
def analyze_and_plot(df, x_col, y_col, title_prefix, filename_suffix):
    """
    Performs Linear Regression and saves the plot.
    """
    x = df[x_col].values
    y = df[y_col].values
    
    slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
    r_squared = r_value**2
    
    print(f"\nAnalysis: {y_col} vs {x_col}")
    print(f"Equation: y = {slope:.4f}x + {intercept:.4f}")
    print(f"R-squared: {r_squared:.4f}")

    # Plotting
    plt.figure(figsize=(10, 6))
    plt.scatter(x, y, color='blue', s=80, alpha=0.7, label='Optimized Cycles')
    
    for i, row in df.iterrows():
        plt.annotate(int(row['Cycle']), (row[x_col], row[y_col]),
                     xytext=(5, 5), textcoords='offset points', fontsize=9)

    x_range = np.linspace(min(x) * 0.9, max(x) * 1.1, 100)
    y_fit = slope * x_range + intercept
    plt.plot(x_range, y_fit, color='red', linestyle='--', linewidth=2,
             label=f'Fit ($R^2={r_squared:.2f}$)')

    plt.title(f"{title_prefix}: {y_col} vs {x_col}")
    plt.xlabel(f"{x_col} Parameter")
    plt.ylabel(f"Calculated {y_col}")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Save
    fn = f"regression_{filename_suffix}.png"
    plt.savefig(fn)
    print(f"Plot saved to {fn}")
    plt.close()
    
    return slope

# MAIN EXECUTION
if __name__ == "__main__":
    print("--- Starting Regression Analysis (Task 3) ---")
    
    # Load Data
    params = load_optimized_parameters()
    
    # Prepare Dataframe
    df = prepare_regression_data(params, NUM_CYCLES, START_CYCLE)
    print("\nData Table (First 5 rows):")
    print(df.head())
    
    # Save CSV for the report
    df.to_csv("final_cycle_parameters.csv", index=False)
    
    # WALDMEIER EFFECT (Amplitude vs Ts)
    analyze_and_plot(df, x_col='Ts', y_col='Amplitude', 
                     title_prefix="Waldmeier Effect", filename_suffix="Ts_vs_Amp")

    # CYCLE ASYMMETRY (Td vs Ts)
    analyze_and_plot(df, x_col='Ts', y_col='Td', 
                     title_prefix="Cycle Asymmetry", filename_suffix="Ts_vs_Td")
    
    # LITERATURE CHECK (Td vs Amplitude)
    print("\n" + "="*40)
    print("LITERATURE COMPARISON")
    print("="*40)
    
    slope_lit = analyze_and_plot(df, x_col='Amplitude', y_col='Td', 
                                 title_prefix="Literature Check", filename_suffix="Amp_vs_Td")
    
    print(f"Your Slope: {slope_lit/365:.5f} Years/SN")
    print(f"Literature: -0.02000 Years/SN")
    
    if abs(slope_lit) < 0.01:
        print("Note: Slope is shallower than literature standard.")
    
    print("\nDone.")