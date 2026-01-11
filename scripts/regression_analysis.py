import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import pandas as pd

# ------------------------------------------------------------------------------
# 1. INPUT DATA (From your HPC Parallel Output)
# ------------------------------------------------------------------------------

# Data from your successful run (Loss: 569.82)
# Format: [T0, Ts, Td] repeating for Cycles 15 to 24
OPTIMIZED_PARAMS = [
    # Cycle 15
    1913.58, 2.08, 4.18,
    # Cycle 16
    1923.13, 2.45, 4.56,
    # Cycle 17
    1933.81, 1.93, 4.38,
    # Cycle 18
    1943.89, 1.80, 4.34,
    # Cycle 19
    1954.26, 1.40, 3.90,
    # Cycle 20
    1964.09, 2.54, 5.25,
    # Cycle 21
    1976.29, 1.68, 4.21,
    # Cycle 22
    1986.37, 1.67, 4.05,
    # Cycle 23
    1996.32, 2.13, 4.69,
    # Cycle 24
    2009.16, 2.48, 4.24
]

START_CYCLE = 15
NUM_CYCLES = 10

# ------------------------------------------------------------------------------
# 2. CALCULATION LOGIC
# ------------------------------------------------------------------------------

def calculate_max_amplitude(Ts, Td):
    """
    Derives the Amplitude from the optimized Ts and Td parameters.
    Based on model: x(t) = (t/Ts)^2 * exp(-(t/Td)^2) * 100
    Max occurs at t = Td.
    """
    # At t=Td, the term becomes (Td/Ts)^2 * exp(-1)
    val_at_max = (Td / Ts)**2 * np.exp(-1)
    # Don't forget the scaling factor used in para_utils.py
    amplitude = val_at_max * 100 
    return amplitude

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
            'Ts': Ts, # Rise parameter
            'Td': Td, # Decay parameter
            'Amplitude': amp
        })
        
    return pd.DataFrame(data_list)

# ------------------------------------------------------------------------------
# 3. REGRESSION & PLOTTING
# ------------------------------------------------------------------------------

def analyze_and_plot(df, x_col, y_col, title_prefix):
    """
    Performs Linear Regression and saves the plot.
    """
    x = df[x_col].values
    y = df[y_col].values
    
    # 1. Linear Regression
    slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
    r_squared = r_value**2
    
    print(f"\nAnalysis: {y_col} vs {x_col}")
    print(f"Equation: y = {slope:.4f}x + {intercept:.4f}")
    print(f"R-squared: {r_squared:.4f}")
    print(f"Correlation: {r_value:.4f}")

    # 2. Plotting
    plt.figure(figsize=(10, 6))
    
    # Scatter points
    plt.scatter(x, y, color='blue', s=80, alpha=0.7, label='Cycles 15-24')
    
    # Annotate points with cycle number
    for i, row in df.iterrows():
        plt.annotate(int(row['Cycle']), 
                     (row[x_col], row[y_col]),
                     xytext=(5, 5), textcoords='offset points', fontsize=9)

    # Regression Line
    x_range = np.linspace(min(x) * 0.9, max(x) * 1.1, 100)
    y_fit = slope * x_range + intercept
    
    plt.plot(x_range, y_fit, color='red', linestyle='--', linewidth=2,
             label=f'Fit ($R^2={r_squared:.2f}$)\n$y={slope:.2f}x + {intercept:.1f}$')

    plt.title(f"{title_prefix}: {y_col} vs {x_col}")
    plt.xlabel(f"{x_col} Parameter")
    plt.ylabel(f"Calculated {y_col}")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Save
    filename = f"regression_{x_col}_vs_{y_col}.png"
    plt.savefig(filename)
    print(f"Plot saved to {filename}")
    plt.close()

# ------------------------------------------------------------------------------
# 4. MAIN EXECUTION
# ------------------------------------------------------------------------------

if __name__ == "__main__":
    print("--- Starting Regression Analysis ---")
    
    # 1. Prepare Data
    df = prepare_regression_data(OPTIMIZED_PARAMS, NUM_CYCLES, START_CYCLE)
    print("\nCalculated Data:")
    print(df[['Cycle', 'Ts', 'Td', 'Amplitude']].round(2))
    
    # 2. Save to CSV (Optional, for your report)
    df.to_csv("final_cycle_parameters.csv", index=False)
    print("\nData saved to final_cycle_parameters.csv")
    
    # 3. ANALYSIS 1: The Waldmeier Effect
    # Relation: Rise Time (Ts) vs Amplitude
    # Expectation: Negative correlation (Lower Ts -> Higher Amplitude)
    analyze_and_plot(df, x_col='Ts', y_col='Amplitude', title_prefix="Waldmeier Effect")

    # 4. ANALYSIS 2: Shape Check
    # Relation: Rise Time (Ts) vs Decay Time (Td)
    # Expectation: Positive correlation (Longer rise usually implies longer decay)
    analyze_and_plot(df, x_col='Ts', y_col='Td', title_prefix="Cycle Asymmetry")
    
    print("\nDone.")