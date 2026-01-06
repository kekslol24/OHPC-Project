import numpy as np
from numba import jit

# --- 1. The Physics Model (JIT Compiled) ---
@jit(nopython=True)
def solar_cycle_model(t, params):
    """
    High-performance Numba implementation of the Hathaway model.
    """
    # Create output array
    x_t = np.zeros_like(t)
    num_cycles = 10
    
    # Pre-extract parameters to avoid indexing repeatedly in the loop
    # Numba handles loops incredibly fast, so we don't need complex broadcasting
    for i in range(len(t)):
        time_val = t[i]
        val_sum = 0.0
        
        for k in range(num_cycles):
            idx = k * 3
            T0 = params[idx]
            Ts = params[idx+1]
            Td = params[idx+2]
            
            # Determine End of Cycle (Start of next T0)
            if k < num_cycles - 1:
                next_T0 = params[idx + 3]
                in_window = (time_val >= T0) and (time_val < next_T0)
            else:
                in_window = (time_val >= T0)
            
            if in_window:
                # Avoid division by zero
                if Ts < 1e-5 or Td < 1e-5: 
                    cycle_val = 0.0
                else:
                    term = (time_val - T0) / Ts
                    cycle_val = (term**2) * np.exp(-(term / Td)**2)
                
                # Assign directly (since PDF defines it piecewise, no summation of overlaps)
                x_t[i] = cycle_val
                break # Found the active cycle, move to next time point
                
    return x_t

@jit(nopython=True)
def mse_loss(y_true, y_pred):
    """
    JIT compiled MSE calculation. 
    Faster than np.mean((y-x)**2) because it avoids creating the temp difference array.
    """
    s = 0.0
    n = len(y_true)
    for i in range(n):
        diff = y_true[i] - y_pred[i]
        s += diff * diff
    return s / n

# --- 2. The SA Engine ---
class SimulatedAnnealing:
    def __init__(self, time_data, y_data, initial_params, temp_start, cooling_rate, sigma):
        self.t = time_data
        self.y = y_data
        # Ensure contiguous arrays for Numba
        self.current_params = np.ascontiguousarray(initial_params, dtype=np.float64)
        self.temp = temp_start
        self.cooling_rate = cooling_rate
        self.sigma = sigma
        
        # Initial Loss
        initial_pred = solar_cycle_model(self.t, self.current_params)
        self.current_loss = mse_loss(self.y, initial_pred)
        
        self.loss_history = [self.current_loss]
        self.best_params = np.copy(self.current_params)
        self.best_loss = self.current_loss

    def neighbor(self, params):
        # Add Gaussian noise
        noise = np.random.normal(0, self.sigma, size=params.shape)
        new_params = params + noise
        
        # Implement the constraints from your friend's code (optional but good idea)
        # Force Rising/Decay times to be positive
        for i in range(len(new_params)):
            if i % 3 != 0: # If Ts or Td
                if new_params[i] < 0.01: new_params[i] = 0.01
                
        return new_params

    def run(self, max_iterations=10000):
        for i in range(max_iterations):
            new_params = self.neighbor(self.current_params)
            
            # The heavy lifting is now done by the JIT functions
            new_pred = solar_cycle_model(self.t, new_params)
            new_loss = mse_loss(self.y, new_pred)
            
            delta_E = new_loss - self.current_loss
            
            if delta_E < 0:
                accept = True
            else:
                prob = np.exp(-delta_E / self.temp)
                accept = np.random.rand() < prob
                
            if accept:
                self.current_params = new_params
                self.current_loss = new_loss
                if self.current_loss < self.best_loss:
                    self.best_loss = self.current_loss
                    self.best_params = np.copy(self.current_params)
            
            self.temp *= self.cooling_rate
            self.loss_history.append(self.current_loss)
            
        return self.best_params, self.loss_history