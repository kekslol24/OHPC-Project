import numpy as np
import random
from numba import njit

# ------------------------------------------------------------------------------
# 1. SOLAR MODEL (JIT COMPITED)
# ------------------------------------------------------------------------------
# njit = nopython jit and fastmath = true allow for the cpu to skip certain accuracy checks.
@njit(fastmath=True)
def solar_model_numba(NUM_CYCLES, t_array, params):
    """
    high performance implementation of solar model.
    """
    # create result array
    x_model = np.zeros_like(t_array)
    
    for k in range(NUM_CYCLES):
        idx = k * 3
        T0 = params[idx]
        Ts = params[idx+1]
        Td = params[idx+2]
        
        # define timeframe
        # in last cycle (k == NUM_CYCLES - 1) goes till the end
        if k < NUM_CYCLES - 1:
            T0_next = params[idx + 3]
        else:
            # a value which is guaranteed higher than every value in the t array
            T0_next = 99999.0 

        # Iterate over time array.
        # Slow in python but fast in numba/C.
        # we avoid boolean masks in memory.
        for i in range(len(t_array)):
            t = t_array[i]
            
            # check if t is in cycle
            if t >= T0 and t < T0_next:
                dt = t - T0
                
                # division check
                if Ts < 1e-5: Ts = 1e-5
                if Td < 1e-5: Td = 1e-5
                
                # Berechnung ohne *100 Skalierung (gemäss deiner letzten Änderung)
                val = (dt / Ts)**2 * np.exp(- (dt / Td)**2)
                
                x_model[i] = val
                
    return x_model

# ------------------------------------------------------------------------------
# 2. MSE LOSS (JIT COMPITED)
# ------------------------------------------------------------------------------
@njit(fastmath=True)
def mse_loss_numba(y_true, y_pred):
    n = len(y_true)
    sum_sq_diff = 0.0
    for i in range(n):
        diff = y_true[i] - y_pred[i]
        sum_sq_diff += diff * diff
    return sum_sq_diff / n

# ------------------------------------------------------------------------------
# 3. SIMULATED ANNEALING (JIT COMPITED)
# ------------------------------------------------------------------------------
@njit(fastmath=True)
def simulated_annealing_numba(NUM_CYCLES, t_data, y_data, initial_params, 
                              initial_temp, cooling_param, max_iter=2000):
    
    # check type
    T0 = float(initial_temp)
    alpha = float(cooling_param)
    
    # copy parameters
    current_params = initial_params.copy()
    
    # Initial Calculation
    y_current_pred = solar_model_numba(NUM_CYCLES, t_data, current_params)
    current_loss = mse_loss_numba(y_data, y_current_pred)
    
    best_params = current_params.copy()
    best_loss = current_loss
    
    # Pre-Allocation for performance (instead of list.append)
    loss_history = np.zeros(max_iter)
    

    for i in range(max_iter):
        
        # 1. Temperature
        T = T0 * (alpha ** i)
        
        # Stopping criterion
        if T <= 1e-8:
            # Add last value till the end for plotting
            loss_history[i:] = current_loss
            break
            
        # 2. Perturbation
        new_params = current_params.copy()

        n_params = len(new_params)
        idx_to_change = np.random.randint(0, n_params)
        
        # Gaussian Noise
        if idx_to_change % 3 == 0: # T0
            noise = np.random.normal(0.0, 0.5)
        else: # Ts or Td
            noise = np.random.normal(0.0, 0.05)
            
        new_params[idx_to_change] += noise
        
        # 3. Loss Calc.
        y_new_pred = solar_model_numba(NUM_CYCLES, t_data, new_params)
        new_loss = mse_loss_numba(y_data, y_new_pred)
        
        # 4. Metropolis Criterion
        delta_E = new_loss - current_loss
        
        accept = False
        if delta_E < 0:
            accept = True
        else:
            prob = np.exp(-delta_E / T)
            if np.random.random() < prob:
                accept = True
                
        if accept:
            current_params = new_params
            current_loss = new_loss
            if new_loss < best_loss:
                best_loss = new_loss
                best_params = new_params.copy()
        
        # save history
        loss_history[i] = current_loss
        
    return best_params, best_loss, loss_history