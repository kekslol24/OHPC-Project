import numpy as np
import math
import random

def solar_model(NUM_CYCLES, t_array, params):
    """
    calculates the model for all 30 Parameters.
    params: Liste [T0_1, Ts_1, Td_1, T0_2, Ts_2, Td_2, ...]
    """
    x_model = np.zeros_like(t_array)
    
    for k in range(NUM_CYCLES):
        idx = k * 3
        T0 = params[idx]
        Ts = params[idx+1]
        Td = params[idx+2]
        
        # define timeframe for current cycle
        start_t = T0
        
        if k < NUM_CYCLES - 1:
            end_t = params[idx + 3] # T0 of next cycle
            mask = (t_array >= start_t) & (t_array < end_t)
        else:
            mask = (t_array >= start_t) # last cycle until end
            
        if np.any(mask):
            dt = t_array[mask] - T0
            # check for division through 0
            Ts = max(Ts, 1e-5)
            Td = max(Td, 1e-5)
            
            val = (dt / Ts)**2 * np.exp(- (dt / Td)**2)

            x_model[mask] = val
            
    return x_model

def mse_loss(y_true, y_pred):
    """
    Loss functionn.
    y_true: Real data (Sunspot Numbers)
    y_pred: Model predictions
    """
    return np.mean((y_true - y_pred)**2)

# ------------------------------------------------------------------------------
# SIMULATED ANNEALING IMPLEMENTIERUNG
# ------------------------------------------------------------------------------

# def get_temperature(sched_type, T0, i, alpha):
#     """Berechnet die Temperatur basierend auf dem Schedule."""
#     if sched_type == 'exp':
#         return T0 * (alpha ** i)
#     elif sched_type == 'lin':
#         temp = T0 - alpha * i
#         return max(temp, 1e-10) 
#     elif sched_type == 'log':
#         if i == 0: return T0
#         return (T0 * alpha) / math.log(1 + i)
#     return T0

def simulated_annealing(NUM_CYCLES, t_data, y_data, initial_params, 
                        initial_temp, cooling_param, max_iter=2000):
    
    # Mapping of arguments for T0 and alpha
    T0 = initial_temp
    alpha = cooling_param
    
    current_params = np.array(initial_params)
    
    # Initial model + mse calculations

    y_current_pred = solar_model(NUM_CYCLES, t_data, current_params)
    current_loss = mse_loss(y_data, y_current_pred)
    
    best_params = np.copy(current_params)
    best_loss = current_loss
    
    loss_history = []
    
    for i in range(max_iter):

        T = T0 * (alpha ** i)
        
        if T <= 1e-8: # checkpoint so no divisions through 0
            break
            
        # perturbation so we can explore the surroundings to escape local minimas
        new_params = np.copy(current_params)
        idx_to_change = random.randint(0, len(new_params)-1)
        
        # Unterscheidung: T0 (Jahre) vs Ts/Td (Parameter)
        if idx_to_change % 3 == 0: # Es ist ein T0
             new_params[idx_to_change] += np.random.normal(0, 0.5) 
        else:
             new_params[idx_to_change] += np.random.normal(0, 0.05) 
        
        # Loss calculation
        y_new_pred = solar_model(NUM_CYCLES, t_data, new_params)
        new_loss = mse_loss(y_data, y_new_pred)
        
        # apply metropolis criterion
        delta_E = new_loss - current_loss
        
        if delta_E < 0:
            
            current_params = new_params
            current_loss = new_loss
            if new_loss < best_loss:
                best_loss = new_loss
                best_params = np.copy(new_params)
        else:
            # accept with probability
            prob = math.exp(-delta_E / T)
            if random.random() < prob:
                current_params = new_params
                current_loss = new_loss
                
        loss_history.append(current_loss)
        
    return best_params, best_loss, loss_history