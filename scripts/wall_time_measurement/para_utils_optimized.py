import numpy as np
import random
from numba import njit

# ------------------------------------------------------------------------------
# 1. SOLAR MODEL (JIT COMPITED)
# ------------------------------------------------------------------------------
# 'fastmath=True' erlaubt der CPU, gewisse Genauigkeits-Checks zu überspringen 
# für extrem schnelle exp() Berechnungen.
@njit(fastmath=True)
def solar_model_numba(NUM_CYCLES, t_array, params):
    """
    High-Performance Implementierung des Modells.
    """
    # Ergebnis-Array erstellen
    x_model = np.zeros_like(t_array)
    
    # Numba optimiert diese Schleife extrem gut
    for k in range(NUM_CYCLES):
        idx = k * 3
        T0 = params[idx]
        Ts = params[idx+1]
        Td = params[idx+2]
        
        # Zeitfenster bestimmen
        # Im letzten Zyklus (k == NUM_CYCLES - 1) geht es bis zum Ende
        if k < NUM_CYCLES - 1:
            T0_next = params[idx + 3]
        else:
            # Ein Wert, der garantiert grösser ist als jedes t im Array
            T0_next = 99999.0 

        # Wir iterieren über das Zeit-Array.
        # Das sieht in Python langsam aus, ist aber in Numba/C rasend schnell.
        # Wir vermeiden so die Erstellung von booleschen Masken im Speicher.
        for i in range(len(t_array)):
            t = t_array[i]
            
            # Prüfen, ob t im aktuellen Zyklus liegt: T0 <= t < T0_next
            if t >= T0 and t < T0_next:
                dt = t - T0
                
                # Division durch 0 Schutz
                # In Numba ist max() sehr effizient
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
    # Numba inlined diese Operation effizient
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
    
    # Typisierung sicherstellen
    T0 = float(initial_temp)
    alpha = float(cooling_param)
    
    # Parameter kopieren
    current_params = initial_params.copy()
    
    # Initial Calculation
    y_current_pred = solar_model_numba(NUM_CYCLES, t_data, current_params)
    current_loss = mse_loss_numba(y_data, y_current_pred)
    
    best_params = current_params.copy()
    best_loss = current_loss
    
    # Pre-Allocation für Performance (statt list.append)
    loss_history = np.zeros(max_iter)
    
    # Hauptschleife - komplett kompiliert!
    for i in range(max_iter):
        
        # 1. Temperatur
        T = T0 * (alpha ** i)
        
        # Abbruchbedingung
        if T <= 1e-8:
            # Den Rest des History Arrays mit dem letzten Wert füllen (für Plotting)
            loss_history[i:] = current_loss
            break
            
        # 2. Perturbation
        new_params = current_params.copy()
        
        # np.random.randint ist Numba-kompatibel
        n_params = len(new_params)
        idx_to_change = np.random.randint(0, n_params)
        
        # Gaussian Noise
        # Numba nutzt hier effiziente Zufallsgeneratoren
        if idx_to_change % 3 == 0: # T0
            noise = np.random.normal(0.0, 0.5)
        else: # Ts oder Td
            noise = np.random.normal(0.0, 0.05)
            
        new_params[idx_to_change] += noise
        
        # 3. Loss Berechnung
        y_new_pred = solar_model_numba(NUM_CYCLES, t_data, new_params)
        new_loss = mse_loss_numba(y_data, y_new_pred)
        
        # 4. Metropolis Kriterium
        delta_E = new_loss - current_loss
        
        accept = False
        if delta_E < 0:
            accept = True
        else:
            # Boltzmann Wahrscheinlichkeit
            prob = np.exp(-delta_E / T)
            if np.random.random() < prob:
                accept = True
                
        if accept:
            current_params = new_params
            current_loss = new_loss
            if new_loss < best_loss:
                best_loss = new_loss
                best_params = new_params.copy()
        
        # History speichern
        loss_history[i] = current_loss
        
    return best_params, best_loss, loss_history