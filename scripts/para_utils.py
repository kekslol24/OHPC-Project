import numpy as np
import math
import random

def solar_model(NUM_CYCLES, t_array, params):
    """
    Berechnet das Modell für alle Zeitpunkte t.
    params: Liste [T0_1, Ts_1, Td_1, T0_2, Ts_2, Td_2, ...] (30 Werte)
    """
    x_model = np.zeros_like(t_array)
    
    # Sortieren ist wichtig, falls der Optimierer die T0s durcheinander bringt,
    # aber laut Aufgabe optimieren wir T0 auch. 
    # Um die stückweise Definition einzuhalten (T0_k <= t < T0_k+1),
    # verlassen wir uns darauf, dass T0_k < T0_k+1 bleibt oder sortieren implizit.
    # Hier implementieren wir es strikt nach Index k.
    
    for k in range(NUM_CYCLES):
        idx = k * 3
        T0 = params[idx]
        Ts = params[idx+1]
        Td = params[idx+2]
        
        # Bestimme das Zeitfenster für diesen Zyklus
        start_t = T0
        
        if k < NUM_CYCLES - 1:
            end_t = params[idx + 3] # T0 des nächsten Zyklus
            mask = (t_array >= start_t) & (t_array < end_t)
        else:
            mask = (t_array >= start_t) # Letzter Zyklus bis Ende
            
        if np.any(mask):
            dt = t_array[mask] - T0
            # Schutz vor Division durch Null oder negativen Werten im Exponenten (Overflow)
            Ts = max(Ts, 1e-5)
            Td = max(Td, 1e-5)
            
            val = (dt / Ts)**2 * np.exp(- (dt / Td)**2)
            x_model[mask] = val * 100 # Skalierungsfaktor (Amplitude ist implizit im Modell ~1/e * Ts/Td, hier angepasst an Daten)
            # Hinweis: Die Formel in der Folie hat keine explizite Amplitude A. 
            # Die Amplitude wird durch das Verhältnis (Td/Ts)^2 gesteuert.
            # Da unsere y_data bis 200 gehen, müssen wir sicherstellen, dass das Modell diese Werte erreichen kann.
            # Die Formel (t/Ts)^2 * exp(-(t/Td)^2) hat Max bei t=Td. Max Wert = (Td/Ts)^2 * exp(-1).
            # Damit Max=150 ist, muss (Td/Ts)^2 * 0.367 ~ 150 sein.
            
    return x_model

def mse_loss(NUM_CYCLES, params, t_data, y_data):
    """Berechnet Mean Squared Error."""
    # Constraint Check: T0 müssen aufsteigend sein
    # Wir addieren eine Strafe (Penalty), wenn T0_k >= T0_k+1
    penalty = 0
    for k in range(NUM_CYCLES - 1):
        idx = k * 3
        if params[idx] >= params[idx+3]:
            penalty += 100000 + (params[idx] - params[idx+3])**2
            
    # Constraint Check: Ts und Td müssen positiv sein
    for k in range(NUM_CYCLES):
        idx = k * 3
        if params[idx+1] <= 0 or params[idx+2] <= 0:
            penalty += 10000
            
    if penalty > 0:
        return penalty

    y_pred = solar_model(NUM_CYCLES, t_data, params)
    mse = np.mean((y_data - y_pred)**2)
    return mse

# ------------------------------------------------------------------------------
# SIMULATED ANNEALING IMPLEMENTIERUNG
# ------------------------------------------------------------------------------

def get_temperature(sched_type, T0, i, alpha):
    """Berechnet die Temperatur basierend auf dem Schedule."""
    if sched_type == 'exp':
        return T0 * (alpha ** i)
    elif sched_type == 'lin':
        # alpha fungiert hier als Abkühlrate pro Schritt
        temp = T0 - alpha * i
        return max(temp, 1e-10) # Vermeide 0 oder negativ
    elif sched_type == 'log':
        # alpha ist hier ein Skalierungsfaktor, oft c
        # T = c / log(1 + i)
        if i == 0: return T0
        return (T0 * alpha) / math.log(1 + i)
    return T0

def simulated_annealing(NUM_CYCLES, t_data, y_data, initial_params, schedule_type, 
                        initial_temp, cooling_param, max_iter=2000):
    
    current_params = np.array(initial_params)
    current_loss = mse_loss(NUM_CYCLES, current_params, t_data, y_data)
    
    best_params = np.copy(current_params)
    best_loss = current_loss
    
    loss_history = []
    temp_history = []
    
    for i in range(max_iter):
        # 1. Temperatur berechnen
        T = get_temperature(schedule_type, initial_temp, i, cooling_param)
        temp_history.append(T)
        
        if T <= 1e-8: # Abbruch wenn zu kalt
            break
            
        # 2. Nachbar vorschlagen (Perturbation)
        # Wir ändern zufällig einen Parameter leicht
        new_params = np.copy(current_params)
        idx_to_change = random.randint(0, len(new_params)-1)
        
        # Stärke der Änderung (Noise) kann auch von T abhängen, hier fixiert oder T-skaliert
        # Folie 27: "high-dimensional... crucial to choose good starting values"
        sigma = 0.1 # Standardabweichung für Änderung
        
        # Unterscheidung: T0 (Jahre) vs Ts/Td (Parameter)
        if idx_to_change % 3 == 0: # Es ist ein T0
             new_params[idx_to_change] += np.random.normal(0, 0.5) # Jahr ändern
        else:
             new_params[idx_to_change] += np.random.normal(0, 0.05) # Form-Parameter ändern
        
        # 3. Loss berechnen
        new_loss = mse_loss(NUM_CYCLES, new_params, t_data, y_data)
        
        # 4. Akzeptanz-Entscheidung
        delta_E = new_loss - current_loss
        
        if delta_E < 0:
            # Besser: Immer akzeptieren
            current_params = new_params
            current_loss = new_loss
            if new_loss < best_loss:
                best_loss = new_loss
                best_params = np.copy(new_params)
        else:
            # Schlechter: Akzeptieren mit Wahrscheinlichkeit exp(-deltaE / T)
            prob = math.exp(-delta_E / T)
            if random.random() < prob:
                current_params = new_params
                current_loss = new_loss
                
        loss_history.append(current_loss)
        
    return best_params, best_loss, loss_history
