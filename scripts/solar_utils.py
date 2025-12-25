import numpy as np

# --- 1. The Physics Model ---
def solar_cycle_model(t, params):
    x_t = np.zeros_like(t, dtype=float)
    num_cycles = 10
    
    for k in range(num_cycles):
        idx = k * 3
        T0 = params[idx]
        Ts = params[idx+1]
        Td = params[idx+2]
        
        # Determine end of this cycle (start of next)
        if k < num_cycles - 1:
            next_T0 = params[idx + 3]
            mask = (t >= T0) & (t < next_T0)
        else:
            mask = (t >= T0)
            
        if np.any(mask):
            t_subset = t[mask]
            # Prevent division by zero
            if Ts == 0 or Td == 0:
                val = np.inf
            else:
                term = (t_subset - T0) / Ts
                val = (term**2) * np.exp(-((t_subset - T0) / Td)**2)
            x_t[mask] = val
    return x_t

def mse_loss(y_true, y_pred):
    return np.mean((y_true - y_pred)**2)

# --- 2. The SA Engine ---
class SimulatedAnnealing:
    def __init__(self, time_data, y_data, initial_params, temp_start, cooling_rate, sigma):
        self.t = time_data
        self.y = y_data
        self.current_params = np.array(initial_params, dtype=float)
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
        
        # OPTIONAL: Enforce physical constraints 
        # (e.g., Ts and Td must be > 0.1 to avoid flat lines or division errors)
        # Ts indices: 1, 4, 7... | Td indices: 2, 5, 8...
        for i in range(len(new_params)):
            if i % 3 != 0: # If it's Ts or Td (not T0)
                 if new_params[i] < 0.01: new_params[i] = 0.01
                 
        return new_params

    def run(self, max_iterations=10000):
        for i in range(max_iterations):
            new_params = self.neighbor(self.current_params)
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