import numpy as np

def mse_loss(y_true, y_pred):
    """Loss function for the SA-model. \n
    -N = number of points in the dataset \n
    -y[i] = datapoint at time t[i]\n
    -x(t[i]) is the models prediction"""
    # 1/N * np.sum((y[i])-x(t[i])**2)
    return np.mean((y_true-y_pred)**2)

# def solar_cycle(t, T0_list, Ts_list, Td_list):
#     conditions = []   
#     functions = []
    
#     for k in range(len(T0_list)):
#         start_time = T0_list[k]
#         end_time = T0_list[k+1] if k < len(T0_list) - 1 else float("inf")
#         mask = (start_time <= t) & (t < end_time)
#         conditions.append(mask)

#         f_k = lambda t, k=k: (((t - T0_list[k]) / Ts_list[k])**2) * np.exp(-((t - T0_list[k]) / Td_list[k])**2)
#         functions.append(f_k)
    
#     return np.piecewise(t, conditions, functions)


def solar_cycle(t, T0_list, Ts_list, Td_list):
    # Sicherstellen, dass t ein numpy Array ist (wichtig für die Maske)
    t = np.asanyarray(t)
    # Erstelle ein leeres Ergebnis-Array mit Nullen
    y = np.zeros_like(t, dtype=float)
    
    for k in range(len(T0_list)):
        t0 = T0_list[k]
        ts = Ts_list[k]
        td = Td_list[k]
        
        # Zeitintervall bestimmen
        start = t0
        end = T0_list[k+1] if k < len(T0_list) - 1 else float('inf')
        
        # Maske: Welche Zeitpunkte t liegen in diesem Zyklus?
        mask = (t >= start) & (t < end)
        
        # Nur für diese Zeitpunkte die Formel berechnen
        if np.any(mask):
            t_sub = t[mask]
            # Formel anwenden (mit Schutz gegen Division durch Null)
            val = ((t_sub - t0) / (ts + 1e-6))**2 * np.exp(-((t_sub - t0) / (td + 1e-6))**2)
            y[mask] = val
            
    return y


def simulated_annealing_lin_dec(x0, T0, sigma, f, n_iter = 2e4, burn_in = 2e3):
    
    x = x0.copy()  # initialize x
    T = T0         # initialize T
    n_params = x0.shape[0]  # number of parameters to be optimized

    # Means and covariance matrix for the jump distribution -> multivariate normal with mean 0 and standard deviation sigma 
    means = np.full(n_params, 0)
    cov_matrix = np.diag(np.full(n_params, sigma))
    
    # Size of the output array after burn_in
    size_out = int(n_iter - burn_in)
    v = np.zeros((size_out, n_params))
    
    iter_counter = 0
    print("Initial loss:", f(x))
    # Start main loop
    while iter_counter < n_iter:
        iter_counter += 1;
        x_old = x;
        x_proposal = x_old + np.random.multivariate_normal(means, cov_matrix )
        DeltaE = f(x_proposal) - f(x_old)
        # Metropolis accept/reject step
        if np.exp(-np.clip(DeltaE/T,-100,100)) >= np.random.rand():
            x = x_proposal
        else:
            x = x_old
        # Update temperature according to schedule
        T = T0*(1-iter_counter/n_iter)
        # Keep track of the algorithm state
        if iter_counter%10 == 0:
            print("Iteration ", iter_counter, " - Temperature:", T, "Loss:", f(x))
        if iter_counter > burn_in:
            v[iter_counter-int(burn_in)-1, :] = x
    
    return v

def simulated_annealing_log_dec(x0, T0, sigma, f, n_iter = 2e4, burn_in = 2e3):
    
    x = x0.copy()  # initialize x
    T = T0         # initialize T
    n_params = x0.shape[0]  # number of parameters to be optimized

    # Means and covariance matrix for the jump distribution -> multivariate normal with mean 0 and standard deviation sigma 
    means = np.full(n_params, 0)
    cov_matrix = np.diag(np.full(n_params, sigma))
    
    # Size of the output array after burn_in
    size_out = int(n_iter - burn_in)
    v = np.zeros((size_out, n_params))
    
    iter_counter = 0
    print("Initial loss:", f(x))
    # Start main loop
    while iter_counter < n_iter:
        iter_counter += 1;
        x_old = x;
        x_proposal = x_old + np.random.multivariate_normal(means, cov_matrix )
        DeltaE = f(x_proposal) - f(x_old)
        # Metropolis accept/reject step
        if np.exp(-np.clip(DeltaE/T,-100,100)) >= np.random.rand():
            x = x_proposal
        else:
            x = x_old
        # Update temperature according to schedule LOGARITHMIC
        T = (T0* np.log(2)) / np.log(iter_counter+1)
        # Keep track of the algorithm state
        if iter_counter%10 == 0:
            print("Iteration ", iter_counter, " - Temperature:", T, "Loss:", f(x))
        if iter_counter > burn_in:
            v[iter_counter-int(burn_in)-1, :] = x
    
    return v

def simulated_annealing_exp_dec(x0, T0, sigma, gamma, f, n_iter = 2e4, burn_in = 2e3):
    
    x = x0.copy()  # initialize x
    T = T0         # initialize T
    n_params = x0.shape[0]  # number of parameters to be optimized

    # Means and covariance matrix for the jump distribution -> multivariate normal with mean 0 and standard deviation sigma 
    means = np.full(n_params, 0)
    cov_matrix = np.diag(np.full(n_params, sigma))
    
    # Size of the output array after burn_in
    size_out = int(n_iter - burn_in)
    v = np.zeros((size_out, n_params))
    
    iter_counter = 0
    print("Initial loss:", f(x))
    # Start main loop
    while iter_counter < n_iter:
        iter_counter += 1;
        x_old = x;
        x_proposal = x_old + np.random.multivariate_normal(means, cov_matrix )
        DeltaE = f(x_proposal) - f(x_old)
        # Metropolis accept/reject step
        if np.exp(-np.clip(DeltaE/T,-100,100)) >= np.random.rand():
            x = x_proposal
        else:
            x = x_old
        # Update temperature according to schedule LOGARITHMIC
        T = gamma * T 
        # Keep track of the algorithm state
        if iter_counter%10 == 0:
            print("Iteration ", iter_counter, " - Temperature:", T, "Loss:", f(x))
        if iter_counter > burn_in:
            v[iter_counter-int(burn_in)-1, :] = x
    
    return v
