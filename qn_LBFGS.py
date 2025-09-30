import numpy as np
import pandas as pd
import sklearn
from sklearn.preprocessing import StandardScaler
def loss(x,y,theta):
    return np.mean((y - x@theta)**2)
def nabla(x, y, theta):
    n = len(y)
    return (2 / n) * x.T @ (x @ theta - y)
def unscale_theta(theta, scaler):
    """Convert theta (trained on scaled features) into equivalent
    theta_raw that works on unscaled features."""
    theta = np.array(theta, dtype=np.float64)
    means = scaler.mean_
    scales = scaler.scale_

    theta_raw = np.zeros_like(theta)
    
    theta_raw[1:] = theta[1:] / scales
    
    theta_raw[0] = theta[0] - np.sum((means / scales) * theta[1:])

    return theta_raw
def qn(X, y,x_val,y_val, lr=0.05, iterations=100, m=10, seed=None):
    n, d = X.shape
    X = X.copy()
    X.insert(0, 'ones', 1) 
    X = X.to_numpy()
    y = y.to_numpy()

    
    X_val = x_val.copy()
    X_val.insert(0,'ones',1)
    X_val = X_val.to_numpy(dtype = np.float64)
    Y_val = y_val.to_numpy(dtype = np.float64)
    scaler = StandardScaler()
    X[:, 1:] = scaler.fit_transform(X[:, 1:])
    X_val[:,1:] = scaler.transform(X_val[:,1:])
    
    def two_loop(H0, g, S, Y):
        q = g.copy()
        alphas, rhos = [], []
        for s, yv in reversed(list(zip(S, Y))):
            rho = 1.0 / (np.dot(yv, s) + 1e-16)
            alpha = rho * np.dot(s, q)
            q = q - alpha * yv
            alphas.append(alpha)
            rhos.append(rho)
        r = H0 * q
        alphas = alphas[::-1]
        rhos = rhos[::-1]
        for (s, yv, alpha, rho) in zip(S, Y, alphas, rhos):
            beta = rho * np.dot(yv, r)
            r = r + s * (alpha - beta)
        return r

    theta = np.random.randn(d+ 1)
    S_mem, Y_mem = [], []
    tl, vl = [], []

    for k in range(1, iterations + 1):
        g_t = nabla(X, y, theta)

        if len(S_mem) == 0:
            direction = -g_t
            H0 = 1.0
        else:
            s_last, y_last = S_mem[-1], Y_mem[-1]
            denom = np.dot(y_last, y_last)
            H0 = np.dot(s_last, y_last) / (denom + 1e-16) if denom > 0 else 1.0
            direction = -two_loop(H0, g_t, S_mem, Y_mem)

        eta = lr
        theta_next = theta + eta * direction

        tl.append(loss(X, y, theta_next))
        vl.append(loss(X_val,Y_val,theta_next))

        g_next = nabla(X, y, theta_next)
        s = theta_next - theta
        u = g_next - g_t
        if np.dot(s, u) > 1e-8:
            S_mem.append(s.copy())
            Y_mem.append(u.copy())
            if len(S_mem) > m:
                S_mem.pop(0)
                Y_mem.pop(0)

        theta = theta_next
    
    theta_raw = unscale_theta(theta, scaler)

    vldf = pd.DataFrame(vl, columns=['validation loss'])
    tldf = pd.DataFrame(tl, columns=['loss'])
    return theta_raw, vldf, tldf