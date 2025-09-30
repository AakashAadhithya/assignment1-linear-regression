import numpy as np
import pandas as pd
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
def svrg(x, y,x_val,y_val, mini_batch_size=100, learning_rate=0.01, iterations=1000,k=3):
    n, d = x.shape
    X = x.copy()
    X.insert(0,'ones',1)
    X = X.to_numpy(dtype = np.float64)
    y = y.to_numpy(dtype = np.float64)
    
    X_val = x_val.copy()
    X_val.insert(0,'ones',1)
    X_val = X_val.to_numpy(dtype = np.float64)
    Y_val = y_val.to_numpy(dtype = np.float64)
    scaler = StandardScaler()
    X[:,1:] = scaler.fit_transform(X[:,1:])
    X_val[:,1:] = scaler.transform(X_val[:,1:])
    

    theta = np.random.randn(d + 1)
    tl, vl = [], []
    num_batches = n // mini_batch_size
    
    
    for epoch in range(iterations):
        indices = np.random.permutation(n)
        X_shuf = X[indices]
        y_shuf = y[indices]
        if epoch % k == 0:
            beta = theta.copy()
            grad_full = nabla(X, y, beta)
        
        for j in range(num_batches):
            start = j * mini_batch_size
            end = start + mini_batch_size
            Xb = X_shuf[start:end]
            yb = y_shuf[start:end]

            grad = nabla(Xb, yb, theta) - nabla(Xb, yb, beta) + grad_full
            theta -= learning_rate * grad

        

        tl.append(loss(X, y, theta))
        vl.append(loss(X_val, Y_val, theta))

    theta_raw = unscale_theta(theta, scaler)

    vldf = pd.DataFrame(vl, columns=['validation loss'])
    tldf = pd.DataFrame(tl, columns=['loss'])
    return theta_raw, vldf, tldf