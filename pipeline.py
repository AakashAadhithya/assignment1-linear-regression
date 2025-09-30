import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
def load_data():
    df = pd.read_csv("diamonds_combined.csv")
    return df
def preprocess(df):
    df_encoded = pd.get_dummies(df, columns = ['cut','color','clarity'], drop_first=True,dtype= int)
    df_train, df_test = train_test_split(df_encoded, test_size=0.2, random_state=65)
    df_train, df_val = train_test_split(df_train, test_size=0.25, random_state=65)  
    x_train = df_train.drop(['price','z'], axis = 1)
    x_val   = df_val  .drop(['price','z'],axis  = 1)
    x_test  = df_test .drop(['price','z'], axis = 1)
    y_train = df_train['price']
    y_val   = df_val  ['price']
    y_test  = df_test ['price']

    return x_train, y_train, x_val, y_val, x_test, y_test
def run_algorithms(x_train, y_train, x_val, y_val):
    from sgd import mb_sgd
    from svrg import svrg
    from qn_LBFGS import qn

    theta_sgd, vldf_sgd, tldf_sgd = mb_sgd(x_train, y_train, x_val, y_val)
    theta_svrg, vldf_svrg, tldf_svrg = svrg(x_train, y_train, x_val, y_val)
    theta_lbfgs, vldf_lbfgs, tldf_lbfgs = qn(x_train, y_train, x_val, y_val)

    return {
        "SGD": (theta_sgd, vldf_sgd, tldf_sgd),
        "SVRG": (theta_svrg, vldf_svrg, tldf_svrg),
        "L-BFGS": (theta_lbfgs, vldf_lbfgs, tldf_lbfgs)
    }
def evaluate(results, x_train, y_train):
    X_tr = x_train.copy()
    X_tr.insert(0,'ones',1)
    X_tr = X_tr.to_numpy(dtype=np.float64)
    for name, (theta, vldf, tldf) in results.items():
        preds = X_tr@ theta
        mse = mean_squared_error(y_train, preds)
        r2 = r2_score(y_train, preds)
        print(f"{name}: Train MSE={mse:.2f}, R2={r2:.4f}")
if __name__ == "__main__":
    df = load_data()
    x_train, y_train, x_val, y_val, x_test, y_test = preprocess(df)
    results = run_algorithms(x_train, y_train, x_val, y_val)
    evaluate(results, x_train, y_train)