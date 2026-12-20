import numpy as np
from mathforge.core.validation import validate_xy

def sigmoid(z):
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1/(1+np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez/(1+ez)
    return out

def binary_cross_entropy(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    if y.shape != p.shape or y.size == 0 or not np.isin(y, [0,1]).all():
        raise ValueError("Binary targets and probabilities must have equal non-empty shapes.")
    p = np.clip(p, 1e-12, 1-1e-12)
    return float(-np.mean(y*np.log(p)+(1-y)*np.log(1-p)))

def logistic_gradient(X, y, weights, bias):
    X, y = validate_xy(X, y)
    if not np.isin(y, [0,1]).all():
        raise ValueError("Targets must be binary.")
    error = sigmoid(X@weights+bias)-y
    return X.T@error/y.size, float(np.mean(error))
