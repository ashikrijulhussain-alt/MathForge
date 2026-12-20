import numpy as np
from mathforge.core.validation import validate_xy

def mean_squared_error(y, prediction):
    y, prediction = np.asarray(y, float), np.asarray(prediction, float)
    if y.shape != prediction.shape or y.size == 0:
        raise ValueError("Targets and predictions must have equal non-empty shapes.")
    return float(np.mean((prediction-y)**2))

def mse_gradient(X, y, weights, bias):
    X, y = validate_xy(X, y)
    error = X @ weights + bias - y
    return 2*X.T@error/y.size, float(2*np.mean(error))
