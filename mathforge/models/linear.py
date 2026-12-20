import numpy as np
from mathforge.core.validation import validate_xy
from mathforge.losses.regression import mse_gradient, mean_squared_error
from mathforge.optimizers import Adam

class LinearRegression:
    def __init__(self, optimizer=None):
        self.optimizer = optimizer or Adam()
    def fit(self, X, y, epochs=500):
        X, y = validate_xy(X, y)
        if epochs < 1: raise ValueError("epochs must be positive")
        w, b = np.zeros(X.shape[1]), 0.0
        self.optimizer.reset()
        self.history_ = []
        for _ in range(epochs):
            dw, db = mse_gradient(X, y, w, b)
            params = self.optimizer.update(np.r_[w,b], np.r_[dw,db])
            w, b = params[:-1], float(params[-1])
            self.history_.append(mean_squared_error(y, X@w+b))
        self.weights_, self.bias_ = w, b
        return self
    def predict(self, X):
        if not hasattr(self, "weights_"): raise RuntimeError("Fit the model first")
        X = np.asarray(X, float)
        if X.ndim != 2 or X.shape[1] != self.weights_.size: raise ValueError("Invalid X shape")
        return X@self.weights_+self.bias_
