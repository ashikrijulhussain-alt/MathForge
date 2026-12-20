import numpy as np
from mathforge.core.validation import validate_xy
from mathforge.losses.classification import sigmoid, binary_cross_entropy, logistic_gradient
from mathforge.optimizers import Adam

class LogisticRegression:
    def __init__(self, optimizer=None, threshold=0.5):
        self.optimizer = optimizer or Adam()
        self.threshold = threshold
    def fit(self, X, y, epochs=500):
        X, y = validate_xy(X, y)
        if not np.isin(y, [0,1]).all(): raise ValueError("y must contain 0 and 1")
        w, b = np.zeros(X.shape[1]), 0.0
        self.optimizer.reset()
        self.history_ = []
        for _ in range(epochs):
            dw, db = logistic_gradient(X, y, w, b)
            params = self.optimizer.update(np.r_[w,b], np.r_[dw,db])
            w, b = params[:-1], float(params[-1])
            self.history_.append(binary_cross_entropy(y, sigmoid(X@w+b)))
        self.weights_, self.bias_ = w, b
        return self
    def predict_proba(self, X): return sigmoid(np.asarray(X)@self.weights_+self.bias_)
    def predict(self, X): return (self.predict_proba(X) >= self.threshold).astype(int)
