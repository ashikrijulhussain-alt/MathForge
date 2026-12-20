import numpy as np

def validate_xy(X, y):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    if X.ndim != 2 or y.ndim != 1:
        raise ValueError("X must be 2-D and y must be 1-D.")
    if X.shape[0] == 0 or X.shape[0] != y.size or X.shape[1] == 0:
        raise ValueError("X and y must have compatible non-empty dimensions.")
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("Inputs must be finite.")
    return X, y
