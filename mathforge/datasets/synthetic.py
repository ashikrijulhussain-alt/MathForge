import numpy as np

def make_linear_data(n=200, noise=0.1, seed=42):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n,2))
    w = np.array([2.0,-3.0])
    y = X@w+1.25+rng.normal(scale=noise,size=n)
    return X, y, w, 1.25

def make_binary_data(n=300, seed=42):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n,2))
    probability = 1/(1+np.exp(-(1.8*X[:,0]-1.2*X[:,1]+0.2)))
    return X, (rng.random(n)<probability).astype(int)
