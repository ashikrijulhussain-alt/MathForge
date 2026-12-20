import numpy as np

class GradientDescent:
    def __init__(self, learning_rate=0.01):
        if learning_rate <= 0: raise ValueError("learning_rate must be positive")
        self.lr = learning_rate
    def reset(self): pass
    def update(self, p, g): return np.asarray(p)-self.lr*np.asarray(g)

class Momentum:
    def __init__(self, learning_rate=0.01, beta=0.9):
        if learning_rate <= 0 or not 0 <= beta < 1: raise ValueError("Invalid hyperparameters")
        self.lr, self.beta = learning_rate, beta
        self.reset()
    def reset(self): self.v = None
    def update(self, p, g):
        p, g = np.asarray(p), np.asarray(g)
        if self.v is None: self.v = np.zeros_like(p)
        self.v = self.beta*self.v+g
        return p-self.lr*self.v

class RMSProp:
    def __init__(self, learning_rate=0.001, beta=0.9, epsilon=1e-8):
        self.lr, self.beta, self.eps = learning_rate, beta, epsilon
        self.reset()
    def reset(self): self.s = None
    def update(self, p, g):
        p, g = np.asarray(p), np.asarray(g)
        if self.s is None: self.s = np.zeros_like(p)
        self.s = self.beta*self.s+(1-self.beta)*g*g
        return p-self.lr*g/(np.sqrt(self.s)+self.eps)

class Adam:
    def __init__(self, learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8):
        self.lr, self.b1, self.b2, self.eps = learning_rate, beta1, beta2, epsilon
        self.reset()
    def reset(self): self.m = self.v = None; self.t = 0
    def update(self, p, g):
        p, g = np.asarray(p), np.asarray(g)
        if self.m is None: self.m, self.v = np.zeros_like(p), np.zeros_like(p)
        self.t += 1
        self.m = self.b1*self.m+(1-self.b1)*g
        self.v = self.b2*self.v+(1-self.b2)*g*g
        mh = self.m/(1-self.b1**self.t)
        vh = self.v/(1-self.b2**self.t)
        return p-self.lr*mh/(np.sqrt(vh)+self.eps)
