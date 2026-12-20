import numpy as np
from mathforge.datasets import make_linear_data
from mathforge.models import LinearRegression
from mathforge.optimizers import Adam

def test_linear_regression_recovers_parameters():
    X,y,w,b=make_linear_data(500,noise=.01,seed=8)
    model=LinearRegression(Adam(.05)).fit(X,y,epochs=1000)
    assert np.allclose(model.weights_,w,atol=.08)
    assert abs(model.bias_-b)<.08
