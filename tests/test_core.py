import numpy as np
from mathforge.core import central_difference_gradient,gradient_check

def test_central_difference():
    f=lambda x:x[0]**2+3*x[1]**2
    assert np.allclose(central_difference_gradient(f,[2.,3.]),[4.,18.],atol=1e-5)

def test_gradient_check():
    x=np.array([2.,3.]); f=lambda z:z[0]**2+3*z[1]**2+4*z[0]*z[1]
    g=np.array([2*x[0]+4*x[1],6*x[1]+4*x[0]])
    assert gradient_check(f,g,x)['passed']
