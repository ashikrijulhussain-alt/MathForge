import numpy as np
from mathforge.core import gradient_check
f=lambda z:z[0]**2+3*z[1]**2+4*z[0]*z[1]
x=np.array([2.,3.]); g=np.array([2*x[0]+4*x[1],6*x[1]+4*x[0]])
print(gradient_check(f,g,x))
