from mathforge.datasets import make_linear_data
from mathforge.models import LinearRegression
from mathforge.optimizers import Adam
X,y,true_w,true_b=make_linear_data(n=500,noise=.03)
model=LinearRegression(Adam(.05)).fit(X,y,epochs=800)
print('True weights:',true_w,'Learned:',model.weights_)
print('True bias:',true_b,'Learned:',model.bias_)
print('Final MSE:',model.history_[-1])
