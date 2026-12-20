from mathforge.datasets import make_linear_data
from mathforge.experiments import compare_optimizers
from mathforge.optimizers import GradientDescent,Momentum,RMSProp,Adam
X,y,*_=make_linear_data(n=400)
opts={'GD':GradientDescent(.05),'Momentum':Momentum(.03),'RMSProp':RMSProp(.01),'Adam':Adam(.03)}
for r in compare_optimizers(X,y,opts,epochs=500): print(r['name'],'loss=',round(r['final_loss'],6),'seconds=',round(r['seconds'],4))
