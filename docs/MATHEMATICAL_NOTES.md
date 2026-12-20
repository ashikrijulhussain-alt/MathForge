# Mathematical Notes

## Linear regression
For design matrix X, weights w, bias b and target y:
\[
\hat y=Xw+b,\qquad J(w,b)=\frac{1}{n}\sum_{i=1}^{n}(\hat y_i-y_i)^2.
\]
Writing e=Xw+b-y:
\[
\nabla_w J=\frac{2}{n}X^T e,\qquad
\frac{\partial J}{\partial b}=\frac{2}{n}\sum_i e_i.
\]

## Gradient descent
\[
\theta_{t+1}=\theta_t-\alpha\nabla J(\theta_t).
\]
The learning rate alpha controls step size.

## Momentum
\[
v_t=\beta v_{t-1}+g_t,\qquad \theta_{t+1}=\theta_t-\alpha v_t.
\]

## RMSProp
\[
s_t=\beta s_{t-1}+(1-\beta)g_t^2,\quad
\theta_{t+1}=\theta_t-\alpha g_t/(\sqrt{s_t}+\epsilon).
\]

## Adam
\[
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\quad
v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2.
\]
\[
\hat m_t=m_t/(1-\beta_1^t),\quad
\hat v_t=v_t/(1-\beta_2^t),\quad
\theta_{t+1}=\theta_t-\alpha\hat m_t/(\sqrt{\hat v_t}+\epsilon).
\]

## Logistic regression
p=sigmoid(Xw+b). Binary cross-entropy:
\[
J=-\frac1n\sum_i[y_i\log p_i+(1-y_i)\log(1-p_i)].
\]
Its gradients are X^T(p-y)/n and mean(p-y).

## Numerical gradient checking
\[
\frac{\partial J}{\partial\theta_j}\approx
\frac{J(\theta+h e_j)-J(\theta-h e_j)}{2h}.
\]
This is a debugging check, not a replacement for analytical derivation.
