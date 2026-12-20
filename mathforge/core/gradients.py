import numpy as np

def central_difference_gradient(function, x, h=1e-5):
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or h <= 0:
        raise ValueError("x must be a vector and h must be positive.")
    grad = np.empty_like(x)
    for i in range(x.size):
        xp, xm = x.copy(), x.copy()
        xp[i] += h
        xm[i] -= h
        grad[i] = (function(xp) - function(xm)) / (2*h)
    return grad

def gradient_check(function, analytic, x, atol=1e-6, rtol=1e-5):
    numeric = central_difference_gradient(function, x)
    analytic = np.asarray(analytic, dtype=float)
    if analytic.shape != numeric.shape:
        raise ValueError("Gradient shapes differ.")
    return {"passed": bool(np.allclose(analytic, numeric, atol=atol, rtol=rtol)),
            "analytic": analytic, "numeric": numeric,
            "max_absolute_error": float(np.max(np.abs(analytic-numeric)))}
