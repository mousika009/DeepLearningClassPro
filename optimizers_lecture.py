"""
Lecture companion code: Gradient Descent, SGD, Momentum and Adam
Run:  python optimizers_lecture.py
Only needs NumPy (Matplotlib optional for the plot at the end).
"""
import numpy as np

# ------------------------------------------------------------------
# 1) Batch Gradient Descent on f(w) = (w - 3)^2
# ------------------------------------------------------------------
def f(w):
    return (w - 3) ** 2

def grad_f(w):
    return 2 * (w - 3)

def gradient_descent(w0=0.0, lr=0.1, steps=20):
    w = w0
    history = [w]
    for t in range(steps):
        w = w - lr * grad_f(w)          # w <- w - eta * dL/dw
        history.append(w)
    return w, history


# ------------------------------------------------------------------
# 2) Stochastic / mini-batch GD for linear regression  y = w*x + b
# ------------------------------------------------------------------
def make_data(n=200, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-2, 2, n)
    y = 2 * X + 1 + rng.normal(0, 0.3, n)   # true w = 2, b = 1
    return X, y

def sgd_linear_regression(X, y, lr=0.05, epochs=20, batch_size=1, seed=0):
    rng = np.random.default_rng(seed)
    w, b = 0.0, 0.0
    n = len(X)
    losses = []
    for epoch in range(epochs):
        idx = rng.permutation(n)                # shuffle every epoch
        for start in range(0, n, batch_size):
            batch = idx[start:start + batch_size]
            xb, yb = X[batch], y[batch]
            err = (w * xb + b) - yb             # prediction error
            dw = np.mean(err * xb)              # dL/dw for L = 1/2 * mean(err^2)
            db = np.mean(err)                   # dL/db
            w -= lr * dw
            b -= lr * db
        losses.append(0.5 * np.mean((w * X + b - y) ** 2))
    return w, b, losses


# ------------------------------------------------------------------
# 3) Momentum
# ------------------------------------------------------------------
def momentum(grad, w0, lr=0.1, beta=0.9, steps=100):
    w = np.array(w0, dtype=float)
    v = np.zeros_like(w)
    path = [w.copy()]
    for t in range(steps):
        g = grad(w)
        v = beta * v + g                        # velocity: running sum of gradients
        w = w - lr * v
        path.append(w.copy())
    return w, np.array(path)


# ------------------------------------------------------------------
# 4) Adam
# ------------------------------------------------------------------
def adam(grad, w0, lr=0.1, beta1=0.9, beta2=0.999, eps=1e-8, steps=100):
    w = np.array(w0, dtype=float)
    m = np.zeros_like(w)
    v = np.zeros_like(w)
    path = [w.copy()]
    for t in range(1, steps + 1):
        g = grad(w)
        m = beta1 * m + (1 - beta1) * g         # 1st moment (mean)
        v = beta2 * v + (1 - beta2) * g ** 2    # 2nd moment (uncentred variance)
        m_hat = m / (1 - beta1 ** t)            # bias correction
        v_hat = v / (1 - beta2 ** t)
        w = w - lr * m_hat / (np.sqrt(v_hat) + eps)
        path.append(w.copy())
    return w, np.array(path)


# ------------------------------------------------------------------
# 5) Plain GD (vector form) for the 2-D comparison
# ------------------------------------------------------------------
def gd(grad, w0, lr=0.1, steps=100):
    w = np.array(w0, dtype=float)
    path = [w.copy()]
    for t in range(steps):
        w = w - lr * grad(w)
        path.append(w.copy())
    return w, np.array(path)

# Elongated "ravine":  L(x, y) = x^2/20 + y^2
def ravine(w):
    return w[0] ** 2 / 20 + w[1] ** 2

def ravine_grad(w):
    return np.array([w[0] / 10, 2 * w[1]])


if __name__ == "__main__":
    # --- GD worked example
    w, hist = gradient_descent(w0=0.0, lr=0.1, steps=20)
    print("GD   first steps:", [round(h, 4) for h in hist[:4]], " final w =", round(w, 4))

    # --- SGD vs mini-batch vs batch
    X, y = make_data()
    for bs, name in [(1, "SGD (batch=1)"), (32, "Mini-batch 32"), (len(X), "Batch GD")]:
        w_, b_, L = sgd_linear_regression(X, y, lr=0.05, epochs=20, batch_size=bs)
        print(f"{name:15s} w={w_:.3f} b={b_:.3f} final loss={L[-1]:.4f}")

    # --- Optimizers on the ravine
    start = [-7.0, 2.0]
    for name, (wf, path) in {
        "GD":       gd(ravine_grad, start, lr=0.4, steps=60),
        "Momentum": momentum(ravine_grad, start, lr=0.1, beta=0.9, steps=60),
        "Adam":     adam(ravine_grad, start, lr=0.5, steps=60),
    }.items():
        print(f"{name:9s} after 60 steps: w={np.round(wf, 4)}  loss={ravine(wf):.2e}")
