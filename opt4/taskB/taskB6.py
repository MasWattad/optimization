import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import approx_fprime

def f(th, x):
    a, b, c = th
    return a * np.exp(-0.001 * b * (x - 110 * c) ** 2)

def r(th, x, y): return f(th, x) - y
def F(th, x, y): return 0.5 * np.sum(r(th, x, y)**2)

# gradient & jacobian 
def grad(th, x, y):
    eps = np.sqrt(np.finfo(float).eps)
    return approx_fprime(th, lambda t: F(t, x, y), eps)

def jac(th, x):
    a, b, c = th
    z = x - 110 * c
    g = np.exp(-0.001 * b * z**2)
    J = np.zeros((len(x), 3))
    J[:, 0] = g
    J[:, 1] = -0.001 * a * z**2 * g
    J[:, 2] = 0.001 * a * b * 2 * z * 110 * g
    return J

# armijo line search
def armijo(th, d, x, y, g, a0=1.0, b=0.5, s=1e-4):
    a = a0
    f0 = F(th, x, y)
    while F(th + a * d, x, y) > f0 + s * a * np.dot(g, d):
        a *= b
    return a

# steepest descent 
def sd(th0, x, y, max_it=500, tol=1e-3):
    th = th0.copy()
    g0 = grad(th, x, y)
    hist_f, hist_g = [F(th, x, y)], [np.linalg.norm(g0)]

    for _ in range(max_it):
        g = grad(th, x, y)
        d = -g
        a = armijo(th, d, x, y, g, a0=0.1)
        th += a * d
        hist_f.append(F(th, x, y))
        hist_g.append(np.linalg.norm(g))
        if np.linalg.norm(g) / np.linalg.norm(g0) < tol:
            break
    return th, hist_f, hist_g

# gauss-newton 
def gn(th0, x, y, max_it=500, tol=1e-3):
    th = th0.copy()
    g0 = grad(th, x, y)
    hist_f, hist_g = [F(th, x, y)], [np.linalg.norm(g0)]

    for _ in range(max_it):
        res = r(th, x, y)
        J = jac(th, x)
        g = J.T @ res
        H = J.T @ J
        d = -np.linalg.solve(H, g)
        a = armijo(th, d, x, y, g, a0=1.0)
        th += a * d
        gk = grad(th, x, y)
        hist_f.append(F(th, x, y))
        hist_g.append(np.linalg.norm(gk))
        if np.linalg.norm(gk) / np.linalg.norm(g0) < tol:
            break
    return th, hist_f, hist_g

np.random.seed(0)
x = np.arange(1, 100)
true_th = [1.2, 2.5, 0.9]
y_clean = f(true_th, x)
y = y_clean + 0.02 * np.random.randn(len(x))

th0 = np.array([1.0, 1.0, 1.0])

th_sd, F_sd, G_sd = sd(th0, x, y)
th_gn, F_gn, G_gn = gn(th0, x, y)

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(F_sd, label="SD")
plt.plot(F_gn, label="GN")
plt.xlabel("Iteration")
plt.ylabel("Objective $F(\\theta^{(k)})$")
plt.title("Objective Convergence")
plt.legend()

plt.subplot(1, 2, 2)
plt.semilogy(G_sd, label="SD")
plt.semilogy(G_gn, label="GN")
plt.xlabel("Iteration")
plt.ylabel("Gradient Norm $\\|\\nabla F(\\theta^{(k)})\\|$")
plt.title("Gradient Norm Convergence")
plt.legend()

plt.tight_layout()
plt.show()
