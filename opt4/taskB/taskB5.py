import numpy as np
import matplotlib.pyplot as plt

data = np.loadtxt('covid-19-USA.txt')
x = np.arange(1, 100)
y = data[:99] / 1_000_000.0

def f(th, x):
    return th[0] * np.exp(-th[1] * (x - th[2])**2)

def res(th, x, y):
    return f(th, x) - y

def obj(th, x, y):
    r = res(th, x, y)
    return 0.5 * np.dot(r, r)

def grad(th, x, y):
    r = res(th, x, y)
    e = np.exp(-th[1] * (x - th[2])**2)
    J = np.vstack([
        e,
        -th[0] * (x - th[2])**2 * e,
        2 * th[0] * th[1] * (x - th[2]) * e
    ]).T
    return J.T @ r

def jac(th, x):
    e = np.exp(-th[1] * (x - th[2])**2)
    return np.vstack([
        e,
        -th[0] * (x - th[2])**2 * e,
        2 * th[0] * th[1] * (x - th[2]) * e
    ]).T

def line_search(th, p, x, y, a0=1.0, c=1e-4, tau=0.5, max_iter=30):
    a = a0
    F0 = obj(th, x, y)
    g = grad(th, x, y)
    for _ in range(max_iter):
        new_th = th + a * p
        F_new = obj(new_th, x, y)
        if F_new <= F0 + c * a * np.dot(g, p):
            return a
        a *= tau
    return a

# Steepest Descent optimizer
def sd(th0, x, y, max_iter=500, tol=1e-3):
    th = th0.copy()
    g0 = grad(th, x, y)
    g0_norm = np.linalg.norm(g0)

    F_hist, g_hist = [], []

    for k in range(max_iter):
        g = grad(th, x, y)
        g_norm = np.linalg.norm(g)
        F = obj(th, x, y)

        F_hist.append(F)
        g_hist.append(g_norm)

        if g_norm / g0_norm < tol:
            print(f"SD converged at iter {k}")
            break

        p = -g
        a = line_search(th, p, x, y, a0=0.5)
        th += a * p

    return th, F_hist, g_hist

# Gauss-Newton optimizer
def gn(th0, x, y, max_iter=500, tol=1e-3, mu=1e-4):
    th = th0.copy()
    g0 = grad(th, x, y)
    g0_norm = np.linalg.norm(g0)

    F_hist, g_hist = [], []

    for k in range(max_iter):
        r = res(th, x, y)
        J = jac(th, x)
        g = J.T @ r
        g_norm = np.linalg.norm(g)
        F = 0.5 * np.dot(r, r)

        F_hist.append(F)
        g_hist.append(g_norm)

        if g_norm / g0_norm < tol:
            print(f"GN converged at iter {k}")
            break

        H = J.T @ J + mu * np.eye(len(th))
        p = -np.linalg.solve(H, g)
        a = line_search(th, p, x, y, a0=1.0)
        th += a * p

    return th, F_hist, g_hist

th0 = np.array([1.0, 0.001, 110.0])
th_sd, F_sd, G_sd = sd(th0, x, y)
th_gn, F_gn, G_gn = gn(th0, x, y)

plt.figure(figsize=(12,5))

plt.subplot(1,2,1)
plt.plot(F_sd, label='SD')
plt.plot(F_gn, label='GN')
plt.xlabel('Iteration')
plt.ylabel('Objective F(θ)')
plt.title('Objective Convergence')
plt.legend()
plt.grid(True)

plt.subplot(1,2,2)
plt.semilogy(G_sd, label='SD')
plt.semilogy(G_gn, label='GN')
plt.xlabel('Iteration')
plt.ylabel('||∇F(θ)|| (log scale)')
plt.title('Gradient Norm Convergence')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()
