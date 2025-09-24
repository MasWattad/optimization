import numpy as np
import matplotlib.pyplot as plt

# set random seed for reproducibility
np.random.seed(0)

# define problem dimensions
m, n = 100, 200        # m: number of rows (measurements), n: number of columns (variables)
non_zeros = 0.1        # 10% of the entries in x are non-zero
sigma = 0.05           # noise standard deviation

# generate random matrix A and sparse vector x_true
A = np.random.randn(m, n)
num_nonzeros = int(n * non_zeros)
nonzero_indices = np.random.permutation(n)[:num_nonzeros]
x_true = np.zeros(n)
x_true[nonzero_indices] = np.random.randn(num_nonzeros)

# normalize x_true such that ||Ax|| = 1
x_true = x_true / np.linalg.norm(A @ x_true)

# generate noisy measurements
noise = sigma * np.random.randn(m)
b = A @ x_true + noise

# compute λ₀ based on ||Aᵀb||_∞
lambda0 = 0.2 * np.linalg.norm(A.T @ b, ord=np.inf)
print(f"λ₀ used: {lambda0:.4f}")

# soft-thresholding function for ISTA
def soft_thresholding(vec, lam):
    return np.sign(vec) * np.maximum(np.abs(vec) - lam, 0)

# ista algorithm with optional warm start
def ista(A, b, lam, x_init=None):
    max_iter = 1000
    n = A.shape[1]
    x = np.zeros(n) if x_init is None else x_init.copy()

    # compute lipschitz constant L and step size
    L = np.linalg.norm(A.T @ A, 2)
    step_size = 1 / L

    # store history
    obj_history = []
    subgrad_norms = []
    x_sequence = []

    for i in range(max_iter):
        # gradient step
        gradient = A.T @ (A @ x - b)

        # soft-thresholding update
        x_next = soft_thresholding(x - step_size * gradient, lam * step_size)

        # objective function value
        residual = A @ x_next - b
        objective = 0.5 * np.linalg.norm(residual)**2 + lam * np.linalg.norm(x_next, 1)
        obj_history.append(objective)

        # subgradient norm (for convergence check)
        subgrad_term = soft_thresholding(x_next - step_size * (A.T @ (A @ x_next - b)), lam * step_size) - x_next
        subgrad_norm = np.linalg.norm(subgrad_term)
        subgrad_norms.append(subgrad_norm)
        x_sequence.append(x_next.copy())

        # stopping criterion
        if subgrad_norm < 1e-3:
            break

        x = x_next

    return x, obj_history, subgrad_norms, x_sequence

# run ista using λ₀
x_star, obj_vals, grad_norms, x_hist = ista(A, b, lambda0)

# compute mse and sparsity
mse = np.mean((x_true - x_star)**2)
nonzeros_hat = np.sum(x_true != 0)
nonzeros_star = np.sum(np.abs(x_star) > 1e-4)

print(f"MSE: {mse:.6f}")
print(f"Sparsity: x̂ has {nonzeros_hat} non-zeros, x* has {nonzeros_star} non-zeros")

# plot true vs recovered signal
plt.figure(figsize=(10, 4))
plt.stem(x_true, linefmt='g-', markerfmt='go', basefmt='k-', label='True x̂')
plt.stem(x_star, linefmt='r--', markerfmt='ro', basefmt='k-', label='Recovered x*')
plt.title("True vs Recovered x")
plt.xlabel("Index")
plt.ylabel("Value")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# plot objective value over iterations
plt.figure()
plt.plot(obj_vals)
plt.title("Objective Value over Iterations")
plt.xlabel("Iteration")
plt.ylabel("Objective Value")
plt.grid(True)
plt.tight_layout()
plt.show()

# plot subgradient norm to monitor convergence
plt.figure()
plt.semilogy(grad_norms)
plt.title("Subgradient Norm over Iterations")
plt.xlabel("Iteration")
plt.ylabel("Subgradient Norm")
plt.grid(True)
plt.tight_layout()
plt.show()

# task 2: evaluate reconstruction quality across different λ values
lambda_factors = np.logspace(-2, 2, 40)         # test λ values from 0.01*λ₀ to 100*λ₀
lambdas = lambda0 * lambda_factors
mselist = []
fscorelist = []
prev_x = np.zeros(n)                            # warm start

for lam in lambdas:
    x_lam, _, _, _ = ista(A, b, lam, x_init=prev_x)
    
    # threshold small values to zero
    x_lam[np.abs(x_lam) < 1e-4] = 0

    # compute mse
    mse = np.mean((x_true - x_lam)**2)
    mselist.append(mse)

    # compute f-score
    psupport = set(np.flatnonzero(x_lam))
    truesupport = set(np.flatnonzero(x_true))
    tp = len(psupport & truesupport)
    fp = len(psupport - truesupport)
    fn = len(truesupport - psupport)

    if (2 * tp + fp + fn) == 0:
        fscore = 1.0
    else:
        fscore = (2 * tp) / (2 * tp + fp + fn)

    fscorelist.append(fscore)
    prev_x = x_lam  # use warm start

# plot mse vs λ
plt.figure()
plt.plot(lambdas, mselist, marker='o')
plt.xscale('log')
plt.xlabel('λ')
plt.ylabel('MSE')
plt.title('MSE vs λ')
plt.grid(True)
plt.tight_layout()
plt.show()

# plot f-score vs λ
plt.figure()
plt.plot(lambdas, fscorelist, marker='o', color='purple')
plt.xscale('log')
plt.xlabel('λ')
plt.ylabel('F-score')
plt.title('F-score vs λ')
plt.grid(True)
plt.tight_layout()
plt.show()

# find optimal lambdas
best_mse_lambda = lambdas[np.argmin(mselist)]
best_fscore_lambda = lambdas[np.argmax(fscorelist)]

print(f"Optimal λ for MSE: {best_mse_lambda:.4f}")
print(f"Optimal λ for F-score: {best_fscore_lambda:.4f}")
