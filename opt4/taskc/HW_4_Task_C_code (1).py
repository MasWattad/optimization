import numpy as np
import struct
from array import array
import os
from os.path import join
import matplotlib.pyplot as plt

# ======== MNIST Loader ============
class MnistDataloader(object):
    def __init__(self, training_images_filepath, training_labels_filepath,
                 test_images_filepath, test_labels_filepath):
        self.training_images_filepath = training_images_filepath
        self.training_labels_filepath = training_labels_filepath
        self.test_images_filepath = test_images_filepath
        self.test_labels_filepath = test_labels_filepath

    def read_images_labels(self, images_filepath, labels_filepath):
        with open(labels_filepath, 'rb') as file:
            magic, size = struct.unpack(">II", file.read(8))
            labels = array("B", file.read())
        with open(images_filepath, 'rb') as file:
            magic, size, rows, cols = struct.unpack(">IIII", file.read(16))
            image_data = array("B", file.read())
        images = [np.array(image_data[i * rows * cols:(i + 1) * rows * cols]).reshape(28, 28)
                  for i in range(size)]
        return images, labels

    def load_data(self):
        x_train, y_train = self.read_images_labels(self.training_images_filepath, self.training_labels_filepath)
        x_test, y_test = self.read_images_labels(self.test_images_filepath, self.test_labels_filepath)
        return (x_train, y_train), (x_test, y_test)

# ======== TASK C 1 ============
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def logistic_regression(w, b, X, y):
    n, m = X.shape
    z = w @ X + b
    p = sigmoid(z)
    loss = -np.sum(y * np.log(p + 1e-10) + (1 - y) * np.log(1 - p + 1e-10))
    error = p - y
    grad_w = X @ error.T
    grad_b = np.sum(error)
    grad = np.concatenate([grad_w, [grad_b]])
    S = np.diag(p * (1 - p))
    X_ext = np.vstack([X, np.ones(m)])
    H = X_ext @ S @ X_ext.T
    return loss, grad, H

# ======== TASK C 2 ============
def grad_check(w, b, X, y, eps=1e-5):
    print("==> Gradient Check:")
    _, grad, _ = logistic_regression(w, b, X, y)
    n = w.size
    grad_numeric = np.zeros(n + 1)

    for i in range(n):
        w_eps = w.copy()
        w_eps[i] += eps
        loss_plus, _, _ = logistic_regression(w_eps, b, X, y)
        w_eps[i] -= 2 * eps
        loss_minus, _, _ = logistic_regression(w_eps, b, X, y)
        grad_numeric[i] = (loss_plus - loss_minus) / (2 * eps)

    loss_plus, _, _ = logistic_regression(w, b + eps, X, y)
    loss_minus, _, _ = logistic_regression(w, b - eps, X, y)
    grad_numeric[-1] = (loss_plus - loss_minus) / (2 * eps)

    print("Diff norm:", np.linalg.norm(grad - grad_numeric))
    assert np.allclose(grad, grad_numeric, atol=1e-4)
    print("✓ Gradient check passed\n")

def hessian_check(w, b, X, y, eps=1e-5):
    print("==> Hessian Check:")
    _, grad, H = logistic_regression(w, b, X, y)
    n = w.size
    H_numeric = np.zeros((n + 1, n + 1))

    for j in range(n):
        w_eps = w.copy()
        w_eps[j] += eps
        _, grad_plus, _ = logistic_regression(w_eps, b, X, y)
        w_eps[j] -= 2 * eps
        _, grad_minus, _ = logistic_regression(w_eps, b, X, y)
        H_numeric[:, j] = (grad_plus - grad_minus) / (2 * eps)

    _, grad_plus, _ = logistic_regression(w, b + eps, X, y)
    _, grad_minus, _ = logistic_regression(w, b - eps, X, y)
    H_numeric[:, -1] = (grad_plus - grad_minus) / (2 * eps)

    print("Diff norm:", np.linalg.norm(H - H_numeric))
    assert np.allclose(H, H_numeric, atol=1e-4)
    print("✓ Hessian check passed")

# ======== TASK C 3 ============
def run_pca_and_plot(X_raw, p=50):
    X_raw = np.array([img.flatten() / 255.0 - 0.5 for img in X_raw]).T
    m = X_raw.shape[1]
    Theta = (1 / m) * (X_raw @ X_raw.T)
    eigvals, eigvecs = np.linalg.eigh(Theta)
    idx = np.argsort(eigvals)[::-1]
    eigvals = eigvals[idx]
    eigvecs = eigvecs[:, idx]
    singular_values = np.sqrt(np.maximum(eigvals, 0))
    plt.figure(figsize=(10, 5))
    plt.plot(singular_values, 'bo-', markersize=2)
    plt.title("Singular Values of Covariance Matrix")
    plt.xlabel("Index")
    plt.ylabel("Singular Value")
    plt.grid(True)
    plt.show()
    Up = eigvecs[:, :p]
    xi = X_raw[:, 0]
    zi = Up.T @ xi
    xi_rec = Up @ zi
    show_side_by_side(xi + 0.5, xi_rec + 0.5)

def show_side_by_side(img1, img2, title1="Original", title2="Reconstructed"):
    fig, axs = plt.subplots(1, 2, figsize=(8, 4))
    axs[0].imshow(img1.reshape(28, 28), cmap='gray')
    axs[0].set_title(title1)
    axs[1].imshow(img2.reshape(28, 28), cmap='gray')
    axs[1].set_title(title2)
    for ax in axs:
        ax.axis('off')
    plt.show()


# === Task C.4 Binary Classification with PCA ===
def logistic_loss(w, X, y, lambd):
    z = w @ X
    p = 1 / (1 + np.exp(-z))
    return -np.mean(y * np.log(p + 1e-10) + (1 - y) * np.log(1 - p + 1e-10)) + 0.5 * lambd * np.sum(w ** 2)

def logistic_grad(w, X, y, lambd):
    z = w @ X
    p = 1 / (1 + np.exp(-z))
    return X @ (p - y).T / X.shape[1] + lambd * w

def logistic_hessian(w, X, lambd):
    z = w @ X
    p = 1 / (1 + np.exp(-z))
    S = np.diag(p * (1 - p))  # ← make diagonal matrix
    return X @ S @ X.T / X.shape[1] + lambd * np.eye(X.shape[0])


def armijo_line_search(f, grad_f, w, d, X, y, lambd, alpha0=1.0, beta=0.5, sigma=1e-4):
    alpha = alpha0
    f_w = f(w, X, y, lambd)
    grad_dot_d = grad_f(w, X, y, lambd) @ d
    while f(w + alpha * d, X, y, lambd) > f_w + sigma * alpha * grad_dot_d:
        alpha *= beta
    return alpha

def solve_logistic(X_train, y_train, X_val, y_val, method="gd", lambd=1e-4, max_iter=100):
    n = X_train.shape[0]
    w = np.zeros(n)
    train_loss, val_loss, train_grad_norm, val_grad_norm = [], [], [], []
    for k in range(max_iter):
        grad = logistic_grad(w, X_train, y_train, lambd)
        loss = logistic_loss(w, X_train, y_train, lambd)
        train_loss.append(loss)
        train_grad_norm.append(np.linalg.norm(grad))
        val_loss.append(logistic_loss(w, X_val, y_val, lambd))
        val_grad_norm.append(np.linalg.norm(logistic_grad(w, X_val, y_val, lambd)))
        if method == "gd":
            d = -grad
        elif method == "newton":
            H = logistic_hessian(w, X_train, lambd)
            d = -np.linalg.solve(H, grad)
        alpha = armijo_line_search(logistic_loss, logistic_grad, w, d, X_train, y_train, lambd, alpha0=1.0 if method == "newton" else 0.1)
        w += alpha * d
        w = np.clip(w, -1, 1)
        if train_grad_norm[-1] < 1e-3:
            break
    return w, train_loss, train_grad_norm, val_loss, val_grad_norm

def plot_convergence(train_loss, val_loss, train_grad, val_grad, title):
    fig, axs = plt.subplots(1, 2, figsize=(12, 4))
    axs[0].plot(train_loss, label="Train"); axs[0].plot(val_loss, label="Validation")
    axs[0].set_title(f"{title} - Loss"); axs[0].legend()
    axs[1].semilogy(train_grad, label="Train"); axs[1].semilogy(val_grad, label="Validation")
    axs[1].set_title(f"{title} - Gradient Norm"); axs[1].legend()
    plt.tight_layout(); plt.show()

def prepare_binary_pca_data(x_data, y_data, digit1, digit2, m_train=2000, m_val=500, p=50):
    indices = [i for i, y in enumerate(y_data) if y == digit1 or y == digit2]
    images = [x_data[i].flatten() / 255.0 - 0.5 for i in indices]
    labels = [1 if y_data[i] == digit2 else 0 for i in indices]
    X_all = np.array(images).T
    y_all = np.array(labels)
    X_train = X_all[:, :m_train]
    y_train = y_all[:m_train]
    X_val = X_all[:, m_train:m_train + m_val]
    y_val = y_all[m_train:m_train + m_val]
    Theta = (1 / m_train) * (X_train @ X_train.T)
    eigvals, eigvecs = np.linalg.eigh(Theta)
    idx = np.argsort(eigvals)[::-1]
    Up = eigvecs[:, idx[:p]]
    Z_train = Up.T @ X_train
    Z_val = Up.T @ X_val
    return Z_train, y_train, Z_val, y_val

def run_task_c4_for_digits(x_train, y_train, digit_pair):
    print(f"===> Running classification for digits {digit_pair[0]} vs {digit_pair[1]}")
    Z_train, y_train_bin, Z_val, y_val_bin = prepare_binary_pca_data(x_train, y_train, digit_pair[0], digit_pair[1])
    for method in ["gd", "newton"]:
        print(f"\nMethod: {method.upper()}")
        w, train_loss, train_grad, val_loss, val_grad = solve_logistic(Z_train, y_train_bin, Z_val, y_val_bin, method=method, lambd=1e-4)
        plot_convergence(train_loss, val_loss, train_grad, val_grad, f"{digit_pair[0]} vs {digit_pair[1]} ({method})")

# === Main Execution ===
if __name__ == "__main__":
    # Load MNIST
    cwd = os.getcwd()  # gets current folder (should be HW4/)
    data_dir = join(cwd, "MNIST")  # goes into MNIST/

    train_images = join(data_dir, "train-images-idx3-ubyte")
    train_labels = join(data_dir, "train-labels-idx1-ubyte")
    test_images = join(data_dir, "t10k-images-idx3-ubyte")
    test_labels = join(data_dir, "t10k-labels-idx1-ubyte")

    mnist_dataloader = MnistDataloader(train_images, train_labels, test_images, test_labels)
    (x_train, y_train), (x_test, y_test) = mnist_dataloader.load_data()



    # Task C.1 & C.2 checks
    m = 10
    X_small = np.array([x_train[i].flatten() / 255.0 for i in range(m)]).T
    y_small = np.array([1 if y_train[i] == 1 else 0 for i in range(m)])
    np.random.seed(0)
    w_init = np.random.randn(X_small.shape[0]) * 0.01
    b_init = 0.0
    grad_check(w_init, b_init, X_small, y_small)
    hessian_check(w_init, b_init, X_small, y_small)

    # Task C.3 PCA
    run_pca_and_plot(x_train[:30000], p=50)
 
    # Task C.4
    run_task_c4_for_digits(x_train, y_train, (0, 1))
    run_task_c4_for_digits(x_train, y_train, (8, 9))