import argparse
import json
import os
import time

import numpy as np

from data import load_mnist

ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(ROOT, "models", "numpy_mlp.npz")
HISTORY_PATH = os.path.join(ROOT, "results", "numpy_history.json")


def relu(z):
    return np.maximum(0, z)


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def cross_entropy(probs, y):
    return -np.mean(np.log(probs[np.arange(len(y)), y] + 1e-12))


class NumpyMLP:
    def __init__(self, sizes=(784, 256, 128, 10), dropout=0.2, seed=0):
        rng = np.random.default_rng(seed)
        self.sizes = sizes
        self.dropout = dropout
        self.params = {}
        for i in range(len(sizes) - 1):
            self.params[f"W{i}"] = rng.standard_normal((sizes[i], sizes[i + 1])).astype(np.float32) * np.sqrt(2.0 / sizes[i])
            self.params[f"b{i}"] = np.zeros((1, sizes[i + 1]), dtype=np.float32)
        self.n_layers = len(sizes) - 1

    def forward(self, x, train=False, rng=None):
        cache = {"a0": x}
        a = x
        for i in range(self.n_layers):
            z = a @ self.params[f"W{i}"] + self.params[f"b{i}"]
            cache[f"z{i}"] = z
            if i == self.n_layers - 1:
                a = softmax(z)
            else:
                a = relu(z)
                if train and self.dropout > 0:
                    mask = (rng.random(a.shape) > self.dropout).astype(np.float32) / (1 - self.dropout)
                    a = a * mask
                    cache[f"mask{i}"] = mask
            cache[f"a{i + 1}"] = a
        return a, cache

    def backward(self, cache, y):
        grads = {}
        n = len(y)
        dz = cache[f"a{self.n_layers}"].copy()
        dz[np.arange(n), y] -= 1
        dz /= n
        for i in reversed(range(self.n_layers)):
            grads[f"W{i}"] = cache[f"a{i}"].T @ dz
            grads[f"b{i}"] = dz.sum(axis=0, keepdims=True)
            if i > 0:
                da = dz @ self.params[f"W{i}"].T
                if f"mask{i - 1}" in cache:
                    da = da * cache[f"mask{i - 1}"]
                dz = da * (cache[f"z{i - 1}"] > 0)
        return grads

    def predict_proba(self, x):
        return self.forward(x.reshape(len(x), -1))[0]

    def predict(self, x):
        return self.predict_proba(x).argmax(axis=1)

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez(path, sizes=np.array(self.sizes), **self.params)

    @classmethod
    def load(cls, path):
        data = np.load(path)
        model = cls(tuple(int(s) for s in data["sizes"]))
        for k in model.params:
            model.params[k] = data[k]
        return model


class Adam:
    def __init__(self, params, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr, self.beta1, self.beta2, self.eps = lr, beta1, beta2, eps
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, params, grads):
        self.t += 1
        for k in params:
            self.m[k] = self.beta1 * self.m[k] + (1 - self.beta1) * grads[k]
            self.v[k] = self.beta2 * self.v[k] + (1 - self.beta2) * grads[k] ** 2
            m_hat = self.m[k] / (1 - self.beta1 ** self.t)
            v_hat = self.v[k] / (1 - self.beta2 ** self.t)
            params[k] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


def evaluate(model, x, y, batch_size=1000):
    losses, correct = [], 0
    for i in range(0, len(x), batch_size):
        probs = model.predict_proba(x[i:i + batch_size])
        losses.append(cross_entropy(probs, y[i:i + batch_size]) * len(probs))
        correct += (probs.argmax(axis=1) == y[i:i + batch_size]).sum()
    return float(sum(losses) / len(x)), float(correct / len(x))


def gradient_check():
    rng = np.random.default_rng(1)
    model = NumpyMLP((6, 5, 4, 3), seed=1)
    for k in model.params:
        model.params[k] = model.params[k].astype(np.float64)
    x = rng.standard_normal((8, 6))
    y = rng.integers(0, 3, 8)
    _, cache = model.forward(x)
    grads = model.backward(cache, y)
    eps = 1e-5
    worst = 0.0
    for k, p in model.params.items():
        it = np.nditer(p, flags=["multi_index"])
        for _ in it:
            idx = it.multi_index
            old = p[idx]
            p[idx] = old + eps
            plus = cross_entropy(model.forward(x)[0], y)
            p[idx] = old - eps
            minus = cross_entropy(model.forward(x)[0], y)
            p[idx] = old
            numeric = (plus - minus) / (2 * eps)
            rel = abs(numeric - grads[k][idx]) / max(1e-8, abs(numeric) + abs(grads[k][idx]))
            worst = max(worst, rel)
    print(f"Gradient check: worst relative error = {worst:.2e} ({'PASS' if worst < 1e-5 else 'FAIL'})")


def train(epochs=15, batch_size=128, lr=1e-3, dropout=0.2, lr_decay=True, seed=0, save=True):
    (x_train, y_train), (x_val, y_val), (x_test, y_test) = load_mnist()
    x_train = x_train.reshape(len(x_train), -1)
    x_val = x_val.reshape(len(x_val), -1)
    x_test = x_test.reshape(len(x_test), -1)

    model = NumpyMLP(dropout=dropout, seed=seed)
    opt = Adam(model.params, lr=lr)
    rng = np.random.default_rng(seed)
    model_path = MODEL_PATH if save else MODEL_PATH.replace(".npz", "_experiment.npz")
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val = 0.0

    for epoch in range(1, epochs + 1):
        start = time.time()
        opt.lr = lr * (0.5 ** ((epoch - 1) // 5)) if lr_decay else lr
        perm = rng.permutation(len(x_train))
        epoch_loss, epoch_correct = 0.0, 0
        for i in range(0, len(x_train), batch_size):
            idx = perm[i:i + batch_size]
            xb, yb = x_train[idx], y_train[idx]
            probs, cache = model.forward(xb, train=True, rng=rng)
            epoch_loss += cross_entropy(probs, yb) * len(idx)
            epoch_correct += (probs.argmax(axis=1) == yb).sum()
            grads = model.backward(cache, yb)
            opt.step(model.params, grads)

        train_loss = epoch_loss / len(x_train)
        train_acc = epoch_correct / len(x_train)
        val_loss, val_acc = evaluate(model, x_val, y_val)
        history["train_loss"].append(float(train_loss))
        history["train_acc"].append(float(train_acc))
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        saved = ""
        if val_acc > best_val:
            best_val = val_acc
            model.save(model_path)
            saved = "  * saved"
        print(f"Epoch {epoch:2d}/{epochs} | train loss {train_loss:.4f} acc {train_acc:.4f} | "
              f"val loss {val_loss:.4f} acc {val_acc:.4f} | {time.time() - start:.1f}s{saved}")

    best = NumpyMLP.load(model_path)
    test_loss, test_acc = evaluate(best, x_test, y_test)
    history["test_loss"], history["test_acc"] = test_loss, test_acc
    if save:
        os.makedirs(os.path.dirname(HISTORY_PATH), exist_ok=True)
        with open(HISTORY_PATH, "w") as f:
            json.dump(history, f, indent=2)
    else:
        os.remove(model_path)
    print(f"\nBest val acc: {best_val:.4f} | Test loss {test_loss:.4f} | Test acc {test_acc:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Neural network from scratch in NumPy for MNIST")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--no-lr-decay", action="store_true")
    parser.add_argument("--experiment", action="store_true", help="train without overwriting the saved model")
    parser.add_argument("--gradcheck", action="store_true", help="verify backprop against numerical gradients")
    args = parser.parse_args()
    if args.gradcheck:
        gradient_check()
    else:
        train(args.epochs, args.batch_size, args.lr, args.dropout, not args.no_lr_decay, save=not args.experiment)
