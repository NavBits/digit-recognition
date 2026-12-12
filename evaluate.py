import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from data import load_mnist
from numpy_mlp import MODEL_PATH as NUMPY_MODEL_PATH, NumpyMLP
from pytorch_cnn import load_model, to_tensor

ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(ROOT, "results")
COLORS = {"NumPy MLP (from scratch)": "#257de0", "PyTorch CNN": "#f47230"}
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT_2, "axes.edgecolor": GRID,
    "xtick.color": TEXT_2, "ytick.color": TEXT_2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "figure.facecolor": "white",
})


def confusion(y_true, y_pred, n=10):
    cm = np.zeros((n, n), dtype=int)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def cnn_predict(model, x, batch_size=1000):
    preds = []
    with torch.no_grad():
        for i in range(0, len(x), batch_size):
            preds.append(model(to_tensor(x[i:i + batch_size])).argmax(1).numpy())
    return np.concatenate(preds)


def plot_curves(histories):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name, h in histories.items():
        epochs = range(1, len(h["train_loss"]) + 1)
        c = COLORS[name]
        axes[0].plot(epochs, h["train_loss"], color=c, lw=2, ls="--", alpha=0.7, label=f"{name} - train")
        axes[0].plot(epochs, h["val_loss"], color=c, lw=2, label=f"{name} - validation")
        axes[1].plot(epochs, np.array(h["train_acc"]) * 100, color=c, lw=2, ls="--", alpha=0.7, label=f"{name} - train")
        axes[1].plot(epochs, np.array(h["val_acc"]) * 100, color=c, lw=2, label=f"{name} - validation")
    axes[0].set(title="Loss per epoch", xlabel="Epoch", ylabel="Cross-entropy loss")
    axes[1].set(title="Accuracy per epoch", xlabel="Epoch", ylabel="Accuracy (%)", ylim=(94, 100))
    axes[1].legend(loc="lower right", fontsize=8)
    for ax in axes:
        ax.title.set_color(TEXT)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "training_curves.png"), dpi=150)
    plt.close(fig)


def plot_confusions(cms):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4))
    for ax, (name, cm) in zip(axes, cms.items()):
        off = cm.copy()
        np.fill_diagonal(off, 0)
        ax.imshow(off, cmap="Blues", vmin=0, vmax=max(off.max(), 1))
        for i in range(10):
            for j in range(10):
                v = cm[i, j]
                if i == j:
                    ax.text(j, i, v, ha="center", va="center", fontsize=7, color=TEXT_2)
                elif v:
                    ax.text(j, i, v, ha="center", va="center", fontsize=8,
                            color="white" if v > off.max() * 0.6 else TEXT)
        ax.set(xticks=range(10), yticks=range(10), xlabel="Predicted digit", ylabel="True digit")
        ax.set_title(f"{name}: {np.trace(cm)} / {cm.sum()} correct", color=TEXT)
        ax.grid(False)
    fig.suptitle("Confusion matrices on the 10,000 test images (colour = mistakes only; diagonal = correct)",
                 color=TEXT_2, fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "confusion_matrices.png"), dpi=150)
    plt.close(fig)


def plot_mistakes(x, y, pred, name, filename, n=24):
    wrong = np.where(pred != y)[0][:n]
    cols = 8
    rows = int(np.ceil(len(wrong) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.4, rows * 1.7))
    for ax in axes.flat:
        ax.axis("off")
    for ax, i in zip(axes.flat, wrong):
        ax.imshow(x[i], cmap="gray_r")
        ax.set_title(f"true {y[i]} / pred {pred[i]}", fontsize=8, color=TEXT)
    fig.suptitle(f"{name}: test images it got wrong", color=TEXT)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, filename), dpi=150)
    plt.close(fig)


def main():
    os.makedirs(RESULTS, exist_ok=True)
    _, _, (x_test, y_test) = load_mnist()

    numpy_model = NumpyMLP.load(NUMPY_MODEL_PATH)
    cnn = load_model()
    preds = {
        "NumPy MLP (from scratch)": numpy_model.predict(x_test),
        "PyTorch CNN": cnn_predict(cnn, x_test),
    }
    with open(os.path.join(RESULTS, "numpy_history.json")) as f:
        numpy_hist = json.load(f)
    with open(os.path.join(RESULTS, "pytorch_history.json")) as f:
        cnn_hist = json.load(f)
    histories = {"NumPy MLP (from scratch)": numpy_hist, "PyTorch CNN": cnn_hist}
    params = {
        "NumPy MLP (from scratch)": sum(v.size for v in numpy_model.params.values()),
        "PyTorch CNN": sum(p.numel() for p in cnn.parameters()),
    }

    cms = {name: confusion(y_test, p) for name, p in preds.items()}
    summary = {}
    print(f"{'Model':<26}{'Params':>10}{'Test acc':>10}{'Errors':>8}")
    for name, cm in cms.items():
        acc = np.trace(cm) / cm.sum()
        per_class = (np.diag(cm) / cm.sum(axis=1)).round(4).tolist()
        summary[name] = {"parameters": int(params[name]), "test_accuracy": round(float(acc), 4),
                         "errors": int(cm.sum() - np.trace(cm)), "per_class_accuracy": per_class,
                         "epochs": len(histories[name]["train_loss"])}
        print(f"{name:<26}{params[name]:>10,}{acc * 100:>9.2f}%{cm.sum() - np.trace(cm):>8}")

    print("\nPer-digit test accuracy (%):")
    print("digit " + "".join(f"{d:>7}" for d in range(10)))
    for name, s in summary.items():
        label = "MLP" if "MLP" in name else "CNN"
        print(f"{label:<6}" + "".join(f"{a * 100:>7.2f}" for a in s["per_class_accuracy"]))

    for name, cm in cms.items():
        off = cm.copy()
        np.fill_diagonal(off, 0)
        top = np.dstack(np.unravel_index(np.argsort(off.ravel())[::-1][:3], off.shape))[0]
        print(f"\n{name} most common confusions: " +
              ", ".join(f"{t} -> {p} ({off[t, p]}x)" for t, p in top))

    with open(os.path.join(RESULTS, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    plot_curves(histories)
    plot_confusions(cms)
    plot_mistakes(x_test, y_test, preds["PyTorch CNN"], "PyTorch CNN", "cnn_mistakes.png")
    plot_mistakes(x_test, y_test, preds["NumPy MLP (from scratch)"], "NumPy MLP", "mlp_mistakes.png")
    print(f"\nPlots saved to {RESULTS}")


if __name__ == "__main__":
    main()
