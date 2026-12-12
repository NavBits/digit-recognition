import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from data import load_mnist

ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(ROOT, "models", "pytorch_cnn.pt")
HISTORY_PATH = os.path.join(ROOT, "results", "pytorch_history.json")
MEAN, STD = 0.1307, 0.3081


class DigitCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def to_tensor(x):
    return torch.from_numpy((x[:, None, :, :] - MEAN) / STD).float()


def make_loader(x, y, batch_size, shuffle):
    return DataLoader(TensorDataset(to_tensor(x), torch.from_numpy(y)), batch_size=batch_size, shuffle=shuffle)


def evaluate(model, loader, criterion, device):
    model.eval()
    loss_sum, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss_sum += criterion(out, y).item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            total += len(y)
    return loss_sum / total, correct / total


def load_model(path=MODEL_PATH, device="cpu"):
    model = DigitCNN()
    model.load_state_dict(torch.load(path, map_location=device))
    return model.to(device).eval()


def train(epochs=10, batch_size=128, lr=1e-3, seed=0):
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    (x_train, y_train), (x_val, y_val), (x_test, y_test) = load_mnist()
    train_loader = make_loader(x_train, y_train, batch_size, True)
    val_loader = make_loader(x_val, y_val, 1000, False)
    test_loader = make_loader(x_test, y_test, 1000, False)

    model = DigitCNN().to(device)
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters()):,}")
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.5)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val = 0.0
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

    for epoch in range(1, epochs + 1):
        start = time.time()
        model.train()
        loss_sum, correct, total = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            total += len(y)
        scheduler.step()

        train_loss, train_acc = loss_sum / total, correct / total
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        for k, v in zip(history, (train_loss, train_acc, val_loss, val_acc)):
            history[k].append(v)

        saved = ""
        if val_acc > best_val:
            best_val = val_acc
            torch.save(model.state_dict(), MODEL_PATH)
            saved = "  * saved"
        print(f"Epoch {epoch:2d}/{epochs} | train loss {train_loss:.4f} acc {train_acc:.4f} | "
              f"val loss {val_loss:.4f} acc {val_acc:.4f} | {time.time() - start:.1f}s{saved}")

    best = load_model(MODEL_PATH, device)
    test_loss, test_acc = evaluate(best, test_loader, criterion, device)
    history["test_loss"], history["test_acc"] = test_loss, test_acc
    os.makedirs(os.path.dirname(HISTORY_PATH), exist_ok=True)
    with open(HISTORY_PATH, "w") as f:
        json.dump(history, f, indent=2)
    print(f"\nBest val acc: {best_val:.4f} | Test loss {test_loss:.4f} | Test acc {test_acc:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CNN in PyTorch for MNIST")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()
    train(args.epochs, args.batch_size, args.lr)
