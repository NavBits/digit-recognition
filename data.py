import gzip
import os
import urllib.request

import numpy as np

MIRRORS = [
    "https://raw.githubusercontent.com/fgnt/mnist/master/",
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
]
FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def _download(filename):
    os.makedirs(DATA_DIR, exist_ok=True)
    path = os.path.join(DATA_DIR, filename)
    if os.path.exists(path):
        return path
    for mirror in MIRRORS:
        try:
            print(f"Downloading {filename} from {mirror}")
            urllib.request.urlretrieve(mirror + filename, path)
            return path
        except Exception as e:
            print(f"  failed: {e}")
    raise RuntimeError(f"Could not download {filename}")


def _read_images(path):
    with gzip.open(path, "rb") as f:
        data = np.frombuffer(f.read(), dtype=np.uint8, offset=16)
    return data.reshape(-1, 28, 28)


def _read_labels(path):
    with gzip.open(path, "rb") as f:
        return np.frombuffer(f.read(), dtype=np.uint8, offset=8).astype(np.int64)


def load_mnist(val_size=5000, seed=42):
    x_train = _read_images(_download(FILES["train_images"]))
    y_train = _read_labels(_download(FILES["train_labels"]))
    x_test = _read_images(_download(FILES["test_images"]))
    y_test = _read_labels(_download(FILES["test_labels"]))

    x_train = x_train.astype(np.float32) / 255.0
    x_test = x_test.astype(np.float32) / 255.0

    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(x_train))
    val_idx, train_idx = idx[:val_size], idx[val_size:]

    return (
        (x_train[train_idx], y_train[train_idx]),
        (x_train[val_idx], y_train[val_idx]),
        (x_test, y_test),
    )


if __name__ == "__main__":
    (xtr, ytr), (xva, yva), (xte, yte) = load_mnist()
    print("train:", xtr.shape, "val:", xva.shape, "test:", xte.shape)
    print("pixel range:", xtr.min(), "-", xtr.max())
    print("class counts:", np.bincount(ytr))
