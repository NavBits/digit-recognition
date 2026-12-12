import argparse
import os

import numpy as np
import torch
from PIL import Image, ImageOps

from numpy_mlp import MODEL_PATH as NUMPY_MODEL_PATH, NumpyMLP
from pytorch_cnn import load_model, to_tensor


def otsu_threshold(img):
    hist, edges = np.histogram(img, bins=256, range=(0, 1))
    centers = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    m0 = np.cumsum(hist * centers) / np.maximum(w0, 1)
    m1 = ((hist * centers).sum() - np.cumsum(hist * centers)) / np.maximum(w1, 1)
    return centers[np.argmax(w0 * w1 * (m0 - m1) ** 2)]


def digit_mask(ink):
    h, w = ink.shape
    labels = np.zeros((h, w), dtype=np.int32)
    components = []
    for sy, sx in zip(*np.nonzero(ink)):
        if labels[sy, sx]:
            continue
        label = len(components) + 1
        labels[sy, sx] = label
        stack, pixels, touches_border = [(sy, sx)], 0, False
        while stack:
            y, x = stack.pop()
            pixels += 1
            if y == 0 or x == 0 or y == h - 1 or x == w - 1:
                touches_border = True
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= ny < h and 0 <= nx < w and ink[ny, nx] and not labels[ny, nx]:
                    labels[ny, nx] = label
                    stack.append((ny, nx))
        components.append((label, pixels, touches_border))

    inside = [c for c in components if not c[2]] or components
    if not inside:
        return np.zeros_like(ink)
    largest = max(c[1] for c in inside)
    keep = [c[0] for c in inside if c[1] >= 0.1 * largest]
    return np.isin(labels, keep)


def preprocess(path):
    pil = ImageOps.exif_transpose(Image.open(path)).convert("L")
    pil.thumbnail((300, 300))
    img = np.asarray(pil, dtype=np.float32) / 255.0
    if np.median(img) > 0.5:
        img = 1.0 - img

    t = otsu_threshold(img)
    img = img * digit_mask(img > t)
    img = np.clip((img - t * 0.5) / max(img.max() - t * 0.5, 1e-6), 0, 1)

    rows, cols = np.where(img > 0)
    if len(rows) == 0:
        raise ValueError(f"No digit found in {path}")
    img = img[rows.min():rows.max() + 1, cols.min():cols.max() + 1]

    h, w = img.shape
    scale = 20.0 / max(h, w)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    small = Image.fromarray((img * 255).astype(np.uint8)).resize((new_w, new_h), Image.LANCZOS)
    small = np.asarray(small, dtype=np.float32) / 255.0

    canvas = np.zeros((28, 28), dtype=np.float32)
    top, left = (28 - new_h) // 2, (28 - new_w) // 2
    canvas[top:top + new_h, left:left + new_w] = small

    ys, xs = np.indices(canvas.shape)
    total = canvas.sum()
    shift_y = int(round(14 - (ys * canvas).sum() / total))
    shift_x = int(round(14 - (xs * canvas).sum() / total))
    shift_y = int(np.clip(shift_y, -top, 28 - new_h - top))
    shift_x = int(np.clip(shift_x, -left, 28 - new_w - left))
    return np.roll(canvas, (shift_y, shift_x), axis=(0, 1))


def main():
    parser = argparse.ArgumentParser(description="Predict the digit in your own image files")
    parser.add_argument("images", nargs="+")
    parser.add_argument("--save-processed", action="store_true",
                        help="save the 28x28 image the models actually see, next to the input")
    args = parser.parse_args()

    mlp = NumpyMLP.load(NUMPY_MODEL_PATH)
    cnn = load_model()

    for path in args.images:
        x = preprocess(path)[None]
        if args.save_processed:
            out = os.path.splitext(path)[0] + "_processed.png"
            Image.fromarray((x[0] * 255).astype(np.uint8)).resize((140, 140), Image.NEAREST).save(out)

        mlp_probs = mlp.predict_proba(x)[0]
        with torch.no_grad():
            cnn_probs = torch.softmax(cnn(to_tensor(x)), dim=1)[0].numpy()

        print(f"\n{os.path.basename(path)}")
        for name, probs in (("NumPy MLP  ", mlp_probs), ("PyTorch CNN", cnn_probs)):
            top3 = np.argsort(probs)[::-1][:3]
            others = ", ".join(f"{d}: {probs[d] * 100:.1f}%" for d in top3[1:])
            print(f"  {name} -> {top3[0]}  ({probs[top3[0]] * 100:.1f}%)   next: {others}")


if __name__ == "__main__":
    main()
