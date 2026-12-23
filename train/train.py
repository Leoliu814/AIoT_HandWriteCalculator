"""Train on 55k MNIST digits + generated operators and pen strokes. Never fit t10k."""

import argparse
import json
import random
import sys
import time
from pathlib import Path
import numpy as np
import cv2
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from papermind.model import DEFAULT_MODEL, SYMBOLS, normalize, GlyphNet
from digits import mnist

# Control points for stroke-style digits and operators. "|" starts a new stroke.
# Paths are defined on a ten-unit drawing grid.
PATHS = [
    ["5,0 2,1 1,4 1,7 2,9 5,10 7,9 9,6 9,3 8,1 5,0 3,1"],
    ["5,0 5,10", "2,3 5,0 5,10", "2,3 5,0 5,10 | 2,10 8,10"],
    ["1,3 2,1 5,0 8,1 9,3 8,5 1,10 9,10", "1,3 3,0 6,0 8,2 7,5 1,10 3,8 9,10"],
    ["1,1 4,0 7,0 8,2 7,4 4,5 7,5 9,7 8,9 5,10 2,10 1,9"],
    ["7,10 7,0 1,7 9,7", "4,0 1,7 9,7 | 7,2 7,10"],
    ["9,0 2,0 2,5 4,4 7,4 9,6 8,9 5,10 2,9 1,8"],
    ["8,0 5,1 2,4 1,7 3,10 6,10 9,8 8,5 5,4 2,6"],
    ["0,0 9,0 3,10", "1,2 1,0 9,0 4,10", "1,0 9,0 4,10 | 3,5 8,5"],
    ["5,5 2,3 3,0 7,0 9,2 7,4 2,6 1,8 3,10 7,10 9,8 8,6 5,5 3,4"],
    ["8,2 6,0 3,0 1,3 2,5 5,6 8,4 8,0 7,10", "8,3 7,1 5,0 2,1 1,4 4,6 8,4 8,1 8,6 7,9 4,10 2,9"],
    ["0,5 5,5 10,5 | 5,0 5,5 5,10"],
    ["0,5 5,5 10,5"],
    ["0,0 5,5 10,10 | 10,0 5,5 0,10"],
    ["0,5 5,5 10,5 | 5,0 | 5,10"],
]
PATHS = [
    [
        [
            np.array([[float(v) for v in pt.split(",")] for pt in st.split()])
            for st in path.split("|")
        ]
        for path in styles
    ]
    for styles in PATHS
]


def pen(index, rng):
    styles = PATHS[index]
    strokes = styles[int(rng.integers(len(styles)))]
    mask = np.zeros((76, 76), np.uint8)
    thickness = int(rng.integers(4, 12))
    sx = rng.uniform(0.52, 0.98) if index < 10 else rng.uniform(0.72, 1.18)
    sy = rng.uniform(0.8, 1.1)
    shear = rng.uniform(-0.23, 0.17)
    for s in strokes:
        arr = s.copy() - 5
        arr[:, 0] = arr[:, 0] * sx + arr[:, 1] * shear
        arr[:, 1] *= sy
        arr = arr * 4.6 + 38 + rng.normal(0, 1.7 if index != 11 else 1, arr.shape)
        if len(arr) == 1:
            cv2.circle(
                mask, tuple(np.int32(arr[0])), max(3, thickness // 2 + 1), 255, -1, cv2.LINE_AA
            )
        else:
            if index in (0, 2, 3, 6, 8, 9) and rng.random() < 0.9:
                # Chaikin corner cutting, preserving endpoints.
                for _ in range(2):
                    mid = np.stack(
                        [0.75 * arr[:-1] + 0.25 * arr[1:], 0.25 * arr[:-1] + 0.75 * arr[1:]], 1
                    )
                    arr = np.concatenate([arr[:1], mid.reshape(-1, 2), arr[-1:]])
            cv2.polylines(mask, [np.int32(arr)], False, 255, thickness, cv2.LINE_AA)
    return normalize(mask)


def model():
    return nn.Sequential(
        nn.Conv2d(1, 12, 5),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(12, 20, 3),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(20, 32, 3),
        nn.ReLU(),
        nn.Flatten(),
        nn.Linear(288, 64),
        nn.ReLU(),
        nn.Dropout(0.18),
        nn.Linear(64, 14),
    )


def augment(a):
    n = len(a)
    # Vary line width and camera / tablet conditions before affine jitter.
    mode = torch.rand(n, 1, 1, 1, device=a.device)
    thick = F.max_pool2d(a, 3, 1, 1)
    thin = -F.max_pool2d(-a, 3, 1, 1)
    a = torch.where(
        mode < 0.22, 0.4 * a + 0.6 * thick, torch.where(mode > 0.77, 0.43 * a + 0.57 * thin, a)
    )
    theta = torch.zeros(n, 2, 3, device=a.device)
    r = torch.rand(n, 6, device=a.device) * 2 - 1
    theta[:, 0, 0] = 1 + r[:, 0] * 0.13
    theta[:, 1, 1] = 1 + r[:, 1] * 0.10
    theta[:, 0, 1] = r[:, 2] * 0.20 + r[:, 3] * 0.13
    theta[:, 1, 0] = -r[:, 2] * 0.20
    theta[:, 0, 2] = r[:, 4] * 0.095
    theta[:, 1, 2] = r[:, 5] * 0.095
    a = F.grid_sample(a, F.affine_grid(theta, a.shape, align_corners=False), align_corners=False)
    return (a + torch.randn_like(a) * 0.027).clamp_(0, 1)


def training_digit(im, rng):
    threshold = int(rng.integers(55, 165))
    if rng.random() < 0.55:
        scale = rng.uniform(0.82, 2.6)
        im = cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        im = cv2.GaussianBlur(im, (5, 5), rng.uniform(0.25, 1.10))
        threshold = int(rng.integers(78, 150))
    return normalize((im > threshold).astype(np.uint8) * 255)


def dataset(x, y, n_operators, n_pen, seed):
    rng = np.random.default_rng(seed)
    digits = [training_digit(im, rng) for im in x]
    labels = list(y)
    for idx in range(14):
        n = n_operators if idx >= 10 else n_pen
        for _ in range(n):
            digits.append(pen(idx, rng))
        labels.extend([idx] * n)
    return np.stack(digits), np.array(labels, dtype=np.int64)


def export(net):
    params = {}
    i = 0
    for layer in net:
        if isinstance(layer, (nn.Conv2d, nn.Linear)):
            params["w%d" % i] = layer.weight.detach().cpu().numpy()
            params["b%d" % i] = layer.bias.detach().cpu().numpy()
            i += 1
    DEFAULT_MODEL.parent.mkdir(exist_ok=True)
    np.savez(DEFAULT_MODEL, **params)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=32)
    args = parser.parse_args()
    seed = 5217
    torch.manual_seed(seed)
    random.seed(seed)
    torch.set_num_threads(5)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Preparing dataset", device, flush=True)
    x, y = mnist()
    tx, ty = dataset(x[:55000], y[:55000], 5500, 1150, seed)
    vx, vy = dataset(x[55000:], y[55000:], 500, 0, seed + 1)
    net = model().to(device)

    def tens(a):
        return torch.from_numpy(a).to(device).float()[:, None] / 255

    tx, ty = tens(tx), torch.from_numpy(ty).to(device)
    val_x, val_y = tens(vx), torch.from_numpy(vy).to(device)
    optim = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.001)
    batch = 384
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optim,
        max_lr=0.003,
        epochs=args.epochs,
        steps_per_epoch=(len(tx) + batch - 1) // batch,
        pct_start=0.14,
    )
    best = -1
    for epoch in range(args.epochs):
        t = time.monotonic()
        net.train()
        for idx in torch.randperm(len(tx), device=device).split(batch):
            optim.zero_grad(set_to_none=True)
            loss = F.cross_entropy(net(augment(tx[idx])), ty[idx])
            loss.backward()
            optim.step()
            scheduler.step()
        net.eval()
        with torch.no_grad():
            pred = torch.cat([net(b).argmax(1) for b in val_x.split(batch)])
            correct = int((pred == val_y).sum())
            print(
                "%02d: %d/%d val, %.1fs" % (epoch + 1, correct, len(vy), time.monotonic() - t),
                flush=True,
            )
            if correct > best:
                best = correct
                export(net)
    test_x, test_y = mnist(True)
    test_x = np.stack([normalize((a > 100).astype(np.uint8) * 255) for a in test_x])
    runtime = GlyphNet()

    def predict(x):
        return np.concatenate([runtime.probabilities(a).argmax(1) for a in np.array_split(x, 100)])

    pred = predict(test_x)
    synthetic_x, synthetic_y = dataset([], [], 500, 0, seed + 2)
    op_pred = predict(synthetic_x)
    stats = {
        "seed": seed,
        "epochs": args.epochs,
        "train_count": len(tx),
        "validation_correct": best,
        "validation_count": len(vy),
        "mnist_test_correct": int((pred == test_y).sum()),
        "mnist_test_total": len(test_y),
        "synthetic_operator_correct": int((op_pred == synthetic_y).sum()),
        "synthetic_operator_total": len(synthetic_y),
        "symbols": SYMBOLS,
        "torch": torch.__version__,
    }
    print(stats, flush=True)
    (ROOT / "models" / "training.json").write_text(json.dumps(stats, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
