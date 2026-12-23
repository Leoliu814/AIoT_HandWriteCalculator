"""Independent small digit checker. Trained from scratch on the training split.
Only simulated stroke styles and MNIST training images are used for fitting.
"""

import argparse
import json
import time
import sys
from pathlib import Path
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from digits import mnist
from train import pen, training_digit
from papermind.model import normalize, GlyphNet, SYMBOLS

SEED = 217109
WEIGHTS = ROOT / "models" / "review.npz"


def handwritten(index, r):
    mask = np.zeros((88, 88), np.uint8)
    shear = r.uniform(-0.28, 0.23)
    pen_size = int(r.integers(2, 10))

    def add(points):
        pts = np.float32(points)
        pts[:, 0] += shear * (pts[:, 1] - 40)
        pts += r.normal(0, 1.3, pts.shape)
        cv2.polylines(mask, [np.int32(pts)], False, 255, pen_size, cv2.LINE_AA)

    if index == 7:
        left = r.uniform(12, 34)
        right = r.uniform(52, 72)
        righty = r.uniform(9, 18)
        toe = r.uniform(max(17, right - 43), right - 11)
        top = [(left, r.uniform(9, 18)), ((left + right) / 2, r.uniform(8, 14)), (right, righty)]
        if r.random() < 0.4:
            top.insert(0, (left + r.uniform(-4, 4), r.uniform(18, 27)))
        add(
            top
            + [
                (right * 0.65 + toe * 0.35 + r.uniform(-3, 3), 34),
                (toe * 0.73 + right * 0.27, 55),
                (toe, 74),
            ]
        )
        if r.random() < 0.38:
            cx = 0.57 * toe + 0.43 * right
            add([(cx - r.uniform(7, 18), 44), (cx, 43), (cx + r.uniform(8, 17), 42)])
    else:
        center_x = r.uniform(36, 49)
        rx = r.uniform(11, 24)
        ry = r.uniform(9, 20)
        cy = 12 + ry
        # A general ellipse with a small opening or overlap and a curved descender.
        beta = r.uniform(-0.42, 0.43)
        t = np.linspace(
            beta + r.uniform(-0.45, 0.60), 2 * np.pi + beta + r.uniform(-0.25, 0.32), 19
        )
        xx = center_x + rx * np.cos(t)
        yy = cy - ry * np.sin(t)
        bowl = list(zip(xx, yy))
        add(bowl)
        right = center_x + rx + r.uniform(-4, 2)
        bottom = right - r.uniform(-1, 37)
        add(
            [
                (right, cy - r.uniform(0, 10)),
                (right, cy + 1),
                (right * 0.90 + bottom * 0.10, 47),
                (right * 0.54 + bottom * 0.46, 63),
                (bottom, 74),
            ]
        )
    return normalize(mask)


def data(x, y, seed, validation=False):
    r = np.random.default_rng(seed)
    xx = [training_digit(im, r) for im in x]
    yy = list(y)
    for digit in range(len(SYMBOLS)):
        for _ in range(
            (100 if validation else 1170) if digit < 10 else (240 if validation else 3700)
        ):
            xx.append(pen(digit, r))
            yy.append(digit)
    for digit in [7, 9]:
        for _ in range(350 if validation else 3100):
            xx.append(handwritten(digit, r))
            yy.append(digit)
    return np.stack(xx), np.int64(yy)


def augment(a):
    n = len(a)
    r = torch.rand(n, 10, device=a.device) * 2 - 1
    # Residual skew, anisotropic scale and camera sampling jitter.
    theta = a.new_zeros(n, 2, 3)
    theta[:, 0, 0] = 1 + 0.12 * r[:, 0]
    theta[:, 1, 1] = 1 + 0.105 * r[:, 1]
    theta[:, 0, 1] = 0.225 * r[:, 2] + 0.15 * r[:, 3]
    theta[:, 1, 0] = -0.225 * r[:, 2]
    theta[:, 0, 2] = 0.083 * r[:, 4]
    theta[:, 1, 2] = 0.083 * r[:, 5]
    a = F.grid_sample(a, F.affine_grid(theta, a.shape, align_corners=False), align_corners=False)
    mode = r[:, 6, None, None, None]
    thick = F.max_pool2d(a, 3, 1, 1)
    thin = -F.max_pool2d(-a, 3, 1, 1)
    a = torch.where(
        mode < -0.44, 0.39 * a + 0.61 * thick, torch.where(mode > 0.52, 0.45 * a + 0.55 * thin, a)
    )
    a = torch.where(r[:, 7, None, None, None] > 0.5, F.avg_pool2d(a, 3, 1, 1), a)
    a = torch.where(
        r[:, 8, None, None, None] > 0.08,
        torch.sigmoid(12 * (a - 0.43 + r[:, 9, None, None, None] * 0.11)),
        a,
    )
    return (a + 0.02 * torch.randn_like(a)).clamp_(0, 1)


def network():
    ops = []
    for i, (a, b, k) in enumerate([(1, 16, 5), (16, 28, 3), (28, 40, 3)]):
        ops.extend([nn.Conv2d(a, b, k, bias=False), nn.BatchNorm2d(b), nn.ReLU()])
        if i < 2:
            ops.append(nn.MaxPool2d(2))
    return nn.Sequential(
        *ops,
        nn.Flatten(),
        nn.Linear(360, 72),
        nn.ReLU(),
        nn.Dropout(0.21),
        nn.Linear(72, len(SYMBOLS))
    )


def export(net):
    weights = {}
    i = 0
    for j, blk in enumerate(net):
        if isinstance(blk, nn.Conv2d):
            blk = torch.nn.utils.fusion.fuse_conv_bn_eval(blk, net[j + 1])
        elif not isinstance(blk, nn.Linear):
            continue
        weights["w%d" % i] = blk.weight.detach().cpu().numpy()
        weights["b%d" % i] = blk.bias.detach().cpu().numpy()
        i += 1
    np.savez(WEIGHTS, **weights)


def train(epochs):
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x, y = mnist()

    def prepare(x, y, seed, validation):
        xx, yy = data(x, y, seed, validation)
        return torch.tensor(xx, device=device).float()[:, None] / 255.0, torch.tensor(
            yy, device=device
        )

    tr, ty = prepare(x[:55000], y[:55000], SEED, False)
    val, vy = prepare(x[55000:], y[55000:], SEED + 1, True)
    net = network().to(device)
    print("samples", len(ty), len(vy), "device", device, flush=True)
    bs = 384
    optim = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.002)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optim, max_lr=0.0032, total_steps=((len(ty) + bs - 1) // bs) * epochs, pct_start=0.14
    )
    best = -1
    start = time.monotonic()
    for e in range(epochs):
        net.train()
        for idx in torch.randperm(len(tr), device=device).split(bs):
            optim.zero_grad(set_to_none=True)
            pred = net(augment(tr[idx]))
            loss = F.cross_entropy(pred, ty[idx])
            loss.backward()
            optim.step()
            schedule.step()
        net.eval()
        with torch.no_grad():
            pred = torch.cat([net(chunk).argmax(1) for chunk in val.split(bs)])
            correct = int((pred == vy).sum())
            swaps = int((((pred == 7) & (vy == 9)) | ((pred == 9) & (vy == 7))).sum())
            print(
                e + 1,
                correct,
                "/",
                len(vy),
                "7/9",
                swaps,
                round(time.monotonic() - start, 1),
                flush=True,
            )
            merit = correct - swaps
            if merit > best:
                best = merit
                export(net)
                metrics = dict(
                    seed=SEED,
                    epochs=epochs,
                    best_epoch=e + 1,
                    training_samples=len(ty),
                    validation_samples=len(vy),
                    validation_correct=correct,
                    validation_79_swaps=swaps,
                    torch=torch.__version__,
                )
    test, labels = mnist(True)
    imgs = np.stack([normalize((z > 100).astype(np.uint8) * 255) for z in test])
    for name, path in [("base", ROOT / "models" / "glyphs.npz"), ("review", WEIGHTS)]:
        model = GlyphNet(path)
        pred = np.concatenate(
            [model.probabilities(piece).argmax(1) for piece in np.array_split(imgs, 100)]
        )
        metrics[name] = dict(
            total=len(labels),
            correct=int((pred == labels).sum()),
            n7=int((labels == 7).sum()),
            n9=int((labels == 9).sum()),
            seven_to_nine=int(((labels == 7) & (pred == 9)).sum()),
            nine_to_seven=int(((labels == 9) & (pred == 7)).sum()),
        )
    print(metrics)
    (ROOT / "models" / "review-training.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=36)
    train(p.parse_args().epochs)
