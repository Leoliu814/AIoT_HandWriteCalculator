"""Train a small fully convolutional, variable-width line reader on simulated handwriting.
Run from repo root with the training environment. No real camera data is written.
"""

from pathlib import Path
import argparse
import sys
import json
import time
import math
import numpy as np
import cv2
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from digits import mnist
from train import pen

TOKENS = "_0123456789+-*/="
SEED = 92453
DEST = ROOT / "models" / "line.npz"


def op(rng, ch):
    m = np.zeros((80, 86), np.uint8)
    t = int(rng.integers(4, 11))

    def stroke(p):
        st = np.int32(np.array(p) + rng.normal(0, 2, (len(p), 2)))
        cv2.polylines(m, [st], False, 255, t, cv2.LINE_AA)

    if ch == "+":
        stroke([(14, 39), (40, 40), (71, 40)])
        stroke([(42, 13), (43, 40), (43, 68)])
    if ch == "-":
        stroke([(10, 39), (42, 40), (74, 40)])
    if ch == "=":
        delta = int(rng.integers(8, 16))
        for sign in (-1, 1):
            x = rng.integers(-4, 5)
            stroke(
                [
                    (12 + x, 40 + delta * sign),
                    (43 + x, 40 + delta * sign),
                    (73 + x, 40 + delta * sign),
                ]
            )
    if ch == "/":
        if rng.random() < 0.22:
            stroke([(71, 11), (44, 40), (14, 69)])
        else:
            stroke([(11, 40), (44, 40), (75, 40)])
            for y in [15, 65]:
                cv2.circle(
                    m, (int(rng.normal(43, 3)), y), int(rng.integers(4, 9)), 255, -1, cv2.LINE_AA
                )
    if ch == "*":
        stroke([(16, 16), (43, 40), (66, 65)])
        stroke([(70, 15), (43, 40), (18, 64)])
        if rng.random() < 0.13:
            stroke([(42, 10), (43, 68)])
    return m


def bank(seed, val=False):
    rng = np.random.default_rng(seed)
    x, y = mnist()
    x, y = (x[-5000:], y[-5000:]) if val else (x[:55000], y[:55000])
    out = [[]]
    for label, ch in enumerate(TOKENS[1:]):
        if label < 10:
            images = list(x[y == label]) + [pen(label, rng) for _ in range(100 if val else 1450)]
            if not val:
                for ff in (
                    cv2.FONT_HERSHEY_SIMPLEX,
                    cv2.FONT_HERSHEY_DUPLEX,
                    cv2.FONT_HERSHEY_SCRIPT_SIMPLEX,
                ):
                    for _ in range(95):
                        im = np.zeros((75, 88), np.uint8)
                        cv2.putText(
                            im, ch, (10, 60), ff, 2.4, 255, int(rng.integers(2, 7)), cv2.LINE_AA
                        )
                        images.append(im)
        else:
            images = [op(rng, ch) for _ in range(350 if val else 3100)]
        arr = []
        for orig in images:
            img = orig.copy()
            if label < 10 and rng.random() < 0.32:
                img = cv2.erode(img, np.ones((2, 2), np.uint8))
                if img.max() < 155:
                    img = orig
            bounds = cv2.boundingRect(np.uint8(img > 90))
            bx, by, bw, bh = bounds
            if not bw or not bh:
                continue
            img = img[by : by + bh, bx : bx + bw]
            if label < 10:
                h = rng.uniform(18.5, 26.5)
                w = np.clip(bw / bh * h * rng.uniform(0.80, 1.22), 3, 25)
            elif ch in "-=":
                w = rng.uniform(12, 24)
                h = rng.uniform(1.4, 4.5) if ch == "-" else rng.uniform(5.5, 14)
            else:
                h = rng.uniform(12, 24)
                w = rng.uniform(0.68, 1.27) * h
            size = (int(round(w)), int(round(h)))
            img = cv2.resize(
                img, size, interpolation=cv2.INTER_AREA if bw > w else cv2.INTER_LINEAR
            )
            img = cv2.copyMakeBorder(img, 4, 4, 6, 6, cv2.BORDER_CONSTANT)
            rot = cv2.getRotationMatrix2D(
                (img.shape[1] * 0.5, img.shape[0] * 0.5), rng.uniform(-10, 10), 1.0
            )
            s = rng.uniform(-0.12, 0.12)
            rot[0, 1] += s
            rot[0, 2] -= s * img.shape[0] / 2
            img = cv2.warpAffine(img, rot, (img.shape[1], img.shape[0]))
            threshold = int(rng.integers(64, 155))
            if rng.random() < 0.6:
                bin_im = cv2.threshold(img, threshold, 255, cv2.THRESH_BINARY)[1]
                if cv2.countNonZero(bin_im) > 0.63 * cv2.countNonZero(np.uint8(img > 96)):
                    img = bin_im
            bx, by, bw, bh = cv2.boundingRect(np.uint8(img > 60))
            if bh and bw:
                arr.append(img[by : by + min(bh, 30), bx : bx + bw].copy())
        out.append(arr)
    return out


# Patterns mix equations, answers, right-edge equals signs and random fragments.
PATTERNS = [
    "dodp",
    "dodd",
    "ddod",
    "ddodd",
    "dddodd",
    "ddodod",
    "doddod",
    "ddoddod",
    "dodod",
    "dod",
    "dod=dd",
    "ddod=d",
    "ddodd=ddd",
    "dod=d",
    "ddodd=",
    "dod=",
    "-dod",
    "dodd=-dd",
    "dddoP",
    "ddoddoP",
    "dodoP",
    "dddd",
    "dPd",
    "ddPdd",
    "dddddd",
    "doood",
    "dd=dd",
]


def batch(glyphs, rng, n, width=300):
    a = np.zeros((n, 32, width), np.uint8)
    labels = np.zeros((n, 10), np.int64)
    lengths = np.zeros(n, np.int64)
    pattern_ids = rng.integers(len(PATTERNS), size=n)
    cols = rng.integers(0, 10000000, size=(n, 10))
    rid = rng.integers(0, 10000000, size=(n, 10))
    jit = rng.normal(size=(n, 10))
    tight = rng.uniform(-1.3, 6.5, size=n)
    gaps = rng.uniform(-1.6, 3.0, size=(n, 10))
    offset = rng.integers(20, 62, size=n)
    yoff = rng.normal(0, 0.95, size=n)
    slants = rng.normal(0, 0.023, size=n)
    for i in range(n):
        pattern = PATTERNS[pattern_ids[i]]
        start = offset[i]
        pos = start
        for j, sym in enumerate(pattern):
            idx = cols[i, j]
            k = (
                idx % 10 + 1
                if sym in "dp"
                else (
                    idx % 4 + 11
                    if sym == "o"
                    else idx % 5 + 11 if sym == "P" else TOKENS.index(sym)
                )
            )
            pool = glyphs[k]
            im = pool[rid[i, j] % len(pool)]
            h, w = im.shape
            if pos + w > width - 17:
                break
            yc = 16 + yoff[i] + jit[i, j] * 1.4 + slants[i] * (pos - start - 55)
            yy = int(max(1, min(31 - h, round(yc - h * 0.5))))
            dest = a[i, yy : yy + h, pos : pos + w]
            np.maximum(dest, im, out=dest)
            labels[i, j] = k
            lengths[i] += 1
            gap = round(tight[i] + gaps[i, j] + (1.7 if k > 10 else 0))
            pos += w + max(-min(w // 4, 2), gap)
    return a, labels, lengths


def model():
    layers = []

    def block(i, o, ks=3, pool=None, pad=0):
        layers.extend([nn.Conv2d(i, o, ks, padding=pad, bias=False), nn.BatchNorm2d(o), nn.ReLU()])
        if pool:
            layers.append(nn.MaxPool2d(pool))

    block(1, 12, pool=2)
    block(12, 20, pool=2)
    block(20, 32, pool=(2, 1))
    block(32, 48, (2, 3))
    block(48, 48, (1, 3), pad=(0, 1))
    layers.append(nn.Conv2d(48, len(TOKENS), 1))
    return nn.Sequential(*layers)


def export(net, path):
    arrays = {}
    index = 0
    for i, layer in enumerate(net):
        if not isinstance(layer, nn.Conv2d):
            continue
        if i + 1 < len(net):
            bn = net[i + 1]
            layer = torch.nn.utils.fusion.fuse_conv_bn_eval(layer, bn)
        arrays["w%d" % index] = layer.weight.detach().cpu().numpy()
        arrays["b%d" % index] = layer.bias.detach().cpu().numpy()
        index += 1
    np.savez(path, **arrays)


def augment(x):
    n = len(x)
    r = torch.rand(n, 7, device=x.device) * 2 - 1
    theta = x.new_zeros(n, 2, 3)
    theta[:, 0, 0] = 1.0 + 0.12 * r[:, 0]
    theta[:, 1, 1] = 1.0 + 0.115 * r[:, 1]
    theta[:, 0, 1] = 0.015 * r[:, 2]
    theta[:, 1, 0] = 0.12 * r[:, 3]
    theta[:, 0, 2] = 0.028 * r[:, 4]
    theta[:, 1, 2] = 0.057 * r[:, 5]
    new = F.grid_sample(x, F.affine_grid(theta, x.shape, align_corners=False), align_corners=False)
    q = r[:, 6, None, None, None]
    th = F.max_pool2d(new, 3, stride=1, padding=1)
    new = torch.where(q < -0.55, th * 0.57 + new * 0.43, new)
    new = torch.where((q > 0.42) & (q < 0.79), (new > 0.45).float(), new)
    return (new + torch.randn_like(new) * 0.02).clamp_(0, 1)


def collapse(ids):
    return "".join(TOKENS[k] for i, k in enumerate(ids) if k and (i == 0 or ids[i - 1] != k))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=5600)
    ap.add_argument("--batch", type=int, default=96)
    args = ap.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device", device, "building data", flush=True)
    train = bank(SEED)
    val = bank(SEED + 1, True)
    print("glyphs", [len(x) for x in train])

    def tensor(a):
        return torch.from_numpy(a).to(device).float()[:, None] / 255

    vx, vy, vl = batch(val, np.random.default_rng(SEED + 1), 800)
    val_y = ["".join(TOKENS[k] for k in row[:count]) for row, count in zip(vy, vl)]
    val_x = tensor(vx)
    net = model().to(device)
    optim = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.004)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optim, max_lr=0.003, total_steps=args.steps, pct_start=0.13
    )
    best = -1
    t = time.monotonic()
    for step in range(1, args.steps + 1):
        a, y, l = batch(train, rng, args.batch)
        x = augment(tensor(a))
        tgt = torch.from_numpy(y).to(device)
        optim.zero_grad(set_to_none=True)
        scores = net(x).squeeze(2).permute(2, 0, 1)
        lp = scores.log_softmax(2)
        loss = F.ctc_loss(
            lp, tgt, torch.full((len(a),), len(lp)), torch.from_numpy(l), zero_infinity=True
        )
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 3.0)
        optim.step()
        scheduler.step()
        if step in (1, 100) or step % 200 == 0 or step == args.steps:
            net.eval()
            with torch.no_grad():
                dec = (
                    torch.cat([net(part).squeeze(2).argmax(1) for part in val_x.split(100)])
                    .cpu()
                    .numpy()
                )
                pred = [collapse(row) for row in dec]
                score = sum(a == b for a, b in zip(pred, val_y))
                print(
                    "%d/%d, loss %.3f, exact %d/%d, %.1fs"
                    % (step, args.steps, float(loss), score, len(vy), time.monotonic() - t),
                    list(zip(pred, val_y))[:3],
                    flush=True,
                )
                if score > best:
                    best = score
                    export(net, DEST)
                    stats = dict(
                        seed=SEED,
                        steps=args.steps,
                        best_step=step,
                        batch_size=args.batch,
                        validation_lines=len(vy),
                        validation_exact=score,
                        torch=torch.__version__,
                        method="CNN + CTC, generated lines",
                        tokens=TOKENS,
                    )
                    (ROOT / "models/line-training.json").write_text(
                        json.dumps(stats, indent=2), encoding="utf8"
                    )
            net.train()


if __name__ == "__main__":
    main()
