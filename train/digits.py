"""Reproducible IDX download. The raw data stays on the training PC."""

from pathlib import Path
import gzip
import hashlib
import urllib.request
import numpy as np

DATA = Path(__file__).resolve().parents[1] / "local"
FILES = {
    "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
    "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
    "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
}
BASES = (
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
)


def fetch(name):
    target = DATA / name
    target.parent.mkdir(exist_ok=True)
    if target.exists() and hashlib.md5(target.read_bytes()).hexdigest() == FILES[name]:
        return
    for base in BASES:
        try:
            with urllib.request.urlopen(base + name, timeout=40) as r:
                data = r.read()
            if hashlib.md5(data).hexdigest() != FILES[name]:
                raise ValueError("unexpected checksum")
            target.write_bytes(data)
            print("Downloaded", base + name, flush=True)
            return
        except (ValueError, OSError) as exc:
            print(base + name, exc, flush=True)
    raise RuntimeError("Missing " + name)


def mnist(test=False):
    prefix = "t10k" if test else "train"
    im = prefix + "-images-idx3-ubyte.gz"
    lab = prefix + "-labels-idx1-ubyte.gz"
    fetch(im)
    fetch(lab)
    x = np.frombuffer(
        gzip.decompress((DATA / im).read_bytes()), dtype=np.uint8, offset=16
    ).reshape(-1, 28, 28)
    y = np.frombuffer(gzip.decompress((DATA / lab).read_bytes()), dtype=np.uint8, offset=8)
    return x, y


if __name__ == "__main__":
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(4) as workers:
        list(workers.map(fetch, FILES))
