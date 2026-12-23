"""Compare matched results from two runs of tests/angle_pairs.py."""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def metrics(cases):
    exact = auto = wrong = swaps = same_length = 0
    for _, _, truth, _, actual, emitted, _ in cases:
        exact += truth == actual
        auto += emitted and truth == actual
        wrong += emitted and truth != actual
        if len(truth) == len(actual):
            same_length += 1
            swaps += sum({a, b} == {"7", "9"} for a, b in zip(truth, actual))
    return dict(
        exact=exact,
        correct_auto=auto,
        wrong_auto=wrong,
        same_length=same_length,
        swaps_79_same_length=swaps,
    )


def compare(oldfile, newfile, versions=("v22", "v23")):
    if len(set(versions)) != 2 or not all(v.startswith("v") and v[1:].isdigit() for v in versions):
        raise ValueError("Expected distinct version labels such as v22 and v23")
    old, new = [json.loads(path.read_text(encoding="utf8")) for path in (oldfile, newfile)]
    config = ("seed", "n", "angles", "dev")
    if any(old[k] != new[k] for k in config):
        raise ValueError("Expected identical generation settings")
    a, b = old["cases"], new["cases"]
    if not a or len(a) != len(b) or any(x[:4] != y[:4] for x, y in zip(a, b)):
        raise ValueError("Expected the same lines and angles in the same order")
    result = {k: old[k] for k in config}
    groups = {}
    for angle in sorted({abs(x[3]) for x in a}):
        pairs = [(x, y) for x, y in zip(a, b) if abs(x[3]) == angle]
        before, after = zip(*pairs)
        gains = sum(x[4] != x[2] and y[4] == y[2] for x, y in pairs)
        losses = sum(x[4] == x[2] and y[4] != y[2] for x, y in pairs)
        auto_losses = sum(x[4] == x[2] and x[5] and (y[4] != y[2] or not y[5]) for x, y in pairs)
        groups[str(angle)] = dict(
            total=len(pairs),
            **{versions[0]: metrics(before), versions[1]: metrics(after)},
            gained_exact=gains,
            lost_exact=losses,
            lost_correct_auto=auto_losses,
        )
    result["by_abs_angle"] = groups
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--versions", nargs=2, default=["v22", "v23"], metavar=("OLD", "NEW"))
    parser.add_argument("--rotation", type=Path, nargs=2, metavar=("OLD", "NEW"), required=True)
    parser.add_argument("--front", type=Path, nargs=2, metavar=("OLD", "NEW"), required=True)
    parser.add_argument("--mild", type=Path, nargs=2, metavar=("OLD", "NEW"))
    parser.add_argument("--output", type=Path, default=ROOT / "local" / "comparison.json")
    args = parser.parse_args()
    result = dict(
        source="Synthetic camera scenes, MNIST test digits and generated strokes",
        versions=args.versions,
        rotation=compare(*args.rotation, versions=args.versions),
        front=compare(*args.front, versions=args.versions),
    )
    if args.mild:
        result["mild"] = compare(*args.mild, versions=args.versions)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    for name in ("rotation", "front", "mild"):
        if name not in result:
            continue
        for key, row in result[name]["by_abs_angle"].items():
            print(
                name,
                key,
                row["total"],
                row[args.versions[0]]["exact"],
                "->",
                row[args.versions[1]]["exact"],
                "lost",
                row["lost_exact"],
            )


if __name__ == "__main__":
    main()
