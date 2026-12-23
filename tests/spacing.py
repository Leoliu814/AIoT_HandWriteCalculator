"""Side-by-side exercises with controlled spacing in multiples of the usual digit height."""

from pathlib import Path
import sys
import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from problem_samples import spaced_pair
from papermind.free import FreeReader


def run():
    cv2.setNumThreads(1)
    reader = FreeReader()
    for scenario in ("aligned", "stacked", "uneven", "long_tail"):
        for gap in (0.32, 1.0, 1.45, 2, 2.5):
            errors = []
            for seed in range(30):
                expected, frame, _ = spaced_pair(scenario, gap, seed)
                ans = reader.detect(frame)
                observed = ans.get("lines", [ans])
                got = [p.get("text") for p in observed]
                if expected != got or not all(p.get("outcome") for p in observed):
                    errors.append((seed, got))
            print(scenario, gap, 30 - len(errors), "/ 30", errors[:2], flush=True)


if __name__ == "__main__":
    run()
