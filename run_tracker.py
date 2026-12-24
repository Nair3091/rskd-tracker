import sys
from pathlib import Path

import numpy as np

from tracker.sort import Tracker

LABELS = Path("data/MOT17Labels/train")


def run(seq, out_dir):
    name = f"MOT17-{seq}-FRCNN"
    dets = np.loadtxt(LABELS / name / "det" / "det.txt", delimiter=",")
    info = (LABELS / name / "seqinfo.ini").read_text().splitlines()
    length = int(next(l for l in info if l.startswith("seqLength")).split("=")[1])

    tracker = Tracker()
    lines = []
    for frame in range(1, length + 1):
        boxes = dets[dets[:, 0] == frame, 2:6]
        for tid, (x, y, w, h) in tracker.step(boxes):
            lines.append(f"{frame},{tid},{x:.2f},{y:.2f},{w:.2f},{h:.2f},1,-1,-1,-1")

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{name}.txt").write_text("\n".join(lines) + "\n")
    print(name, "frames:", length, "boxes:", len(lines), "IDs:", tracker.next_id - 1)


if __name__ == "__main__":
    for seq in sys.argv[1:]:
        run(seq, Path("results/baseline"))