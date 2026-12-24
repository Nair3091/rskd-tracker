import sys
from pathlib import Path

import numpy as np

from tracker.cmc import CameraMotion, CMCTracker
from tracker.sort import Tracker

DATA = Path("data")
LABELS = DATA / "MOT17Labels/train"


def run(seq, out_dir, cmc=False, **settings):
    name = f"MOT17-{seq}-FRCNN"
    dets = np.loadtxt(LABELS / name / "det" / "det.txt", delimiter=",")
    lines_in = (LABELS / name / "seqinfo.ini").read_text().splitlines()
    info = dict(l.split("=", 1) for l in lines_in if "=" in l)

    tracker = (CMCTracker if cmc else Tracker)(**settings)
    motion = CameraMotion(DATA / f"{name}-raw.webm", int(info["imWidth"])) if cmc else None

    lines = []
    for frame in range(1, int(info["seqLength"]) + 1):
        boxes = dets[dets[:, 0] == frame, 2:6]
        tracks = tracker.step(boxes, motion.next(boxes)) if cmc else tracker.step(boxes)
        for tid, (x, y, w, h) in tracks:
            lines.append(f"{frame},{tid},{x:.2f},{y:.2f},{w:.2f},{h:.2f},1,-1,-1,-1")

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{name}.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    cmc = "--cmc" in sys.argv
    for seq in [a for a in sys.argv[1:] if a != "--cmc"]:
        run(seq, Path("results") / ("cmc" if cmc else "baseline"), cmc=cmc)