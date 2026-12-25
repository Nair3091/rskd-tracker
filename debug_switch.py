from pathlib import Path

import numpy as np

from tracker.cmc import CameraMotion, CMCTracker
from tracker.sort import iou_matrix

NAME = "MOT17-11-FRCNN"
SEQ = Path("data/MOT17Labels/train") / NAME
gt = np.loadtxt(SEQ / "gt/gt.txt", delimiter=",")
dets = np.loadtxt(SEQ / "det/det.txt", delimiter=",")

tracker = CMCTracker()
motion = CameraMotion(f"data/{NAME}-raw.webm", 1920)

for f in range(1, 878):
    boxes = dets[dets[:, 0] == f, 2:6]
    tracker.step(boxes, motion.next(boxes))
    person = 31 if 427 <= f <= 447 else 67 if 873 <= f <= 877 else None
    if person is None:
        continue
    truth = gt[(gt[:, 0] == f) & (gt[:, 1] == person), 2:6]
    det_iou = iou_matrix(truth, boxes).max(initial=0)
    print(f"\nframe {f}  person {person}  best detection IoU {det_iou:.2f}")
    for t in tracker.tracks:
        iou = iou_matrix(truth, t.box()[None]).max(initial=0)
        if iou > 0.1 or (person == 31 and t.id == 30):
            print(f"  track {t.id}  misses {t.misses}  IoU with person {iou:.2f}"
                  f"  box {t.box().round().astype(int).tolist()}")