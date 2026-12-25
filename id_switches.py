from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from tracker.sort import iou_matrix

NAME = "MOT17-11-FRCNN"
SEQ = Path("data/MOT17Labels/train") / NAME
OUT = Path("results/switches")

gt = np.loadtxt(SEQ / "gt/gt.txt", delimiter=",")
gt = gt[(gt[:, 6] == 1) & (gt[:, 7] == 1)]          # scored pedestrians only
dets = np.loadtxt(SEQ / "det/det.txt", delimiter=",")
res = np.loadtxt(Path("results/cmc") / f"{NAME}.txt", delimiter=",")

last, switches = {}, []                              # person -> (frame, ID, box)
for f in range(1, int(gt[:, 0].max()) + 1):
    g, r = gt[gt[:, 0] == f], res[res[:, 0] == f]
    iou = iou_matrix(g[:, 2:6], r[:, 2:6])
    for i, j in zip(*linear_sum_assignment(-iou)):
        if iou[i, j] < 0.5:
            continue
        person, tid, box = int(g[i, 1]), int(r[j, 1]), r[j, 2:6]
        if person in last and last[person][1] != tid:
            switches.append((person, *last[person], f, tid, box))
        last[person] = (f, tid, box)

needed = {s[1] for s in switches} | {s[4] for s in switches}
video = cv2.VideoCapture(f"data/{NAME}-raw.webm")
frames = {}
for f in range(1, max(needed) + 1):
    ok, img = video.read()
    if f in needed:
        frames[f] = img


def draw(f, tid, box):
    img = frames[f].copy()
    x, y, w, h = (box * 0.5).astype(int)             # video is half size
    cv2.rectangle(img, (x, y), (x + w, y + h), (0, 0, 255), 2)
    cv2.putText(img, f"frame {f}  ID {tid}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    return img


OUT.mkdir(parents=True, exist_ok=True)
print("no  person  frames      IDs      gap  detected  min_vis  overlap")
for n, (person, f0, id0, box0, f1, id1, box1) in enumerate(switches, 1):
    span = gt[(gt[:, 1] == person) & (gt[:, 0] > f0) & (gt[:, 0] <= f1)]
    detected = sum(
        iou_matrix(row[None, 2:6], dets[dets[:, 0] == row[0], 2:6]).max(initial=0) >= 0.5
        for row in span[:-1])
    me = span[-1]
    others = gt[(gt[:, 0] == f1) & (gt[:, 1] != person)]
    overlap = iou_matrix(me[None, 2:6], others[:, 2:6]).max(initial=0)
    print(f"{n:<4}{person:<8}{f0}->{f1:<6}{id0}->{id1:<6}{f1 - f0 - 1:<5}"
          f"{detected:<10}{span[:, 8].min():<9.2f}{overlap:.2f}")
    cv2.imwrite(str(OUT / f"{n:02}.jpg"), np.hstack([draw(f0, id0, box0), draw(f1, id1, box1)]))