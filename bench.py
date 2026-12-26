import time

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from tracker.cmc import CameraMotion
from tracker.detector import Detector
from tracker.sort import Tracker, iou_matrix


def ms(fn, repeats=1):
    start = time.perf_counter()
    for _ in range(repeats):
        fn()
    return 1000 * (time.perf_counter() - start) / repeats


path = "samples/MOT17-02-FRCNN-raw.webm"
video = cv2.VideoCapture(path)
detector, motion, tracker = Detector(), CameraMotion(path, 960), Tracker()
times = {"decode": [], "detector": [], "camera motion": [], "tracker": []}
for _ in range(100):
    start = time.perf_counter()
    ok, frame = video.read()
    times["decode"].append(1000 * (time.perf_counter() - start))
    boxes = None

    def detect():
        global boxes
        boxes = detector(frame)

    times["detector"].append(ms(detect))
    times["camera motion"].append(ms(lambda: motion.next(boxes)))
    times["tracker"].append(ms(lambda: tracker.step(boxes)))
for name, values in times.items():
    print(f"{name:<15}{np.median(values):8.2f} ms per frame")

for n in (20, 500):
    boxes = np.array([[60 * (i % 25), 130 * (i // 25), 40, 100] for i in range(n)], float)
    t = Tracker()
    for _ in range(5):
        t.step(boxes)
    predicted = np.array([k.box() for k in t.tracks])
    iou = iou_matrix(predicted, boxes)
    print(f"\n{n} targets")
    print(f"  predict    {ms(lambda: [k.predict() for k in t.tracks], 20):9.2f} ms")
    print(f"  IoU        {ms(lambda: iou_matrix(predicted, boxes), 20):9.2f} ms")
    print(f"  Hungarian  {ms(lambda: linear_sum_assignment(-iou), 20):9.2f} ms")
    print(f"  update     {ms(lambda: [k.update(b) for k, b in zip(t.tracks, boxes)], 20):9.2f} ms")