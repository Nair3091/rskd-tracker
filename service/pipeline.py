import cv2

from tracker.cmc import CameraMotion, CMCTracker
from tracker.detector import Detector

MAX_SECONDS = 20
detector = Detector()


def probe(path):
    """Returns (fps, frame count), or raises ValueError with a message for the user."""
    video = cv2.VideoCapture(str(path))
    fps = video.get(cv2.CAP_PROP_FPS)
    if not video.isOpened() or not 1 <= fps <= 120:
        raise ValueError("This file is not a readable video.")
    frames = 0
    while video.grab():
        frames += 1
        if frames > MAX_SECONDS * fps + 1:
            raise ValueError(f"The clip is longer than {MAX_SECONDS} seconds.")
    if frames == 0:
        raise ValueError("The video has no frames.")
    return fps, frames


def process(path, out_path, fps, total, on_progress):
    video = cv2.VideoCapture(str(path))
    size = (int(video.get(3)), int(video.get(4)))
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"VP80"), fps, size)
    if not writer.isOpened():
        raise RuntimeError("Could not create the output video")

    motion = CameraMotion(path, size[0])
    tracker = CMCTracker(max_age=round(2 * fps))     # remember a hidden target for 2 s
    seen = {}
    for i in range(total):
        ok, frame = video.read()
        if not ok:
            break
        boxes = detector(frame)
        for tid, (x, y, w, h) in tracker.step(boxes, motion.next(boxes)):
            tid, t = int(tid), round(i / fps, 2)
            seen.setdefault(tid, [t, t])[1] = t
            p1, p2 = (int(x), int(y)), (int(x + w), int(y + h))
            cv2.rectangle(frame, p1, p2, (0, 255, 0), 2)
            cv2.putText(frame, str(tid), (p1[0], max(p1[1] - 5, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        writer.write(frame)
        on_progress((i + 1) / total)
    writer.release()
    return [{"id": k, "first_seen": a, "last_seen": b} for k, (a, b) in sorted(seen.items())]