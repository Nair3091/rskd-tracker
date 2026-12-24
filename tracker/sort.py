import numpy as np
from filterpy.kalman import KalmanFilter
from scipy.optimize import linear_sum_assignment


def iou_matrix(a, b):
    """Overlap between every box in a and every box in b. Boxes are x, y, w, h."""
    a, b = a[:, None, :], b[None, :, :]
    left_top = np.maximum(a[..., :2], b[..., :2])
    right_bottom = np.minimum(a[..., :2] + a[..., 2:], b[..., :2] + b[..., 2:])
    inter = np.prod(np.clip(right_bottom - left_top, 0, None), axis=2)
    union = np.prod(a[..., 2:], axis=2) + np.prod(b[..., 2:], axis=2) - inter
    return inter / np.maximum(union, 1e-9)


def to_measurement(box):
    x, y, w, h = box
    return np.array([x + w / 2, y + h / 2, w, h], dtype=float).reshape(4, 1)


class Track:
    def __init__(self, box):
        # State: centre x, centre y, width, height, and the velocity of each
        self.kf = KalmanFilter(dim_x=8, dim_z=4)
        self.kf.F = np.eye(8)
        self.kf.F[:4, 4:] = np.eye(4)          # position += velocity
        self.kf.H = np.eye(4, 8)               # we only measure the box
        self.kf.P[4:, 4:] *= 1000.0            # initial velocity is unknown
        self.kf.Q[4:, 4:] *= 0.01              # velocity changes slowly
        self.kf.R *= 10.0                      # detector noise
        self.kf.x[:4] = to_measurement(box)
        self.id = None                         # assigned once confirmed
        self.hits = 1
        self.misses = 0

    def box(self):
        cx, cy, w, h = self.kf.x[:4, 0]
        return np.array([cx - w / 2, cy - h / 2, w, h])

    def predict(self):
        if self.misses > 0:                    # stop size drifting while hidden
            self.kf.x[6:] = 0
        self.kf.predict()
        self.kf.x[2:4] = np.maximum(self.kf.x[2:4], 1.0)
        return self.box()

    def update(self, box):
        self.kf.update(to_measurement(box))
        self.hits += 1
        self.misses = 0


class Tracker:
    def __init__(self, iou_min=0.3, max_age=30, min_hits=3):
        self.iou_min = iou_min      # weakest overlap accepted as a match
        self.max_age = max_age      # frames a lost track survives
        self.min_hits = min_hits    # detections needed before it gets an ID
        self.tracks = []
        self.next_id = 1
        self.frame = 0

    def step(self, boxes):
        """boxes: N x 4 array for one frame. Returns a list of (id, box)."""
        self.frame += 1

        # 1. Predict
        predicted = np.array([t.predict() for t in self.tracks]).reshape(-1, 4)

        # 2. Score and 3. Match
        iou = iou_matrix(predicted, boxes)
        rows, cols = linear_sum_assignment(-iou)
        matches = [(r, c) for r, c in zip(rows, cols) if iou[r, c] >= self.iou_min]

        # 4. Manage tracks
        for r, c in matches:
            self.tracks[r].update(boxes[c])
        matched_tracks = {r for r, _ in matches}
        matched_boxes = {c for _, c in matches}
        for i, t in enumerate(self.tracks):
            if i not in matched_tracks:
                t.misses += 1
        # Unconfirmed tracks die on the first miss, confirmed ones after max_age
        self.tracks = [
            t for t in self.tracks
            if t.misses == 0 or (t.id is not None and t.misses <= self.max_age)
        ]
        self.tracks += [Track(b) for i, b in enumerate(boxes) if i not in matched_boxes]

        output = []
        for t in self.tracks:
            if t.misses:
                continue
            if t.id is None and (t.hits >= self.min_hits or self.frame == 1):
                t.id, self.next_id = self.next_id, self.next_id + 1
            if t.id is not None:
                output.append((t.id, t.box()))
        return output