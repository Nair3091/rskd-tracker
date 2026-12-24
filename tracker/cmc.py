import cv2
import numpy as np

from tracker.sort import Tracker


class CameraMotion:
    """Estimates how the background moved between consecutive frames."""

    def __init__(self, video_path, label_width):
        self.video = cv2.VideoCapture(str(video_path))
        self.label_width = label_width
        self.prev = None
        self.prev_mask = None

    def next(self, boxes):
        ok, frame = self.video.read()
        if not ok:
            raise RuntimeError("Could not read video frame")
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        scale = gray.shape[1] / self.label_width

        # Hide people, so only background points are used
        mask = np.full(gray.shape, 255, np.uint8)
        for x, y, w, h in boxes * scale:
            mask[max(int(y), 0):max(int(y + h), 0), max(int(x), 0):max(int(x + w), 0)] = 0

        warp = np.array([[1.0, 0, 0], [0, 1.0, 0]])   # "no motion"
        if self.prev is not None:
            points = cv2.goodFeaturesToTrack(self.prev, 500, 0.01, 7, mask=self.prev_mask)
            if points is not None:
                moved, status, _ = cv2.calcOpticalFlowPyrLK(self.prev, gray, points, None)
                good = status.ravel() == 1
                if good.sum() >= 10:
                    estimate, _ = cv2.estimateAffinePartial2D(points[good], moved[good])
                    if estimate is not None:
                        warp = estimate
                        warp[:, 2] /= scale           # video pixels -> label pixels
        self.prev, self.prev_mask = gray, mask
        return warp


class CMCTracker(Tracker):
    """Baseline tracker, with tracks moved by the camera motion first."""

    def step(self, boxes, warp):
        A, shift = warp[:, :2], warp[:, 2]
        zoom = np.sqrt(abs(np.linalg.det(A)))
        M = np.zeros((8, 8))
        for i in (0, 4):                              # position, then velocity
            M[i:i + 2, i:i + 2] = A
            M[i + 2:i + 4, i + 2:i + 4] = zoom * np.eye(2)
        for t in self.tracks:
            t.kf.x = M @ t.kf.x
            t.kf.x[:2, 0] += shift
            t.kf.P = M @ t.kf.P @ M.T
        return super().step(boxes)