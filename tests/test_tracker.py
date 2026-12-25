import numpy as np

from tracker.sort import Tracker


def box(frame):
    return np.array([[100 + 5 * frame, 100, 50, 120]], dtype=float)


def test_id_survives_missed_detections():
    tracker = Tracker()
    for f in range(10):
        first = tracker.step(box(f))
    for _ in range(5):                          # target hidden
        assert tracker.step(np.empty((0, 4))) == []
    back = tracker.step(box(15))
    assert [i for i, _ in back] == [i for i, _ in first]