import cv2
import numpy as np
import onnxruntime as ort


class Detector:
    """YOLOv8n (ONNX, CPU). Returns person boxes as x, y, w, h."""

    def __init__(self, path="models/yolov8n.onnx", conf=0.4, nms=0.5):
        self.session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0].name
        self.conf, self.nms = conf, nms

    def __call__(self, frame):
        h, w = frame.shape[:2]
        r = 640 / max(h, w)
        small = cv2.resize(frame, (round(w * r), round(h * r)))
        canvas = np.full((640, 640, 3), 114, np.uint8)
        canvas[:small.shape[0], :small.shape[1]] = small
        blob = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255

        out = self.session.run(None, {self.input: blob})[0][0].T   # 8400 x 84
        scores = out[:, 4]                                          # class 0 = person
        keep = scores >= self.conf
        boxes, scores = out[keep, :4] / r, scores[keep]
        boxes[:, :2] -= boxes[:, 2:] / 2                            # centre -> corner
        idx = cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), self.conf, self.nms)
        return boxes[np.array(idx, dtype=int).reshape(-1)]