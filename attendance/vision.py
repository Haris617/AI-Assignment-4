"""Detection (YuNet), alignment + embedding (SFace), and face-quality checks.

The pretrained backbones only do feature extraction. All decision logic
(thresholds, matching, unknown rejection, quality gate) lives in matcher.py,
quality() below and liveness/*.py and is our own design.
"""
from dataclasses import dataclass, field

import cv2
import numpy as np

import config


@dataclass
class Face:
    box: tuple                 # x, y, w, h in original-frame pixels
    landmarks: np.ndarray      # 5x2: right eye, left eye, nose, right mouth, left mouth
    det_score: float
    raw: np.ndarray            # YuNet row (15 values), needed by SFace.alignCrop
    embedding: np.ndarray = None
    quality: dict = field(default_factory=dict)


class FaceEngine:
    def __init__(self, det_score=config.DET_SCORE_THRESHOLD):
        self.detector = cv2.FaceDetectorYN.create(
            str(config.YUNET_MODEL), "", (320, 320), det_score, config.DET_NMS_THRESHOLD, 5000)
        self.recognizer = cv2.FaceRecognizerSF.create(str(config.SFACE_MODEL), "")

    # -- detection ---------------------------------------------------------
    def detect(self, frame):
        h, w = frame.shape[:2]
        scale = min(1.0, config.DET_MAX_SIDE / max(h, w))
        small = cv2.resize(frame, (int(w * scale), int(h * scale))) if scale < 1 else frame
        self.detector.setInputSize((small.shape[1], small.shape[0]))
        _, rows = self.detector.detect(small)
        faces = []
        if rows is None:
            return faces
        for r in rows:
            r = r.copy()
            r[:14] /= scale
            box = tuple(int(v) for v in r[:4])
            lm = r[4:14].reshape(5, 2)
            faces.append(Face(box=box, landmarks=lm, det_score=float(r[14]), raw=r))
        return faces

    # -- embedding ---------------------------------------------------------
    def align(self, frame, face):
        return self.recognizer.alignCrop(frame, face.raw)          # 112x112 BGR

    def embed_aligned(self, aligned):
        f = self.recognizer.feature(aligned).flatten().astype(np.float32)
        return f / (np.linalg.norm(f) + 1e-9)                     # unit length -> cosine = dot

    def embed(self, frame, face):
        face.embedding = self.embed_aligned(self.align(frame, face))
        return face.embedding

    def analyse(self, frame):
        """Detect every face in the frame, embed it and score its quality."""
        faces = self.detect(frame)
        for f in faces:
            self.embed(frame, f)
            f.quality = quality(frame, f)
        return faces


def yaw_proxy(lm):
    """Horizontal nose offset from the eye midpoint, normalised by eye distance.
    ~0 frontal, negative/positive when the head turns."""
    eye_mid = (lm[0] + lm[1]) / 2
    iod = np.linalg.norm(lm[0] - lm[1]) + 1e-6
    return float((lm[2, 0] - eye_mid[0]) / iod)


def crop(frame, box, margin=0.25):
    x, y, w, h = box
    mx, my = int(w * margin), int(h * margin)
    H, W = frame.shape[:2]
    return frame[max(0, y - my):min(H, y + h + my), max(0, x - mx):min(W, x + w + mx)]


def quality(frame, face):
    """Return measurements and a list of problems. Problems never cause a
    silent wrong match: they downgrade an ACCEPT to REVIEW (manual check)."""
    c = crop(frame, face.box, 0.0)
    if c.size == 0:
        return {"ok": False, "problems": ["out_of_frame"]}
    gray = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)
    q = {
        "face_px": int(face.box[2]),
        # sharpness at most at the recogniser's input size (112 px): a big webcam face is
        # shrunk first, so it is not called blurry just because it has more pixels
        "blur_var": float(cv2.Laplacian(
            gray if gray.shape[1] <= 112 else
            cv2.resize(gray, (112, round(112 * gray.shape[0] / gray.shape[1])),
                       interpolation=cv2.INTER_AREA), cv2.CV_64F).var()),
        "brightness": float(gray.mean()),
        "yaw": yaw_proxy(face.landmarks),
        "det_score": face.det_score,
    }
    problems = []
    if q["face_px"] < config.MIN_FACE_PX:
        problems.append("too_far")
    if q["blur_var"] < config.MIN_BLUR_VAR:
        problems.append("blurry")
    if q["brightness"] < config.MIN_BRIGHTNESS:
        problems.append("too_dark")
    if abs(q["yaw"]) > config.MAX_ABS_YAW:
        problems.append("side_angle")
    q["problems"] = problems
    q["ok"] = not problems
    return q
