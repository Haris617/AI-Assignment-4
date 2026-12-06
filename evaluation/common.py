"""Shared helpers for the evaluation scripts."""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from attendance.matcher import Gallery  # noqa: E402
from attendance.vision import FaceEngine, quality, yaw_proxy  # noqa: E402

FIG = config.RESULTS_DIR / "figures"
FIG.mkdir(parents=True, exist_ok=True)
PFIG = config.PRIVATE_RESULTS_DIR / "figures"     # figures from our own (class) data
PFIG.mkdir(parents=True, exist_ok=True)


SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2 = "#191919", "#666666"


def plot_style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.bbox": "tight", "font.size": 9,
        "axes.edgecolor": "#cccccc", "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "axes.titlesize": 10, "axes.titleweight": "bold", "axes.grid": True,
        "grid.color": "#ececec", "grid.linewidth": 0.6, "xtick.color": INK2,
        "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 2, "legend.frameon": False, "legend.fontsize": 8,
        "axes.prop_cycle": matplotlib.cycler(color=SERIES),
    })
    return plt


def save_json(obj, name, private=False):
    p = (config.PRIVATE_RESULTS_DIR if private else config.RESULTS_DIR) / name
    p.write_text(json.dumps(obj, indent=2, default=float))
    print(f"saved {p}")


class Embedder:
    """Detect the most central face and embed it; caches results per path."""

    def __init__(self, det_score=0.5):
        self.engine = FaceEngine(det_score=det_score)
        self.times = {"detect": [], "embed": []}

    def face(self, img, central=True):
        t0 = time.perf_counter()
        faces = self.engine.detect(img)
        self.times["detect"].append(time.perf_counter() - t0)
        if not faces:
            return None
        if central:
            h, w = img.shape[:2]
            return min(faces, key=lambda f: np.hypot(f.box[0] + f.box[2] / 2 - w / 2,
                                                     f.box[1] + f.box[3] / 2 - h / 2))
        return max(faces, key=lambda f: f.box[2] * f.box[3])

    def embed_image(self, img):
        """Returns dict(emb, yaw, quality, face) or None (failure to acquire)."""
        f = self.face(img)
        if f is None:
            return None
        t0 = time.perf_counter()
        e = self.engine.embed(img, f)
        self.times["embed"].append(time.perf_counter() - t0)
        return {"emb": e, "yaw": yaw_proxy(f.landmarks), "quality": quality(img, f), "face": f}


def identify(gallery, probes, t_accept=config.T_ACCEPT, t_review=config.T_REVIEW,
             margin=config.MIN_MARGIN, use_quality=False):
    """probes: list of (true_id_or_None, info_or_None). Failure to acquire -> UNKNOWN."""
    recs = []
    for true, info in probes:
        if info is None:
            recs.append({"true": true, "pred": None, "status": "UNKNOWN", "score": -1.0})
            continue
        q_ok = info["quality"]["ok"] if use_quality else True
        d = gallery.decide(info["emb"], q_ok, t_accept, t_review, margin)
        recs.append({"true": true, "pred": d.student_id, "status": d.status, "score": d.score})
    return recs


def genuine_impostor_from_identification(gallery, probes):
    """For each probe: score against its own identity (genuine) and against
    every other enrolled identity (impostor). Unknown persons give impostor
    scores only."""
    gen, imp = [], []
    idx = {sid: k for k, sid in enumerate(gallery.ids)}
    for true, info in probes:
        if info is None:
            continue
        s = gallery.scores(info["emb"])
        for sid, k in idx.items():
            (gen if sid == true else imp).append(float(s[k]))
    return np.array(gen), np.array(imp)


# ---------------------------------------------------------- degradations --
def low_light(img, factor=0.30, gamma=1.6, noise=6, seed=0):
    rng = np.random.default_rng(seed)
    x = (img.astype(np.float32) / 255) ** gamma * factor * 255
    x += rng.normal(0, noise, x.shape)
    return np.clip(x, 0, 255).astype(np.uint8)


def motion_blur(img, k=9):
    kern = np.zeros((k, k), np.float32)
    kern[k // 2, :] = 1 / k
    return cv2.filter2D(img, -1, kern)


def far_away(img, scale=0.25):
    h, w = img.shape[:2]
    small = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def surgical_mask(img, face):
    """Draw a mask over nose-tip-to-chin using the detected landmarks."""
    out = img.copy()
    lm = face.landmarks
    x, y, w, h = face.box
    top = int(lm[2, 1] - 0.05 * h)
    pts = np.array([[x, top], [x + w, top], [x + w, y + int(0.92 * h)],
                    [x + w // 2, y + h + int(0.05 * h)], [x, y + int(0.92 * h)]], np.int32)
    cv2.fillPoly(out, [pts], (215, 190, 150))
    return out


def sunglasses(img, face):
    out = img.copy()
    lm = face.landmarks
    iod = np.linalg.norm(lm[0] - lm[1])
    for e in lm[:2]:
        cv2.ellipse(out, (int(e[0]), int(e[1])), (int(0.42 * iod), int(0.28 * iod)), 0, 0, 360,
                    (20, 20, 20), -1)
    cv2.line(out, tuple(lm[0].astype(int)), tuple(lm[1].astype(int)), (20, 20, 20), 3)
    return out
