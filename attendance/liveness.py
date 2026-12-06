"""Two liveness (presentation-attack detection) strategies + fusion.

Strategy A - challenge-response with 3-D parallax (multi-frame)
    The kiosk asks for a random sequence of head turns (e.g. RIGHT, LEFT).
    A turn counts only if (i) the yaw proxy reaches +/-CHALLENGE_YAW in the
    requested direction and (ii) the nose shows 3-D parallax: we fit an affine
    map from the frontal frame's four planar points (eyes, mouth corners) to the
    turned frame and measure how far the nose is from where a FLAT object would
    put it. A printed photo or phone screen that is tilted moves like a plane,
    so the residual stays near zero. The random order defeats a pre-recorded
    replay video. The identity must stay the same across frames.

Strategy B - colour-texture analysis (single frame)
    Recaptured faces (print / screen) lose fine texture, gain moire and halftone
    patterns, show compressed colour gamut and specular glare. Features:
      * rotation-invariant uniform LBP (P=8, R=1 and R=2) on Y, Cr, Cb channels
      * FFT energy in high / mid frequency rings + peakiness (moire)
      * HSV saturation / value statistics and glare fraction
    An RBF-SVM outputs P(real).

Fusion: LIVENESS_MODE = both -> both must pass (security-first);
        texture -> B only (class-photo mode, faster); challenge -> A only.
"""
import random
import time

import cv2
import numpy as np

import config
from attendance.vision import crop, yaw_proxy

# ============================================================== Strategy B ====
_RIU2 = None


def _riu2_table():
    """Map every 8-bit LBP code to its rotation-invariant-uniform label (0..9)."""
    global _RIU2
    if _RIU2 is None:
        t = np.zeros(256, np.uint8)
        for c in range(256):
            bits = [(c >> i) & 1 for i in range(8)]
            trans = sum(bits[i] != bits[(i + 1) % 8] for i in range(8))
            t[c] = sum(bits) if trans <= 2 else 9
        _RIU2 = t
    return _RIU2


def lbp_hist(ch, radius):
    ch = ch.astype(np.int16)
    h, w = ch.shape
    r = radius
    centre = ch[r:h - r, r:w - r]
    code = np.zeros_like(centre, np.uint8)
    for i, a in enumerate(np.linspace(0, 2 * np.pi, 8, endpoint=False)):
        dy, dx = int(round(-r * np.sin(a))), int(round(r * np.cos(a)))
        nb = ch[r + dy:h - r + dy, r + dx:w - r + dx]
        code |= ((nb >= centre).astype(np.uint8) << i)
    lab = _riu2_table()[code]
    hist = np.bincount(lab.ravel(), minlength=10).astype(np.float32)
    return hist / (hist.sum() + 1e-9)


def fft_features(gray):
    g = gray.astype(np.float32) - gray.mean()
    F = np.abs(np.fft.fftshift(np.fft.fft2(g)))
    F = np.log1p(F)
    h, w = F.shape
    yy, xx = np.mgrid[:h, :w]
    rad = np.hypot(yy - h / 2, xx - w / 2) / (min(h, w) / 2)
    tot = F.sum() + 1e-9
    low = F[rad < 0.15].sum() / tot
    mid = F[(rad >= 0.15) & (rad < 0.5)].sum() / tot
    high = F[rad >= 0.5].sum() / tot
    ring = F[(rad >= 0.3) & (rad < 0.9)]
    peak = (ring.max() - ring.mean()) / (ring.std() + 1e-9)      # moire spikes
    return np.array([low, mid, high, peak / 10], np.float32)


def texture_features(face_bgr):
    img = cv2.resize(face_bgr, (128, 128), interpolation=cv2.INTER_AREA)
    ycc = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32) / 255
    feats = [lbp_hist(ycc[:, :, c], r) for c in range(3) for r in (1, 2)]
    s, v = hsv[:, :, 1], hsv[:, :, 2]
    feats.append(np.array([s.mean(), s.std(), v.mean(), v.std(),
                           (v > 0.95).mean(), (s < 0.08).mean()], np.float32))
    feats.append(fft_features(ycc[:, :, 0]))
    return np.concatenate(feats)                                     # 70 dims


class TextureLiveness:
    def __init__(self, model_path=config.TEXTURE_MODEL):
        self.model, self.threshold = None, config.TEXTURE_THRESHOLD
        if model_path and model_path.exists():
            import joblib
            saved = joblib.load(model_path)
            if isinstance(saved, dict):          # model + the threshold chosen from its data
                self.model, self.threshold = saved["model"], saved["threshold"]
            else:
                self.model = saved

    @property
    def ready(self):
        return self.model is not None

    def score(self, frame, face):
        """P(real) in [0,1]; 0.5 (undecided) when no model is trained yet."""
        if not self.ready:
            return 0.5
        x = texture_features(crop(frame, face.box, 0.15))[None]
        return float(self.model.predict_proba(x)[0, 1])


def train_texture_model(X, y, out_path=config.TEXTURE_MODEL, threshold=None):
    """y: 1 = bona fide, 0 = attack. RBF-SVM with Platt-scaled P(real); chosen over logistic
    regression, random forest, extra trees and gradient boosting by per-video error on the
    public spoof samples. The file stores the model AND its decision threshold."""
    import warnings

    import joblib
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    clf = make_pipeline(StandardScaler(), SVC(C=4.0, gamma="scale", probability=True,
                                              class_weight="balanced", random_state=0))
    with warnings.catch_warnings():   # 'probability' is deprecated from sklearn 1.9 (pinned <1.11)
        warnings.simplefilter("ignore", FutureWarning)
        clf.fit(X, y)
    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": clf, "threshold": float(threshold if threshold is not None
                                                      else config.TEXTURE_THRESHOLD)}, out_path)
    return clf


# ============================================================== Strategy A ====
def parallax_residual(frontal_lm, turned_lm):
    """Nose displacement not explained by a planar (affine) motion, / eye dist."""
    src = frontal_lm[[0, 1, 3, 4]].astype(np.float32)
    dst = turned_lm[[0, 1, 3, 4]].astype(np.float32)
    A, _ = cv2.estimateAffine2D(src, dst)
    if A is None:
        return 0.0
    pred = A @ np.array([frontal_lm[2, 0], frontal_lm[2, 1], 1.0])
    iod = np.linalg.norm(turned_lm[0] - turned_lm[1]) + 1e-6
    return float(np.linalg.norm(pred - turned_lm[2]) / iod)


def _shape_jump(a, b, iod):
    """Largest landmark change between two frames, translation removed, / eye distance."""
    return float(np.linalg.norm((b - b.mean(0)) - (a - a.mean(0)), axis=1).max()) / iod


class ChallengeSession:
    """State machine fed one face per frame. Call update(face, embedding)."""
    PROMPTS = {"LEFT": "Turn your head to YOUR LEFT", "RIGHT": "Turn your head to YOUR RIGHT",
               "CENTER": "Look straight at the camera"}

    def __init__(self, steps=config.CHALLENGE_STEPS, rng=random, sequence=None, use_clock=True):
        # Independent random directions: a blind replay matches with p = 2**-steps.
        self.sequence = list(sequence) if sequence else [rng.choice(["LEFT", "RIGHT"])
                                                         for _ in range(steps)]
        self.idx = 0
        self.use_clock = use_clock
        self.started = time.time()
        self.frontal = None
        self.ref_emb = None
        self.need_center = False      # must come back to centre between turns
        self.prev_lm = None
        self.prev_t = None            # time of the previous frame (frame-rate-aware continuity)
        self.jump_lm = None           # landmarks just after a large jump, not yet confirmed
        self.jump_n = 0
        self.max_parallax = 0.0
        self.last_yaw = 0.0           # for the on-screen turn meter
        self.result = None            # None (running) | True | False
        self.reason = ""

    @property
    def prompt(self):
        if self.frontal is None or self.need_center:
            return self.PROMPTS["CENTER"]
        if self.idx < len(self.sequence):
            return self.PROMPTS[self.sequence[self.idx]]
        return "Done"

    def update(self, face, embedding):
        if self.result is not None:
            return self.result
        # The clock starts at the first straight look, so a slow start (finding the camera,
        # a low frame rate) never counts against the person.
        if self.use_clock and self.frontal is not None and \
                time.time() - self.started > config.CHALLENGE_TIMEOUT_S:
            return self._finish(False, f"timeout: {self.idx} of {len(self.sequence)} turns done "
                                       f"in {config.CHALLENGE_TIMEOUT_S:g} s")
        yaw = yaw_proxy(face.landmarks)
        self.last_yaw = yaw
        # continuity: a real head moves smoothly; swapping photos makes landmarks jump to a
        # new pose and stay there. A one-frame detector glitch jumps away and straight back,
        # so a jump only counts once the next frame confirms the new pose.
        lm = face.landmarks
        iod = np.linalg.norm(lm[0] - lm[1]) + 1e-6
        now = time.time()
        # CHALLENGE_MAX_JUMP is per frame at >= 15 frames/s. At a low frame rate (Colab: 2-3
        # frames/s) a normal head turn moves much further between two frames, so the limit
        # grows with the time between frames (a photo swap is then harder to tell apart).
        dt = (now - self.prev_t) if (self.use_clock and self.prev_t is not None) else 0.0
        max_jump = config.CHALLENGE_MAX_JUMP * max(1.0, dt * 15.0)
        self.prev_t = now
        if self.prev_lm is not None:
            jump = _shape_jump(self.prev_lm, lm, iod)
            if jump > max_jump:
                if self.jump_lm is not None and \
                        _shape_jump(self.jump_lm, lm, iod) <= max_jump:
                    self.jump_n += 1
                    if self.jump_n >= 1:
                        return self._finish(False, f"discontinuous motion (photo swap?), "
                                                   f"jump {jump:.2f}")
                else:
                    self.jump_n = 0
                self.jump_lm = lm.copy()
                return None                       # skip the frame until it is confirmed
        self.jump_lm, self.jump_n = None, 0
        self.prev_lm = lm.copy()
        if self.frontal is None:
            if abs(yaw) < config.CHALLENGE_FRONTAL:
                self.frontal, self.ref_emb = face.landmarks.copy(), embedding
                self.started = time.time()
            return None
        # Same person? Checked only when the face is near-straight (start and every return to
        # the centre): a strongly turned face naturally looks less like the straight one,
        # especially on a low-quality camera. A swapped-in face is caught at the next centre.
        if self.ref_emb is not None and abs(yaw) < 1.5 * config.CHALLENGE_FRONTAL and \
                float(self.ref_emb @ embedding) < 0.25:
            return self._finish(False, "different face during challenge")
        if self.need_center:
            if abs(yaw) < config.CHALLENGE_FRONTAL:
                self.need_center = False
            return None
        want = self.sequence[self.idx]
        # Webcam image is not mirrored: the user's LEFT moves the nose to image right (+yaw).
        sign = 1 if want == "LEFT" else -1
        if sign * yaw >= config.CHALLENGE_YAW:
            par = parallax_residual(self.frontal, face.landmarks)
            self.max_parallax = max(self.max_parallax, par)
            if par >= config.CHALLENGE_PARALLAX:
                self.idx += 1
                self.need_center = True
                if self.idx == len(self.sequence):
                    return self._finish(True, f"passed, parallax {self.max_parallax:.2f}")
        elif -sign * yaw >= config.CHALLENGE_YAW:
            return self._finish(False, f"turned the wrong way (asked {want}, yaw {yaw:+.2f})")
        return None

    def gap(self):
        """No face in this frame (motion blur, looked away): restart the continuity check,
        so the next face is not compared with one from before the gap."""
        self.prev_lm, self.prev_t, self.jump_lm, self.jump_n = None, None, None, 0

    def _finish(self, ok, reason):
        self.result, self.reason = ok, reason
        return ok


def run_challenge_offline(frames_with_faces, sequence):
    """Evaluate the challenge on a recorded clip (list of (face, embedding) per frame,
    (None, None) for a frame without a face).
    `sequence` is the instruction the person / attacker was following when the
    clip was recorded (e.g. ["LEFT", "RIGHT"]). This measures the geometric
    (parallax) part; the random-order part is analysed separately
    (a blind replay passes with probability 2**-steps)."""
    sess = ChallengeSession(sequence=sequence, use_clock=False)
    for face, emb in frames_with_faces:
        if face is None:
            sess.gap()
        elif sess.update(face, emb) is not None:
            break
    if sess.result is None:
        sess._finish(False, "challenge not completed")
    return bool(sess.result), sess.reason, sess.max_parallax
