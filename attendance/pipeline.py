"""The attendance station: detection -> quality -> recognition -> liveness -> DB.

Live mode (door camera): one person at a time does the challenge; texture
score is averaged over the frames of that person.
Photo mode (class photo / single frame): challenge is impossible, so only the
texture check runs and a face is marked present only if texture passes; such
marks carry the note "photo mode" in the roster, so the teacher can see them.
"""
import time

import numpy as np

import config
from attendance.liveness import ChallengeSession, TextureLiveness
from attendance.matcher import ACCEPT, REVIEW, UNKNOWN, Gallery, explain
from attendance.vision import FaceEngine, yaw_proxy


TEXTURE_MODES = ("texture", "both", "adaptive", "flag")    # modes that compute the texture score


class Station:
    def __init__(self, db, course, liveness_mode=config.LIVENESS_MODE):
        self.db = db
        self.engine = FaceEngine()
        self.gallery = Gallery().load(db.gallery_items())
        self.texture = TextureLiveness()
        self.mode = liveness_mode
        self.session_id = db.session(course)
        self.marked = {r["student_id"] for r in db.roster(self.session_id)
                       if r["status"] == "present"}
        self.challenge = None          # active ChallengeSession for the person at the door
        self.front = None              # (decision, quality) of the latest near-straight frame
        self.window = []               # freestyle mode: (decision, quality) of recent frames
        self.tex_scores = []
        self.last_seen = 0.0           # perf_counter time the last face was seen (live mode)
        self.last_reason = ""          # why the last final decision was made (shown on screen)
        self.cooldown = {}             # student_id -> time; avoids repeated flags
        self.timings = []
        if self.mode in TEXTURE_MODES and not self.texture.ready:
            print(f"WARNING: texture liveness model not trained yet ({config.TEXTURE_MODEL}). "
                  "Texture check returns 0.5 = undecided. Run evaluation/eval_liveness.py first.")

    def _texture_ok(self, score):
        # threshold stored with the trained model (chosen from its data), else config.
        # In "flag" mode the texture check never blocks: doubtful marks go to the teacher.
        return self.mode in ("none", "challenge", "flag") or score >= self.texture.threshold

    def _soft_flag(self, label, d, tex):
        """'flag' mode: a doubtful anti-spoof score does not block the mark, it is put in the
        teacher's review queue as a possible photo / screen."""
        if (self.mode == "flag" and label == "PRESENT" and tex is not None
                and tex < self.texture.threshold):
            self.last_reason = (f"marked, but flagged for the teacher: anti-spoof check unsure "
                                f"(P(real) {tex:.2f} < {self.texture.threshold:.2f})")
            self._flag_once(d.student_id, d.score, tex, "possible photo / screen: anti-spoof "
                            f"check unsure (P(real) {tex:.2f}); student was marked present")
            return "PRESENT (flagged)"
        return label

    # ------------------------------------------------------------- photo mode
    def process_photo(self, frame):
        t0 = time.perf_counter()
        faces = self.engine.analyse(frame)
        out = []
        for f in faces:
            d = self.gallery.decide(f.embedding, f.quality["ok"])
            # None = no texture check in this mode (shown as "-", never as a fake 1.00)
            live = self.texture.score(frame, f) if self.mode in TEXTURE_MODES else None
            label = self._soft_flag(self._commit(d, live, self._texture_ok(live), f.quality,
                                                 photo=True), d, live)
            out.append((f, d, live, label))
        self.timings.append((time.perf_counter() - t0) / max(1, len(faces)))
        return out

    # -------------------------------------------------------------- live mode
    def process_live(self, frame):
        t0 = time.perf_counter()
        faces = self.engine.analyse(frame)
        out, prompt = [], ""
        main = max(faces, key=lambda f: f.box[2] * f.box[3]) if faces else None
        if main is not None:
            self.last_seen = t0
        elif t0 - self.last_seen > 1.0:          # the person left: start over for the next one
            self.challenge, self.tex_scores, self.window = None, [], []
        elif self.challenge is not None:         # a blurred frame mid-turn: just a gap
            self.challenge.gap()
        for f in faces:
            d = self.gallery.decide(f.embedding, f.quality["ok"])
            if f is main and (d.status != UNKNOWN or self.challenge is not None):
                # Liveness runs for EVERY recognised person at the camera, also one who is
                # already marked present: otherwise a photo of them would be shown as
                # "ALREADY MARKED" without any check. A running challenge keeps going even
                # if a strongly turned face scores UNKNOWN for a moment.
                label, prompt = self._live_step(frame, f, d)
            elif d.status == UNKNOWN:
                label = "UNKNOWN"
            else:
                label = "WAITING"          # one person at a time; others are checked in turn
            out.append((f, d, None, label))
        self.timings.append(time.perf_counter() - t0)
        return out, prompt

    def _live_step(self, frame, f, d):
        """Liveness for the person at the camera.
        flag           : freestyle (default) - never any instruction; a doubtful anti-spoof
                         score still marks the student but flags it for the teacher
        none / texture : freestyle - decided from a few frames, no instructions
        adaptive       : freestyle; only if the texture check is doubtful, this person is
                         asked for the head-turn challenge (step-up) instead of being rejected
        challenge/both : the head-turn challenge for everyone (both = AND texture)"""
        if self.mode in ("challenge", "both") and self.challenge is None:
            # One challenge per person at the camera. It is NOT restarted when the best match
            # flickers between look-alikes during a turn.
            self.challenge, self.tex_scores, self.front = ChallengeSession(), [], None
        if self.challenge is not None and abs(yaw_proxy(f.landmarks)) < 1.5 * config.CHALLENGE_FRONTAL:
            # The challenge ends at the peak of the last turn, where the face is strongly
            # turned (lower score, "side angle" quality). Identity is therefore decided on
            # the latest near-straight frame of the same challenge.
            self.front = (d, f.quality)
        if self.mode in TEXTURE_MODES:
            self.tex_scores.append(self.texture.score(frame, f))
        tex = float(np.mean(self.tex_scores[-15:])) if self.tex_scores else None
        if self.challenge is None:
            return self._freestyle_step(f, d, tex)
        res = self.challenge.update(f, f.embedding)
        if res is None:
            return "LIVENESS CHECK", self.challenge.prompt
        ch, self.challenge = self.challenge, None
        if not res and ch.reason.startswith("different face"):
            # The next person stepped in: start over for them instead of flagging them.
            # Just as safe - a photo swapped in must still pass the checks by itself.
            self.tex_scores, self.window = [], []
            if self.mode == "adaptive":
                return "CHECKING...", ""
            self.challenge, self.front = ChallengeSession(), (d, f.quality)
            self.challenge.update(f, f.embedding)
            return "LIVENESS CHECK", self.challenge.prompt
        if self.front is not None:
            d, quality = self.front
        else:
            quality = f.quality
        if not res:
            self.last_reason = f"head-turn check failed: {ch.reason}"
            self._flag_once(d.student_id, d.score, tex, f"liveness challenge failed: {ch.reason}")
            return "SPOOF?", ""
        if self.mode == "adaptive":           # the stronger check settled the texture doubt
            return self._commit(d, tex, True, quality,
                                note=f"step-up head-turn check {ch.reason}"), ""
        return self._commit(d, tex, self._texture_ok(tex), quality, note=ch.reason), ""

    def _freestyle_step(self, f, d, tex):
        """No instructions: the person just looks at the camera. After FREESTYLE_FRAMES
        recognised frames the student is marked if at least FREESTYLE_VOTES of them are a
        confident ACCEPT of the same student (one blurry or dark frame on a weak webcam
        does not decide), and the texture check passes. Returns (label, prompt)."""
        self.window.append((d, f.quality))
        if len(self.window) < config.FREESTYLE_FRAMES:
            return "CHECKING...", ""
        votes = {}
        for dd, q in self.window:
            if dd.status == ACCEPT:
                votes.setdefault(dd.student_id, []).append((dd, q))
        best_sid = max(votes, key=lambda s: len(votes[s]), default=None)
        if best_sid is not None and len(votes[best_sid]) >= config.FREESTYLE_VOTES:
            d_final, q_final = max(votes[best_sid], key=lambda v: v[0].score)
        else:                                        # not confident: best frame -> REVIEW
            d_final, q_final = max(self.window, key=lambda v: v[0].score)
        self.window = []
        if self.mode == "adaptive" and d_final.status != UNKNOWN and not self._texture_ok(tex):
            # step-up: a photo or screen cannot do the head turns; a real person can
            self.challenge, self.front = ChallengeSession(), (d_final, q_final)
            self.last_reason = (f"texture check unsure (P(real) {tex:.2f} < "
                                f"{self.texture.threshold:.2f}) - head turns requested")
            return "LIVENESS CHECK", self.challenge.prompt
        label = self._commit(d_final, tex, self._texture_ok(tex), q_final,
                             note=f"freestyle, {config.FREESTYLE_FRAMES} frames")
        return self._soft_flag(label, d_final, tex), ""

    # ------------------------------------------------------------------ write
    def _commit(self, d, live, live_ok, quality, photo=False, note=""):
        """Final decision for one face. self.last_reason says why, for the screen."""
        self.last_reason = note
        if d.status == UNKNOWN:
            self.last_reason = d.reason
            return "UNKNOWN"
        if d.student_id in self.marked:
            if d.status == ACCEPT:
                return "ALREADY MARKED"
            # a low-confidence look-alike of someone already present: could be an impostor
            self.last_reason = "low-confidence match to a student who is already marked present"
            self._flag_once(d.student_id, d.score, live, self.last_reason)
            return "REVIEW"
        if not live_ok:
            self.last_reason = (f"texture check failed: P(real) {live:.2f} < "
                                f"{self.texture.threshold:.2f}")
            self._flag_once(d.student_id, d.score, live, f"texture liveness low ({live:.2f})")
            return "SPOOF?"
        if d.status == ACCEPT:
            self.db.mark(self.session_id, d.student_id, "present", "auto", d.score, live,
                         ("photo mode; " if photo else "") + note)
            self.marked.add(d.student_id)
            return "PRESENT"
        self.last_reason = explain(d, quality)
        self._flag_once(d.student_id, d.score, live, self.last_reason)
        return "REVIEW"

    def _flag_once(self, sid, score, live, reason):
        t = time.time()
        if t - self.cooldown.get(sid, 0) > 30:
            self.cooldown[sid] = t
            self.db.flag(self.session_id, sid, score, live, reason)
