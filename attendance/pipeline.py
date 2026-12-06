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
from attendance.vision import FaceEngine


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
        self.challenge_sid = None
        self.tex_scores = []
        self.last_seen = 0.0           # perf_counter time the last face was seen (live mode)
        self.last_reason = ""          # why the last final decision was made (shown on screen)
        self.cooldown = {}             # student_id -> time; avoids repeated flags
        self.timings = []
        if self.mode in ("texture", "both") and not self.texture.ready:
            print(f"WARNING: texture liveness model not trained yet ({config.TEXTURE_MODEL}). "
                  "Texture check returns 0.5 = undecided. Run evaluation/eval_liveness.py first.")

    def _texture_ok(self, score):
        return self.mode in ("none", "challenge") or score >= config.TEXTURE_THRESHOLD

    # ------------------------------------------------------------- photo mode
    def process_photo(self, frame):
        t0 = time.perf_counter()
        faces = self.engine.analyse(frame)
        out = []
        for f in faces:
            d = self.gallery.decide(f.embedding, f.quality["ok"])
            live = self.texture.score(frame, f) if self.mode != "none" else 1.0
            label = self._commit(d, live, self._texture_ok(live), f.quality, photo=True)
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
            self.challenge, self.tex_scores = None, []
        elif self.challenge is not None:         # a blurred frame mid-turn: just a gap
            self.challenge.gap()
        for f in faces:
            d = self.gallery.decide(f.embedding, f.quality["ok"])
            if d.status == UNKNOWN:
                label = "UNKNOWN"
            elif f is main:
                # Liveness runs for EVERY recognised person at the camera, also one who is
                # already marked present: otherwise a photo of them would be shown as
                # "ALREADY MARKED" without any check.
                label, prompt = self._live_step(frame, f, d)
            else:
                label = "WAITING"          # one person at a time; others are checked in turn
            out.append((f, d, None, label))
        self.timings.append(time.perf_counter() - t0)
        return out, prompt

    def _live_step(self, frame, f, d):
        if self.mode in ("texture", "both"):
            self.tex_scores.append(self.texture.score(frame, f))
        tex = float(np.mean(self.tex_scores[-15:])) if self.tex_scores else 1.0
        if self.mode in ("none", "texture"):
            if self.mode == "texture" and len(self.tex_scores) < 5:
                return "CHECKING...", "Hold still"
            return self._commit(d, tex, self._texture_ok(tex), f.quality), ""
        if self.challenge is None or self.challenge_sid != d.student_id:
            self.challenge, self.challenge_sid, self.tex_scores = ChallengeSession(), d.student_id, []
        res = self.challenge.update(f, f.embedding)
        if res is None:
            return "LIVENESS CHECK", self.challenge.prompt
        ch, self.challenge = self.challenge, None
        if not res:
            self.last_reason = f"head-turn check failed: {ch.reason}"
            self._flag_once(d.student_id, d.score, tex, f"liveness challenge failed: {ch.reason}")
            return "SPOOF?", ""
        return self._commit(d, tex, self._texture_ok(tex), f.quality, note=ch.reason), ""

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
                                f"{config.TEXTURE_THRESHOLD:.2f}")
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
