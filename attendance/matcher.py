"""Open-set matching with a three-zone decision (our own design).

Each enrolled student has K unit-length embeddings (templates). For a probe
embedding p we compute an identity score per student:

  centroid : cos(p, mean template)            - robust to one bad template
  max      : max_k cos(p, t_k)                 - best for pose variety
  hybrid   : 0.5*centroid + 0.5*mean(top-2)    - default; ablated in evaluation

Decision for best score s1 and runner-up s2:
  ACCEPT   s1 >= T_ACCEPT and s1 - s2 >= MIN_MARGIN and quality ok
  REVIEW   s1 >= T_REVIEW  (or an ACCEPT that failed margin / quality)
  UNKNOWN  otherwise -> never forced onto the nearest identity
"""
from dataclasses import dataclass

import numpy as np

import config

ACCEPT, REVIEW, UNKNOWN = "ACCEPT", "REVIEW", "UNKNOWN"


@dataclass
class Decision:
    status: str
    student_id: object
    score: float
    second: float
    reason: str


class Gallery:
    def __init__(self, strategy=config.MATCH_STRATEGY):
        self.strategy = strategy
        self.ids, self.templates, self.centroids = [], [], None
        self._padded, self._valid, self._counts = None, None, None

    def load(self, items):
        """items: iterable of (student_id, ndarray[K,128])."""
        self.ids, self.templates = [], []
        for sid, T in items:
            T = np.asarray(T, np.float32)
            T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-9
            self.ids.append(sid)
            self.templates.append(T)
        if self.templates:
            C = np.stack([t.mean(0) for t in self.templates])
            self.centroids = C / (np.linalg.norm(C, axis=1, keepdims=True) + 1e-9)
            # all templates in one padded block [students, K_max, 128], so one matrix
            # product scores the whole class (no Python loop per student)
            k = max(len(t) for t in self.templates)
            self._padded = np.zeros((len(self.templates), k, self.templates[0].shape[1]), np.float32)
            self._valid = np.zeros((len(self.templates), k), bool)
            for i, t in enumerate(self.templates):
                self._padded[i, :len(t)] = t
                self._valid[i, :len(t)] = True
            self._counts = self._valid.sum(1)
        return self

    def __len__(self):
        return len(self.ids)

    def scores(self, p):
        """Identity score for every enrolled student."""
        if not self.ids:
            return np.zeros(0, np.float32)
        cen = self.centroids @ p
        if self.strategy == "centroid":
            return cen
        sims = np.where(self._valid, self._padded @ p, -np.inf)       # [students, K_max]
        if self.strategy == "max":
            return sims.max(1)
        top = -np.sort(-sims, axis=1)[:, :2]                          # best two per student
        top2 = np.where(self._counts >= 2, top.mean(1), top[:, 0])     # one template: just it
        return 0.5 * cen + 0.5 * top2

    def decide(self, p, quality_ok=True, t_accept=config.T_ACCEPT,
               t_review=config.T_REVIEW, margin=config.MIN_MARGIN):
        s = self.scores(p)
        if len(s) == 0:
            return Decision(UNKNOWN, None, 0.0, 0.0, "empty gallery")
        order = np.argsort(s)[::-1]
        s1 = float(s[order[0]])
        s2 = float(s[order[1]]) if len(s) > 1 else -1.0
        sid = self.ids[order[0]]
        if s1 >= t_accept:
            if s1 - s2 < margin:
                return Decision(REVIEW, sid, s1, s2, "ambiguous: two students score similarly")
            if not quality_ok:
                return Decision(REVIEW, sid, s1, s2, "poor image quality")
            return Decision(ACCEPT, sid, s1, s2, "match")
        if s1 >= t_review:
            return Decision(REVIEW, sid, s1, s2, "low confidence")
        return Decision(UNKNOWN, None, s1, s2, "below threshold - not enrolled")


def explain(decision, quality):
    """Human-readable explanation for rejected / flagged cases (bonus extension)."""
    parts = [f"best score {decision.score:.2f} (accept >= {config.T_ACCEPT:.2f}, "
             f"review >= {config.T_REVIEW:.2f})"]
    if decision.second > -1:
        parts.append(f"margin to next student {decision.score - decision.second:.2f} "
                     f"(needs {config.MIN_MARGIN:.2f})")
    if quality and quality.get("problems"):
        parts.append("image problems: " + ", ".join(quality["problems"]))
    return f"{decision.reason}; " + "; ".join(parts)
