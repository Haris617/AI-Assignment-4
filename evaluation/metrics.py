"""Biometric metrics (ISO/IEC 19795-1 and ISO/IEC 30107-3 terminology)."""
import numpy as np


# ------------------------------------------------------------- verification --
def far_frr(genuine, impostor, thresholds):
    g, i = np.asarray(genuine), np.asarray(impostor)
    far = np.array([(i >= t).mean() for t in thresholds])     # impostor accepted
    frr = np.array([(g < t).mean() for t in thresholds])      # genuine rejected
    return far, frr


def eer(genuine, impostor):
    th = np.unique(np.concatenate([genuine, impostor]))
    far, frr = far_frr(genuine, impostor, th)
    k = np.argmin(np.abs(far - frr))
    return float((far[k] + frr[k]) / 2), float(th[k])


def threshold_at_far(impostor, target):
    """Smallest threshold whose FAR <= target."""
    s = np.sort(np.asarray(impostor))[::-1]
    k = int(np.floor(target * len(s)))
    return float(s[k] + 1e-6) if k < len(s) else float(s[-1])


def roc_points(genuine, impostor, n=400):
    lo = min(np.min(genuine), np.min(impostor))
    hi = max(np.max(genuine), np.max(impostor))
    th = np.linspace(lo, hi, n)
    far, frr = far_frr(genuine, impostor, th)
    return th, far, frr


def bootstrap_ci(fn, *arrays, n=500, seed=0):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        vals.append(fn(*[a[rng.integers(0, len(a), len(a))] for a in arrays]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


# ------------------------------------------------------ open-set identification --
def open_set_report(records):
    """records: list of dicts with keys
         true  : enrolled id, or None for an unknown person
         pred  : predicted id or None (UNKNOWN)
         status: ACCEPT | REVIEW | UNKNOWN
    Counts an auto-ACCEPT as the system's claim. REVIEW goes to a human.
      precision = correct accepts / all accepts
      recall    = correct accepts / enrolled probes        (= DIR at the threshold)
      FPIR      = unknown probes accepted as someone / unknown probes
      misID     = enrolled probes accepted as the WRONG student / enrolled probes
      review    = share of probes sent to manual review
    """
    known = [r for r in records if r["true"] is not None]
    unk = [r for r in records if r["true"] is None]
    acc = [r for r in records if r["status"] == "ACCEPT"]
    tp = sum(1 for r in acc if r["pred"] == r["true"] and r["true"] is not None)
    p = tp / len(acc) if acc else 1.0
    rc = tp / len(known) if known else 0.0
    f1 = 2 * p * rc / (p + rc) if p + rc else 0.0
    return {
        "n_known_probes": len(known), "n_unknown_probes": len(unk),
        "precision": p, "recall": rc, "f1": f1,
        "fpir": sum(1 for r in unk if r["status"] == "ACCEPT") / len(unk) if unk else 0.0,
        "unknown_correctly_rejected": sum(1 for r in unk if r["status"] == "UNKNOWN") / len(unk)
        if unk else 0.0,
        "misidentification_rate": sum(1 for r in known if r["status"] == "ACCEPT" and
                                      r["pred"] != r["true"]) / len(known) if known else 0.0,
        "review_rate": sum(1 for r in records if r["status"] == "REVIEW") / len(records),
        "review_rate_known": sum(1 for r in known if r["status"] == "REVIEW") / len(known)
        if known else 0.0,
        "review_rate_unknown": sum(1 for r in unk if r["status"] == "REVIEW") / len(unk)
        if unk else 0.0,
        "false_reject_known": sum(1 for r in known if r["status"] == "UNKNOWN") / len(known)
        if known else 0.0,
    }


# -------------------------------------------------------- presentation attack --
def apcer_bpcer(scores, labels, attack_types, threshold):
    """scores = P(bona fide); labels 1 = bona fide, 0 = attack.
    APCER per attack type = attacks classified as bona fide.
    BPCER = bona fide classified as attack.  ACER = (max APCER + BPCER) / 2."""
    scores, labels, attack_types = map(np.asarray, (scores, labels, attack_types))
    bona = scores[labels == 1]
    out = {"BPCER": float((bona < threshold).mean()) if len(bona) else float("nan"), "APCER": {}}
    for t in sorted(set(attack_types[labels == 0])):
        s = scores[(labels == 0) & (attack_types == t)]
        out["APCER"][t] = float((s >= threshold).mean())
    worst = max(out["APCER"].values()) if out["APCER"] else 0.0
    out["APCER_max"] = worst
    out["ACER"] = (worst + out["BPCER"]) / 2
    return out
