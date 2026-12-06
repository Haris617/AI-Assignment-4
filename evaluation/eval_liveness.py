"""Liveness (presentation attack detection) evaluation + texture-model training.

REAL DATA (what the report must use):
  python evaluation/eval_liveness.py --data data/own/liveness [--clips data/own/challenge]

  data/own/liveness/<type>/<subject>[_<take>].mp4 (or <subject>/ folder)
      type: real, print, screen, video; files may also be encrypted (.mp4.enc)
      -> texture SVM, subject-disjoint 5-fold CV, APCER per attack type, BPCER,
         then the final model is trained on everything -> config.TEXTURE_MODEL
  data/own/challenge/<type>/<subject>[_<take>]_<SEQ>.mp4   e.g. real/ali_LRL.mp4, print/ali_LRL.mp4
      SEQ = the turn sequence that was asked (L/R). Runs the challenge offline
      on each clip and the fused ablation none / texture / challenge / both.

CHALLENGE GEOMETRY SIMULATION (justifies the parallax threshold):
  python evaluation/eval_liveness.py --simulate
      simulated 3-D head vs flat photo vs photo swap -> challenge pass rates
"""
import argparse
import random
from pathlib import Path

import cv2
import numpy as np
from sklearn.model_selection import GroupKFold

from common import FIG, INK2, PFIG, SERIES, Embedder, plot_style, save_json
import config
from attendance.db import media_ext, media_stem, plain_name, raw_open
from attendance.enrollment import read_image, video_frames, warn_unencrypted
from attendance.liveness import (parallax_residual, run_challenge_offline, texture_features,
                                 train_texture_model)
from attendance.vision import Face, crop, yaw_proxy
from metrics import apcer_bpcer

plt = plot_style()
VID = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".3gp"}
IMGX = {".jpg", ".jpeg", ".png", ".bmp"}


def frames_of(p, max_n=30):
    """A photo, or max_n frames spread evenly over the WHOLE video (not just its start)."""
    if media_ext(p) in IMGX:
        img = read_image(p)
        return [img] if img is not None else []
    return video_frames(p, max_n)


def subject_of(p):
    """'01-134231-001_2.webm.enc' -> '01-134231-001': several takes of one person stay
    together, so cross-validation is subject-disjoint."""
    return media_stem(p).split("_")[0]


# ============================================================ texture model ====
def cv_texture(X, y, types, groups, tag):
    """Subject-disjoint cross-validation -> out-of-fold P(real) for every sample."""
    oof = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=min(5, len(set(groups)))).split(X, y, groups):
        if len(set(y[tr])) < 2:            # this fold's training part has only one class
            oof[te] = 0.5                  # (too few subjects recorded both): undecided
            continue
        clf = train_texture_model(X[tr], y[tr], out_path=None)
        oof[te] = clf.predict_proba(X[te])[:, 1]
    res = {"n_samples": int(len(y)), "n_bona_fide": int(y.sum()),
           "n_attacks": {t: int(((types == t) & (y == 0)).sum()) for t in sorted(set(types[y == 0]))},
           "n_subjects": len(set(groups))}
    res["at_0.5"] = apcer_bpcer(oof, y, types, 0.5)
    ths = np.linspace(0.02, 0.98, 49)
    curves = [apcer_bpcer(oof, y, types, t) for t in ths]
    # operating point: the strictest (highest) threshold that still keeps BPCER <= 5 %
    ok = [t for t, c in zip(ths, curves) if c["BPCER"] <= 0.05]
    t5 = float(max(ok)) if ok else 0.5
    res["threshold_bpcer_5pct"] = t5
    res["at_bpcer_5pct"] = apcer_bpcer(oof, y, types, t5)
    fig, ax = plt.subplots(figsize=(5.8, 3.2))
    ax.plot(ths, [c["BPCER"] for c in curves], label="BPCER (real person rejected)", color=SERIES[0])
    for k, t in enumerate(sorted(res["at_0.5"]["APCER"])):
        ax.plot(ths, [c["APCER"][t] for c in curves], label=f"APCER {t}", color=SERIES[k + 1])
    ax.axvline(config.TEXTURE_THRESHOLD, color=INK2, ls="--", lw=1)
    ax.set(xlabel="texture threshold on P(real)", ylabel="error rate", ylim=(0, 1.02),
           title=f"Texture liveness error vs threshold ({tag})")
    ax.legend(loc="center left", bbox_to_anchor=(1, .5))
    fig.savefig(PFIG / f"liveness_texture_{tag}.png")
    plt.close(fig)
    return res, oof


def load_texture_dataset(root, emb):
    X, y, types, groups = [], [], [], []
    for tdir in sorted(Path(root).iterdir()):
        if not tdir.is_dir():
            continue
        for sdir in sorted(tdir.iterdir()):
            files = [sdir] if sdir.is_file() else sorted(sdir.iterdir())
            subject = subject_of(sdir) if sdir.is_file() else sdir.name
            for p in files:
                if media_ext(p) not in VID | IMGX:
                    continue
                for fr in frames_of(p):
                    f = emb.face(fr, central=False)
                    if f is None:
                        continue
                    X.append(texture_features(crop(fr, f.box, 0.15)))
                    y.append(1 if tdir.name == "real" else 0)
                    types.append(tdir.name)
                    groups.append(subject)
    return np.array(X), np.array(y), np.array(types), np.array(groups)


# =========================================================== challenge clips ====
def eval_clips(root, emb, texture_model):
    rows = []
    for tdir in sorted(Path(root).iterdir()):
        for p in sorted(tdir.glob("*")):
            if media_ext(p) not in VID:
                continue
            seq = [{"L": "LEFT", "R": "RIGHT"}[c] for c in media_stem(p).split("_")[-1].upper()]
            ff, tex = [], []
            with raw_open(p) as local:
                cap = cv2.VideoCapture(str(local))
                while True:
                    ok, fr = cap.read()
                    if not ok:
                        break
                    f = emb.face(fr, central=False)
                    if f is None:
                        ff.append((None, None))
                        continue
                    emb.engine.embed(fr, f)
                    ff.append((f, f.embedding))
                    if texture_model is not None and len(tex) < 15:
                        tex.append(texture_model.predict_proba(
                            texture_features(crop(fr, f.box, 0.15))[None])[0, 1])
                cap.release()
            passed, reason, par = run_challenge_offline(ff, seq)
            rows.append({"clip": plain_name(p), "type": tdir.name, "challenge_pass": passed,
                         "reason": reason, "parallax": par,
                         "texture": float(np.mean(tex)) if tex else 0.5})
    return rows


def fusion_ablation(rows, tex_t=config.TEXTURE_THRESHOLD):
    y = np.array([1 if r["type"] == "real" else 0 for r in rows])
    types = np.array([r["type"] for r in rows])
    variants = {
        "none": np.ones(len(rows)),
        "texture only": np.array([r["texture"] for r in rows]),
        "challenge only": np.array([1.0 if r["challenge_pass"] else 0.0 for r in rows]),
        "both (AND)": np.array([1.0 if r["challenge_pass"] and r["texture"] >= tex_t else 0.0
                                for r in rows]),
    }
    out = {}
    for k, s in variants.items():
        thr = tex_t if k == "texture only" else 0.5
        out[k] = apcer_bpcer(s, y, types, thr)
    return out


# ============================================== challenge simulation ====
def head_landmarks(yaw_deg, planar=False, f=600.0, dist=500.0, noise=1.0, rng=None):
    """Project five 3-D face points (mm). planar=True -> a flat photo of a face."""
    P = np.array([[-32, 0, 0], [32, 0, 0], [0, 38, 28], [-25, 70, 4], [25, 70, 4]], np.float64)
    if planar:
        P[:, 2] = 0
    th = np.radians(yaw_deg)
    R = np.array([[np.cos(th), 0, np.sin(th)], [0, 1, 0], [-np.sin(th), 0, np.cos(th)]])
    Q = P @ R.T
    uv = f * Q[:, :2] / (dist - Q[:, 2:3]) + [320, 200]
    if rng is not None:
        uv += rng.normal(0, noise, uv.shape)
    return uv


def synthetic_challenge(n=300):
    """Simulated trials: real 3-D head, tilted flat photo, and photo-swap attack."""
    rng = np.random.default_rng(1)
    random.seed(1)
    emb = np.ones(128, np.float32) / np.sqrt(128)

    def faces_for(traj, planar):
        out = []
        for a in traj:
            lm = head_landmarks(a, planar, rng=rng)
            out.append((Face(box=(0, 0, 100, 100), landmarks=lm.astype(np.float32), det_score=1,
                             raw=None), emb))
        return out

    def trajectory(seq, amp):
        traj = list(np.zeros(4))
        for s in seq:
            a = amp if s == "LEFT" else -amp
            traj += list(np.linspace(0, a, 8)) + list(np.linspace(a, 0, 8))
        return traj

    res = {}
    for kind in ("real head", "flat photo tilted", "photo swap (pre-turned photos)"):
        passes = []
        for _ in range(n):
            seq = [random.choice(["LEFT", "RIGHT"]) for _ in range(config.CHALLENGE_STEPS)]
            amp = rng.uniform(20, 40)
            if kind == "real head":
                ff = faces_for(trajectory(seq, amp), planar=False)
            elif kind == "flat photo tilted":
                ff = faces_for(trajectory(seq, rng.uniform(20, 60)), planar=True)
            else:   # attacker swaps between photos of the person turned L / frontal / R
                traj = []
                for s in seq:
                    traj += [0] * 4 + [amp if s == "LEFT" else -amp] * 4
                ff = faces_for(traj, planar=False)
            passes.append(run_challenge_offline(ff, seq)[0])
        res[kind] = float(np.mean(passes))
    # parallax vs yaw curve for the figure
    angles = np.arange(0, 46, 3)
    real = [parallax_residual(head_landmarks(0), head_landmarks(a)) for a in angles]
    flat = [parallax_residual(head_landmarks(0, True), head_landmarks(a, True)) for a in angles]
    yaws = [yaw_proxy(head_landmarks(a)) for a in angles]
    fig, ax = plt.subplots(figsize=(5.2, 3))
    ax.plot(angles, real, label="real 3-D head", color=SERIES[0])
    ax.plot(angles, flat, label="flat photo / screen", color=SERIES[1])
    ax.axhline(config.CHALLENGE_PARALLAX, color=INK2, ls="--", lw=1)
    ax.text(1, config.CHALLENGE_PARALLAX + .01, "parallax threshold", fontsize=7, color=INK2)
    ax.set(xlabel="head / photo rotation (degrees)", ylabel="nose parallax residual",
           title="Why a tilted photo cannot pass the head-turn challenge (simulation)")
    ax.legend(loc="upper left")
    fig.savefig(FIG / "liveness_parallax_simulation.png")
    plt.close(fig)
    return {"pass_rate": res, "yaw_proxy_at_angles": dict(zip(map(int, angles), yaws)),
            "blind_replay_order_guess_probability": 0.5 ** config.CHALLENGE_STEPS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--clips")
    ap.add_argument("--simulate", action="store_true")
    a = ap.parse_args()
    if a.simulate:
        save_json({"challenge_simulation": synthetic_challenge()}, "liveness_simulation.json")
        return
    if not a.data:
        ap.error("--data (recorded real and spoof samples) or --simulate")
    for folder in (a.data, a.clips):
        if folder:
            warn_unencrypted(folder)
    emb = Embedder()
    X, y, t, g = load_texture_dataset(a.data, emb)
    if len(set(g)) < 2 or y.sum() == 0 or (y == 0).sum() == 0:
        raise SystemExit(f"Not enough liveness data yet: {len(set(g))} subject(s), {int(y.sum())} real "
                         f"and {int((y == 0).sum())} attack face samples. Record real/ and at least one "
                         "attack type for 2+ subjects first (MANUAL_STEPS.md, Step 6).")
    tex, _ = cv_texture(X, y, t, g, "own_data")
    model = train_texture_model(X, y, config.TEXTURE_MODEL)
    out = {"texture": tex}
    b5 = tex["at_bpcer_5pct"]
    print(f"texture model: {tex['n_samples']} face frames, {tex['n_subjects']} subjects | at the "
          f"deployed threshold {config.TEXTURE_THRESHOLD}: BPCER {tex['at_0.5']['BPCER']:.1%}, APCER "
          + ", ".join(f"{k} {v:.1%}" for k, v in tex["at_0.5"]["APCER"].items())
          + f" | threshold for BPCER <= 5%: {tex['threshold_bpcer_5pct']:.2f} (APCER max "
          f"{b5['APCER_max']:.1%})")
    rows = eval_clips(a.clips, emb, model) if a.clips and Path(a.clips).is_dir() else []
    if rows:
        out["clips"] = rows
        out["fusion_ablation"] = fusion_ablation(rows)
        out["note"] = ("texture scores on clips come from the final model; for a strictly "
                       "unbiased clip result record clips from subjects not in --data")
        for k, r in out["fusion_ablation"].items():
            print(f"  {k:<15} BPCER {r['BPCER']:.1%}  APCER " +
                  ", ".join(f"{t} {v:.1%}" for t, v in r["APCER"].items()))
    elif a.clips:
        print("no challenge clips found - record them in notebook cell 3c (challenge/...)")
    save_json(out, "liveness_own.json", private=True)


if __name__ == "__main__":
    main()
