"""Liveness (presentation attack detection) evaluation + texture-model training.

PUBLIC SPOOF SAMPLES (no recording needed; downloaded once, ~2 GB, non-commercial licences):
  python evaluation/eval_liveness.py --public [--data ... --clips ...]
      -> results/liveness_public.json (subject-disjoint CV on public data) and a texture
         model trained on the public data plus any own recordings given with --data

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
import csv
import random
import tarfile
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from sklearn.datasets import get_data_home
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
def per_video(p, y, types, files):
    """Mean P(real) per recording (live mode also averages over a person's frames)."""
    ids = sorted(set(files))
    return (np.array([p[files == f].mean() for f in ids]), np.array([y[files == f][0] for f in ids]),
            np.array([types[files == f][0] for f in ids]))


def stepup_threshold(vp, vy, rate=config.TEXTURE_STEPUP_RATE):
    """Strictest threshold that sends at most `rate` of real recordings to the head-turn
    step-up (BPCER per video <= rate). Returns (threshold, target_met)."""
    ths = np.round(np.linspace(0.02, 0.98, 97), 2)
    ok = [t for t in ths if (vp[vy == 1] < t).mean() <= rate]
    return (float(max(ok)), True) if ok else (float(ths[0]), False)


def cv_texture(X, y, types, groups, files, tag, fig_dir=PFIG):
    """Subject-disjoint cross-validation -> out-of-fold P(real) for every frame, judged per
    frame and per recording (video / photo)."""
    oof = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=min(5, len(set(groups)))).split(X, y, groups):
        if len(set(y[tr])) < 2:            # this fold's training part has only one class
            oof[te] = 0.5                  # (too few subjects recorded both): undecided
            continue
        clf = train_texture_model(X[tr], y[tr], out_path=None)
        oof[te] = clf.predict_proba(X[te])[:, 1]
    res = {"n_samples": int(len(y)), "n_bona_fide": int(y.sum()),
           "n_attacks": {t: int(((types == t) & (y == 0)).sum()) for t in sorted(set(types[y == 0]))},
           "n_subjects": len(set(groups)), "n_recordings": len(set(files))}
    res["at_0.5"] = apcer_bpcer(oof, y, types, 0.5)                       # per frame
    ths = np.linspace(0.02, 0.98, 49)
    ok = [t for t in ths if apcer_bpcer(oof, y, types, t)["BPCER"] <= 0.05]
    res["threshold_bpcer_5pct"] = float(max(ok)) if ok else None          # None: not reachable
    if ok:
        res["at_bpcer_5pct"] = apcer_bpcer(oof, y, types, res["threshold_bpcer_5pct"])
    vp, vy, vt = per_video(oof, y, types, files)
    t_up, met = stepup_threshold(vp, vy)
    res["per_video"] = {"n_real": int(vy.sum()), "n_attack": int((vy == 0).sum()),
                        "at_0.5": apcer_bpcer(vp, vy, vt, 0.5),
                        "stepup_threshold": t_up, "stepup_target": config.TEXTURE_STEPUP_RATE,
                        "stepup_target_met": met, "at_stepup": apcer_bpcer(vp, vy, vt, t_up)}
    curves = [apcer_bpcer(vp, vy, vt, t) for t in ths]
    fig, ax = plt.subplots(figsize=(5.8, 3.2))
    ax.plot(ths, [c["BPCER"] for c in curves], label="BPCER (real person flagged)", color=SERIES[0])
    for k, a in enumerate(sorted(res["per_video"]["at_0.5"]["APCER"])):
        ax.plot(ths, [c["APCER"][a] for c in curves], label=f"APCER {a}", color=SERIES[k + 1])
    ax.axvline(t_up, color=INK2, ls="--", lw=1)
    ax.text(t_up + .01, .95, "step-up threshold", fontsize=7, color=INK2)
    ax.set(xlabel="texture threshold on mean P(real) per recording", ylabel="error rate",
           ylim=(0, 1.02), title=f"Texture liveness per recording ({tag})")
    ax.legend(loc="center left", bbox_to_anchor=(1, .5))
    fig.savefig(fig_dir / f"liveness_texture_{tag}.png")
    plt.close(fig)
    return res, oof


def own_samples(root):
    """(file, type, subject) for data/own/liveness/<type>/<subject>[_<take>].<ext>
    (or <type>/<subject>/ folders of photos / videos)."""
    out = []
    if not root or not Path(root).is_dir():
        return out
    for tdir in sorted(Path(root).iterdir()):
        if not tdir.is_dir():
            continue
        for sdir in sorted(tdir.iterdir()):
            files = [sdir] if sdir.is_file() else sorted(sdir.iterdir())
            subject = subject_of(sdir) if sdir.is_file() else sdir.name
            out += [(p, tdir.name, subject) for p in files if media_ext(p) in VID | IMGX]
    return out


# ===================================================== public spoof samples ====
# Free samples from TrainingDataPro on Hugging Face (no login), used for non-commercial
# research only; downloaded once into the scikit-learn data folder, never redistributed.
PUBLIC = Path(get_data_home()) / "public_spoof"
_HF = "https://huggingface.co/datasets/UniqueData/{}/resolve/main/data/{}"
PUBLIC_FILES = [  # (Hugging Face dataset, remote file, local name)
    ("printed_photos_attacks", "printed_photos_attacks.csv", "print.csv"),
    ("printed_photos_attacks", "live_video.tar.gz", "print_live_video.tar.gz"),
    ("printed_photos_attacks", "live_selfie.tar.gz", "print_live_selfie.tar.gz"),
    ("printed_photos_attacks", "attack.tar.gz", "print_attack.tar.gz"),
    ("anti-spoofing_replay", "anti-spoofing_replay.csv", "replay.csv"),
    ("anti-spoofing_replay", "videos.tar.gz", "replay_videos.tar.gz"),
]
PUBLIC_SOURCES = [
    {"name": "TrainingDataPro printed_photos_attacks (free sample: 26 people, live video + selfie "
             "+ printed-photo attack video each)",
     "url": "https://huggingface.co/datasets/TrainingDataPro/printed_photos_attacks",
     "license": "CC BY-ND 4.0"},
    {"name": "TrainingDataPro anti-spoofing_replay (free sample: 30 videos replayed on a phone "
             "or tablet screen)",
     "url": "https://huggingface.co/datasets/TrainingDataPro/anti-spoofing_replay",
     "license": "CC BY-NC-ND 4.0"},
]


def fetch_public():
    """Download (once) and safely extract the public samples. Returns the folder."""
    dl = PUBLIC / "downloads"
    dl.mkdir(parents=True, exist_ok=True)
    for repo, remote, local in PUBLIC_FILES:
        dst = dl / local
        if not dst.exists():
            print(f"downloading {repo}/{remote} ...", flush=True)
            tmp = dst.with_name(dst.name + ".part")
            urllib.request.urlretrieve(_HF.format(repo, remote), tmp)
            tmp.rename(dst)
        if local.endswith(".tar.gz"):
            out = PUBLIC / local[:-len(".tar.gz")]
            if not (out / ".done").exists():
                with tarfile.open(dst) as tf:
                    tf.extractall(out, filter="data")       # refuses absolute / ../ paths
                (out / ".done").touch()
    return PUBLIC


def public_samples():
    """(file, type, subject): print set -> real (video + selfie) and print attacks of the same
    26 people; replay set -> 'video' attacks (a recorded face replayed on a screen)."""
    root = fetch_public()
    out = []
    for folder, kind in (("print_live_video", "real"), ("print_live_selfie", "real"),
                         ("print_attack", "print")):
        for p in sorted((root / folder).rglob("*")):
            if p.is_file() and media_ext(p) in VID | IMGX:
                out.append((p, kind, f"print-set-{p.stem}"))          # file number = person
    vids = {p.relative_to(root / "replay_videos").as_posix().lower(): p
            for p in (root / "replay_videos").rglob("*") if p.is_file()}
    with open(root / "downloads" / "replay.csv", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter=";"):
            link = row["link"].strip().lower()
            p = vids.get(link) or next((v for k, v in vids.items() if k.endswith(link)), None)
            if p is not None:
                out.append((p, "video", f"replay-set-{row['worker_id'][:10]}"))
    counts = {k: sum(1 for _, t, _ in out if t == k) for k in ("real", "print", "video")}
    print("public samples (files):", counts)
    return out


def load_texture_samples(samples, emb, max_frames=30):
    """Texture features of the largest face in up to max_frames frames per file.
    y = 1 for bona fide (type 'real'), 0 for an attack."""
    X, y, types, groups, files = [], [], [], [], []
    for p, kind, subject in samples:
        for fr in frames_of(p, max_frames):
            f = emb.face(fr, central=False)
            if f is None:
                continue
            X.append(texture_features(crop(fr, f.box, 0.15)))
            y.append(1 if kind == "real" else 0)
            types.append(kind)
            groups.append(subject)
            files.append(str(p))
    return (np.array(X).reshape(len(X), -1), np.array(y), np.array(types), np.array(groups),
            np.array(files))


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
        # deployed default: texture decides; if it is doubtful the head turns decide
        "adaptive (step-up)": np.array([1.0 if r["texture"] >= tex_t or r["challenge_pass"] else 0.0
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
    ap.add_argument("--public", action="store_true",
                    help="also use the public spoof samples (downloaded once, ~2 GB)")
    ap.add_argument("--enroll", help="enrollment videos of our class, used as extra real faces")
    a = ap.parse_args()
    if a.simulate:
        save_json({"challenge_simulation": synthetic_challenge()}, "liveness_simulation.json")
        return
    if not (a.data or a.public or a.enroll):
        ap.error("--public, --data and/or --enroll (recorded samples), or --simulate")
    for folder in (a.data, a.clips, a.enroll):
        if folder and Path(folder).is_dir():
            warn_unencrypted(folder)
    emb = Embedder()
    sets = {}                                    # name -> (X, y, types, groups, recordings)

    pub = None
    if a.public:                                 # public benchmark: results are public too
        sets["public"] = load_texture_samples(public_samples(), emb)
        pub, _ = cv_texture(*sets["public"], "public", FIG)
        save_json({"texture": pub, "sources": PUBLIC_SOURCES}, "liveness_public.json")
        report_texture("public samples", pub)

    own = {}
    if a.data:
        s = load_texture_samples(own_samples(a.data), emb)
        y, g = s[1], s[3]
        if len(set(g)) < 2 or y.sum() == 0 or (y == 0).sum() == 0:
            msg = (f"Not enough own spoof recordings yet: {len(set(g))} subject(s), {int(y.sum())} real "
                   f"and {int((y == 0).sum())} attack face samples (MANUAL_STEPS.md, Step 6).")
            if not (a.public or a.enroll):
                raise SystemExit(msg)
            print(msg + " Continuing without them.")
        else:
            tex, _ = cv_texture(*s, "own_data")
            report_texture("own recordings", tex)
            own["texture"] = tex
            sets["own"] = s

    if a.enroll:                                 # our class's real faces (enrollment videos)
        enr = load_texture_samples(enroll_samples(a.enroll), emb, max_frames=12)
        if len(enr[1]):
            if pub is not None:
                # bias check: does a model trained on other people's phones flag OUR real faces?
                m = train_texture_model(sets["public"][0], sets["public"][1], out_path=None)
                vp, _, _ = per_video(m.predict_proba(enr[0])[:, 1], enr[1], enr[2], enr[4])
                thr = pub["per_video"]["stepup_threshold"]
                own["enrollment_bias_check"] = {
                    "n_people": len(set(enr[3])), "threshold": thr,
                    "share_flagged": float((vp < thr).mean()), "median_p_real": float(np.median(vp))}
                print(f"bias check: a public-only model would send {(vp < thr).mean():.1%} of our "
                      f"{len(set(enr[3]))} enrolled people to the head-turn step-up")
            sets["enroll"] = enr

    if not sets:
        raise SystemExit("No liveness data: use --public and/or record spoof clips (Step 6).")
    # final model on everything; its threshold from a subject-disjoint CV over the same data,
    # so that at most TEXTURE_STEPUP_RATE of real people are sent to the head-turn step-up
    allX = np.concatenate([s[0] for s in sets.values()])
    ally = np.concatenate([s[1] for s in sets.values()])
    if len(sets) == 1 and pub is not None:
        final = pub
    else:
        cat = [np.concatenate([s[i] for s in sets.values()]) for i in range(5)]
        final, _ = cv_texture(*cat, "combined")
        report_texture("all data combined", final)
        own["combined"] = final
    thr = final["per_video"]["stepup_threshold"]
    model = train_texture_model(allX, ally, config.TEXTURE_MODEL, threshold=thr)
    print(f"texture model saved: {config.TEXTURE_MODEL} ({len(ally)} face frames, "
          f"threshold {thr:.2f})")

    rows = eval_clips(a.clips, emb, model) if a.clips and Path(a.clips).is_dir() else []
    if rows:
        own["clips"] = rows
        own["fusion_ablation"] = fusion_ablation(rows, thr)
        own["note"] = ("texture scores on clips come from the final model; for a strictly "
                       "unbiased clip result record clips from subjects not in --data")
        for k, r in own["fusion_ablation"].items():
            print(f"  {k:<15} BPCER {r['BPCER']:.1%}  APCER " +
                  ", ".join(f"{t} {v:.1%}" for t, v in r["APCER"].items()))
    elif a.clips:
        print("no challenge clips found - record them in notebook cell 3c (challenge/...)")
    own["deployed_threshold"] = thr
    if a.data or a.enroll:
        save_json(own, "liveness_own.json", private=True)


def enroll_samples(root):
    """Enrollment videos / photo folders as bona fide samples: (file, 'real', roll_no)."""
    out = []
    if root and Path(root).is_dir():
        for p in sorted(Path(root).iterdir()):
            files = sorted(p.iterdir()) if p.is_dir() else [p]
            roll = p.name if p.is_dir() else media_stem(p)
            out += [(f, "real", f"enroll-{roll}") for f in files if media_ext(f) in VID | IMGX]
    return out


def report_texture(name, tex):
    v = tex["per_video"]
    up = v["at_stepup"]
    print(f"texture, {name}: {tex['n_samples']} face frames, {tex['n_recordings']} recordings, "
          f"{tex['n_subjects']} subjects")
    print(f"   per recording at the step-up threshold {v['stepup_threshold']:.2f}: real people sent "
          f"to the head turns {up['BPCER']:.1%} (target <= {v['stepup_target']:.0%}"
          f"{'' if v['stepup_target_met'] else ', NOT reachable'}); attacks that pass without "
          f"them: " + ", ".join(f"{k} {x:.1%}" for k, x in up["APCER"].items()))


if __name__ == "__main__":
    main()
