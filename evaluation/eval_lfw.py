"""Public-benchmark evaluation on LFW (Labeled Faces in the Wild).

  python evaluation/eval_lfw.py

LFW is downloaded by scikit-learn (fetch_lfw_pairs) into ~/scikit_learn_data.
Experiments:
  1. Verification on the standard 6,000 LFW pairs -> FAR/FRR/EER, ROC, DET,
     operating thresholds (justifies T_ACCEPT / T_REVIEW in config.py).
  2. Open-set identification: 40 enrolled identities x 10 enrollment images,
     their remaining images as probes, plus unknown (never enrolled) people.
     Precision / recall / F1 / FPIR across thresholds.
  3. Ablations: matching strategy, templates per student, margin rule.
  4. Robustness: low light, motion blur, distance, mask, sunglasses (synthetic)
     and head angle (natural LFW pose variation); crowded frames.
  5. Latency and footprint on this CPU.
  6. Error analysis: worst false rejects / false accepts saved as an image.
"""
import platform
import random
import time
from pathlib import Path

import cv2
import numpy as np
from sklearn.datasets import get_data_home

from common import (FIG, INK2, SERIES, Embedder, far_away, genuine_impostor_from_identification,
                    identify, low_light, motion_blur, plot_style, save_json, sunglasses,
                    surgical_mask)
import config
from attendance.matcher import Gallery
from metrics import bootstrap_ci, eer, far_frr, open_set_report, roc_points, threshold_at_far

LFW = Path(get_data_home()) / "lfw_home"
IMG = LFW / "lfw_funneled"
plt = plot_style()
rng = random.Random(42)
EMB = Embedder()
cache = {}


def path(name, n):
    return IMG / name / f"{name}_{int(n):04d}.jpg"


def info_for(p):
    if p not in cache:
        cache[p] = EMB.embed_image(cv2.imread(str(p)))
    return cache[p]


# ======================================================== 1. verification ====
def verification():
    lines = (LFW / "pairs.txt").read_text().strip().splitlines()[1:]
    gen, imp, fta, pairs = [], [], 0, []
    for ln in lines:
        t = ln.split("\t")
        if len(t) == 3:
            a, b, same = path(t[0], t[1]), path(t[0], t[2]), True
        else:
            a, b, same = path(t[0], t[1]), path(t[2], t[3]), False
        ia, ib = info_for(a), info_for(b)
        if ia is None or ib is None:
            fta += 1
            s = -1.0                       # failure to acquire = reject (conservative)
        else:
            s = float(ia["emb"] @ ib["emb"])
        (gen if same else imp).append(s)
        pairs.append((a, b, same, s))
    gen, imp = np.array(gen), np.array(imp)
    e, t_eer = eer(gen, imp)
    ci = bootstrap_ci(lambda g, i: eer(g, i)[0], gen, imp, n=200)
    ops = {}
    for name, t in [("opencv_default_0.363", 0.363), ("T_REVIEW", config.T_REVIEW),
                    ("T_ACCEPT", config.T_ACCEPT), ("EER", t_eer),
                    ("FAR=1%", threshold_at_far(imp, 0.01)),
                    ("FAR=0.1%", threshold_at_far(imp, 0.001))]:
        far, frr = far_frr(gen, imp, [t])
        ops[name] = {"threshold": round(float(t), 4), "FAR": float(far[0]), "FRR": float(frr[0])}
    # 10-fold accuracy with threshold chosen on the other 9 folds (standard protocol)
    acc = []
    for k in range(10):
        test = slice(k * 600, (k + 1) * 600)
        lab = np.array([p[2] for p in pairs])
        sc = np.array([p[3] for p in pairs])
        mask = np.ones(len(pairs), bool)
        mask[test] = False
        cand = np.linspace(-0.2, 0.9, 221)
        best = cand[np.argmax([((sc[mask] >= c) == lab[mask]).mean() for c in cand])]
        acc.append(((sc[test] >= best) == lab[test]).mean())
    res = {"pairs": len(pairs), "genuine": len(gen), "impostor": len(imp),
           "failure_to_acquire_pairs": fta, "EER": e, "EER_95CI": ci, "EER_threshold": t_eer,
           "accuracy_10fold_mean": float(np.mean(acc)), "accuracy_10fold_std": float(np.std(acc)),
           "operating_points": ops}

    th, far, frr = roc_points(gen, imp, 600)
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
    ax[0].hist(gen, 60, alpha=.75, color=SERIES[0], label="genuine (same person)")
    ax[0].hist(imp, 60, alpha=.75, color=SERIES[1], label="impostor (different people)")
    top = ax[0].get_ylim()[1]
    ax[0].set_ylim(0, top * 1.35)
    for t, lab in [(config.T_REVIEW, "T_review"), (config.T_ACCEPT, "T_accept")]:
        ax[0].axvline(t, color=INK2, ls="--", lw=1)
        ax[0].text(t - 0.01, top * 0.55, lab, fontsize=7, color=INK2, rotation=90, ha="right")
    ax[0].set(title="Score distributions (LFW pairs)", xlabel="cosine similarity", ylabel="pairs")
    ax[0].legend(loc="upper center", ncol=1, fontsize=7)
    ax[1].plot(far, 1 - frr, color=SERIES[0])
    ax[1].set(xscale="log", xlim=(1e-4, 1), ylim=(0.8, 1.0), title="ROC",
              xlabel="False Accept Rate (log)", ylabel="True Accept Rate (1 - FRR)")
    ax[2].plot(far, frr, color=SERIES[0])
    ax[2].plot([1e-4, 1], [1e-4, 1], color="#cccccc", lw=1)
    ax[2].scatter([e], [e], color=SERIES[1], s=30, zorder=3)
    ax[2].annotate(f"EER {e * 100:.2f}%", (e, e), xytext=(8, -4), textcoords="offset points",
                   fontsize=8, color=INK2)
    ax[2].set(xscale="log", yscale="log", xlim=(1e-4, 1), ylim=(1e-3, 1), title="DET",
              xlabel="False Accept Rate (log)", ylabel="False Reject Rate (log)")
    fig.tight_layout()
    fig.savefig(FIG / "lfw_verification.png")
    plt.close(fig)
    return res, pairs


# ================================================ 2-4. open-set identification ====
def build_protocol(n_enrolled=40, n_enroll_imgs=10, max_probes=8, n_unknown=60):
    people = {}
    for d in IMG.iterdir():
        if d.is_dir():
            people[d.name] = sorted(d.glob("*.jpg"))
    rich = sorted([n for n, v in people.items() if len(v) >= n_enroll_imgs + 3])
    rng.shuffle(rich)
    enrolled = rich[:n_enrolled]
    others = sorted([n for n in people if n not in enrolled and len(people[n]) >= 2])
    rng.shuffle(others)
    unknown = others[:n_unknown]
    enroll, probes = {}, []
    for n in enrolled:
        imgs = people[n][:]
        rng.shuffle(imgs)
        enroll[n] = imgs[:n_enroll_imgs]
        probes += [(n, p) for p in imgs[n_enroll_imgs:n_enroll_imgs + max_probes]]
    for n in unknown:
        probes += [(None, p) for p in people[n][:3]]
    return enroll, probes


aug_cache = {}


def aug_embs(p):
    if p not in aug_cache:
        from attendance.enrollment import augment_aligned
        al = EMB.engine.align(cv2.imread(str(p)), info_for(p)["face"])
        aug_cache[p] = [EMB.engine.embed_aligned(a) for a in augment_aligned(al)]
    return aug_cache[p]


def make_gallery(enroll, k=10, strategy=config.MATCH_STRATEGY, augment=False):
    items = []
    for n, imgs in enroll.items():
        ok = [p for p in imgs[:k] if info_for(p) is not None]
        E = [info_for(p)["emb"] for p in ok]
        if augment:
            E += [e for p in ok for e in aug_embs(p)]
        if E:
            items.append((n, np.stack(E)))
    return Gallery(strategy).load(items)


def identification(enroll, probes):
    P = [(t, info_for(p)) for t, p in probes]
    g = make_gallery(enroll)
    out = {"protocol": {"enrolled_identities": len(enroll), "enroll_images_each": 10,
                        "known_probes": sum(1 for t, _ in P if t), "unknown_probes":
                        sum(1 for t, _ in P if t is None),
                        "unknown_identities": len({p.parent.name for t, p in probes if t is None})}}
    out["at_config_thresholds"] = open_set_report(identify(g, P))
    gen, imp = genuine_impostor_from_identification(g, P)
    out["gallery_EER"] = eer(gen, imp)[0]

    # threshold sweep (single threshold = T_accept, no review zone) -> curves
    ths = np.round(np.arange(0.20, 0.66, 0.02), 2)
    sweep = [dict(threshold=float(t), **open_set_report(identify(g, P, t, t, 0.0))) for t in ths]
    out["sweep"] = sweep
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    for key, lab, c in [("precision", "Precision", SERIES[0]), ("recall", "Recall (DIR)", SERIES[1]),
                        ("f1", "F1", SERIES[2]), ("fpir", "FPIR (unknown accepted)", SERIES[7])]:
        ax.plot(ths, [s[key] for s in sweep], label=lab, color=c)
    ax.axvline(config.T_ACCEPT, color=INK2, ls="--", lw=1)
    ax.text(config.T_ACCEPT + .005, .05, "chosen T_accept", fontsize=7, color=INK2)
    ax.set(title="Open-set identification vs threshold (LFW, 40 enrolled)",
           xlabel="acceptance threshold (cosine)", ylabel="rate", ylim=(0, 1.02))
    ax.legend(loc="center left", bbox_to_anchor=(1, .5))
    fig.savefig(FIG / "lfw_openset_sweep.png")
    plt.close(fig)

    # ---- ablations
    abl = {}
    for strat in ("centroid", "max", "hybrid"):
        abl[f"strategy={strat}"] = open_set_report(identify(make_gallery(enroll, 10, strat), P))
    for k in (1, 3, 5, 10):
        abl[f"templates={k}"] = open_set_report(identify(make_gallery(enroll, k), P))
    abl["no_margin_rule"] = open_set_report(identify(g, P, margin=0.0))
    abl["no_review_zone (T_review=T_accept)"] = open_set_report(
        identify(g, P, config.T_ACCEPT, config.T_ACCEPT))
    abl["forced_closed_set (no unknown rejection)"] = open_set_report(
        identify(g, P, -1.0, -1.0, 0.0))
    abl["with_quality_gate"] = open_set_report(identify(g, P, use_quality=True))
    for strat in ("centroid", "max", "hybrid"):
        abl[f"augmented_templates, strategy={strat}"] = open_set_report(
            identify(make_gallery(enroll, 10, strat, augment=True), P))
    # stress test: the same choices at a looser threshold (what happens if the class
    # data forces T_accept down)
    for strat in ("centroid", "max", "hybrid"):
        abl[f"@T=0.40 strategy={strat}"] = open_set_report(
            identify(make_gallery(enroll, 10, strat), P, 0.40, config.T_REVIEW))
    abl["@T=0.40 hybrid, no_margin_rule"] = open_set_report(
        identify(g, P, 0.40, config.T_REVIEW, 0.0))
    abl["@T=0.40 hybrid, augmented_templates"] = open_set_report(
        identify(make_gallery(enroll, 10, "hybrid", augment=True), P, 0.40, config.T_REVIEW))
    out["ablations"] = abl
    return out, g, P


def robustness(g, probes, g_aug=None):
    conds = {
        "clean": lambda im, f: im,
        "low_light": lambda im, f: low_light(im),
        "motion_blur": lambda im, f: motion_blur(im, 11),
        "far_away (1/4 res)": lambda im, f: far_away(im, 0.25),
        "mask (lower face)": lambda im, f: surgical_mask(im, f),
        "sunglasses": lambda im, f: sunglasses(im, f),
    }
    sub = [(t, p) for t, p in probes]
    res = {}
    for name, fn in conds.items():
        P = []
        for t, p in sub:
            im = cv2.imread(str(p))
            base = info_for(p)
            if base is None:
                P.append((t, None))
                continue
            P.append((t, EMB.embed_image(fn(im, base["face"]))))
        r = open_set_report(identify(g, P))
        r["failure_to_acquire"] = sum(1 for _, i in P if i is None) / len(P)
        if g_aug is not None:
            r["augmented_gallery"] = open_set_report(identify(g_aug, P))
        res[name] = r
    # natural pose bins (yaw proxy), known probes only + all unknowns
    bins = {"frontal |yaw|<0.10": (0, .10), "slight 0.10-0.25": (.10, .25), "side >0.25": (.25, 9)}
    for name, (lo, hi) in bins.items():
        P = [(t, info_for(p)) for t, p in probes
             if info_for(p) is not None and lo <= abs(info_for(p)["yaw"]) < hi]
        r = open_set_report(identify(g, P))
        r["n_probes"] = len(P)
        res[f"pose: {name}"] = r

    names = list(res)
    fig, ax = plt.subplots(figsize=(7.4, 3.4))
    x = np.arange(len(names))
    w = 0.38
    ax.bar(x - w / 2 - .01, [res[n]["recall"] for n in names], w, label="Recall (correctly marked)",
           color=SERIES[0])
    ax.bar(x + w / 2 + .01, [res[n]["review_rate_known"] for n in names], w,
           label="Sent to manual review (instead of guessing)", color=SERIES[3])
    ax.set_xticks(x, names, rotation=30, ha="right")
    ax.set(ylim=(0, 1.25), yticks=np.arange(0, 1.01, 0.2), ylabel="share of genuine probes",
           title="Robustness (LFW probes)")
    ax.legend(loc="upper center", ncol=2)
    fig.savefig(FIG / "lfw_robustness.png")
    plt.close(fig)
    return res


def crowded_frames(probes, n_frames=10, grid=4):
    """Mosaics of 16 different people = a crowded class photo."""
    imgs = [p for _, p in probes]
    det_rec, times = [], []
    eng = EMB.engine
    for k in range(n_frames):
        pick = rng.sample(imgs, grid * grid)
        tiles = [cv2.resize(cv2.imread(str(p)), (200, 200)) for p in pick]
        rows = [np.hstack(tiles[r * grid:(r + 1) * grid]) for r in range(grid)]
        mosaic = np.vstack(rows)
        t0 = time.perf_counter()
        faces = eng.analyse(mosaic)
        times.append(time.perf_counter() - t0)
        det_rec.append(min(1.0, len(faces) / (grid * grid)))
    return {"faces_per_frame": grid * grid, "frame_size": f"{grid * 200}x{grid * 200}",
            "detection_recall": float(np.mean(det_rec)),
            "time_per_frame_ms": float(np.mean(times) * 1000),
            "time_per_face_ms": float(np.mean(times) * 1000 / (grid * grid))}


def cpu_name():
    """Readable CPU model on Windows (laptop) and Linux (Google Colab)."""
    try:
        if platform.system() == "Windows":
            import winreg
            k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                               r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown CPU"


def latency(g):
    cam = cv2.resize(cv2.imread(str(next(IMG.glob("*/*.jpg")))), (640, 480))
    eng = EMB.engine
    t = {"detect_640x480": [], "align_embed": [], "match_gallery": [], "texture_liveness": []}
    from attendance.liveness import texture_features
    for _ in range(60):
        t0 = time.perf_counter()
        faces = eng.detect(cam)
        t["detect_640x480"].append(time.perf_counter() - t0)
        if not faces:
            continue
        t0 = time.perf_counter()
        e = eng.embed(cam, faces[0])
        t["align_embed"].append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        g.decide(e)
        t["match_gallery"].append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        texture_features(cam[faces[0].box[1]:faces[0].box[1] + faces[0].box[3],
                             faces[0].box[0]:faces[0].box[0] + faces[0].box[2]])
        t["texture_liveness"].append(time.perf_counter() - t0)
    ms = {k: float(np.median(v) * 1000) for k, v in t.items() if v}
    ms["total_per_frame"] = sum(ms.values())
    return {"hardware": {"cpu": cpu_name(), "python": platform.python_version(),
                         "opencv": cv2.__version__, "os": platform.platform()},
            "median_ms": ms,
            "footprint_MB": {"yunet": config.YUNET_MODEL.stat().st_size / 1e6,
                             "sface": config.SFACE_MODEL.stat().st_size / 1e6,
                             "template_per_student_KB (15 x 128 float32, encrypted)":
                                 15 * (128 * 4 * 4 / 3 + 100) / 1024}}


def error_gallery(pairs):
    """Hardest genuine pairs (false rejects) and impostor pairs (false accepts)."""
    gen = sorted([p for p in pairs if p[2] and p[3] > -1], key=lambda p: p[3])[:4]
    imp = sorted([p for p in pairs if not p[2]], key=lambda p: -p[3])[:4]
    tiles = []
    for (a, b, same, s), kind in [(p, "FALSE REJECT") for p in gen] + [(p, "FALSE ACCEPT") for p in imp]:
        A = cv2.resize(cv2.imread(str(a)), (160, 160))
        B = cv2.resize(cv2.imread(str(b)), (160, 160))
        t = np.hstack([A, B])
        bar = np.full((34, 320, 3), 255, np.uint8)
        cv2.putText(bar, f"{kind}  cos={s:.2f}", (6, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (40, 40, 200) if kind == "FALSE ACCEPT" else (160, 90, 0), 1)
        tiles.append(np.vstack([bar, t]))
    rows = [np.hstack(tiles[i:i + 4]) for i in (0, 4)]
    cv2.imwrite(str(FIG / "lfw_error_analysis.jpg"), np.vstack(rows))
    return {"false_rejects": [(a.parent.name, round(s, 3)) for a, b, _, s in gen],
            "false_accepts": [(f"{a.parent.name} vs {b.parent.name}", round(s, 3))
                              for a, b, _, s in imp]}


def main():
    t0 = time.time()
    ver, pairs = verification()
    print(f"verification: EER={ver['EER']:.4f}  acc={ver['accuracy_10fold_mean']:.4f}")
    enroll, probes = build_protocol()
    ident, g, P = identification(enroll, probes)
    print("identification @config:", {k: round(v, 3) for k, v in ident["at_config_thresholds"].items()})
    rob = robustness(g, probes, make_gallery(enroll, 10, config.MATCH_STRATEGY, augment=True))
    crowd = crowded_frames(probes)
    lat = latency(g)
    err = error_gallery(pairs)
    save_json({"verification": ver, "identification": ident, "robustness": rob,
               "crowded": crowd, "latency": lat, "errors": err,
               "config": {"T_ACCEPT": config.T_ACCEPT, "T_REVIEW": config.T_REVIEW,
                          "MIN_MARGIN": config.MIN_MARGIN, "strategy": config.MATCH_STRATEGY},
               "runtime_s": time.time() - t0}, "lfw_summary.json")


if __name__ == "__main__":
    main()
