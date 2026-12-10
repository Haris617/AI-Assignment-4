"""Evaluation on YOUR OWN class dataset (consenting volunteers).

  python evaluation/eval_own_data.py --root data/own

Expected layout (one video per person named after them, or a folder per person with
photos / videos; 12 frames are taken from each enrollment video, 8 from each test video)
  data/own/enroll/<roll_no>.mp4                >= 10 images per enrolled student
  data/own/test/<condition>/<person>.mp4       condition = classroom, corridor, low_light,
                                               mask, glasses, cap, side_angle, far, crowd...
                                               person = roll_no, or unknown_01..unknown_10
  data/own/metadata.csv                        roll_no,gender,skin_tone,glasses
                                               (skin_tone e.g. Fitzpatrick I-II / III-IV / V-VI)

Outputs results/own_summary.json and figures: ROC/DET, per-condition bars,
per-subgroup table (fairness), threshold sweep, error-case montage.
"""
import argparse
import csv
import json
import shutil
import subprocess
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from common import (PFIG, INK2, SERIES, Embedder, genuine_impostor_from_identification, identify,
                    plot_style, save_json)
import config
from attendance.db import media_ext, raw_open
from attendance.enrollment import (IMAGE_EXT, VIDEO_EXT, people_in, select_templates,
                                   warn_unencrypted)
from attendance.matcher import Gallery
from metrics import bootstrap_ci, eer, far_frr, open_set_report, roc_points, threshold_at_far

plt = plot_style()


def recording_info(root):
    """When and with which device the videos were recorded (from the video metadata, via
    ffprobe if it is installed - it is in Colab), and how many files per folder."""
    files = [p for sub in ("enroll", "test") for p in sorted((root / sub).rglob("*"))
             if p.is_file() and media_ext(p) in VIDEO_EXT | IMAGE_EXT]
    def folder(p):                        # "enroll" or "test/<condition>"
        parts = p.relative_to(root).parts
        return parts[0] if parts[0] == "enroll" else "/".join(parts[:2])
    info = {"files": dict(Counter(folder(p) for p in files)), "dates": [], "devices": {}}
    if not shutil.which("ffprobe"):
        return info
    dates, devices = set(), Counter()
    for p in files:
        if media_ext(p) not in VIDEO_EXT:
            continue
        with raw_open(p) as local:
            r = subprocess.run(["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format",
                                str(local)], capture_output=True, text=True)
        try:
            tags = {k.lower(): v for k, v in json.loads(r.stdout)["format"].get("tags", {}).items()}
        except (ValueError, KeyError):
            continue
        if tags.get("creation_time"):
            dates.add(tags["creation_time"][:10])
        model = (tags.get("com.apple.quicktime.model") or tags.get("com.android.model")
                 or tags.get("model"))
        make = tags.get("com.apple.quicktime.make") or tags.get("com.android.manufacturer")
        if model:
            devices[f"{make} {model}".strip() if make and make not in model else model] += 1
    info["dates"], info["devices"] = sorted(dates), dict(devices)
    return info


def holdout_split(sets):
    """Fallback when no test sessions were recorded yet: every 4th person (in roll-number
    order) is held out completely and acts as a never-enrolled stranger; everyone else
    enrolls with 2 of every 3 images and is tested on the third. Same session, so the
    result is optimistic - the report says so."""
    sets = sorted(sets, key=lambda x: x[0])
    unknown = {p for k, (p, _) in enumerate(sets) if len(sets) >= 4 and k % 4 == 3}
    enroll, test = [], []
    for p, frames in sets:
        if p in unknown:
            test.append(("holdout", f"unknown_{p}", frames))
        elif len(frames) >= 6:
            enroll.append((p, [f for k, f in enumerate(frames) if k % 3 != 2]))
            test.append(("holdout", p, [f for k, f in enumerate(frames) if k % 3 == 2]))
        else:
            enroll.append((p, frames))
    return enroll, test, unknown


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(config.DATA_DIR / "own"))
    a = ap.parse_args()
    root = Path(a.root)
    warn_unencrypted(root)
    emb = Embedder()

    # ---- test sessions, or (none recorded yet) a same-session holdout of the enrollment images
    enroll_sets = [(p, f) for p, f in people_in(root / "enroll") if f]
    tdir = root / "test"
    test_sets = [(c.name, person, frames)
                 for c in (sorted(x for x in tdir.iterdir() if x.is_dir()) if tdir.exists() else [])
                 for person, frames in people_in(c, per_video=8) if frames]
    protocol, held_out = "test_sessions", set()
    if not test_sets:
        protocol = "holdout"
        enroll_sets, test_sets, held_out = holdout_split(enroll_sets)
        print(f"No test sessions in {tdir} yet: using a same-session holdout of the enrollment "
              f"images ({len(held_out)} people held out as strangers).")

    # ---- gallery from enrollment folders (same cleaning as the real system)
    items, enroll_report = [], {}
    for person, frames in enroll_sets:
        E, rep = select_templates(emb.engine, frames)
        enroll_report[person] = rep
        if len(E):
            items.append((person, E))
    g = Gallery().load(items)
    enrolled = set(g.ids)

    meta = {}
    if (root / "metadata.csv").exists():
        with open(root / "metadata.csv", newline="", encoding="utf-8") as fh:
            meta = {r["roll_no"]: r for r in csv.DictReader(fh)}

    # ---- probes
    probes = []          # (condition, person, true_id_or_None, info, thumbnail)
    for cond, person, frames in test_sets:
        true = person if person in enrolled else None
        for img in frames:
            probes.append((cond, person, true, emb.embed_image(img), cv2.resize(img, (180, 180))))
    P = [(t, i) for _, _, t, i, _ in probes]

    out = {"protocol": protocol, "n_held_out_people": len(held_out),
           "enrollment": enroll_report, "n_enrolled": len(g), "n_probes": len(P),
           "n_unknown_people": len({p for _, p, t, _, _ in probes if t is None}),
           "failure_to_acquire": sum(1 for _, i in P if i is None) / max(1, len(P))}

    # ---- verification-style scores, EER, operating points
    gen, imp = genuine_impostor_from_identification(g, P)
    if len(gen) == 0 or len(imp) == 0:
        raise SystemExit(f"Not enough test data yet: {len(g)} enrolled, {len(P)} test frames, "
                         f"{len(gen)} genuine and {len(imp)} impostor comparisons. Upload the "
                         "enroll/ and test/ videos first (MANUAL_STEPS.md, Steps 4-5).")
    e, t_e = eer(gen, imp)
    out["verification"] = {"EER": e, "EER_95CI": bootstrap_ci(lambda x, y: eer(x, y)[0], gen, imp, n=200),
                           "EER_threshold": t_e, "n_genuine": len(gen), "n_impostor": len(imp)}
    ops = {}
    for name, t in [("T_REVIEW", config.T_REVIEW), ("T_ACCEPT", config.T_ACCEPT), ("EER", t_e),
                    ("FAR=1%", threshold_at_far(imp, .01)), ("FAR=0.1%", threshold_at_far(imp, .001))]:
        far, frr = far_frr(gen, imp, [t])
        ops[name] = {"threshold": float(t), "FAR": float(far[0]), "FRR": float(frr[0])}
    out["verification"]["operating_points"] = ops

    th, far, frr = roc_points(gen, imp)
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.2))
    ax[0].plot(far, 1 - frr, color=SERIES[0])
    ax[0].set(xscale="log", title="ROC (own class data)", xlabel="FAR (log)", ylabel="TAR")
    ax[1].plot(far, frr, color=SERIES[0])
    ax[1].scatter([e], [e], color=SERIES[1], zorder=3)
    ax[1].annotate(f"EER {e * 100:.2f}%", (e, e), xytext=(8, -4), textcoords="offset points",
                   fontsize=8, color=INK2)
    ax[1].set(xscale="log", yscale="log", title="DET (own class data)", xlabel="FAR (log)",
              ylabel="FRR (log)")
    fig.tight_layout()
    fig.savefig(PFIG / "own_roc_det.png")
    plt.close(fig)

    # ---- open-set identification at config thresholds + sweep
    out["identification"] = open_set_report(identify(g, P))
    out["identification_with_quality_gate"] = open_set_report(identify(g, P, use_quality=True))
    out["sweep"] = [dict(threshold=float(t), **open_set_report(identify(g, P, t, t, 0.0)))
                    for t in np.round(np.arange(0.2, 0.66, 0.02), 2)]

    # ---- robustness per condition
    conds = sorted({c for c, *_ in probes})
    out["per_condition"] = {}
    for c in conds:
        sub = [(t, i) for cc, _, t, i, _ in probes if cc == c]
        r = open_set_report(identify(g, sub))
        r["n"] = len(sub)
        out["per_condition"][c] = r
    fig, ax = plt.subplots(figsize=(7, 3.2))
    x = np.arange(len(conds))
    ax.bar(x - .2, [out["per_condition"][c]["recall"] for c in conds], .38, color=SERIES[0],
           label="Recall")
    ax.bar(x + .2, [out["per_condition"][c]["review_rate_known"] for c in conds], .38,
           color=SERIES[3], label="Manual review")
    ax.set_xticks(x, conds, rotation=30, ha="right")
    ax.set(ylim=(0, 1.25), yticks=np.arange(0, 1.01, 0.2),
           title="Robustness by test condition (own data)", ylabel="share of genuine probes")
    ax.legend(loc="upper center", ncol=2)
    fig.savefig(PFIG / "own_per_condition.png")
    plt.close(fig)

    # ---- fairness: per subgroup (enrolled probes only)
    out["fairness"] = {}
    for attr in ("gender", "skin_tone", "glasses"):
        groups = {}
        for _, person, t, i, _ in probes:
            if t and person in meta and meta[person].get(attr):
                groups.setdefault(meta[person][attr], []).append((t, i))
        if groups:
            fa = {}
            for gname, sub in groups.items():
                r = open_set_report(identify(g, sub))
                gen_s, _ = genuine_impostor_from_identification(g, sub)
                r["FRR_at_T_ACCEPT"] = float((gen_s < config.T_ACCEPT).mean()) if len(gen_s) else None
                r["n_probes"] = len(sub)
                r["n_people"] = len({person for _, person, t, _, _ in probes
                                     if t and meta.get(person, {}).get(attr) == gname})
                fa[gname] = r
            out["fairness"][attr] = fa
    out["composition"] = {attr: dict(Counter(meta[p][attr] for p in enrolled
                                             if p in meta and meta[p].get(attr)))
                          for attr in ("gender", "skin_tone", "glasses")}
    out["enrollment_kept_mean"] = float(np.mean([r.get("kept", 0) for r in enroll_report.values()]))
    out["recording"] = recording_info(root)

    # ---- error analysis montage
    wrong, cases = [], []
    for c, person, t, i, p in probes:
        if i is None:
            cases.append({"condition": c, "kind": "no face found", "score": None, "problems": []})
            continue
        d = g.decide(i["emb"])
        if (t and (d.status != "ACCEPT" or d.student_id != t)) or (t is None and d.status == "ACCEPT"):
            wrong.append((c, person, d, p))
            kind = ("stranger accepted" if t is None else
                    "wrong student" if d.status == "ACCEPT" else f"missed ({d.status})")
            cases.append({"condition": c, "kind": kind, "score": d.score,
                          "problems": i["quality"]["problems"]})
    out["error_cases"] = cases
    # montage: every false accept first (the costly errors), then a mix of conditions
    accepts = [w for w in wrong if w[2].status == "ACCEPT"]
    by_cond = {}
    for w in wrong:
        if w[2].status != "ACCEPT":
            by_cond.setdefault(w[0], []).append(w)
    mixed = [lst[k] for k in range(max(map(len, by_cond.values()), default=0))
             for lst in by_cond.values() if k < len(lst)]
    tiles = []
    for c, person, d, p in (accepts + mixed)[:12]:
        im = p.copy()
        cv2.rectangle(im, (0, 0), (180, 34), (255, 255, 255), -1)
        cv2.putText(im, f"{c}: {d.status}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, .42, (0, 0, 180), 1)
        cv2.putText(im, f"s={d.score:.2f} true={person[:8]}", (4, 29), cv2.FONT_HERSHEY_SIMPLEX, .38,
                    (60, 60, 60), 1)
        tiles.append(im)
    if tiles:
        while len(tiles) % 4:
            tiles.append(np.full_like(tiles[0], 255))
        cv2.imwrite(str(PFIG / "own_error_cases.jpg"),
                    np.vstack([np.hstack(tiles[k:k + 4]) for k in range(0, len(tiles), 4)]))
    else:                                       # no errors: never show an old run's montage
        (PFIG / "own_error_cases.jpg").unlink(missing_ok=True)
    out["n_error_cases"] = len(wrong)
    save_json(out, "own_summary.json", private=True)


if __name__ == "__main__":
    main()
