"""Turn a set of enrollment images into a clean set of templates.

Data-problem handling (Task 2):
  * no face / several faces  -> keep the largest face, skip if none
  * blur, too dark, too small -> skipped (quality gate)
  * near-duplicate frames     -> dropped (cosine > ENROLL_DUPLICATE_COS)
  * mislabeled image          -> dropped if far from the robust centre of the
                                 other images of the same person (cos < 0.30)
  * class imbalance           -> capped at ENROLL_MAX_TEMPLATES per student,
                                 so no student dominates the gallery
"""
from pathlib import Path

import numpy as np

import config
from attendance.db import media_ext, media_stem, raw_open


IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".3gp", ".webm"}


def video_frames(path, k):
    """`k` evenly spaced frames of a video (plain or .enc). Reads sequentially, so it also
    works for browser (.webm) recordings whose frame count is unknown."""
    import cv2
    with raw_open(path) as local:
        cap = cv2.VideoCapture(str(local))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if n <= 0:
            n = 0
            while cap.grab():
                n += 1
            cap.release()
            cap = cv2.VideoCapture(str(local))
        want = set(np.linspace(0, max(0, n - 1), k).astype(int).tolist())
        frames, i = [], 0
        while cap.grab():
            if i in want:
                ok, f = cap.retrieve()
                if ok:
                    frames.append(f)
            i += 1
        cap.release()
    return frames


MAX_IMAGE_SIDE = 1600      # phone photos (4000 px, 12 MB) are shrunk: faces stay large, memory stays low


def read_image(path):
    import cv2
    with raw_open(path) as local:
        img = cv2.imread(str(local))
    if img is not None and max(img.shape[:2]) > MAX_IMAGE_SIDE:
        s = MAX_IMAGE_SIDE / max(img.shape[:2])
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return img


def read_media(folder, per_video=12):
    """All photos in a folder, plus `per_video` evenly spaced frames from each video.
    So a short phone video per person can replace taking many separate photos."""
    frames = []
    for p in sorted(Path(folder).iterdir()):
        ext = media_ext(p)
        if ext in IMAGE_EXT:
            img = read_image(p)
            if img is not None:
                frames.append(img)
        elif ext in VIDEO_EXT:
            frames += video_frames(p, per_video)
    return frames


def people_in(folder, per_video=12):
    """Yield (person_id, frames) for each sub-folder <id>/ or each video file <id>.mp4
    (or <id>.mp4.enc)."""
    for p in sorted(Path(folder).iterdir()):
        if p.is_dir():
            yield p.name, read_media(p, per_video)
        elif media_ext(p) in VIDEO_EXT:
            yield media_stem(p), video_frames(p, per_video)


def warn_unencrypted(root):
    """Print a warning if raw photos / videos under `root` are still unencrypted."""
    n = sum(1 for p in Path(root).rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXT | VIDEO_EXT)
    if n:
        print(f"WARNING: {n} raw photo/video file(s) in {root} are NOT encrypted yet. "
              f"Encrypt them: notebook cell 3d (python manage.py encrypt-raw).")


def augment_aligned(aligned):
    """Template-level augmentation on the 112x112 aligned crop:
       mirror   -> covers the other half-profile (pose)
       darker   -> classroom back rows / evening lectures (low light)
       contrast -> washed-out window light"""
    import cv2
    dark = np.clip(((aligned / 255.0) ** 1.5) * 0.55 * 255, 0, 255).astype(np.uint8)
    flat = cv2.convertScaleAbs(aligned, alpha=0.6, beta=70)
    return [cv2.flip(aligned, 1), dark, flat]


def largest_face(faces):
    return max(faces, key=lambda f: f.box[2] * f.box[3]) if faces else None


def select_templates(engine, images, strict_quality=True, augment=config.ENROLL_AUGMENT):
    """images: list of BGR frames. Returns (embeddings[K,128], report dict).
    With augment=True each kept image adds its mirrored / darkened / low-contrast
    embeddings (only embeddings are stored, never the images)."""
    report = {"input": len(images), "no_face": 0, "low_quality": 0, "duplicate": 0,
              "outlier": 0}
    embs, quals, aligned = [], [], []
    for img in images:
        faces = engine.analyse(img)
        f = largest_face(faces)
        if f is None:
            report["no_face"] += 1
            continue
        hard = [p for p in f.quality["problems"] if p in ("blurry", "too_far")]
        if strict_quality and hard:
            report["low_quality"] += 1
            continue
        embs.append(f.embedding)
        quals.append(f.quality["blur_var"])
        aligned.append(engine.align(img, f) if augment else None)
    if not embs:
        return np.zeros((0, 128), np.float32), report
    E = np.stack(embs)

    # mislabeled / outlier: compare with the median embedding of the set
    if len(E) >= 4:
        centre = np.median(E, axis=0)
        centre /= np.linalg.norm(centre) + 1e-9
        keep = (E @ centre) >= 0.30
        report["outlier"] = int((~keep).sum())
        E = E[keep]
        quals = [q for q, k in zip(quals, keep) if k]
        aligned = [a for a, k in zip(aligned, keep) if k]

    # near-duplicates: greedy, sharpest image first
    order = np.argsort(quals)[::-1]
    chosen = []
    for i in order:
        if all(float(E[i] @ E[j]) < config.ENROLL_DUPLICATE_COS for j in chosen):
            chosen.append(i)
        else:
            report["duplicate"] += 1
    chosen = chosen[:config.ENROLL_MAX_TEMPLATES]
    report["kept"] = len(chosen)
    out = [E[i] for i in chosen]
    if augment:
        for i in chosen:
            out += [engine.embed_aligned(a) for a in augment_aligned(aligned[i])]
        report["augmented_templates"] = len(out) - len(chosen)
    return np.stack(out), report
