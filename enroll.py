"""Enroll students.

From folders (bulk):   python enroll.py --folder data/own/enroll --roster data/own/roster.csv
    data/own/enroll/<roll_no>.mp4  (or a folder <roll_no>/ with photos / videos; 12 frames per
    video)  and roster.csv: roll_no,name
From the webcam:       python enroll.py --camera --roll 01-134231-001 --name "Ali Khan"

Raw images are NOT stored - only encrypted embeddings (unless --keep-raw).
Only enroll people who have signed the consent form (docs/Consent_Form.docx).
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2

import config
from attendance.db import DB, encrypt_bytes_to
from attendance.enrollment import people_in, select_templates, warn_unencrypted
from attendance.vision import FaceEngine

POSES = ["Look straight", "Turn slightly LEFT", "Turn slightly RIGHT", "Chin slightly UP",
         "Chin slightly DOWN", "Smile", "Neutral face", "Look straight (glasses on if you wear them)",
         "Tilt head left", "Tilt head right", "Look straight", "Step a little back"]



def capture(engine, n_per_pose=2, cam=0):
    cap = cv2.VideoCapture(cam)
    shots = []
    for pose in POSES:
        got = 0
        while got < n_per_pose:
            ok, frame = cap.read()
            if not ok:
                raise SystemExit("Camera not available")
            view = cv2.flip(frame, 1)
            cv2.putText(view, f"{pose}  - press SPACE ({got}/{n_per_pose})  q=quit", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            for f in engine.detect(frame):
                x, y, w, h = f.box
                x = frame.shape[1] - x - w
                cv2.rectangle(view, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.imshow("Enrollment", view)
            k = cv2.waitKey(1) & 0xFF
            if k == ord(" "):
                shots.append(frame.copy())
                got += 1
            elif k == ord("q"):
                break
    cap.release()
    cv2.destroyAllWindows()
    return shots


def enroll_one(db, engine, roll, name, images, keep_raw=False):
    E, rep = select_templates(engine, images)
    if len(E) < 3:
        status = "NOT ENROLLED: fewer than 3 usable images - record again in better light"
    elif len(E) < config.ENROLL_MIN_IMAGES:
        status = f"ENROLLED with only {len(E)} templates (aim for {config.ENROLL_MIN_IMAGES}+)"
    else:
        status = f"OK ({len(E)} templates)"
    print(f"{roll:>16}  {name:<24} {rep}  -> {status}")
    if len(E) < 3:
        return False
    db.add_student(roll, name, E)
    if keep_raw:                     # only with explicit consent; stored encrypted
        out = config.DATA_DIR / "raw_enroll" / roll
        for i, im in enumerate(images):
            encrypt_bytes_to(cv2.imencode(".jpg", im)[1].tobytes(), out / f"{i:02d}.jpg")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder")
    ap.add_argument("--roster")
    ap.add_argument("--camera", action="store_true")
    ap.add_argument("--roll")
    ap.add_argument("--name")
    ap.add_argument("--keep-raw", action="store_true",
                    help="also keep raw images (needs explicit consent)")
    a = ap.parse_args()
    db, engine = DB(), FaceEngine()
    if a.camera:
        if not (a.roll and a.name):
            ap.error("--camera needs --roll and --name")
        enroll_one(db, engine, a.roll, a.name, capture(engine), a.keep_raw or config.KEEP_RAW_IMAGES)
    elif a.folder:
        warn_unencrypted(a.folder)
        names = {}
        if a.roster:
            if not Path(a.roster).exists():
                sys.exit(f"{a.roster} not found. Make roster.csv (columns roll_no,name) first "
                         "(MANUAL_STEPS.md, Step 7).")
            with open(a.roster, newline="", encoding="utf-8") as fh:
                names = {r["roll_no"]: r["name"] for r in csv.DictReader(fh)}
        for roll, frames in people_in(a.folder):
            enroll_one(db, engine, roll, names.get(roll, roll), frames, a.keep_raw or config.KEEP_RAW_IMAGES)
    else:
        ap.error("use --folder or --camera")


if __name__ == "__main__":
    main()
