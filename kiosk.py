"""Attendance kiosk.

  python kiosk.py --course CSC-325 --camera            # live door camera
  python kiosk.py --course CSC-325 --image class.jpg   # class photo
  python kiosk.py --course CSC-325 --video clip.mp4    # recorded video
  --liveness flag|adaptive|texture|both|challenge|none   (default from config.py)
"""
import argparse
import time

import cv2
import numpy as np

import config
from attendance.db import DB
from attendance.pipeline import Station

COLORS = {"PRESENT": (0, 200, 0), "ALREADY MARKED": (0, 160, 0), "REVIEW": (0, 200, 255),
          "UNKNOWN": (0, 0, 255), "SPOOF?": (255, 0, 255), "LIVENESS CHECK": (255, 200, 0),
          "CHECKING...": (255, 200, 0), "WAITING": (190, 190, 190),
          "PRESENT (flagged)": (0, 200, 160)}


def names(db):
    return {s["id"]: f"{s['roll_no']} {s['name']}" for s in db.students()}


def draw(frame, results, who, prompt="", mirror=False):
    view = cv2.flip(frame, 1) if mirror else frame.copy()
    W = frame.shape[1]
    for f, d, live, label in results:
        x, y, w, h = f.box
        if mirror:
            x = W - x - w
        c = COLORS.get(label, (200, 200, 200))
        cv2.rectangle(view, (x, y), (x + w, y + h), c, 2)
        text = label if d.student_id is None else f"{label}: {who.get(d.student_id, '?')}"
        text = f"{text} ({d.score:.2f})"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty = max(th + 8, y - 4)                       # label on a filled bar above the box
        cv2.rectangle(view, (x - 1, ty - th - 6), (x + tw + 6, ty + 2), c, -1)
        cv2.putText(view, text, (x + 3, ty - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1,
                    cv2.LINE_AA)
    if prompt:
        cv2.rectangle(view, (0, 0), (W, 44), (0, 0, 0), -1)
        cv2.putText(view, prompt, (12, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    return view


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--course", required=True)
    ap.add_argument("--camera", action="store_true")
    ap.add_argument("--cam-index", type=int, default=0)
    ap.add_argument("--image")
    ap.add_argument("--video")
    ap.add_argument("--liveness", default=config.LIVENESS_MODE,
                    choices=["none", "texture", "flag", "adaptive", "challenge", "both"])
    a = ap.parse_args()
    if not (a.camera or a.image or a.video):
        ap.error("choose an input: --camera, --image or --video")
    db = DB()
    st = Station(db, a.course, a.liveness)
    who = names(db)
    print(f"Gallery: {len(st.gallery)} students | session {st.session_id} | liveness={a.liveness}")

    if a.image:
        img = cv2.imread(a.image)
        res = st.process_photo(img)
        for f, d, live, label in res:
            print(f"{label:<15} {who.get(d.student_id, '-'):<35} score={d.score:.3f} "
                  f"liveness={'-' if live is None else f'{live:.2f}'} quality={f.quality['problems']}")
        print(f"{len(res)} faces, {np.mean(st.timings) * 1000:.0f} ms per face")
        cv2.imshow("Result", draw(img, res, who))
        cv2.waitKey(0)
        return

    cap = cv2.VideoCapture(a.cam_index if a.camera else a.video)
    fps_t = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        res, prompt = st.process_live(frame)
        view = draw(frame, res, who, prompt, mirror=a.camera)
        fps = 1 / max(1e-3, time.time() - fps_t)
        fps_t = time.time()
        cv2.putText(view, f"{fps:.1f} FPS  present: {len(st.marked)}  q=quit",
                    (10, view.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        cv2.imshow("Attendance kiosk", view)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()
    print(f"mean processing time per frame: {np.mean(st.timings) * 1000:.0f} ms")


if __name__ == "__main__":
    main()
