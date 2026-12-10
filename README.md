# Automated Attendance via Face Recognition (AI CCP, Assignment 4)

A face-recognition attendance system with open-set recognition (unknown people
are rejected), two liveness checks against photo, screen and video spoofs,
encrypted biometric templates, and a teacher admin page for review, correction,
CSV export and deletion on request.

| Part | Choice |
|---|---|
| Detection | YuNet (OpenCV Zoo, CNN, 0.2 MB), handles many faces per frame |
| Recognition | SFace embeddings (OpenCV Zoo, 128-d, 39 MB) + **our** open-set matcher (hybrid centroid/top-2 score, three-zone ACCEPT / REVIEW / UNKNOWN with a margin rule and a quality gate) |
| Liveness (default) | Colour-texture analysis: LBP on Y/Cr/Cb + FFT moire features + HSV glare features with an RBF-SVM. No head movement needed: a doubtful score still marks the student but flags it for the teacher |
| Liveness (strict, optional) | Random head-turn challenge + 3-D nose-parallax test + motion-continuity test (multi-frame) |
| Storage | SQLite. Embeddings only, Fernet-encrypted, key kept outside the DB. Access log, retention purge, delete on request |
| Interface | OpenCV kiosk (live camera / class photo / video) + Flask admin web app |

Tested on an Intel Core i5-1145G7 (4C/8T, 2.6 GHz), 32 GB RAM, Windows 11, no GPU, Python 3.15, OpenCV 5.1.

## 0. Google Colab (recommended)

Open the notebook straight from GitHub (nothing to upload; cell 1 downloads the code):
https://colab.research.google.com/github/Haris617/AI-Assignment-4/blob/main/Attendance_Colab.ipynb
and run the cells top to bottom. It covers setup, enrollment, the experiments, the
report, the live webcam attendance/spoofing check and the admin website. The notebook keeps
all personal data in a second, private Drive folder (`My Drive/AI Assignment 4 - PRIVATE`), so
this project folder can be shared as open source. The sections below are the same steps on a
local machine.

## 1. Install

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python setup_models.py          # downloads YuNet + SFace from the OpenCV Zoo
```

## 2. Reproduce the public-benchmark results (LFW)

```powershell
python evaluation\eval_lfw.py                  # ~10-15 min on a laptop CPU; downloads LFW (~230 MB) on first run
python evaluation\eval_liveness.py --simulate  # head-turn challenge geometry simulation
python report\build_report.py                  # rebuilds report\Report.docx with the new numbers
```

Results are written to `results/*.json` and the figures to `results/figures/`.

## 3. Use it with your own class

1. Get a signed consent form (`docs/Consent_Form.docx`) from every volunteer.
   Optional: keep personal data outside the project folder with
   `$env:ATTENDANCE_PRIVATE_DIR = "D:\attendance-private"` (data, keys, own results and the filled report go there).
2. Set the teacher password: `python manage.py set-password`, and the group data password for this
   shell: `$env:RAW_DATA_PASSWORD = "..."`. Encrypt recorded videos / photos after copying them in:
   `python manage.py encrypt-raw data/own` (originals are deleted; the scripts read the `.enc` files).
3. Enroll:
   * webcam: `python enroll.py --camera --roll 01-134231-001 --name "Ali Khan"`
   * folders: `python enroll.py --folder data/own/enroll --roster data/own/roster.csv`
4. Train the texture liveness model on your recorded real and spoof samples
   (layout in `docs/Data_Collection_Protocol.md`):
   `python evaluation\eval_liveness.py --data data/own/liveness --clips data/own/challenge`
5. Run the kiosk:
   * door camera: `python kiosk.py --course CSC-325 --camera`
   * class photo: `python kiosk.py --course CSC-325 --image class.jpg`
6. Run the admin page: `python admin_app.py`, then open http://127.0.0.1:5000
7. Evaluate on your data: `python evaluation\eval_own_data.py --root data/own`

## 4. Admin commands

```powershell
python manage.py students           # list enrolled students
python manage.py delete <roll_no>   # delete all data of one student
python manage.py purge              # apply the retention policy
python manage.py encrypt-raw [dir]  # encrypt raw videos / photos (default data/own)
```

## 5. Project layout

```
config.py                  all thresholds / operating points (justified in the report)
attendance/vision.py       YuNet detection, SFace embedding, quality gate
attendance/matcher.py      open-set matching + three-zone decision + explanations
attendance/liveness.py     challenge-response (parallax) + texture liveness
attendance/enrollment.py   enrollment cleaning (blur, duplicates, mislabels) + augmentation
attendance/db.py           encrypted SQLite storage, access log, retention, deletion
attendance/pipeline.py     the attendance station (photo mode and live mode)
enroll.py / kiosk.py / admin_app.py / manage.py   user-facing programs
Attendance_Colab.ipynb     everything above, run from Google Colab
evaluation/                metrics, LFW, own-data and liveness experiments
report/                    report builder + generated Report.docx
docs/                      consent form template, dataset description, contribution statement
```

## 6. Privacy notes

* The attendance system stores no raw face images (`KEEP_RAW_IMAGES = False`). Only 128-d embeddings, encrypted.
* Raw evaluation videos / photos are stored encrypted (`*.enc`, Fernet with a key derived from the
  group data password via PBKDF2-SHA256; the password itself is never stored). They are decrypted
  one at a time into a temporary local file that is deleted right after reading.
* Everything about real people lives under `ATTENDANCE_PRIVATE_DIR` (default: this folder):
  `data/`, `keys/`, the own-data results, the trained texture model and the filled report.
  Keep that folder private. `data/` and `keys/` are in `.gitignore`. Never submit or upload raw faces.

## 7. Credits

YuNet (Wu et al., 2023) and SFace (Zhong et al., 2021) from the OpenCV Zoo (Apache-2.0);
LFW (Huang et al., 2007); OpenCV, scikit-learn, Flask, cryptography.
