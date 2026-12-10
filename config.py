"""Central configuration. Every threshold here is an *operating point* that the
evaluation scripts measure and justify -- do not change one without re-running
the evaluation and updating the report."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"      # public results (LFW benchmark, simulation)
# Everything about real people lives under PRIVATE_DIR. By default that is the project
# folder itself; set ATTENDANCE_PRIVATE_DIR to keep it in a separate private folder
# (the Colab notebook does this, so the project folder can be shared as open source).
PRIVATE_DIR = Path(os.environ.get("ATTENDANCE_PRIVATE_DIR") or ROOT)
DATA_DIR = PRIVATE_DIR / "data"     # raw faces (encrypted) + database; never committed
KEYS_DIR = PRIVATE_DIR / "keys"     # encryption key lives apart from the database
PRIVATE_RESULTS_DIR = PRIVATE_DIR / "results"   # own-data results: roll numbers, face crops
REPORT_PATH = PRIVATE_DIR / "report" / "Report.docx"   # the filled report shows face crops
DB_PATH = DATA_DIR / "attendance.db"
KEY_PATH = KEYS_DIR / "template.key"

# ---- Models (OpenCV Zoo, Apache-2.0) ----------------------------------------
YUNET_MODEL = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
SFACE_MODEL = MODELS_DIR / "face_recognition_sface_2021dec.onnx"
TEXTURE_MODEL = PRIVATE_DIR / "models" / "texture_liveness.joblib"   # trained on own faces
MODEL_VERSION = "sface_2021dec"

# ---- Detection ----------------------------------------------------------------
DET_SCORE_THRESHOLD = 0.80   # YuNet face confidence
DET_NMS_THRESHOLD = 0.30
DET_MAX_SIDE = 960           # frames are resized so the long side <= this (speed)

# ---- Quality gate (graceful degradation) -----------------------------------
MIN_FACE_PX = 60             # face box width (px) below this -> "too far"
MIN_BLUR_VAR = 40.0          # Laplacian variance below this -> "blurry"
MIN_BRIGHTNESS = 50          # mean gray level below this -> "too dark"
MAX_ABS_YAW = 0.35           # |yaw proxy| above this -> "side angle"

# ---- Open-set recognition (three-zone decision) ----------------------------
# Cosine similarity. ACCEPT >= T_ACCEPT and margin ok ; REVIEW between ; else UNKNOWN.
# Chosen from LFW results (results/lfw_summary.json):
#  * 1:1 FAR = 0.1 % is at 0.350, but a 1:N search over ~40 students multiplies the
#    false-accept chance, so T_ACCEPT sits above the highest LFW impostor score (0.412)
#    in the plateau where open-set FPIR = 0 and recall = 100 % (0.44-0.48).
#  * T_REVIEW is at the EER point (0.303).  Re-tune both on class data.
T_ACCEPT = 0.45
T_REVIEW = 0.30
# Notebook cell 5c raises T_ACCEPT for your class if needed and stores it in the private
# folder (settings.json), so it survives Colab restarts without editing this file.
if (PRIVATE_DIR / "settings.json").exists():
    import json as _json
    T_ACCEPT = float(_json.loads((PRIVATE_DIR / "settings.json").read_text()).get("T_ACCEPT", T_ACCEPT))
MIN_MARGIN = 0.06            # best minus second-best identity score
MATCH_STRATEGY = "hybrid"    # "centroid" | "max" | "hybrid"  (ablation in eval)

# ---- Enrollment ----------------------------------------------------------------
ENROLL_MIN_IMAGES = 10
ENROLL_MAX_TEMPLATES = 15
ENROLL_DUPLICATE_COS = 0.97  # near-identical captures are dropped
ENROLL_AUGMENT = False       # mirrored / darkened / low-contrast template embeddings.
                             # LFW ablation: +1.1 pt recall in low light, +2.5 pt with sunglasses,
                             # but FPIR 0 % -> 1.3 % (1.3 % -> 3.9 % at T=0.40), so OFF by
                             # default (security first)

# ---- Liveness ------------------------------------------------------------------
CHALLENGE_STEPS = 3            # random head turns; blind replay passes with p = 1/8
CHALLENGE_TIMEOUT_S = 10.0     # for the turns, counted from the first straight look
CHALLENGE_FRONTAL = 0.10       # |yaw proxy| below this counts as "looking straight"
CHALLENGE_YAW = 0.18           # yaw proxy needed to count a turn
CHALLENGE_PARALLAX = 0.10      # 3-D parallax residual needed (flat photo ~0)
CHALLENGE_MAX_JUMP = 0.15      # max per-frame face-shape change / eye distance (photo swap);
                               # a real turn at 15 fps changes shape ~0.04 per frame
TEXTURE_THRESHOLD = 0.50       # P(real) fallback; a trained model carries its own threshold,
TEXTURE_STEPUP_RATE = 0.35     # chosen as the strictest one that sends at most this share of
                               # real people (per video, cross-validated) to the head-turn step
# "flag" (default) = never any head movement: a recognised student is marked; if the texture
#             (anti-spoof) check is doubtful the mark is ALSO put in the teacher's review queue
#             as "possible photo / screen" (human in the loop).
# "adaptive" = no instructions, head turns only when the texture check is doubtful.
# "texture" = texture blocks doubtful faces. "both" = strict: head turns AND texture for
#             everyone. "challenge" / "none" for the ablation.
LIVENESS_MODE = "flag"
FREESTYLE_FRAMES = 3           # freestyle: frames looked at before deciding
FREESTYLE_VOTES = 2            # ... of which at least this many must be a confident ACCEPT

# ---- Privacy -------------------------------------------------------------------
TEMPLATE_RETENTION_DAYS = 150  # ~ one semester, then templates are purged
ATTENDANCE_RETENTION_DAYS = 365
KEEP_RAW_IMAGES = False        # only embeddings are stored by default
