"""SQLite storage with privacy-by-design.

* Only embeddings are stored (no raw face images unless KEEP_RAW_IMAGES).
* Templates are encrypted with Fernet (AES-128-CBC + HMAC-SHA256). The key is
  kept in keys/template.key, outside the database, so a stolen .db file alone
  does not expose biometric templates.
* Every enrolment, mark, correction, export and deletion is written to an
  append-only access_log.
* Templates expire after TEMPLATE_RETENTION_DAYS; `python manage.py purge`
  removes expired templates and old attendance rows.
* delete_student() removes all personal and biometric data on request.
* Raw evaluation videos / photos (data/own) are stored encrypted (<name>.enc) with a key
  derived from the group's data password, which is typed in each session and never
  saved. They are decrypted only into a temporary local file while a script reads them.
"""
import base64
import contextlib
import csv
import io
import json
import os
import sqlite3
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC

import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS students (
    id INTEGER PRIMARY KEY,
    roll_no TEXT UNIQUE NOT NULL,
    name TEXT NOT NULL,
    consent_at TEXT NOT NULL,
    enrolled_at TEXT NOT NULL,
    expires_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS templates (
    id INTEGER PRIMARY KEY,
    student_id INTEGER NOT NULL REFERENCES students(id) ON DELETE CASCADE,
    model_version TEXT NOT NULL,
    blob BLOB NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY,
    course TEXT NOT NULL,
    date TEXT NOT NULL,
    UNIQUE(course, date)
);
CREATE TABLE IF NOT EXISTS attendance (
    id INTEGER PRIMARY KEY,
    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    student_id INTEGER NOT NULL REFERENCES students(id) ON DELETE CASCADE,
    marked_at TEXT NOT NULL,
    status TEXT NOT NULL,          -- present | review | rejected
    method TEXT NOT NULL,          -- auto | manual
    score REAL, liveness REAL,
    note TEXT,
    UNIQUE(session_id, student_id) -- prevents duplicate marking
);
CREATE TABLE IF NOT EXISTS review_queue (
    id INTEGER PRIMARY KEY,
    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    candidate_id INTEGER REFERENCES students(id) ON DELETE SET NULL,
    created_at TEXT NOT NULL,
    score REAL, liveness REAL,
    reason TEXT,
    resolved INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS access_log (
    id INTEGER PRIMARY KEY,
    at TEXT NOT NULL,
    actor TEXT NOT NULL,
    action TEXT NOT NULL,
    detail TEXT
);
CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT);
"""


def now():
    return datetime.now().isoformat(timespec="seconds")


def _load_key():
    config.KEYS_DIR.mkdir(exist_ok=True)
    if not config.KEY_PATH.exists():
        config.KEY_PATH.write_bytes(Fernet.generate_key())
        try:
            os.chmod(config.KEY_PATH, 0o600)
        except OSError:
            pass
    return Fernet(config.KEY_PATH.read_bytes())


# ------------------------------------------------------ raw data encryption ----
RAW_SUFFIX = ".enc"
_raw_cache = {}


def raw_fernet(password=None):
    """Fernet key for raw videos / photos, derived from the group data password
    (PBKDF2-SHA256, 600k rounds). keys/raw_data.json holds only the random salt and a
    check value, so a wrong password is refused instead of producing garbage."""
    pw = password or os.environ.get("RAW_DATA_PASSWORD")
    if not pw:
        raise SystemExit("The raw data is encrypted: type the group data password first "
                         "(notebook cell 1b).")
    if pw in _raw_cache:
        return _raw_cache[pw]
    info_path = config.KEYS_DIR / "raw_data.json"
    info = json.loads(info_path.read_text()) if info_path.exists() else None
    salt = base64.b64decode(info["salt"]) if info else os.urandom(16)
    kdf = PBKDF2HMAC(algorithm=hashes.SHA256(), length=32, salt=salt, iterations=600_000)
    f = Fernet(base64.urlsafe_b64encode(kdf.derive(pw.encode())))
    if info is None:              # first use: this password becomes the data password
        config.KEYS_DIR.mkdir(exist_ok=True)
        info_path.write_text(json.dumps({"salt": base64.b64encode(salt).decode(),
                                         "check": f.encrypt(b"raw-data-ok").decode()}))
    else:
        try:
            f.decrypt(info["check"].encode())
        except InvalidToken:
            raise SystemExit("Wrong group data password.") from None
    _raw_cache[pw] = f
    return f


def plain_name(p):
    """File name without the .enc suffix: 'R01.mp4.enc' -> 'R01.mp4'."""
    n = Path(p).name
    return n[:-len(RAW_SUFFIX)] if n.endswith(RAW_SUFFIX) else n


def media_ext(p):
    return Path(plain_name(p)).suffix.lower()


def media_stem(p):
    return Path(plain_name(p)).stem


def encrypt_bytes_to(data, path):
    """Write `data` encrypted to <path>.enc (used for webcam recordings)."""
    out = Path(str(path) + RAW_SUFFIX)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(raw_fernet().encrypt(data))
    return out


def encrypt_raw_folder(root, exts):
    """Encrypt every unencrypted media file under `root` and delete the original.
    Returns the number of files encrypted."""
    n = 0
    for p in sorted(Path(root).rglob("*")):
        if p.is_file() and not p.name.endswith(RAW_SUFFIX) and p.suffix.lower() in exts:
            encrypt_bytes_to(p.read_bytes(), p)
            p.unlink()
            n += 1
    return n


@contextlib.contextmanager
def raw_open(p):
    """Yield a readable local path for a media file. An encrypted file is decrypted into
    a temporary file on the local disk (not the Drive folder), deleted right after."""
    p = Path(p)
    if not p.name.endswith(RAW_SUFFIX):
        yield p
        return
    fd, tmp = tempfile.mkstemp(suffix=media_ext(p))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(raw_fernet().decrypt(p.read_bytes()))
        yield Path(tmp)
    finally:
        os.remove(tmp)


class DB:
    def __init__(self, path=config.DB_PATH):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.con = sqlite3.connect(path, check_same_thread=False)
        self.con.row_factory = sqlite3.Row
        self.con.execute("PRAGMA foreign_keys = ON")
        self.con.executescript(SCHEMA)
        self.fernet = _load_key()

    # ---------------------------------------------------------------- logging
    def log(self, actor, action, detail=""):
        self.con.execute("INSERT INTO access_log(at, actor, action, detail) VALUES (?,?,?,?)",
                         (now(), actor, action, detail))
        self.con.commit()

    # --------------------------------------------------------------- students
    def add_student(self, roll_no, name, embeddings, actor="enroll"):
        exp = (datetime.now() + timedelta(days=config.TEMPLATE_RETENTION_DAYS)).isoformat(
            timespec="seconds")
        cur = self.con.execute(
            "INSERT INTO students(roll_no, name, consent_at, enrolled_at, expires_at) "
            "VALUES (?,?,?,?,?) ON CONFLICT(roll_no) DO UPDATE SET name=excluded.name, "
            "enrolled_at=excluded.enrolled_at, expires_at=excluded.expires_at RETURNING id",
            (roll_no, name, now(), now(), exp))
        sid = cur.fetchone()[0]
        self.con.execute("DELETE FROM templates WHERE student_id=?", (sid,))
        for e in embeddings:
            blob = self.fernet.encrypt(np.asarray(e, np.float32).tobytes())
            self.con.execute("INSERT INTO templates(student_id, model_version, blob, created_at) "
                             "VALUES (?,?,?,?)", (sid, config.MODEL_VERSION, blob, now()))
        self.con.commit()
        self.log(actor, "enroll", f"{roll_no} ({len(embeddings)} templates)")
        return sid

    def gallery_items(self):
        rows = self.con.execute(
            "SELECT student_id, blob FROM templates WHERE model_version=?",
            (config.MODEL_VERSION,)).fetchall()
        by = {}
        for r in rows:
            v = np.frombuffer(self.fernet.decrypt(r["blob"]), np.float32)
            by.setdefault(r["student_id"], []).append(v)
        return [(k, np.stack(v)) for k, v in by.items()]

    def students(self):
        return self.con.execute(
            "SELECT s.*, (SELECT COUNT(*) FROM templates t WHERE t.student_id=s.id) AS n_templates "
            "FROM students s ORDER BY roll_no").fetchall()

    def student(self, sid):
        return self.con.execute("SELECT * FROM students WHERE id=?", (sid,)).fetchone()

    def delete_student(self, sid, actor):
        s = self.student(sid)
        if s is None:
            return False
        self.con.execute("DELETE FROM students WHERE id=?", (sid,))   # cascades
        self.con.commit()
        self.log(actor, "delete_student", f"{s['roll_no']} - all biometric and attendance data")
        return True

    # ------------------------------------------------------------- attendance
    def session(self, course, date=None):
        date = date or datetime.now().date().isoformat()
        self.con.execute("INSERT OR IGNORE INTO sessions(course, date) VALUES (?,?)",
                         (course, date))
        self.con.commit()
        return self.con.execute("SELECT id FROM sessions WHERE course=? AND date=?",
                                (course, date)).fetchone()[0]

    def mark(self, session_id, student_id, status, method, score=None, liveness=None,
             note="", actor="kiosk"):
        """Insert or update one mark. Returns False if the student was already
        marked present (duplicate)."""
        row = self.con.execute("SELECT status FROM attendance WHERE session_id=? AND student_id=?",
                               (session_id, student_id)).fetchone()
        if row and row["status"] == "present" and method == "auto":
            return False
        self.con.execute(
            "INSERT INTO attendance(session_id, student_id, marked_at, status, method, score, "
            "liveness, note) VALUES (?,?,?,?,?,?,?,?) ON CONFLICT(session_id, student_id) DO "
            "UPDATE SET status=excluded.status, method=excluded.method, marked_at=excluded.marked_at, "
            "score=excluded.score, liveness=excluded.liveness, note=excluded.note",
            (session_id, student_id, now(), status, method, score, liveness, note))
        self.con.commit()
        self.log(actor, "mark", f"session {session_id} student {student_id} -> {status} ({method})")
        return True

    def clear_session(self, session_id, actor):
        """Empty one session again (all marks and review entries), e.g. to repeat a test or
        demo on the same day. Logged in the access log."""
        n = self.con.execute("DELETE FROM attendance WHERE session_id=?", (session_id,)).rowcount
        self.con.execute("DELETE FROM review_queue WHERE session_id=?", (session_id,))
        self.con.commit()
        self.log(actor, "clear_session", f"session {session_id} ({n} marks removed)")
        return n

    def flag(self, session_id, candidate_id, score, liveness, reason):
        self.con.execute("INSERT INTO review_queue(session_id, candidate_id, created_at, score, "
                         "liveness, reason) VALUES (?,?,?,?,?,?)",
                         (session_id, candidate_id, now(), score, liveness, reason))
        self.con.commit()
        self.log("kiosk", "flag_review", f"session {session_id} candidate {candidate_id}: {reason}")

    def sessions(self):
        return self.con.execute(
            "SELECT se.*, (SELECT COUNT(*) FROM attendance a WHERE a.session_id=se.id AND "
            "a.status='present') AS n_present, (SELECT COUNT(*) FROM review_queue r WHERE "
            "r.session_id=se.id AND r.resolved=0) AS n_review FROM sessions se "
            "ORDER BY date DESC, course").fetchall()

    def roster(self, session_id):
        """Every enrolled student with their status for this session."""
        return self.con.execute(
            "SELECT s.id AS student_id, s.roll_no, s.name, COALESCE(a.status,'absent') AS status, "
            "a.method, a.marked_at, a.score, a.liveness, a.note FROM students s LEFT JOIN "
            "attendance a ON a.student_id=s.id AND a.session_id=? ORDER BY s.roll_no",
            (session_id,)).fetchall()

    def reviews(self, session_id):
        return self.con.execute(
            "SELECT r.*, s.roll_no, s.name FROM review_queue r LEFT JOIN students s ON "
            "s.id=r.candidate_id WHERE r.session_id=? AND r.resolved=0 ORDER BY r.created_at",
            (session_id,)).fetchall()

    def resolve(self, review_id, actor):
        self.con.execute("UPDATE review_queue SET resolved=1 WHERE id=?", (review_id,))
        self.con.commit()
        self.log(actor, "resolve_review", str(review_id))

    def export_csv(self, session_id, actor):
        se = self.con.execute("SELECT * FROM sessions WHERE id=?", (session_id,)).fetchone()
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["course", "date", "roll_no", "name", "status", "method", "marked_at",
                    "match_score", "liveness_score", "note"])
        for r in self.roster(session_id):
            w.writerow([se["course"], se["date"], r["roll_no"], r["name"], r["status"],
                        r["method"] or "", r["marked_at"] or "",
                        "" if r["score"] is None else f"{r['score']:.3f}",
                        "" if r["liveness"] is None else f"{r['liveness']:.3f}", r["note"] or ""])
        self.log(actor, "export_csv", f"session {session_id}")
        return buf.getvalue()

    # ---------------------------------------------------------------- privacy
    def purge(self, actor="retention"):
        t = now()
        n_t = self.con.execute(
            "DELETE FROM templates WHERE student_id IN (SELECT id FROM students WHERE expires_at < ?)",
            (t,)).rowcount
        cutoff = (datetime.now() - timedelta(days=config.ATTENDANCE_RETENTION_DAYS)).date().isoformat()
        n_s = self.con.execute("DELETE FROM sessions WHERE date < ?", (cutoff,)).rowcount
        self.con.commit()
        self.log(actor, "purge", f"{n_t} expired templates, {n_s} old sessions")
        return n_t, n_s

    def access_log(self, limit=300):
        return self.con.execute("SELECT * FROM access_log ORDER BY id DESC LIMIT ?",
                                (limit,)).fetchall()

    def get_setting(self, key):
        r = self.con.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
        return r[0] if r else None

    def set_setting(self, key, value):
        self.con.execute("INSERT OR REPLACE INTO settings(key, value) VALUES (?,?)", (key, value))
        self.con.commit()
