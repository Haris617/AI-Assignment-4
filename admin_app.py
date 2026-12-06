"""Teacher admin interface (Flask).  python admin_app.py  ->  http://127.0.0.1:5000

Set the password first:  python manage.py set-password
Features: sessions list, roster per session, manual correction, review queue
(confirm / reject low-confidence and liveness-failed cases), CSV export,
student list with delete-on-request, access log.
"""
import secrets
import time
from functools import wraps

from flask import (Flask, Response, abort, redirect, render_template_string, request, session,
                   url_for)
from werkzeug.security import check_password_hash

from attendance.db import DB

app = Flask(__name__)
db = DB()
app.secret_key = db.get_setting("flask_secret") or secrets.token_hex(32)
db.set_setting("flask_secret", app.secret_key)

BASE = """<!doctype html><html><head><meta charset="utf-8"><title>Attendance admin</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
body{font-family:system-ui,Segoe UI,sans-serif;margin:0;background:#f6f7f9;color:#1d2330}
header{background:#1d3557;color:#fff;padding:12px 24px;display:flex;gap:20px;align-items:center}
header a{color:#fff;text-decoration:none;opacity:.9} header b{margin-right:auto}
main{max-width:1100px;margin:24px auto;padding:0 16px}
table{border-collapse:collapse;width:100%;background:#fff;font-size:14px}
th,td{padding:7px 10px;border-bottom:1px solid #e3e6eb;text-align:left}
th{background:#eef1f5} .present{color:#167a2f;font-weight:600}.absent{color:#a12}
.review{color:#b26a00;font-weight:600} button,select{padding:4px 8px}
.card{background:#fff;padding:16px;border-radius:8px;margin-bottom:18px;box-shadow:0 1px 3px #0001}
.danger{background:#a12;color:#fff;border:0;border-radius:4px}
</style></head><body><header><b>Face Attendance - Admin</b>
<a href="{{url_for('home')}}">Sessions</a><a href="{{url_for('students')}}">Students</a>
<a href="{{url_for('log')}}">Access log</a><a href="{{url_for('logout')}}">Logout</a></header>
<main>{% block body %}{% endblock %}</main></body></html>"""


def page(body, **kw):
    return render_template_string(BASE.replace("{% block body %}{% endblock %}", body), **kw)


def login_required(fn):
    @wraps(fn)
    def wrap(*a, **k):
        if not session.get("user"):
            return redirect(url_for("login"))
        return fn(*a, **k)
    return wrap


@app.route("/login", methods=["GET", "POST"])
def login():
    err = ""
    if request.method == "POST":
        h = db.get_setting("admin_hash")
        if h and check_password_hash(h, request.form.get("password", "")):
            session["user"] = "teacher"
            db.log("teacher", "login", request.remote_addr)
            return redirect(url_for("home"))
        db.log("anonymous", "login_failed", request.remote_addr)
        time.sleep(1.0)                    # slows down password guessing
        err = "Wrong password" if h else "No password set - run: python manage.py set-password"
    return render_template_string(
        "<form method=post style='max-width:320px;margin:80px auto;font-family:sans-serif'>"
        "<h2>Teacher login</h2><input type=password name=password autofocus style='width:100%'>"
        "<p><button>Login</button></p><p style='color:#a12'>{{err}}</p></form>", err=err)


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.route("/")
@login_required
def home():
    return page("""<div class=card><h2>Sessions</h2><table><tr><th>Date</th><th>Course</th>
    <th>Present</th><th>Pending review</th><th></th></tr>
    {% for s in sessions %}<tr><td>{{s.date}}</td><td>{{s.course}}</td><td>{{s.n_present}}</td>
    <td>{{s.n_review}}</td><td><a href="{{url_for('session_view', sid=s.id)}}">open</a> |
    <a href="{{url_for('export', sid=s.id)}}">CSV</a></td></tr>{% endfor %}</table></div>""",
                sessions=db.sessions())


@app.route("/session/<int:sid>")
@login_required
def session_view(sid):
    db.log("teacher", "view_session", str(sid))
    return page("""
    <div class=card><h2>Needs manual confirmation ({{reviews|length}})</h2>
    <table><tr><th>Time</th><th>Candidate</th><th>Match score</th><th>Liveness</th><th>Reason</th><th></th></tr>
    {% for r in reviews %}<tr><td>{{r.created_at[11:]}}</td><td>{{r.roll_no or '-'}} {{r.name or ''}}</td>
    <td>{{'%.3f'|format(r.score or 0)}}</td><td>{{'%.2f'|format(r.liveness) if r.liveness is not none else '-'}}</td><td>{{r.reason}}</td>
    <td><form method=post action="{{url_for('resolve', sid=sid, rid=r.id)}}">
    <button name=act value=confirm {{'disabled' if not r.candidate_id}}>Confirm present</button>
    <button name=act value=reject>Reject</button></form></td></tr>{% endfor %}</table></div>
    <div class=card><h2>Roster</h2><p><a href="{{url_for('export', sid=sid)}}">Export CSV</a></p>
    <table><tr><th>Roll no</th><th>Name</th><th>Status</th><th>How</th><th>Time</th><th>Score</th><th>Correct</th></tr>
    {% for r in roster %}<tr><td>{{r.roll_no}}</td><td>{{r.name}}</td><td class="{{r.status}}">{{r.status}}</td>
    <td>{{r.method or ''}}</td><td>{{(r.marked_at or '')[11:]}}</td>
    <td>{{'%.3f'|format(r.score) if r.score is not none else ''}}</td>
    <td><form method=post action="{{url_for('correct', sid=sid, stu=r.student_id)}}">
    <select name=status><option>present</option><option>absent</option><option>late</option></select>
    <button>Save</button></form></td></tr>{% endfor %}</table></div>""",
                sid=sid, roster=db.roster(sid), reviews=db.reviews(sid))


@app.post("/session/<int:sid>/review/<int:rid>")
@login_required
def resolve(sid, rid):
    r = db.con.execute("SELECT * FROM review_queue WHERE id=?", (rid,)).fetchone()
    if r is None:
        abort(404)
    if request.form["act"] == "confirm" and r["candidate_id"]:
        db.mark(sid, r["candidate_id"], "present", "manual", r["score"], r["liveness"],
                "confirmed by teacher", actor="teacher")
    db.resolve(rid, "teacher")
    return redirect(url_for("session_view", sid=sid))


@app.post("/session/<int:sid>/correct/<int:stu>")
@login_required
def correct(sid, stu):
    status = request.form["status"]
    if status not in ("present", "absent", "late"):
        abort(400)
    db.mark(sid, stu, status, "manual", note="teacher correction", actor="teacher")
    return redirect(url_for("session_view", sid=sid))


@app.route("/session/<int:sid>/export.csv")
@login_required
def export(sid):
    return Response(db.export_csv(sid, "teacher"), mimetype="text/csv",
                    headers={"Content-Disposition": f"attachment; filename=attendance_{sid}.csv"})


@app.route("/students")
@login_required
def students():
    return page("""<div class=card><h2>Enrolled students</h2>
    <p>Only encrypted face embeddings are stored - no photos. Templates expire automatically.</p>
    <table><tr><th>Roll no</th><th>Name</th><th>Templates</th><th>Consent</th><th>Expires</th><th></th></tr>
    {% for s in students %}<tr><td>{{s.roll_no}}</td><td>{{s.name}}</td><td>{{s.n_templates}}</td>
    <td>{{s.consent_at[:10]}}</td><td>{{s.expires_at[:10]}}</td>
    <td><form method=post action="{{url_for('delete_student', stu=s.id)}}"
    onsubmit="return confirm('Permanently delete ALL data of {{s.roll_no}}? This cannot be undone.')">
    <button class=danger>Delete data</button></form></td></tr>{% endfor %}</table></div>""",
                students=db.students())


@app.post("/students/<int:stu>/delete")
@login_required
def delete_student(stu):
    db.delete_student(stu, "teacher")
    return redirect(url_for("students"))


@app.route("/log")
@login_required
def log():
    return page("""<div class=card><h2>Access log (latest 300)</h2><table>
    <tr><th>Time</th><th>Actor</th><th>Action</th><th>Detail</th></tr>
    {% for l in logs %}<tr><td>{{l.at}}</td><td>{{l.actor}}</td><td>{{l.action}}</td><td>{{l.detail}}</td></tr>
    {% endfor %}</table></div>""", logs=db.access_log())


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
