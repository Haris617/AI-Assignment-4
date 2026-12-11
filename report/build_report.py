"""Builds the report (Report.docx) from the results JSON files and figures.

  python report/build_report.py

Every section is written from the measured results. Sections that need our own class
data show a yellow [ACTION NEEDED] note until own_summary.json / liveness_own.json exist
(in config.PRIVATE_RESULTS_DIR); run the evaluation scripts, then rebuild.
The report is saved to config.REPORT_PATH (the private folder in Colab).
"""
import os
import json
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402

FIG = config.RESULTS_DIR / "figures"                 # public: LFW benchmark, simulation
PFIG = config.PRIVATE_RESULTS_DIR / "figures"        # private: our own class data


def load(name, private=False):
    p = (config.PRIVATE_RESULTS_DIR if private else config.RESULTS_DIR) / name
    return json.loads(p.read_text()) if p.exists() else None


LFW = load("lfw_summary.json")
SYN = load("liveness_simulation.json")
OWN = load("own_summary.json", private=True)
HOLDOUT = bool(OWN) and OWN.get("protocol") == "holdout"   # no separate test sessions recorded
LIV = load("liveness_own.json", private=True)
PUB = load("liveness_public.json")            # texture check on public spoof samples

ATTACKS = ("print", "screen", "video")
FUSION_KEY = {"both": "both (AND)", "texture": "texture only", "challenge": "challenge only",
              "none": "none", "adaptive": "adaptive (step-up)",
              "flag": "texture only"}[config.LIVENESS_MODE]   # flag: texture decides the flag


def final_liveness():
    """(name, APCER/BPCER dict) of the configured liveness setting on our own attacks."""
    if not LIV:
        return None
    fa = LIV.get("fusion_ablation", {})
    if FUSION_KEY in fa:
        return FUSION_KEY, fa[FUSION_KEY]
    if "texture" in LIV:                         # no challenge clips: texture alone, per recording
        v = LIV["texture"]["per_video"]
        return f"texture at {v['stepup_threshold']:.2f}", v["at_stepup"]
    return None


def fairness_gaps():
    """Per attribute: the groups with the highest and lowest FRR at T_accept."""
    out = []
    for attr, groups in ((OWN or {}).get("fairness") or {}).items():
        vals = [(g, r["FRR_at_T_ACCEPT"], r["n_people"]) for g, r in groups.items()
                if r.get("FRR_at_T_ACCEPT") is not None]
        if len(vals) >= 2:
            out.append((attr, max(vals, key=lambda v: v[1]), min(vals, key=lambda v: v[1])))
    return out


def decision():
    """Deployment decision from the own-data results, with the reasons."""
    reasons = []
    fl = final_liveness()
    if fl and fl[1]["APCER_max"] > 0.10:
        worst = max(fl[1]["APCER"], key=fl[1]["APCER"].get)
        reasons.append(f"the final liveness setting still accepts {pct(fl[1]['APCER'][worst])} of "
                       f"{worst} attacks (target <= 10%)")
    if fl and fl[1]["BPCER"] > 0.10:
        reasons.append(f"{pct(fl[1]['BPCER'])} of genuine attempts fail the final liveness setting "
                       f"(target <= 10%, a retry is allowed)")
    if OWN:
        avg = OWN["verification"]["operating_points"]["T_ACCEPT"]["FRR"]
        for attr, hi, lo in fairness_gaps():
            if hi[2] >= 5 and hi[1] > 2 * max(avg, 0.01) and hi[1] - lo[1] >= 0.05:
                reasons.append(f"students with {attr} = {hi[0]} fall below T_accept {pct(hi[1])} "
                               f"of the time, more than twice the average ({pct(avg)})")
        if OWN["verification"]["operating_points"]["T_ACCEPT"]["FAR"] > 0.001:
            reasons.append("the own-data FAR at T_accept is above the 0.1% target")
    return ("not yet: pilot only" if reasons else "deploy with conditions"), reasons


doc = Document()
st = doc.styles["Normal"]
st.font.name, st.font.size = "Calibri", Pt(10.5)
st.paragraph_format.space_after = Pt(4)
for s in doc.sections:
    s.left_margin = s.right_margin = Cm(2.0)
    s.top_margin = s.bottom_margin = Cm(1.9)
FIGNO = [0]
TABNO = [0]


def pct(x, d=1):
    return "n/a" if x is None or x != x else f"{100 * x:.{d}f}%"      # x != x: NaN


def H(text, level=1):
    doc.add_heading(text, level)


def P(text, italic=False, bold_lead=None):
    p = doc.add_paragraph()
    if bold_lead:
        p.add_run(bold_lead).bold = True
    r = p.add_run(text)
    r.italic = italic
    return p


def B(text, lead=None):
    p = doc.add_paragraph(style="List Bullet")
    if lead:
        p.add_run(lead).bold = True
    p.add_run(text)


FINAL = os.environ.get("REPORT_FINAL") == "1"   # submission copy: no yellow boxes


def TODO(text, final=None):
    """A gap in the data. Working copy: a yellow ACTION NEEDED box saying what to do.
    Final copy (REPORT_FINAL=1): the honest limitation sentence `final`, or nothing."""
    if FINAL:
        if final:
            P(final)
        return
    p = doc.add_paragraph()
    r = p.add_run("[ACTION NEEDED] " + text)
    r.font.highlight_color = WD_COLOR_INDEX.YELLOW
    r.bold = True


def shade(cell, hex_fill):
    tcPr = cell._tc.get_or_add_tcPr()
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear")
    sh.set(qn("w:color"), "auto")
    sh.set(qn("w:fill"), hex_fill)
    tcPr.append(sh)


def T(headers, rows, caption, widths=None, size=9):
    TABNO[0] += 1
    cp = doc.add_paragraph()
    cp.add_run(f"Table {TABNO[0]}. {caption}").bold = True
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for c, h in zip(t.rows[0].cells, headers):
        c.text = ""
        r = c.paragraphs[0].add_run(str(h))
        r.bold, r.font.size = True, Pt(size)
        shade(c, "DCE6F2")
    for row in rows:
        cells = t.add_row().cells
        for c, v in zip(cells, row):
            c.text = ""
            r = c.paragraphs[0].add_run(str(v))
            r.font.size = Pt(size)
    if widths:
        for row in t.rows:
            for c, w in zip(row.cells, widths):
                c.width = Cm(w)
    doc.add_paragraph()
    return t


def F(path, caption, width=16):
    if not Path(path).exists():
        TODO(f"figure missing: {Path(path).name} - run notebook section 5, then cell 6")
        return
    FIGNO[0] += 1
    doc.add_picture(str(path), width=Cm(width * 0.85))   # compact: keeps the report <= 18 pages
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    c = doc.add_paragraph()
    c.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = c.add_run(f"Figure {FIGNO[0]}. {caption}")
    r.italic, r.font.size = True, Pt(9)


def page_break():
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


# =================================================================== cover ====
# The assignment's own front page (group details + CLO table), so nothing has to be attached.
t = doc.add_paragraph()
t.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = t.add_run("Artificial Intelligence\nBSCS 5\nDepartment of Computer Science\n"
              "Bahria University, Lahore Campus")
r.bold, r.font.size = True, Pt(14)
t = doc.add_paragraph()
t.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = t.add_run("Assignment: [4]    Complex Computing Problem (CCP)")
r.bold, r.font.size = True, Pt(12)
for label in ("Group Number", "Group members names", "Group members Roll No"):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.add_run(f"{label}: ").bold = True
    p.add_run("_" * (62 - len(label)))
doc.add_paragraph()
t = doc.add_table(rows=3, cols=4)
t.style = "Table Grid"
t.alignment = WD_TABLE_ALIGNMENT.CENTER
for row, vals in zip(t.rows, [["Evaluation of CLO", "Question Number", "Marks", "Obtained Marks"],
                              ["CLO3: Appraise real world problems for machine learning based "
                               "solutions.", "1", "5", ""],
                              ["", "Total Marks", "5", ""]]):
    for c, v, w in zip(row.cells, vals, (8, 2.8, 2, 3.2)):
        c.width = Cm(w)
        c.text = ""
        run = c.paragraphs[0].add_run(v)
        run.font.size = Pt(10)
        run.bold = row is t.rows[0] or v == "Total Marks"
for c in t.rows[0].cells:
    shade(c, "DCE6F2")
doc.add_paragraph()
t = doc.add_paragraph()
t.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = t.add_run("Automated Attendance via Face Recognition:\nDesign, Evaluation and a Deployment Recommendation")
r.bold, r.font.size = True, Pt(20)
r.font.color.rgb = RGBColor(0x1D, 0x35, 0x57)
page_break()

# ================================================================ summary ====
H("Executive summary")
if LFW:
    v, idn = LFW["verification"], LFW["identification"]["at_config_thresholds"]
    lat = LFW["latency"]["median_ms"]
    P(f"We built a face-recognition attendance system that detects every face in a camera frame or "
      f"class photo, recognises enrolled students with an open-set matcher (unknown people are "
      f"rejected, not forced onto the nearest student), runs a passive anti-spoof check on every "
      f"mark (doubtful marks are flagged for the teacher; a head-turn challenge is available as a "
      f"stricter mode), and stores only "
      f"encrypted face templates. On the public LFW benchmark the "
      f"embedding model reaches an equal error rate of {pct(v['EER'], 2)} "
      f"(10-fold accuracy {pct(v['accuracy_10fold_mean'], 2)}). In an open-set test with 40 enrolled "
      f"identities and {LFW['identification']['protocol']['unknown_identities']} unknown people, "
      f"our chosen operating point gives precision {pct(idn['precision'])}, recall {pct(idn['recall'])} "
      f"and accepts {pct(idn['fpir'])} of unknown probes. Uncertain cases are sent to the teacher "
      f"instead of being guessed: {pct(idn['review_rate_known'])} of genuine students and "
      f"{pct(idn['review_rate_unknown'])} of strangers. A full "
      f"recognition decision takes about {lat['total_per_frame']:.0f} ms per face on a CPU "
      f"({LFW['latency']['hardware']['cpu']}, no GPU), well inside the 1-2 s budget.")
if OWN:
    ov, oi = OWN["verification"], OWN["identification"]
    s = (f"On our own class data ({OWN['n_enrolled']} enrolled students, {OWN['n_unknown_people']} "
         + (f"held-out classmates as strangers, same-session holdout of the enrollment photos, so "
            f"optimistic) the EER is " if HOLDOUT else
            f"never-enrolled people, {len(OWN['per_condition'])} test conditions) the EER is ") +
         f"{pct(ov['EER'], 2)}; at the operating point {pct(oi['recall'])} of genuine probes are "
         f"auto-marked and {pct(oi['fpir'], 2)} of strangers are accepted.")
    fl = final_liveness()
    if fl:
        s += (f" The final liveness setting ({fl[0]}) rejects {pct(1 - fl[1]['APCER_max'])} of the "
              f"hardest attack type (APCER {pct(fl[1]['APCER_max'])}) at BPCER {pct(fl[1]['BPCER'])}.")
    gaps = fairness_gaps()
    if gaps:
        attr, hi, lo = max(gaps, key=lambda x: x[1][1] - x[2][1])
        s += (f" The largest subgroup gap is by {attr}: {pct(hi[1])} ({hi[0]}, {hi[2]} people) vs "
              f"{pct(lo[1])} ({lo[0]}, {lo[2]} people) of genuine probes below T_accept.")
    P(s)
if PUB:
    pv = PUB["texture"]["per_video"]
    P(f"Liveness: on public spoof samples the passive texture check alone is weak (per recording, "
      f"at the threshold that sends {pct(pv['at_stepup']['BPCER'])} of real people to the teacher's "
      f"review, " + ", ".join(f"{pct(v)} of {k} attacks" for k, v in pv["at_stepup"]["APCER"].items())
      + " still pass), and on our low-quality webcam in Colab (about 2.6 frames per second) the "
        "head-turn challenge rejected real students. Our default therefore never asks for head "
        "movement: a recognised student is marked, and a doubtful anti-spoof score puts the mark "
        "in the teacher's review queue as a possible photo (Sections 5.2, 6.4).")
dec, why = decision()
P(f"Recommendation (Section 9): {dec}"
  + (" until the own-data results are in" if not OWN else "")
  + ". Use it as an assistant to the teacher, with a manual fallback and an appeals process. "
    "Do not use it as the only record of attendance, and only enrol students who opt in.")

# ======================================================== 1. formulation ====
H("1. Problem formulation")
P("Manual roll-call costs 5-10 minutes per lecture and is easy to fake by proxy marking. The "
  "aim is a system that marks attendance automatically and reliably, without being fooled by "
  "photos or videos and without creating an unacceptable privacy risk. Accuracy, spoofing "
  "resistance, speed and privacy pull against each other, so every design choice below is "
  "backed by a measured trade-off.")
T(["Element", "Definition"], [
    ["Input", "A camera frame (door kiosk, one person at a time) or a class photo / video frame "
              "(many faces); course code and date; the enrolled gallery of encrypted templates."],
    ["Output", "For each detected face: PRESENT (auto-marked), REVIEW (flagged for the teacher), "
               "UNKNOWN (not enrolled) or SPOOF? (liveness failed); a timestamped attendance "
               "record per student and session, without duplicates; a CSV export."],
    ["Task type", "Open-set 1:N identification + presentation-attack detection (binary)."],
    ["Success metrics", "FAR / FRR / EER (verification), precision / recall / F1 and FPIR "
                        "(open-set identification), APCER per attack type and BPCER (liveness), "
                        "latency per person, footprint, and per-subgroup error rates."],
    ["Targets we set", "FAR <= 0.1% at the auto-accept threshold; FRR (incl. review) such that "
                       "<= 10% of genuine students need a manual check; APCER <= 10% for each "
                       "attack type with BPCER <= 10% for the final liveness setting (texture "
                       "alone tuned to BPCER 5%); <= 2 s per person; no subgroup with FRR more "
                       "than twice the average."],
], "Formal problem definition", widths=[3.5, 12.5])
P("Failure costs are asymmetric, so they drive the thresholds:")
T(["Error", "Who is hurt", "Cost", "Design response"], [
    ["False accept (wrong student / impostor marked present)", "Institution, honest students",
     "High: proxy attendance undermines the whole system and is invisible afterwards",
     "Strict auto-accept threshold (FAR <= 0.1%), margin rule, liveness"],
    ["False reject (genuine student not recognised)", "The student", "Medium: annoyance, risk "
     "of being marked absent unfairly", "Review zone + manual confirmation + appeals; never "
     "auto-mark absent from a single failed attempt"],
    ["Spoof accepted", "Institution", "High (same as false accept, but deliberate)",
     "Texture check on every mark, doubtful marks flagged for the teacher; head-turn challenge in the stricter modes"],
    ["Bona fide rejected as spoof", "The student", "Medium", "Retry, then teacher confirmation"],
    ["Data breach", "All students", "Very high: biometrics cannot be changed like a password",
     "Embeddings only, encryption, key separation, retention, minimal data"],
], "Failure costs", widths=[4, 3, 4.5, 4.5])

# ======================================================== 2. stakeholders ====
H("2. Stakeholders")
T(["Stakeholder", "Wants", "Fears", "How the design responds"], [
    ["Students", "Fast entry, no proxy unfairness, correct records",
     "Being wrongly marked absent; surveillance; data leaks; bias against their group",
     "Opt-in consent, review zone instead of guessing, appeals, embeddings only, deletion on request, fairness check"],
    ["Teachers", "Save class time, reliable records, simple tool",
     "Extra admin work from false alarms; disputes with students",
     "Admin page with review queue, one-click confirm / correct, CSV export, explanations for flags"],
    ["Administration", "Accurate attendance for eligibility rules, low cost",
     "Legal / reputational risk, system misuse", "Laptop-class hardware, audit log, written retention policy"],
    ["Security staff", "Resistance to spoofing and tampering", "Photo / video attacks, database theft",
     "Two liveness methods, encryption, key separation, access log"],
    ["Data protection officer", "Lawful, minimal, transparent processing",
     "Function creep (e.g. tracking students elsewhere), indefinite storage",
     "Purpose limitation in the consent form, data minimisation, 150-day template expiry, purge command"],
], "Stakeholders, interests and conflicts", widths=[2.8, 3.6, 4.3, 5.3], size=8.5)
P("The conflicts are real: administration wants a strict system that never accepts a proxy, "
  "students want one that never rejects them, and the DPO wants as little data as possible "
  "while developers want raw images for retraining. Section 8 states which side we chose and why.")

# =========================================================== 3. threats ====
H("3. Threat model")
P("Attacker: a student who wants a friend marked present, or an outsider after the biometric "
  "database. Assets: attendance integrity and the students' face templates. Ratings are "
  "1 (low) to 3 (high); risk = likelihood x impact.")
T(["Attack", "Likelihood", "Impact", "Risk", "Mitigation in our system", "Residual risk"], [
    ["Printed photo of an absent student", "3", "2", "6", "Texture check flags it for the teacher; in the stricter modes the head-turn challenge (a flat photo cannot turn)", "Medium (default) / low (strict)"],
    ["Photo on a phone / laptop screen", "3", "2", "6", "Texture check (moire, glare, colour gamut) flags it; stricter modes add the head-turn challenge", "Medium (default) / low (strict)"],
    ["Replay of a video of the student", "2", "2", "4", "Texture check flags it; strict mode adds a random 3-step turn order (a blind replay passes with p = 1/8)", "Medium"],
    ["Bent printed photo (curved so the eyes recede)", "2", "2", "4", "Texture check only: our simulation shows a print bent by 10 mm or more and turned 35-55 degrees can fake the nose parallax", "Medium"],
    ["Photo swapping (pre-turned photos)", "1", "2", "2", "Texture check; in the stricter modes also the motion-continuity test", "Low-medium"],
    ["3-D mask / deepfake injection", "1", "3", "3", "Out of scope for laptop hardware; teacher review and spot checks", "Medium (accepted)"],
    ["Look-alike / twin", "1", "2", "2", "Margin rule: ambiguous matches go to review", "Low"],
    ["Enrollment fraud (someone enrols in another's name)", "1", "3", "3", "Enrollment only in front of the teacher with student ID card; consent form signed", "Low"],
    ["Database theft", "2", "3", "6", "No raw images; Fernet-encrypted templates; key stored separately; retention purge", "Low"],
    ["Insider misuse (admin edits records)", "2", "2", "4", "Password login; every mark, correction, export and deletion logged", "Low-medium"],
    ["Denial of service (blocking camera, crowding)", "2", "1", "2", "Manual roll-call fallback", "Low"],
], "Threat model", widths=[3.4, 1.4, 1.3, 1, 6, 2], size=8)

H("Assumptions and limits", 2)
for s in ["One kiosk at the classroom door, students pass one at a time (live mode); class photos "
          "are an extra mode with texture-only liveness, and those marks are flagged.",
          "A typical laptop webcam (720p) at 0.5-1.5 m and indoor lighting; no IR or depth sensor.",
          "Pretrained models (YuNet, SFace) are used as feature extractors only; all decision "
          "logic is our own.",
          "The class gallery is small (30-60 students), so exhaustive matching is cheap.",
          "Results from about 30 volunteers cannot prove fairness for every subgroup; we report "
          "sample sizes and treat small-group results as indicative only.",
          "The system is evaluated as a prototype and is not connected to any real institutional system."]:
    B(s)

# ============================================================== 4. data ====
H("4. Data collection and preparation")
H("4.1 Datasets", 2)
if LFW:
    pr = LFW["identification"]["protocol"]
    P(f"Public benchmark: Labeled Faces in the Wild (LFW; Huang et al., 2007), 13,233 images of "
      f"5,749 people, unconstrained news photos with pose, lighting, expression and age variation. "
      f"We use (a) the standard 6,000 verification pairs (10 folds) and (b) our own open-set "
      f"identification protocol: {pr['enrolled_identities']} identities enrolled with 10 images "
      f"each, {pr['known_probes']} probe images of those identities, and {pr['unknown_probes']} "
      f"probes of {pr['unknown_identities']} people who were never enrolled.")
if HOLDOUT:
    P("Own class dataset: consenting volunteers from our class, following the protocol in "
      "docs/Data_Collection_Protocol.md. Each student gave a set of phone photos (straight, slight "
      "left / right, different expressions). Separate test sessions on another day were not "
      "recorded, so the own-data evaluation uses a same-session holdout: every fourth student (in "
      "roll-number order) is left out of the gallery and acts as a never-enrolled stranger, and "
      "every other student enrolls with two of every three photos and is tested on the third. "
      "Probes and templates come from the same day, light and camera, so the own-data numbers are "
      "an optimistic upper bound; the LFW results (unconstrained photos) and the synthetic "
      "conditions in Section 6.5 are the conservative estimate.")
elif FINAL and not OWN:
    n_own = (LIV or {}).get("enrollment_bias_check", {}).get("n_people")
    P("Own class dataset: consenting volunteers from our class, following the protocol in "
      "docs/Data_Collection_Protocol.md. "
      + (f"{n_own} students " if n_own else "Our volunteers ")
      + "gave a set of phone photos each (straight, slight left / right, different expressions), "
      "stored encrypted in a private folder; a real-face clip was recorded with the laptop webcam "
      "used in the demo. Separate test sessions on another day and never-enrolled volunteers were "
      "not recorded in time; Table 5 shows what we collected against the minimums.")
else:
    P("Own class dataset: consenting volunteers from our class, recorded with the protocol in "
      "docs/Data_Collection_Protocol.md. Each enrolled student gave one 10-15 s phone video (straight, "
      "left / right, up / down, smile, glasses on and off), from which 12 frames are taken; each test "
      "session is a 5-10 s video per person (8 frames) on a different day and place from enrollment; "
      "the spoof and challenge clips were recorded with the laptop webcam used in the demo.")
PENDING = "not collected" if FINAL else "pending: recorded data"
_n_own = (LIV or {}).get("enrollment_bias_check", {}).get("n_people")
own_rows = [["Enrolled identities", "30-50",
             OWN["n_enrolled"] if OWN else (f"{_n_own} (photo sets)" if FINAL and _n_own else PENDING)],
            ["Enrollment images per identity (after cleaning)", ">= 10",
             f"{OWN['enrollment_kept_mean']:.1f} on average" if OWN and "enrollment_kept_mean" in OWN
             else ("phone photos per student (encrypted)" if FINAL and _n_own else PENDING)],
            ["Test sessions (classroom, corridor, low light, occlusion)", ">= 3",
             ("none: same-session holdout (see text)" if HOLDOUT else ", ".join(OWN["per_condition"]))
             if OWN else PENDING],
            ["Unknown / impostor persons", "10",
             (f"{OWN['n_unknown_people']} held-out classmates" if HOLDOUT else OWN["n_unknown_people"])
             if OWN else PENDING],
            ["Spoof samples (print, screen, video)", ">= 100",
             "; ".join(([f"own webcam: {sum(LIV['texture']['n_attacks'].values())} face frames ("
                         + ", ".join(f"{k} {v}" for k, v in LIV['texture']['n_attacks'].items()) + ")"]
                        if LIV and "texture" in LIV else []) +
                       ([f"public: {PUB['texture']['per_video']['n_attack']} attack recordings, "
                         f"{sum(PUB['texture']['n_attacks'].values())} face frames"] if PUB else []))
             or PENDING]]
T(["Item", "Minimum", "Collected"], own_rows, "Own dataset against the assignment minimums",
  widths=[7.5, 2.3, 6.2])
if OWN:
    rec = OWN.get("recording") or {}
    s = (f"In total {OWN['n_probes']} test frames were evaluated "
         f"({pct(OWN['failure_to_acquire'])} had no detectable face).")
    if rec.get("files"):
        s += " Files per folder: " + ", ".join(f"{k} {v}" for k, v in rec["files"].items()) + "."
    if rec.get("dates"):
        s += (f" Recording dates (from the video metadata): {rec['dates'][0]}"
              + (f" to {rec['dates'][-1]}" if len(rec["dates"]) > 1 else "") + ".")
    if rec.get("devices"):
        s += " Recording devices: " + ", ".join(f"{k} ({v} videos)" for k, v in rec["devices"].items()) + "."
    comp = {a: c for a, c in (OWN.get("composition") or {}).items() if c}
    if comp:
        s += (" Self-reported composition of the enrolled students (counts only): "
              + "; ".join(f"{a}: " + ", ".join(f"{k} {v}" for k, v in sorted(c.items()))
                          for a, c in comp.items()) + ".")
    P(s)
H("4.2 Ethics and consent", 2)
P("Every participant signed the consent form (docs/Consent_Form.docx). It states what is "
  "collected, the purpose, that only encrypted templates go into the attendance database, "
  "the deletion date (end of semester), the right to withdraw at any time with deletion "
  "within 7 days, and separate opt-ins for spoofing tests, the optional demographic fields "
  "and any appearance in the report or demo. The raw research recordings were stored encrypted "
  "in a private Google Drive folder shared with the group members, separate from the open-source "
  "project folder, and processed in Google Colab; they are deleted at the end of the semester. No images were scraped from social media. "
  "Spoofing tests were run only against our own test accounts.")
H("4.3 Data problems and how we handled them", 2)
T(["Problem", "Handling (attendance/enrollment.py, vision.py)", "Why"], [
    ["No face / several faces in an enrollment image", "Keep the largest face, skip images with none", "Enrollment images must show exactly the student"],
    ["Blur, too small, too dark", "Quality gate: Laplacian variance, face width, mean brightness; enrollment drops blurry / tiny faces; at run time quality problems turn ACCEPT into REVIEW", "A bad template poisons every later match; at run time it is safer to ask than to guess"],
    ["Near-duplicate frames", f"Greedy removal of embeddings with cosine > {config.ENROLL_DUPLICATE_COS}, sharpest first", "Duplicates add no information and bias the centroid"],
    ["Mislabeled images", "Drop embeddings with cosine < 0.30 to the median of the student's set, and show them for a manual check", "One wrong-person template can cause false accepts"],
    ["Class imbalance", f"At most {config.ENROLL_MAX_TEMPLATES} templates per student", "Students with many images should not dominate the max-based scores"],
    ["Lighting variation", "Template augmentation (below); low-light condition tested explicitly", "Back rows and evening classes are darker than enrollment"],
], "Data problems", widths=[3.5, 7.5, 5], size=8.5)
H("4.4 Preprocessing and augmentation", 2)
for lead, s in [("Resize for detection: ", f"frames are scaled so the long side is at most {config.DET_MAX_SIDE} px. This keeps detection time constant and still finds faces of ~30 px."),
                ("Landmark alignment: ", "each face is warped to a canonical 112x112 crop using the five YuNet landmarks (SFace.alignCrop). This removes in-plane rotation and scale, which the embedding model expects."),
                ("L2 normalisation: ", "embeddings are scaled to unit length so cosine similarity is a dot product and thresholds are comparable across students."),
                ("Template augmentation (tested, then switched off): ", "for every kept enrollment image the system can also store the embeddings of a mirrored copy (pose), a darkened gamma-corrected copy (low light) and a low-contrast copy (window glare). The ablation in Section 6 showed a small recall gain under degradation but a clear rise in unknown people accepted, so it is off by default (ENROLL_AUGMENT = False). The texture liveness model is trained on all recorded frames of each video, which already varies pose, distance and light."),
                ("Texture crop: ", "for liveness the face box is enlarged by 15% to include the face border, where print edges and screen bezels appear, and resized to 128x128.")]:
    B(s, lead)

# ============================================================ 5. design ====
H("5. System design")
P("The pipeline is: camera frame -> detection -> quality check -> alignment + embedding -> "
  "open-set matching -> liveness -> database / review queue -> admin interface. "
  "A change in one stage affects the others: a stricter quality gate lowers false accepts but "
  "raises the review load, and the strict head-turn challenge adds seconds per student.")
T(["Component", "Choice", "Alternatives considered and why rejected"], [
    ["Detector", "YuNet CNN (0.2 MB, multi-face, 5 landmarks)", "Haar / HOG: many misses on side angles and low light; MTCNN / RetinaFace: slower on CPU"],
    ["Recognition", "Embedding-based: SFace (128-d embedding, 39 MB ONNX), cosine matching", "LBPH / Eigenfaces: far less robust to light and pose; fine-tuned CNN classifier: needs retraining on every new student and is closed-set; ArcFace-R100: somewhat more accurate but several times slower and ~250 MB"],
    ["Matching", f"Our hybrid score = 0.5 x centroid + 0.5 x mean of top-2 templates; three zones with margin {config.MIN_MARGIN}", "Pure max (sensitive to one outlier template); pure centroid (blurs pose variety); see ablation"],
    ["Unknown rejection", f"Threshold on the best score: ACCEPT >= {config.T_ACCEPT}, REVIEW >= {config.T_REVIEW}, else UNKNOWN", "Closed-set argmax would mark every visitor as some student (ablation shows the damage)"],
    ["Liveness A", f"Random {config.CHALLENGE_STEPS}-step head-turn challenge + nose-parallax + motion continuity", "Blink detection needs dense landmarks (extra model) and is beaten by a video"],
    ["Liveness B", "Colour LBP + FFT + HSV features, RBF-SVM", "CNN real-vs-spoof classifier: needs far more spoof data than we can collect ethically"],
    ["Storage", "SQLite + Fernet encryption, key outside the DB", "Plain embeddings: readable if the file is stolen; raw images: highest breach impact"],
    ["Interface", "OpenCV kiosk + Flask admin web app", "Desktop-only GUI cannot be used from the teacher's phone"],
], "Design decisions", widths=[2.6, 6.2, 7.2], size=8.5)
H("5.1 Open-set decision logic (our own work)", 2)
P("For a probe embedding p and each student with templates t_k, the identity score is "
  "s = 0.5 * cos(p, mean(t)) + 0.5 * mean(top-2 of cos(p, t_k)). With s1 the best and s2 "
  "the runner-up score:")
B(f"ACCEPT if s1 >= T_accept ({config.T_ACCEPT}) and s1 - s2 >= {config.MIN_MARGIN} and the image quality is acceptable;")
B(f"REVIEW if s1 >= T_review ({config.T_REVIEW}), or if an ACCEPT failed the margin or quality test: the teacher sees the candidate, the scores and a plain-language explanation;")
B("UNKNOWN otherwise: the person is treated as not enrolled.")
P("A student is marked present only once per session (unique constraint in the database). A "
  "low-confidence match to a student who is already present is flagged as a possible "
  "impostor rather than silently ignored.")
H("5.2 Liveness", 2)
P(f"Challenge-response with 3-D parallax. The kiosk asks for {config.CHALLENGE_STEPS} random head "
  "turns (LEFT / RIGHT) and a return to the centre between them. A turn only counts if the yaw "
  "estimate passes the threshold and the nose shows 3-D parallax. We fit an affine (planar) "
  "transform from the frontal frame's eyes and mouth corners to the turned frame and measure "
  "how far the nose is from where a flat object would put it. A tilted photo or phone moves "
  "like a plane, so its residual stays near zero (see the parallax figure in Section 6.4). A per-frame continuity test "
  "catches attackers who swap between photos of different poses: the face shape may not jump to a "
  "new pose and stay there. A jump that lasts one frame (a landmark glitch) is ignored, and a frame "
  "without a face restarts the test, because the first webcam tests showed that an all-or-nothing rule "
  "rejected real students. The person's identity is checked against the first straight look "
  "only when the face is near-straight again (a strongly turned face naturally scores lower), "
  "and the attendance decision is taken from the latest straight frame, not from the turned "
  "frame that completes the challenge. A replayed video can only "
  f"pass if it happens to contain the requested random order (p = 1/{2 ** config.CHALLENGE_STEPS}).")
P("Colour-texture analysis. Recaptured faces lose fine skin texture and gain print halftone, "
  "screen moire, glare and a compressed colour gamut. We extract rotation-invariant uniform "
  "LBP histograms (radius 1 and 2) on the Y, Cr and Cb channels, four FFT band-energy and "
  "peak features, and six HSV saturation / brightness / glare statistics (70 features). An "
  "RBF-SVM outputs P(real). In live mode the score is averaged over the frames of the person at the camera.")
P("Liveness modes and the default. Default ('flag', mark + flag): the student just looks at "
  f"the camera; after {config.FREESTYLE_FRAMES} recognised frames they are marked if at least "
  f"{config.FREESTYLE_VOTES} are a confident ACCEPT of the same student (one blurred frame from a "
  "weak webcam neither marks nor blocks anyone). The texture check runs on every mark; if it is "
  "doubtful the student is still marked, but the mark goes into the teacher's review queue as a "
  "'possible photo / screen'. The texture threshold is chosen from cross-validated data and "
  f"stored with the model (the strictest value that flags at most {config.TEXTURE_STEPUP_RATE:.0%} "
  "of real recordings). Stricter modes: 'adaptive' asks only doubtful people for one head-turn "
  "challenge, and 'both' asks everyone; a photo or phone screen cannot pass the challenge, "
  "because a flat face cannot move its nose relative to its eyes. We arrived at the default in "
  "steps, from tests on a real low-quality webcam in Google Colab: at about 2.6 frames per "
  "second a normal head turn moved so far between two frames that the photo-swap test fired "
  "(we then made that test frame-rate-aware), the texture model trained on other people's "
  "phones doubted every real face on our webcam, and users found the instructions annoying. "
  "Blocking on such an uncertain check would reject real students, while not checking at all "
  "would hide proxies; flagging keeps a human in the loop for exactly the doubtful cases. "
  "Every recognised person at the camera is checked, also one already marked present, so a "
  "photo of a present student is not shown as already marked. Section 6.4 compares none / "
  "texture / challenge / both / adaptive.")
H("5.3 Privacy by design", 2)
for s in ["Data minimisation: only 128-d embeddings are stored. Raw enrollment images are discarded after "
          "embedding (KEEP_RAW_IMAGES = False).",
          "Encryption: templates are encrypted with Fernet (AES-128-CBC + HMAC-SHA256). The key "
          "file is kept outside the database, so a copied .db file reveals no templates.",
          "Raw research data: the evaluation videos and photos are encrypted at rest with Fernet, "
          "using a key derived (PBKDF2-SHA256, 600,000 rounds) from a group password that is typed "
          "in each session and never stored. Scripts decrypt one file at a time to a temporary local "
          "file that is deleted straight after; webcam clips are encrypted before they are written.",
          "Separation: the code is open source, but everything about real people (raw data, roster, "
          "database, keys, own-data results and this filled report) lives in a separate private "
          "folder (ATTENDANCE_PRIVATE_DIR), so publishing the code cannot leak participant data.",
          f"Retention: templates expire after {config.TEMPLATE_RETENTION_DAYS} days (one semester), attendance "
          f"rows after {config.ATTENDANCE_RETENTION_DAYS} days; `manage.py purge` enforces both.",
          "Access log: every enrollment, mark, flag, correction, export, login and deletion is logged "
          "with actor and time, and the log is visible to the teacher.",
          "Right to erasure: one button (or `manage.py delete`) removes a student and all of their "
          "templates and attendance rows.",
          "Purpose limitation: the kiosk runs only during lectures and stores no video."]:
    B(s)
H("5.4 Interface", 2)
P("The kiosk shows a coloured box per face (green PRESENT, amber REVIEW, red UNKNOWN, magenta "
  "SPOOF?) and, in strict mode, the head-turn prompt. The password-protected admin web page lists the "
  "sessions; for each session it shows the review queue (confirm or reject, with explanation), "
  "the full roster with manual correction, a CSV export, the enrolled students with expiry dates "
  "and a delete button, and the access log. Because no face images are stored, a review case is "
  "settled by the teacher in the room (calling the student's name) during the same lecture, "
  "which is also the manual fallback when the camera fails. The same pipeline also runs in "
  "Google Colab: the browser sends each webcam frame to the notebook and gets the boxes, names "
  "(and in strict mode the head-turn prompt) back on top of the live video. Only the box data "
  "travels back, but the browser round trip still limits Colab to a few frames per second, far "
  "below a local camera; nothing is saved.")
if (PFIG / "demo_real_live.jpg").exists():          # frames from our recorded demo (private)
    F(PFIG / "demo_real_live.jpg", "Live check in Google Colab (default mode): a recognised student "
      "who was already marked in this lecture is shown as ALREADY MARKED and not counted twice.", 12)
    if (PFIG / "demo_real_spoof.jpg").exists():
        F(PFIG / "demo_real_spoof.jpg", "Live spoof attempt in strict mode: a photo of an enrolled "
          "classmate cannot complete the random head turn, so the attempt ends as SPOOF?.", 15)
    if (PFIG / "demo_real_admin.jpg").exists():
        F(PFIG / "demo_real_admin.jpg", "Teacher admin page: the review queue with the reason for every "
          "flag, including a photo flagged as a possible screen.", 15)
else:
    F(FIG / "demo_live_view.jpg", "Live view, rendered by the real pipeline on a demo frame made of public "
      "LFW photos: an enrolled student during the strict-mode head-turn challenge and a stranger (UNKNOWN).", 14)
    F(FIG / "demo_admin_session.png", "Admin page for one session (demo data): review queue with the reason "
      "for each flag, and the roster with manual correction and CSV export.", 15)

# ======================================================== 6. evaluation ====
H("6. Experiments and evaluation")
if LFW:
    hw = LFW["latency"]["hardware"]
    P(f"Hardware: {hw['cpu']}, no GPU, {hw['os']}, Python {hw['python']}, OpenCV "
      f"{hw['opencv']}. All numbers are reproducible with the commands in the README.")
H("6.1 Verification: FAR, FRR, EER" + (" (LFW and own data)" if OWN else " (LFW)"), 2)
if LFW:
    v = LFW["verification"]
    P(f"On the 6,000 LFW pairs the EER is {pct(v['EER'], 2)} (95% bootstrap CI "
      f"{pct(v['EER_95CI'][0], 2)} - {pct(v['EER_95CI'][1], 2)}) at cosine {v['EER_threshold']:.3f}. "
      f"Standard 10-fold accuracy is {pct(v['accuracy_10fold_mean'], 2)} +/- "
      f"{pct(v['accuracy_10fold_std'], 2)}. {v['failure_to_acquire_pairs']} pairs had an image "
      f"where no face was detected; they are counted as rejections.")
    T(["Operating point", "Threshold (cosine)", "FAR", "FRR"],
      [[k, f"{o['threshold']:.3f}", pct(o["FAR"], 2), pct(o["FRR"], 2)]
       for k, o in v["operating_points"].items()], "Verification error at candidate thresholds (LFW)",
      widths=[5, 3.5, 3.5, 3.5])
    F(FIG / "lfw_verification.png", "Genuine / impostor score distributions, ROC and DET curves on LFW.")
if OWN:
    ov = OWN["verification"]
    op = ov["operating_points"]
    P(f"Own class data: EER {pct(ov['EER'], 2)} (95% CI {pct(ov['EER_95CI'][0], 2)} - "
      f"{pct(ov['EER_95CI'][1], 2)}) at cosine {ov['EER_threshold']:.3f}, from {ov['n_genuine']} genuine "
      f"and {ov['n_impostor']} impostor comparisons. At T_accept {config.T_ACCEPT} FAR is "
      f"{pct(op['T_ACCEPT']['FAR'], 2)} and FRR {pct(op['T_ACCEPT']['FRR'], 2)}; at T_review "
      f"{config.T_REVIEW} FAR is {pct(op['T_REVIEW']['FAR'], 2)} and FRR {pct(op['T_REVIEW']['FRR'], 2)}. "
      f"The FAR = 0.1% point on our data is {op['FAR=0.1%']['threshold']:.3f}.")
    F(PFIG / "own_roc_det.png", "ROC and DET curves on our own class data.", 12)
H("6.2 Open-set identification" + (" (LFW protocol and own data)" if OWN else " (LFW protocol)"), 2)
if LFW:
    s = LFW["identification"]["at_config_thresholds"]
    P(f"With the chosen thresholds, {pct(s['recall'])} of enrolled probes are auto-marked correctly "
      f"(precision {pct(s['precision'])}, F1 {s['f1']:.3f}). {pct(s['misidentification_rate'], 2)} "
      f"are marked as the wrong student and {pct(s['fpir'], 2)} of unknown people are accepted "
      f"(FPIR). {pct(s['review_rate_known'])} of genuine probes and {pct(s['review_rate_unknown'])} "
      f"of stranger probes land in the review zone. The second number is the price of not "
      f"silently discarding look-alikes: in a real class few strangers walk through the door, "
      f"so the teacher's actual workload is close to the first. The next figure shows the full "
      f"trade-off as the threshold changes.")
    F(FIG / "lfw_openset_sweep.png", "Precision, recall, F1 and FPIR against the acceptance threshold.", 14)
if OWN:
    oi, oq = OWN["identification"], OWN["identification_with_quality_gate"]
    P(f"Own class data ({oi['n_known_probes']} probes of enrolled students, {oi['n_unknown_probes']} "
      f"of {OWN['n_unknown_people']} " + ("held-out classmates" if HOLDOUT else "never-enrolled people")
      + f"): precision {pct(oi['precision'])}, recall "
      f"{pct(oi['recall'])}, F1 {oi['f1']:.3f}, wrong student {pct(oi['misidentification_rate'], 2)}, "
      f"FPIR {pct(oi['fpir'], 2)}; {pct(oi['review_rate_known'])} of genuine and "
      f"{pct(oi['review_rate_unknown'])} of stranger probes go to review. With the quality gate on "
      f"(as deployed) recall is {pct(oq['recall'])} and {pct(oq['review_rate_known'])} of genuine "
      f"probes go to review.")
H("6.3 Ablations", 2)
if LFW:
    rows = []
    for k, r in LFW["identification"]["ablations"].items():
        rows.append([k, pct(r["precision"]), pct(r["recall"]), pct(r["fpir"], 2),
                     pct(r["misidentification_rate"], 2), pct(r["review_rate_known"]),
                     pct(r["review_rate_unknown"])])
    T(["Variant", "Precision", "Recall", "FPIR", "Wrong student", "Review (genuine)",
       "Review (strangers)"], rows,
      f"Ablations on the LFW open-set protocol (default: hybrid, 10 templates, margin, review zone, "
      f"T_accept {config.T_ACCEPT}; '@T=0.40' rows repeat a choice at a looser threshold)",
      widths=[5.6, 1.6, 1.6, 1.6, 1.8, 1.9, 1.9], size=8)
    a = LFW["identification"]["ablations"]
    g = lambda k, m: a[k][m]  # noqa: E731
    fp = lambda k: pct(g(k, "fpir"))  # noqa: E731
    P(f"Matching strategy. At the chosen threshold the FPIR is {fp('strategy=hybrid')} for hybrid, "
      f"{fp('strategy=centroid')} for centroid and {fp('strategy=max')} for max. At the looser "
      f"threshold of 0.40 the gap opens: {fp('@T=0.40 strategy=hybrid')} hybrid, "
      f"{fp('@T=0.40 strategy=centroid')} centroid, {fp('@T=0.40 strategy=max')} max. Max-matching "
      f"is pulled up by one lucky template, so it accepts look-alikes first. We keep hybrid "
      f"because it degrades most slowly if the class data forces a lower threshold. Centroid is "
      f"a close second with a slightly lower review load for strangers "
      f"({pct(g('strategy=centroid', 'review_rate_unknown'))} vs "
      f"{pct(g('strategy=hybrid', 'review_rate_unknown'))}).")
    P("Templates per student. " + ", ".join(
        f"{k}: recall {pct(g(f'templates={k}', 'recall'))}, FPIR {fp(f'templates={k}')}"
        for k in (1, 3, 5, 10)) +
      ". With too few templates, genuine students at unusual angles fall below the threshold, and "
      "single images let a stranger's chance match dominate. More templates raise the review load "
      "for strangers, the cost of keeping look-alikes visible to the teacher.")
    P(f"Unknown rejection and margin. Forcing every face onto the nearest student (closed-set) "
      f"accepts {fp('forced_closed_set (no unknown rejection)')} of strangers and drops precision to "
      f"{pct(g('forced_closed_set (no unknown rejection)', 'precision'))}: open-set rejection is "
      f"essential. The margin rule changes nothing at T_accept {config.T_ACCEPT} on LFW "
      f"(FPIR {fp('no_margin_rule')} without it), and at 0.40 it gives "
      f"{fp('@T=0.40 hybrid, no_margin_rule')} without vs {fp('@T=0.40 strategy=hybrid')} with. It "
      f"is a safeguard for look-alike classmates (siblings, twins), which LFW hardly contains.")
    P(f"Quality gate. With it, {pct(g('with_quality_gate', 'recall'))} of genuine probes are "
      f"auto-marked instead of {pct(g('strategy=hybrid', 'recall'))}; the other "
      f"{pct(g('with_quality_gate', 'review_rate_known'))} go to review (mostly strong side angles). "
      f"It does not change FPIR on LFW, but it keeps blurred or dark webcam frames from being "
      f"auto-accepted, so we keep it on. This is the graceful-degradation requirement in action.")
    P(f"Template augmentation. FPIR goes from {fp('strategy=hybrid')} to "
      f"{fp('augmented_templates, strategy=hybrid')} (at 0.40: {fp('@T=0.40 strategy=hybrid')} -> "
      f"{fp('@T=0.40 hybrid, augmented_templates')}), while robustness improves only slightly "
      f"(Section 6.5). We switched it off: a direct case of robustness versus security.")
H("6.4 Liveness: APCER and BPCER", 2)
if PUB:
    pt = PUB["texture"]
    pv = pt["per_video"]
    att = [a for a in ATTACKS if a in pt["at_0.5"]["APCER"]]
    rows = [["Per frame, threshold 0.50", pct(pt["at_0.5"]["BPCER"])] +
            [pct(pt["at_0.5"]["APCER"][a]) for a in att],
            ["Per recording, threshold 0.50", pct(pv["at_0.5"]["BPCER"])] +
            [pct(pv["at_0.5"]["APCER"][a]) for a in att],
            [f"Per recording, step-up threshold {pv['stepup_threshold']:.2f}", pct(pv["at_stepup"]["BPCER"])] +
            [pct(pv["at_stepup"]["APCER"][a]) for a in att]]
    T(["Texture check", "BPCER"] + [f"APCER {a}" for a in att], rows,
      "Texture liveness on public spoof samples (subject-disjoint 5-fold cross-validation)",
      widths=[6.4, 2.6] + [2.8] * len(att))
    names = "; ".join(f"{s['name']}, {s['license']}" for s in PUB.get("sources", []))
    P(f"Public spoof benchmark. Because collecting hundreds of spoof samples from classmates is "
      f"slow, we also used free public samples ({names}): {pt['n_samples']} face frames from "
      f"{pt['n_subjects']} subjects or attack recordings ({pt['n_bona_fide']} bona fide; attacks: "
      + ", ".join(f"{k} {v}" for k, v in pt["n_attacks"].items()) +
      f"; {pt['n_recordings']} recordings). 'video' are faces replayed on a phone or tablet "
      f"screen. Folds never share a subject. Per recording means the mean P(real) over its frames, "
      f"as the live check averages over a person's frames. The result is sobering: at the "
      f"threshold that sends at most {pv['stepup_target']:.0%} of real people to the teacher's "
      f"review, {pct(pv['at_stepup']['APCER'].get('print'))} of printed photos and "
      f"{pct(pv['at_stepup']['APCER'].get('video'))} of screen replays would still pass on texture "
      f"alone. We compared five classifiers (RBF-SVM, logistic regression, random forest, extra "
      f"trees, gradient boosting) and richer 59-bin colour-LBP features: all reached a per-recording "
      f"equal error rate of roughly 20-30% (Section 11), the known weakness of hand-crafted "
      f"texture features across devices. Two further caveats: these clips come from many phones, "
      f"not our webcam; and the real faces and screen replays show different populations, so a "
      f"colour model may partly learn skin tone. This is why the texture check alone never "
      f"rejects anyone in our default mode: a doubtful score marks the student but flags the mark "
      f"for the teacher, and the stricter modes add the head-turn challenge (Section 5.2), which a "
      f"photo or screen cannot pass.")
    F(FIG / "liveness_texture_public.png", "Texture liveness per recording against the threshold (public samples).", 13)
if LIV and "enrollment_bias_check" in LIV:
    bc = LIV["enrollment_bias_check"]
    P(f"Bias check on our own population: a texture model trained only on the public samples "
      f"would send {pct(bc['share_flagged'])} of our {bc['n_people']} enrolled classmates (scored on "
      f"their enrollment images) to the teacher's review (median P(real) {bc['median_p_real']:.2f}). "
      f"The deployed model therefore also learns from our enrollment images as real faces.")
if LIV and "combined" in LIV:
    cb = LIV["combined"]
    cv = cb["per_video"]
    att = [a for a in ATTACKS if a in cv["at_0.5"]["APCER"]]
    thr = LIV.get("deployed_threshold", cv["stepup_threshold"])
    rows = [["Per frame, threshold 0.50", pct(cb["at_0.5"]["BPCER"])] +
            [pct(cb["at_0.5"]["APCER"][a]) for a in att],
            ["Per recording, threshold 0.50", pct(cv["at_0.5"]["BPCER"])] +
            [pct(cv["at_0.5"]["APCER"][a]) for a in att],
            [f"Per recording, deployed threshold {thr:.2f}", pct(cv["at_stepup"]["BPCER"])] +
            [pct(cv["at_stepup"]["APCER"][a]) for a in att]]
    T(["Deployed texture model", "BPCER"] + [f"APCER {a}" for a in att], rows,
      "Deployed liveness model: public samples + our class (subject-disjoint cross-validation)",
      widths=[6.4, 2.6] + [2.8] * len(att))
    P(f"Deployed model. The model used in the live check is trained on the public samples together "
      f"with our own recordings and enrollment images ({cb['n_samples']} face frames, "
      f"{cb['n_recordings']} recordings, {cb['n_subjects']} subjects; {cv['n_real']} real and "
      f"{cv['n_attack']} attack recordings in the per-recording evaluation). At the deployed "
      f"threshold {thr:.2f} it flags {pct(cv['at_stepup']['BPCER'])} of real recordings for the "
      f"teacher (BPCER) and lets "
      + " and ".join(f"{pct(cv['at_stepup']['APCER'][a])} of {a} attacks" for a in att)
      + f" through unflagged (worst-case APCER {pct(cv['at_stepup']['APCER_max'])}, ACER "
      f"{pct(cv['at_stepup']['ACER'])})."
      + (f" Compared with the public-only model (APCER {pct(PUB['texture']['per_video']['at_stepup']['APCER_max'])}, "
         f"BPCER {pct(PUB['texture']['per_video']['at_stepup']['BPCER'])}), adding our class changes the "
         f"worst-case APCER by {(cv['at_stepup']['APCER_max'] - PUB['texture']['per_video']['at_stepup']['APCER_max']) * 100:+.1f} "
         f"points and BPCER by {(cv['at_stepup']['BPCER'] - PUB['texture']['per_video']['at_stepup']['BPCER']) * 100:+.1f} points."
         if PUB else "")
      + " In strict mode the head-turn challenge stops the remaining photos, as shown in the demo video.")
if LIV and "texture" in LIV:
    tx = LIV["texture"]
    tv = tx["per_video"]
    rows = [["Texture per frame @0.50", pct(tx["at_0.5"]["BPCER"])] +
            [pct(tx["at_0.5"]["APCER"].get(a)) for a in ("print", "screen", "video")],
            [f"Texture per recording @{tv['stepup_threshold']:.2f}", pct(tv["at_stepup"]["BPCER"])] +
            [pct(tv["at_stepup"]["APCER"].get(a)) for a in ("print", "screen", "video")]]
    if "fusion_ablation" in LIV:
        for k, r in LIV["fusion_ablation"].items():
            rows.append([k, pct(r["BPCER"])] + [pct(r["APCER"].get(a)) for a in ("print", "screen", "video")])
    T(["Configuration", "BPCER", "APCER print", "APCER screen", "APCER video"], rows,
      "Liveness on our recorded attacks (subject-disjoint cross-validation)", widths=[5, 2.5, 2.8, 2.8, 2.8])
    s = (f"On our own webcam recordings ({tx['n_samples']} face frames, {tx['n_recordings']} "
         f"recordings, {tx['n_subjects']} subjects, subject-disjoint cross-validation) the texture "
         f"check sends {pct(tv['at_stepup']['BPCER'])} of real recordings to the step-up and lets "
         + ", ".join(f"{pct(x)} of {a} attacks" for a, x in tv["at_stepup"]["APCER"].items())
         + " through on texture alone.")
    fa = LIV.get("fusion_ablation")
    if fa and "both (AND)" in fa:
        s += (f" On the challenge clips, texture only gives APCER {pct(fa['texture only']['APCER_max'])} "
              f"(worst type), the head-turn challenge only {pct(fa['challenge only']['APCER_max'])}, "
              f"both {pct(fa['both (AND)']['APCER_max'])} and our adaptive default "
              f"{pct(fa['adaptive (step-up)']['APCER_max'])}, with BPCER (real students finally "
              f"rejected) {pct(fa['texture only']['BPCER'])} / {pct(fa['challenge only']['BPCER'])} / "
              f"{pct(fa['both (AND)']['BPCER'])} / {pct(fa['adaptive (step-up)']['BPCER'])}. (Clip "
              f"texture scores come from the final model, so the clip rows are slightly optimistic "
              f"for texture.)")
    P(s)
    F(PFIG / "liveness_texture_own_data.png", "Texture liveness per recording against the threshold (own data).", 14)
elif PUB and FINAL:
    pass        # the deployed-model table above and the demo video cover our own attacks
elif PUB:
    P("Spoof clips recorded with our own demo webcam are optional in this setup (the deployed "
      "model is trained on the public samples and our enrollment videos); if recorded, their "
      "results and the none / texture / challenge / both / adaptive ablation appear here, and the "
      "live demo shows the attacks in real time.")
else:
    TODO("run the first cell of notebook section 5 (it downloads public spoof samples) and "
         "rebuild (cell 6): the APCER / BPCER tables and their discussion appear here automatically.")
if SYN:
    c = SYN["challenge_simulation"]["pass_rate"]
    P(f"Mechanism check by simulation (not evidence of field performance). We projected a 3-D "
      f"five-point face model and a flat copy of it through a pinhole camera with 1 px landmark "
      f"noise. Over 300 simulated trials each, a real head completed the random challenge "
      f"{pct(c['real head'])} of the time, a tilted flat photo {pct(c['flat photo tilted'])}, and "
      f"an attacker swapping pre-turned photos {pct(c['photo swap (pre-turned photos)'])} (the "
      f"continuity test). Real-head failures were turns smaller than about 21 degrees, which is "
      f"what the yaw threshold demands; the photo swaps that passed used similarly small angles, "
      f"where one swap moves the landmarks no more than a quick real turn does.")
    F(FIG / "liveness_parallax_simulation.png", "Nose-parallax residual for a real head and a flat photo (simulation).", 12)
H("6.5 Robustness", 2)
if LFW:
    rob = LFW["robustness"]
    rows = []
    for k, r in rob.items():
        aug = r.get("augmented_gallery")
        rows.append([k, r.get("n_probes", ""), pct(r["recall"]), pct(r["review_rate_known"]),
                     pct(r["fpir"], 2), pct(r.get("failure_to_acquire")) if "failure_to_acquire" in r else "",
                     pct(aug["recall"]) if aug else ""])
    T(["Condition (LFW probes)", "n", "Recall", "Review (genuine)", "FPIR", "No face found", "Recall, augmented gallery"],
      rows, "Robustness: synthetic degradations and natural pose (LFW)", widths=[4.4, 1.2, 1.7, 1.7, 1.6, 2.2, 3], size=8)
    F(FIG / "lfw_robustness.png", "Correctly marked vs sent to review, by condition.", 14)
    cr = LFW["crowded"]
    P(f"Crowded frames: on {cr['frame_size']} mosaics of {cr['faces_per_frame']} different people "
      f"the detector found {pct(cr['detection_recall'])} of faces, and the whole frame (detect + "
      f"embed + quality for every face) took {cr['time_per_frame_ms']:.0f} ms, "
      f"{cr['time_per_face_ms']:.0f} ms per face.")
    P("The synthetic conditions are approximations: real masks change the shape of the lower face "
      "and real low light adds sensor noise and motion blur together."
      + (" The own-data results below are the ones that count." if OWN or not FINAL else ""),
      italic=True)
if OWN:
    rows = [[c, r["n"], pct(r["recall"]), pct(r["review_rate_known"]), pct(r["fpir"], 2),
             pct(r["misidentification_rate"], 2)] for c, r in OWN["per_condition"].items()]
    T(["Condition (own data)", "n", "Recall", "Review", "FPIR", "Wrong student"], rows,
      "Robustness on our own test sessions", widths=[5, 1.5, 2.2, 2.2, 2.2, 2.5])
    F(PFIG / "own_per_condition.png", "Own data: recall and review rate by condition.", 14)
else:
    n_own = (LIV or {}).get("enrollment_bias_check", {}).get("n_people")
    TODO("record the class data (MANUAL_STEPS.md Steps 4-5), run the second cell of notebook "
         "section 5 and rebuild (cell 6): own-data EER, open-set results per condition, fairness "
         "and error analysis appear in Sections 4.1 and 6 automatically.",
         final=("Own-data recognition numbers are not part of this submission. Our class collection "
                + (f"has {n_own} enrolled volunteers " if n_own else "is small ")
                + "and separate test sessions on another day were not recorded in time, so an EER "
                "or per-condition table from it would not be meaningful. The LFW results above and "
                "the live demonstration in the demo video (recognition, a stranger, the review queue "
                "and the spoof attack) are our evidence for recognition performance; Section 11 lists "
                "this as the main limitation."))
H("6.6 Latency and resources", 2)
if LFW:
    m = LFW["latency"]["median_ms"]
    fp = LFW["latency"]["footprint_MB"]
    T(["Stage", "Median time (ms)"], [[k.replace("_", " "), f"{v:.1f}"] for k, v in m.items()],
      "Latency per frame with one face, 640x480, laptop CPU", widths=[8, 4])
    P(f"Footprint: detector {fp['yunet']:.2f} MB + recogniser {fp['sface']:.1f} MB; one student's "
      f"encrypted templates take a few tens of KB, so a class of 50 needs well under 5 MB. Model "
      f"and database together fit easily on a Raspberry Pi-class device. The default mode decides "
      f"after {config.FREESTYLE_FRAMES} recognised frames: about "
      f"{config.FREESTYLE_FRAMES * m['total_per_frame'] / 1000:.2f} s of computation on this laptop "
      f"with a local camera, and about 1-2 s in Google Colab, where the browser round trip limits "
      f"the live view to a few frames per second (about 2 in our tests). A step-up (or strict mode) adds the "
      f"head-turn challenge, 3-6 s of the student's time, capped at {config.CHALLENGE_TIMEOUT_S:g} s "
      f"after the first straight look; that, not computation, then dominates entry time (Section 8).")
H("6.7 Fairness", 2)
if OWN and OWN.get("fairness"):
    rows = [[attr, g, r["n_people"], r["n_probes"], pct(r["recall"]), pct(r["FRR_at_T_ACCEPT"]),
             pct(r["review_rate_known"])]
            for attr, groups in OWN["fairness"].items() for g, r in groups.items()]
    T(["Attribute", "Group", "People", "Probes", "Recall", "FRR @T_accept", "Review"], rows,
      "Results by subgroup (own data, self-reported in metadata.csv)",
      widths=[2.6, 2.4, 1.8, 1.8, 2.2, 2.8, 2.2], size=8.5)
    avg = OWN["verification"]["operating_points"]["T_ACCEPT"]["FRR"]
    parts = []
    for attr, hi, lo in fairness_gaps():
        parts.append(f"by {attr}, the share of genuine probes below T_accept ranges from {pct(lo[1])} "
                     f"({lo[0]}, {lo[2]} people) to {pct(hi[1])} ({hi[0]}, {hi[2]} people)")
    small = sorted({g for groups in OWN["fairness"].values() for g, r in groups.items()
                    if r["n_people"] < 10})
    joined = "; ".join(parts)
    s = (f"Across all enrolled students {pct(avg)} of genuine probes fall below T_accept. "
         + (joined[0].upper() + joined[1:] + ". " if parts else ""))
    flagged = [r for r in decision()[1] if r.startswith("students with")]
    s += (("This exceeds our target of at most twice the average: " + "; ".join(flagged) + ". ")
          if flagged else "No group exceeds our target of at most twice the average FRR. ")
    if small:
        s += (f"Groups with fewer than 10 people ({', '.join(small)}) give very wide uncertainty: "
              f"one or two people with unusual photos can move their rate by tens of points, so "
              f"these results are indicative only, not proof of fairness. ")
    s += ("Because uncertain matches go to review instead of being rejected, a weaker group costs "
          "the teacher more manual checks rather than causing more false absences.")
    P(s)
else:
    P("LFW has no reliable demographic labels in the scikit-learn release, so fairness "
      + ("could only be measured on our own data." if FINAL else
         "is measured only on our own data, using the self-reported fields in metadata.csv."))
    TODO("fill metadata.csv (MANUAL_STEPS.md Step 7) and rerun notebook section 5: the fairness "
         "tables by gender, skin tone and glasses and their discussion appear here.",
         final="We did not collect demographic details from our volunteers, and with a handful of "
               "people any subgroup comparison would be noise, so we report no subgroup numbers. "
               "Published evaluations (NIST FRVT Part 3) show that face recognition error rates can "
               "differ by demographic group, so a real deployment must measure this on its own "
               "students first. Our design limits the harm: a weaker match leads to teacher review, "
               "never to an automatic absence, and every flag is explained.")
H("6.8 Error analysis", 2)
if LFW:
    e = LFW["errors"]
    P("The figure below shows the hardest LFW cases. The lowest-scoring genuine pairs ("
      + ", ".join(f"{n} {s:.2f}" for n, s in e["false_rejects"][:3])
      + ") combine strong pose change, occlusion or large age gaps. The highest-scoring impostor "
        "pairs (" + ", ".join(f"{n} {s:.2f}" for n, s in e["false_accepts"][:2])
      + ") are people of similar age, ethnicity and pose, often in similar photos. This is why "
        "we use a margin rule and a review zone rather than a single threshold. Genuine scores "
        "close to zero usually mean the detector picked a different face in the picture (a "
        "second person near the centre) or a labelling error in LFW itself, not a pure "
        "recognition failure.")
    F(FIG / "lfw_error_analysis.jpg", "Hardest false rejects (top) and false accepts (bottom) on LFW.", 16)
if OWN:
    cases = OWN.get("error_cases", [])
    if cases:
        from collections import Counter
        by_kind = Counter(c["kind"] for c in cases)
        by_cond = Counter(c["condition"] for c in cases)
        probs = Counter(p for c in cases for p in c["problems"])
        n_cond = {c: r["n"] for c, r in OWN["per_condition"].items()}
        worst = max(by_cond, key=lambda c: by_cond[c] / max(1, n_cond.get(c, 1)))
        s = (f"On our own data {len(cases)} of {OWN['n_probes']} test frames "
             f"{'was' if len(cases) == 1 else 'were'} not handled correctly: " + ", ".join(f"{v} {k}" for k, v in by_kind.most_common()) + ". "
             f"By condition: " + ", ".join(f"{k} {v} of {n_cond.get(k, '?')}" for k, v in by_cond.most_common())
             + f". The hardest condition was {worst}.")
        if probs:
            s += (" The quality check found these problems in the failed frames: "
                  + ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in probs.most_common()) + ". ")
        missed = [c["score"] for c in cases if c["kind"].startswith("missed") and c["score"] is not None]
        if missed:
            n_rev, n_unk = by_kind.get("missed (REVIEW)", 0), by_kind.get("missed (UNKNOWN)", 0)
            rng_s = (f"{missed[0]:.2f}" if len(missed) == 1 else
                     f"{min(missed):.2f}-{max(missed):.2f} (median {sorted(missed)[len(missed) // 2]:.2f})")
            s += (f" Missed genuine frames scored {rng_s}; {n_rev} went to the teacher's review "
                  f"queue and {n_unk} {'was' if n_unk == 1 else 'were'} treated as unknown.")
        if by_kind.get("wrong student") or by_kind.get("stranger accepted"):
            s += (" Every false accept is listed in the figure; these are the cases that matter most, "
                  "and they are the reason to keep T_accept strict and the margin rule on.")
        else:
            s += " No frame was auto-accepted as the wrong student or as a stranger."
        P(s)
        if (PFIG / "own_error_cases.jpg").exists():
            F(PFIG / "own_error_cases.jpg", "Failure cases on our own data (up to 12).", 14)
    else:
        P(f"On our own data every one of the {OWN['n_probes']} test frames was handled correctly "
          f"(no wrong student, no stranger accepted, no genuine student missed), so there is no "
          f"own-data failure to show; the LFW cases above show where the model breaks.")

# ======================================================== 7. operating point ====
H("7. Recommended configuration and operating threshold")
if LFW:
    ops = LFW["verification"]["operating_points"]
    top_imp = LFW["errors"]["false_accepts"][0][1]
    P(f"We set T_accept = {config.T_ACCEPT}. The 1:1 FAR = 0.1% point on LFW is "
      f"{ops['FAR=0.1%']['threshold']:.3f}, but attendance is a 1:N search: with N = 40 students a "
      f"stranger gets 40 chances to exceed the threshold, so the per-person false-accept risk is "
      f"roughly N times the 1:1 FAR. We therefore placed T_accept above the highest impostor score "
      f"seen in all 3,000 LFW impostor pairs ({top_imp:.3f}), inside the plateau of the open-set "
      f"sweep where no stranger is auto-accepted and recall is still 100%. At {config.T_ACCEPT} the "
      f"1:1 FAR is {pct(ops['T_ACCEPT']['FAR'], 2)} (none of 3,000; the 95% upper bound is "
      f"0.1%) and FRR is {pct(ops['T_ACCEPT']['FRR'], 2)}. Genuine students below it are not "
      f"rejected: T_review = {config.T_REVIEW} sits at the EER point ({ops['EER']['threshold']:.3f}), "
      f"and everything between the two goes to the teacher. The library's default threshold "
      f"(0.363) gives 1:1 FAR {pct(ops['opencv_default_0.363']['FAR'], 2)}, which is too lenient "
      f"for 1:N use.")
if OWN:
    op = OWN["verification"]["operating_points"]
    if op["T_ACCEPT"]["FAR"] <= 0.001:
        P(f"Re-check on our own data: at T_accept = {config.T_ACCEPT} the own-data FAR is "
          f"{pct(op['T_ACCEPT']['FAR'], 2)} (target <= 0.1%; the FAR = 0.1% point on our data is "
          f"{op['FAR=0.1%']['threshold']:.3f}), so the threshold chosen on LFW holds for our class and "
          f"we kept it. The own-data FRR at T_accept is {pct(op['T_ACCEPT']['FRR'], 2)}; these students "
          f"are not rejected but sent to review.")
    else:
        TODO(f"the own-data FAR at T_accept {config.T_ACCEPT} is {pct(op['T_ACCEPT']['FAR'], 2)}, above "
             f"the 0.1% target. Set T_ACCEPT in config.py to {op['FAR=0.1%']['threshold']:.2f}, rerun "
             f"the section 5 cells and rebuild the report.")
T(["Setting", "Value", "Justification"], [
    ["Detector / embedder", "YuNet + SFace", "Section 5; fast enough on CPU with headroom"],
    ["Matching strategy", config.MATCH_STRATEGY, "Ablation table, Section 6.3"],
    ["Templates per student", f"10-{config.ENROLL_MAX_TEMPLATES}, no augmentation", "Ablation: recall saturates at 3; augmentation raised FPIR"],
    ["T_accept / T_review / margin", f"{config.T_ACCEPT} / {config.T_REVIEW} / {config.MIN_MARGIN}", "Above every LFW impostor score (1:N safety); review zone from the EER"],
    ["Quality gate", "on", "Blurred / dark / side faces go to review, never auto-accepted"],
    ["Liveness", (f"mark + flag: texture check on every mark, doubtful ones to the teacher's "
                  f"queue; {config.FREESTYLE_VOTES} of {config.FREESTYLE_FRAMES} frames ACCEPT"
                  if config.LIVENESS_MODE == "flag" else
                  f"adaptive: texture check, head turns if doubtful; {config.FREESTYLE_VOTES} of "
                  f"{config.FREESTYLE_FRAMES} frames ACCEPT" if config.LIVENESS_MODE == "adaptive" else
                  f"{config.LIVENESS_MODE}: {config.CHALLENGE_STEPS}-step challenge AND texture"),
     "No instructions, no real student rejected by an uncertain check; 'adaptive' / 'both' for exams (Sections 5.2, 6.4, 8)"],
    ["Retention", f"{config.TEMPLATE_RETENTION_DAYS} days templates", "One semester; consent form"],
], "Final configuration", widths=[4, 5, 7])

# ======================================================== 8. conflicts ====
H("8. Handling the conflicting requirements")
for lead, s in [
    ("Accuracy vs speed. ", "SFace is a compact model. Larger models such as ArcFace-R100 are "
     "more accurate on hard benchmarks but several times slower and larger. Our measured latency leaves "
     "headroom, but the accuracy we already have on a 40-50 student gallery is enough, and the "
     "teacher review covers the rest. We chose the small model and spend the spare time budget "
     "on liveness instead."),
    ("Security vs convenience. ", "Instead of one threshold we use two. Auto-accept is strict "
     "(FAR <= 0.1%), so proxies are very unlikely, and genuine students who fall below it are "
     "sent to review, not rejected. The convenience cost is a few clicks for the teacher, "
     "measured by the review rate."),
    ("Spoof resistance vs usability. ", "This is the trade-off we changed our mind on. The "
     "head-turn challenge is the stronger defence, but in real use it added several seconds per "
     "student, failed real students on a low-quality webcam at a low frame rate, and annoyed "
     "users. Texture alone was convenient but weak across devices (Section 6.4). We therefore "
     "deploy mark + flag: no instructions and no blocking (about 1-2 s per student), and the "
     "teacher checks the flagged marks, so the cost of security is a few clicks for suspicious "
     "cases instead of a hurdle for every student. The price is that a good photo can be marked "
     "until the teacher reviews the flag. The teacher can switch to 'adaptive' or 'both' with "
     "one setting, for example for an exam or after a proxy incident."),
    ("Utility vs privacy. ", "We store embeddings, not images. The price is that changing the "
     "model (a new SFace version) requires every student to re-enrol, because old templates "
     "cannot be converted. We accept that cost because a leaked image database is permanent "
     "harm, while re-enrolment takes two minutes."),
    ("Fairness vs average accuracy. ", "We report error rates per subgroup and use the review "
     "zone, so a subgroup with lower scores gets more manual checks rather than more false "
     "absences. If one group's FRR were much higher, we would lower T_review for everyone "
     "rather than tune thresholds per group, which would mean treating students differently "
     "by demographic."),
]:
    P(s, bold_lead=lead)

# ======================================================== 9. recommendation ====
H("9. Deployment recommendation")
dec, why = decision()
if not OWN and FINAL:
    P(f"Decision: {dec}. It rests on the public benchmark, our anti-spoof results and the live "
      f"demonstration; recognition numbers on our own class are still missing (Section 6.5), so "
      f"the first step is a supervised pilot in one course.")
elif not OWN:
    P(f"Decision: {dec} (provisional: it is re-derived automatically from the own-data results).")
elif why:
    P(f"Decision: {dec}. The system works, but our own measurements miss a target we set in "
      f"Section 1: " + "; ".join(why) + ". We would run a supervised pilot (the teacher checks "
      "every list) and fix these points before any wider use. Even then, the conditions below apply.")
else:
    met = ["FAR at T_accept <= 0.1%"]
    met += ["worst-case APCER <= 10% with BPCER <= 10%"] if LIV else []
    met += ["no subgroup above twice the average FRR"] if fairness_gaps() else []
    unchecked = ([] if LIV else ["liveness (no spoof data)"]) + \
                ([] if fairness_gaps() else ["fairness (no subgroup data)"])
    P(f"Decision: {dec}. On our own class data the system meets the targets of Section 1 that we "
      f"could measure ({', '.join(met)})"
      + (f"; not measured: {', '.join(unchecked)}" if unchecked else "") + ".")
P("The recognition accuracy and speed are sufficient, and the open-set design plus review zone "
  "keep the most damaging error (proxy attendance) rare. But a biometric attendance system is "
  "only acceptable if:")
for s in ["participation is opt-in, and students who decline are marked by the normal roll-call "
          "with no disadvantage;",
          "the system never marks anyone absent on its own: the teacher confirms the final list, "
          "and a student can appeal any record within a fixed period (e.g. 7 days) through the "
          "admin page or the course teacher;",
          "the deployment meets the targets in Section 1 on the institution's own data and is "
          "re-evaluated each semester, including the per-subgroup error rates;",
          "templates are deleted at the end of each semester, and the key and database are "
          "managed by IT, not by individual teachers;",
          "a written policy forbids any use beyond lecture attendance (no tracking on campus, no "
          "sharing with third parties)."]:
    B(s)
P("We would not deploy it as a fully automatic, mandatory system. The remaining spoofing risk "
  "(a good video replay, 3-D masks), the small-sample fairness evidence and the permanence of "
  "biometric harm do not justify it, given that a QR code with a teacher's visual check is a "
  "cheaper, non-biometric alternative for many courses.")

# ======================================================== 10. ethics ====
H("10. Ethical and legal discussion")
for lead, s in [
    ("Consent. ", "Consent must be free. In a classroom the teacher has power over students, so "
     "consent is only meaningful if refusing has no consequences and an equal alternative exists."),
    ("Data minimisation and retention. ", "We collect the minimum (embeddings and a roll number) "
     "and delete it at the end of the semester. The GDPR (Art. 9) treats biometric data as a "
     "special category that needs explicit consent, purpose limitation and strong security, and "
     "Pakistan's proposed Personal Data Protection Bill follows the same principles. Our design "
     "follows them regardless of which law formally applies."),
    ("Surveillance and function creep. ", "A camera that identifies students can easily be "
     "extended to track them in corridors or record behaviour. The system stores no video, runs "
     "only at the classroom door during lectures, and its purpose is fixed in the consent form."),
    ("Breach risk. ", "Face templates cannot be revoked like a password. Encryption, key "
     "separation, retention limits and an access log reduce but do not remove this risk."),
    ("Bias. ", "Face recognition models have shown higher error rates for some demographic "
     "groups (Grother et al., NIST FRVT 2019). We measure this on our own class, but 30-50 "
     "people are too few to rule out a gap, which is another reason to keep a human in the loop."),
    ("Manual fallback and appeals. ", "Every automatic decision can be reviewed and corrected by "
     "the teacher, every correction is logged, and students can see and contest their record."),
]:
    P(s, bold_lead=lead)

# ======================================================== 11. limits ====
H("11. Limitations and future work")
for s in (["Recognition was not measured on separate test sessions of our own class; this needs "
           "a few weeks of real lectures with more volunteers before any wider use."]
          if FINAL and not OWN else []) + [
          "The own dataset is small and from one camera; results may not transfer to other rooms or cameras.",
          "Hand-crafted texture features generalise poorly across cameras: on the public samples all five "
          "classifiers we tried (and richer colour-LBP features) stayed at a per-recording error of about "
          "20-30%. A CNN trained on a large anti-spoofing set, plus more of our own webcam recordings, "
          "would be the next step.",
          "The texture model is trained on our own few attack instruments (one printer, a few phones); "
          "an unseen screen type may get through. A CNN trained on a public anti-spoofing dataset "
          "(e.g. CelebA-Spoof, OULU-NPU) would generalise better.",
          "Mask robustness relies on the general model; a mask-aware embedding or periocular matching "
          "would help.",
          "Appearance changes over a semester are only partly covered; periodic template updates from "
          "confirmed high-confidence matches would track them (with care to avoid template poisoning).",
          "No defence against 3-D masks or camera-feed injection; an IR / depth camera would add one. "
          "A strongly bent print is stopped only by the texture check; dense landmarks (e.g. "
          "cheek-to-nose depth over many points) would make the geometric test stricter.",
          "Continuous attendance during the lecture and a comparison with QR / RFID on cost, speed and "
          "fairness are natural extensions."]:
    B(s)

# ======================================================== refs ====
H("References")
for r in ["Huang, G. B., Ramesh, M., Berg, T., & Learned-Miller, E. (2007). Labeled Faces in the Wild. UMass Amherst Tech. Report 07-49.",
          "Wu, W., Peng, H., & Yu, S. (2023). YuNet: A tiny millisecond-level face detector. Machine Intelligence Research, 20, 656-665.",
          "Zhong, Y., Deng, W., Hu, J., Zhao, D., Li, X., & Wen, D. (2021). SFace: Sigmoid-constrained hypersphere loss for robust face recognition. IEEE TIP, 30, 2587-2598.",
          "Boulkenafet, Z., Komulainen, J., & Hadid, A. (2016). Face spoofing detection using colour texture analysis. IEEE TIFS, 11(8), 1818-1830.",
          "Ojala, T., Pietikainen, M., & Maenpaa, T. (2002). Multiresolution gray-scale and rotation invariant texture classification with local binary patterns. IEEE TPAMI, 24(7), 971-987.",
          "ISO/IEC 30107-3:2017. Biometric presentation attack detection - Part 3: Testing and reporting.",
          "ISO/IEC 19795-1:2021. Biometric performance testing and reporting - Part 1: Principles and framework.",
          "Grother, P., Ngan, M., & Hanaoka, K. (2019). Face Recognition Vendor Test Part 3: Demographic Effects. NISTIR 8280.",
          "Regulation (EU) 2016/679 (General Data Protection Regulation), Article 9.",
          "TrainingDataPro (2023). printed_photos_attacks and anti-spoofing_replay (free samples). Hugging Face datasets, CC BY-ND 4.0 / CC BY-NC-ND 4.0.",
          "OpenCV, scikit-learn, Flask and cryptography open-source libraries."]:
    doc.add_paragraph(r, style="List Number")

H("Appendix: Individual contributions")
P("See docs/Individual_Contribution.docx (signed by all members).")

out = config.REPORT_PATH
out.parent.mkdir(parents=True, exist_ok=True)
doc.save(out)
print("saved", out)
