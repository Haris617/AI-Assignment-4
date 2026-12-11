# What You Must Do: Step by Step

The code, the anti-spoof model setup, the public results and the report text are **done**.
What is left needs real people: consent forms, recording your classmates, running the notebook, and the demo.
Everything runs in **Google Colab**. Open the notebook with this link (it loads the newest code from GitHub, nothing to upload):
**https://colab.research.google.com/github/Haris617/AI-Assignment-4/blob/main/Attendance_Colab.ipynb**

Each step says **Do** (what you do) and **Done when** (how you know it worked).

---

## Overview

| Step | What | When | Time |
|---|---|---|---|
| 0 | Open the notebook from GitHub | every time | 1 min |
| 1 | First Colab run: passwords and folders | once | 10 min |
| 2 | Consent forms | before any recording | 1–2 days |
| 3 | `roster.csv` and `metadata.csv` | before Step 7 | 20 min |
| 4 | Record enrollment videos (30+ classmates) | class period 1 | 1 period |
| 5 | Record test videos (+ 10 unknown people) | another day / places | 1 period |
| 6 | Upload, rename, encrypt (after every recording day) | after Steps 4 and 5 | 30 min |
| 7 | Enroll everyone (cell 4a) | after Steps 3, 4, 6 | 10 min |
| 8 | Train the anti-spoof model (cell 5a) | after Step 7 | 10 min |
| 9 | Results + report (cells 5b, 5c, 6) | after Step 8 | 20 min |
| 10 | Try the live system + admin site (7a, 7b, 7c, 8) | after Step 8 | 30 min |
| 11 | Finish the report | after Step 9 | 1 hour |
| 12 | Contribution statement | any time | 15 min |
| 13 | Demo video | at the end | 1 hour |
| 14 | Submit | at the end | 15 min |
| 15 | Delete the data | after the course | 5 min |
| (A) | *Optional:* own webcam spoof clips (cell 3c) | any time | 30 min |

**Every time you open the notebook, first run cells `1`, `1b` and `2`** (setup, data password, webcam helpers).

### Two folders, two rules

| Drive folder | Holds | Sharing |
|---|---|---|
| `AI Assignment 4` (old upload of the code) | not needed any more: the notebook loads the code from GitHub | delete it, or leave it |
| `AI Assignment 4 - PRIVATE` | classmates' videos (encrypted), roster, database, keys, own results, the filled report | **group members only.** Share → add each member's Gmail. *General access* must say **Restricted** |

Never put photos or videos of people anywhere else, and never send the PRIVATE folder's link to anyone outside the group.

---

## Step 0: Open the notebook

**Do**
1. Open **https://colab.research.google.com/github/Haris617/AI-Assignment-4/blob/main/Attendance_Colab.ipynb** (bookmark it).
2. Signed in with the Google account that owns `AI Assignment 4 - PRIVATE`.
3. Optional: **File → Save a copy in Drive** if you want your own copy; the link above always has the newest code.

**Done when:** Colab shows *Face-Recognition Attendance - Google Colab*. Cell 1 downloads the code from GitHub each session.

---

## Step 1: First Colab run (passwords and folders)

**Do**
1. Open the notebook (Step 0).
2. Run **cell 1**, then click **Connect to Google Drive** and allow.
3. Run **cell 1b**: choose the **group data password** (10+ characters, typed twice). All classmates' videos are encrypted with it.
   - Every group member uses the same one. Tell it **in person**, never write it in a chat, file or the notebook.
   - **If it is lost, the videos can never be opened again.**
4. Run **cell 2**.
5. Run **cell 3**: choose the **teacher password** (8+ characters) for the admin website.
6. Run **cell 3b**: creates the empty folders in `AI Assignment 4 - PRIVATE/data/own/`.

**Done when:** cell 3b prints *Created AI Assignment 4 - PRIVATE/data/own/...*, and Drive shows the folder `AI Assignment 4 - PRIVATE`.
Share that folder with your group members only (see the table above).

---

## Step 2: Consent forms (before any recording)

**Do**
1. Open `docs/Consent_Form.docx` in Word. Fill in: group number, teacher's name, **deletion date** (last day of the semester), a contact name and email.
2. Print about **45 copies**: 30+ volunteers to enroll, 10 "unknown" people, spares.
3. Show the plan to your teacher and get approval.
4. Every volunteer reads the form, ticks the boxes they agree to, and signs.
   - The group leader keeps the paper forms. **Never** upload or photograph them.
   - Note who did **not** tick "fairness details". They are left out of `metadata.csv` (Step 3).

**Done when:** you hold 30+ signed forms of people to enroll and 10 of people who will NOT be enrolled.

---

## Step 3: `roster.csv` and `metadata.csv` (Google Sheets)

**Do**
1. sheets.google.com → blank sheet. Row 1 exactly `roll_no`, `name`; one row per enrolled student:

   | roll_no | name |
   |---|---|
   | 01-134231-001 | Ali Khan |

2. **File → Download → Comma-separated values (.csv)**. Upload it to `AI Assignment 4 - PRIVATE/data/own/` and rename it to exactly **`roster.csv`**.
3. Same for **`metadata.csv`**: row 1 `roll_no`, `gender`, `skin_tone`, `glasses`. Only people who ticked "fairness details"; leave a cell empty if they didn't want to say.

   | roll_no | gender | skin_tone | glasses |
   |---|---|---|---|
   | 01-134231-001 | M | III-IV | yes |

   `skin_tone`: `I-II` (light), `III-IV` (medium), `V-VI` (dark). Each person picks their own.
4. Delete both downloaded files from the laptop's Downloads folder.

**Done when:** `roster.csv` and `metadata.csv` are in `AI Assignment 4 - PRIVATE/data/own/`.

---

## Step 4: Record enrollment videos (class period 1)

**Phone setup:** landscape, 1080p, normal video mode (no beauty / portrait / filters). iPhone: Settings → Camera → Formats → **Most Compatible**.
Phone at face height, about **1 metre** away, **one person per video**, normal light (not against a bright window).

**Do:** for **each of 30+ volunteers**, one **10–15 second** video:

| Seconds | The person |
|---|---|
| 0–3 | looks straight at the phone, neutral face |
| 3–6 | slowly turns the head left, back to the centre, then right |
| 6–9 | chin slightly up, then slightly down |
| 9–12 | smiles |
| 12–15 | if they wear glasses: takes them off and looks straight |

**Done when:** you have one video per volunteer, and you know which video belongs to which roll number.
(The system takes 12 frames from each video, which covers the "10+ images per person" requirement.)

---

## Step 5: Record test videos (a different day and different places)

**Do:** for **every enrolled person**, a **5–10 second** video in each situation (at least 3 situations; all 4 if you can):

| Situation | How |
|---|---|
| `classroom` | sitting at a desk, phone on a table at the front, normal lights |
| `corridor` | walking slowly toward the phone in the corridor |
| `low_light` | classroom lights off (window light only), or the back row in the evening |
| `mask` | wearing a mask, **or** sunglasses, **or** a cap |

Plus **10 unknown people** (signed consent, NOT enrolled): one 5–10 s video each in the classroom.
Make it imperfect on purpose: side angles, movement, uneven light (the brief asks for that).

**Done when:** every enrolled person has 3–4 test videos, and you have 10 videos of unknown people.

---

## Step 6: Upload, rename, encrypt (after EVERY recording day)

Uploaded videos are **not encrypted** until you do this, so do it the same day.

**Do**
1. Phone: **Google Drive app** → `AI Assignment 4 - PRIVATE` → `data` → `own` → the right folder → **+ → Upload**:

   | Video | Folder | Rename to (tap ⋮ → Rename) |
   |---|---|---|
   | enrollment | `enroll/` | `<roll_no>.mp4`, e.g. `01-134231-001.mp4` |
   | test | `test/classroom/`, `test/corridor/`, `test/low_light/`, `test/mask/` | `<roll_no>.mp4` |
   | unknown person | `test/classroom/` | `unknown_01.mp4` … `unknown_10.mp4` |

   Keep the ending (`.mp4` / `.mov`). Never use names in file names.
2. Colab: run cells **1, 1b, 2**, then **cell 3d**. It encrypts every new video (`.mp4` → `.mp4.enc`) and deletes the original.
3. drive.google.com → **Bin → Empty bin** (the unencrypted originals sit there otherwise).
4. Phone: delete the videos from the gallery **and** from *Recently deleted*. If Google Photos backs up the camera, delete them there and in its Bin too.

**Done when:** cell 3d prints *Encrypted N file(s)*, the Drive folders show only `.enc` files, and the Bin and the phone are empty.

---

## Step 7: Enroll everyone (cell 4a)

**Do:** cells 1, 1b, 2, then **cell 4a**.

**Done when:** every person's line ends in `OK (N templates)`.
- `ENROLLED with only N templates` or `NOT ENROLLED`: record that person's enrollment video again (better light, slow full head movement), do Step 6, run 4a again.
- *roster.csv not found*: do Step 3.

---

## Step 8: Train the anti-spoof model (cell 5a)

The anti-spoof model learns from **free public spoof samples** (downloaded automatically, about 2 GB, onto Colab's own disk, not your Drive)
plus your classmates' **enrollment videos** as examples of real faces of your class.

**Do:** cells 1, 1b, 2, then **cell 5a** (about 10 minutes; most of it is the download).

**Done when:** 5a prints `texture model saved: ... threshold 0.xx`.
- Run it **again** whenever more enrollment videos are added, or if you record own spoof clips (Step A).
- Until 5a has run, the anti-spoof check cannot flag photos (cell 7a then shows a warning).

---

## Step 9: Results and report (cells 5b, 5c, 6)

**Do**
1. **Cell 5b**: recognition results (a few minutes). If `test/` is still empty, it says so and uses a
   *same-session holdout* instead: some of each person's enrollment photos are kept back as test photos and every
   4th person acts as a stranger. The report says this openly; real test photos (Step 5) give better marks.
2. **Cell 5c**: the threshold check.
   - Prints `OK` → go on.
   - Prints *T_ACCEPT raised to 0.xx and saved* → run **5b** and **5c** again (it is saved in the PRIVATE folder,
     nothing to edit). Before using 7a: **Runtime → Restart session**, cells 1, 1b, 2.
3. **Cell 6**: writes the whole report into `AI Assignment 4 - PRIVATE/report/Report.docx`.
   For the copy you hand in, set `FINAL = True` in cell 6 and run it again: gaps in the data become
   honest limitation sentences instead of yellow ACTION NEEDED boxes.
4. In Drive, right-click `Report.docx` → **Make a copy** → rename the copy `Report_FINAL.docx`. Only write in the copy (cell 6 overwrites `Report.docx` every time).

**Done when:** `Report_FINAL.docx` exists in the private `report` folder.

---

## Step 10: Try the live system and the admin website

**Do**
1. **Cell 7a**: set `COURSE` (e.g. `CSC-325`), run it. Run it again after enrolling someone new or after 5a.
2. **Cell 7b**: the live camera. Allow the camera. People come in front of it one after another.
   - Just look at the camera for about a second → **PRESENT** (in red above the video). **No head movement, no instructions**,
     same as 7c.
   - If the anti-spoof check is unsure (a photo, a phone screen, sometimes a real face on a weak webcam), you are still
     marked, the result says **PRESENT (flagged)**, and the teacher finds a *"possible photo / screen"* entry on the admin
     site (cell 8). There the teacher keeps the mark or corrects it to absent.
   - Want to block photos instead of flagging them? In 7a set `LIVENESS = 'adaptive'` (head-turn check only when
     unsure) or `'both'` (head turns for everyone), and run 7a again.
   - Click **Stop** when finished.
3. **Cell 7c**: upload a group photo → every face gets a box and a result.
4. **Cell 8**: open the printed link, log in with the teacher password (Step 1). Look at: sessions, the "Needs manual confirmation" queue, corrections, CSV export, Students (delete button), Access log.

**Done when:** you were marked PRESENT in 7b, a photo of you on a phone gave PRESENT (flagged) and showed up in the
admin site's "Needs manual confirmation" list.

**If 7b doesn't mark you**, read the reason after the dash in the red line:

| Message | What to do |
|---|---|
| `REVIEW ... image problems: blurry / too_dark` | more light on your face, sit closer, clean the webcam |
| `REVIEW ... low confidence` | enroll yourself again with **cell 4b** in the same place and light, then 7a |
| `PRESENT (flagged)` on your real face every time | fine, you are marked. Fewer flags: run 5a after uploading the enrollment videos, or record a few `liveness/real` clips (Step A) and run 5a |
| `UNKNOWN` | you are not enrolled in this database (Step 7 or cell 4b), or 7a was not run again after enrolling |
| `ALREADY MARKED` straight away after restarting Colab | normal: there is one session per course per day and you were marked earlier today. To test again from zero, set `START_EMPTY = True` in 7a, run 7a once, then set it back to `False` |
| asked to turn your head | 7a is set to `'adaptive'` or `'both'`; set `LIVENESS = 'flag'` and run 7a again |
| (strict modes) `head-turn check failed: timeout` | turn further and come back to the centre; set `CHALLENGE_TIMEOUT_S` to 15 in `config.py` if needed |
| (strict modes) `turned the wrong way` every time you turn the right way | your webcam image is mirrored: tell me and I'll flip it |

After any change to `config.py`: **Runtime → Restart session**, then cells 1, 1b, 2, 7a.

---

## Step 11: Finish the report (`Report_FINAL.docx`)

**Do**
1. Download `Report_FINAL.docx` from Drive and open it in **Word** (Google Docs breaks the formatting).
2. **Page 1** (the assignment's front page): type the group number, all names and roll numbers on the three lines.
3. Ctrl + F → search **ACTION NEEDED**. A yellow box appears only if data is missing (e.g. no `metadata.csv`) and says which step to do. Do it, rerun 5b and 6, make a new copy.
4. Check the page count is **12–18** (Word status bar).
5. Every member reads the whole report; anyone can be asked about any part in the viva.

**Done when:** no ACTION NEEDED box is left, page 1 has all names, 12–18 pages.

---

## Step 12: Contribution statement

**Do:** open `docs/Individual_Contribution.docx`, change the rows to what each person **really** did, adjust the percentages, everyone signs.

**Done when:** signed by all members.

---

## Step 13: Demo video (max 10 minutes)

Record the screen with **Win + G** (Xbox Game Bar) or OBS Studio while using the notebook.

| Time | Show |
|---|---|
| 0:00–1:00 | the group, the problem, that it runs in Google Colab |
| 1:00–2:00 | enroll one member live (cell 4b), then cell 7a |
| 2:00–3:30 | cell 7b: a real person looks at the camera → PRESENT; stays → ALREADY MARKED |
| 3:30–4:00 | a non-enrolled person steps in → UNKNOWN |
| 4:00–6:00 | **live spoofing**: printed photo / phone photo / replayed video → **PRESENT (flagged)** → open the admin site: the "possible photo" entry → correct it to absent. Then set 7a to `LIVENESS = 'both'`: the same photo cannot do the head turns → **SPOOF?** |
| 6:00–6:30 | cell 7c: class photo, many faces at once |
| 6:30–8:00 | admin site (cell 8): confirm a review case, correct a record, export CSV, delete a student, access log |
| 8:00–9:30 | the report: EER, ROC/DET, the spoof (APCER/BPCER) table, threshold choice, recommendation |

Rehearse once. Silence notifications. Have the printed photo and a phone with a photo and a video of the person ready.

**Done when:** one video file, at most 10 minutes, with a live spoof attempt.

---

## Step 14: Submit

**Do**
1. Everything is collected in the folder **`Desktop\AI Assignment 4 - LMS Submission`**. Already in it:
   `2_Code.zip`, `3_Dataset_Description.docx`, `3_Consent_Form.docx` (blank template), `5_Individual_Contribution.docx`.
2. Add the two files only you can make:
   - `1_Report.pdf`: open `Report_FINAL.docx` in Word → **File → Save As → PDF**
   - `4_Demo_Video.mp4`: the demo video (Step 13)
3. Fill in and sign `5_Individual_Contribution.docx`.
4. Upload all six files to LMS.

**Never hand in or share** anything else from `AI Assignment 4 - PRIVATE` (videos, roster, database, keys).

---

## Step 15: After the course

**Do:** in Drive, delete the whole `AI Assignment 4 - PRIVATE` folder, then **Bin → Empty bin** (promised on the consent form).

**If someone withdraws earlier:** admin site → **Students** → **Delete data** for that person; delete their files in
`AI Assignment 4 - PRIVATE/data/own` (names start with their roll number); empty the Bin.

---

## Step A (optional): Own webcam spoof clips (cell 3c)

You can skip this: the anti-spoof model already works with the public samples. Own clips make it more reliable for **your** webcam
and add an own-camera table to the report. Only for group members who ticked "spoofing tests"; only attack your own group's accounts.

**Prepare** (per member): a clear front photo printed in colour on A4 (face ~15 cm tall); the same photo on a phone; a 10 s phone video of them turning the head left-right-left.

**Do:** in cell 3c set `ROLL` (roll number) and `KIND`, run it, click **Start recording**, do what the line above the camera says. Running the same `KIND` again adds a new take.
When holding a photo or phone, **keep your own face out of the picture**.

| `KIND` | In front of the webcam |
|---|---|
| `liveness/real` | the real person, moving naturally (record several, the most useful one) |
| `liveness/print` | the printed photo; flat in one take, strongly bent (curved) in another |
| `liveness/screen` | the photo on the phone, full brightness |
| `liveness/video` | the head-turn video playing on the phone |
| `challenge/real` | the real person: Left → centre → Right → centre → Left → centre (their own left) |
| `challenge/print` / `challenge/screen` / `challenge/video` | the photo / phone photo / video, tilted left, right, left |

Then run **5a** again (and 6 for the report).

**Done when:** cell 3c printed *saved encrypted ...* for each clip, and 5a was run again.
