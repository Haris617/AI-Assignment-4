# What You Must Do Manually: Step by Step (Google Colab)

Everything runs in **Google Colab** from one notebook: `Attendance_Colab.ipynb`.
Your laptop is only used to upload the folder once and to record the screen for the demo.
The code, the public-benchmark results and most of the report are already done.

**Total time:** about 2 class periods for recording, 1 evening for spoofs, 1 day for writing and the demo.
**Split the work:** one member handles consent forms, one films, one uploads and renames files, one writes.

---

## Step 0: Put the project in Google Drive (once, 10 minutes)

1. Go to **drive.google.com** → **My Drive** → **New** → **New folder** → name it exactly `AI Assignment 4`.
2. Open that new folder.
3. On the laptop, open the `AI Assignment 4` folder, select **everything except `.venv`**
   (Ctrl + A, then Ctrl + click `.venv` to unselect), and drag it into the Drive folder in the browser.
4. Wait until the upload panel at the bottom right says all items are uploaded.

**Two folders, two rules:**

| Folder | Holds | Sharing |
|---|---|---|
| `AI Assignment 4` | code, notebook, docs, public LFW results | open source: you may share it by link |
| `AI Assignment 4 - PRIVATE` (cell 1 creates it) | the videos (encrypted), roster, database, keys, own-data results, the filled report | **group members only**: Share → add each member's Gmail. Under *General access* it must say **Restricted**. Never "Anyone with the link". |

Never put videos or photos of people into the public folder. In Colab, use **Edit → Clear all outputs**
before sharing the notebook, so no webcam image stays saved in it.

## Step 1: Open the notebook

1. In Drive, double-click `Attendance_Colab.ipynb` → **Open with** → **Google Colaboratory**.
   *(If Colaboratory is not in the list: Open with → Connect more apps → search "Colaboratory" → Install.)*
2. Run cells by clicking the ▶ button on each cell, from the top.
3. **Every time you open the notebook**, run **cell 1** (setup), **cell 1b** (data password) and **cell 2** (webcam helpers) first.
   - Cell 1 asks for Google Drive access → click **Connect to Google Drive** and allow.
   - Cell 1b asks for the **group data password**. The very first time, you choose it (10+ characters, typed twice).
     All raw videos are encrypted with it. Every member uses the same one. Tell it to members **in person**,
     never write it in the notebook, a chat or a file. **If it is lost, the videos can't be opened any more.**
4. **Once only:**
   - **Cell 3**: type a teacher password (8+ characters) and press Enter. Remember it.
   - **Cell 3b**: creates the empty data folders in `AI Assignment 4 - PRIVATE/data/own/...`.
5. When a cell uses the webcam, the browser asks for camera permission → **Allow**.

---

## Step 2: Paperwork (before any recording)

1. Open `docs/Consent_Form.docx` in Word and fill in the blanks:
   - group number
   - course teacher's name
   - the **deletion date** (last day of the semester)
   - a **contact** name and email for withdrawal
2. Print **45 copies**: 30+ enrolled volunteers, 10 "unknown" people, and spares.
3. Show the plan to your teacher and get approval (the assignment's week-2 milestone).
4. Every volunteer reads the form, ticks the boxes they agree to, and signs.
   - The group leader keeps the signed forms. **Never** upload or photograph them.
   - Note who **did not** tick "spoofing tests" or "fairness details", and leave them out of Steps 6 and 7.
5. Everyone is identified by **roll number** in file names. Never use names.

---

## Step 3: Phone setup

- Install the **Google Drive** app on the phone you film with and log in to the account that holds the project.
- **iPhone:** Settings → Camera → Formats → **Most Compatible**.
- **Android:** normal video mode, 1080p, 30 fps. Turn beauty, portrait and filter modes off.
- Film **landscape**, at face height, about **1 metre** away, with **one person per video**.

**All `data/own/...` paths below are inside `AI Assignment 4 - PRIVATE`, never inside the public project folder.**

**How to upload and rename from the phone:**
Drive app → open `AI Assignment 4 - PRIVATE` → `data` → `own` → the right folder → **+** → **Upload** → pick the video.
Then tap **⋮** next to the file → **Rename** → type the roll number (keep `.mp4` / `.mov` at the end).

**Straight after every upload session (the videos are not encrypted until you do this):**
1. In Colab run cells **1**, **1b**, then **3d**. It encrypts every new video (`.mp4` → `.mp4.enc`) and deletes the original.
2. drive.google.com → **Bin** → **Empty bin** (the deleted originals sit there otherwise).
3. On the phone, delete the videos from the gallery **and** from *Recently deleted*.
   If Google Photos backs up the camera, delete them in Google Photos (and its Bin) as well.

---

## Step 4: Record enrollment (class period 1)

For **each of 30+ volunteers**, record **one 10–15 second video**:

| Seconds | What the person does |
|---|---|
| 0–3 | Look straight at the phone, neutral face |
| 3–6 | Slowly turn the head left, back to the centre, then right |
| 6–9 | Chin slightly up, then slightly down |
| 9–12 | Smile |
| 12–15 | If they wear glasses: take them off and look straight |

- Normal classroom light, not against a bright window.
- Upload to **`data/own/enroll/`** and rename it to the roll number, e.g. `01-134231-001.mp4`.
- The scripts take 12 frames from each video, which covers the "10+ images per person" requirement.

---

## Step 5: Record the test sessions (different day, different places)

For **every enrolled person**, record a **5–10 second** clip in each situation.
At least 3 situations are required; do all 4 if you can:

| Upload to | How to record it |
|---|---|
| `data/own/test/classroom/` | Person sitting at a desk, phone on a table at the front, normal lights |
| `data/own/test/corridor/` | Person walks slowly toward the phone in the corridor |
| `data/own/test/low_light/` | Classroom lights **off**, window light only, or the back row in the evening |
| `data/own/test/mask/` | Wearing a mask, **or** sunglasses, **or** a cap (write down which) |

- Rename each to the roll number: e.g. `data/own/test/low_light/01-134231-001.mp4`.
- Make it imperfect on purpose (side angles, movement, uneven light). The assignment asks for that.
- If someone's look changed since enrollment (haircut, beard, glasses), **write it down** for the report.

**The 10 unknown people:** 10 people who **signed consent but are NOT enrolled**. Record one 5–10 s clip each in the classroom.
Upload to `data/own/test/classroom/` named `unknown_01.mp4`, `unknown_02.mp4`, ... `unknown_10.mp4`.

---

## Step 6 (optional): Record spoofs with your own webcam (group members only)

**You can skip this step.** The anti-spoof model is trained on free public spoof samples (the first cell of
section 5 downloads them), and the report uses their results. Your own clips only make it more reliable for
*your* webcam and add an own-camera table to the report.

Use **3–5 group members** who ticked "spoofing tests". Record with the **same laptop webcam you will use in the demo**,
so the system learns that camera.

### 6a. Prepare the fake faces (for each member)
1. Take a clear, front-facing **photo** of them with the phone, in good light.
2. **Print** it in colour on A4, with the face about 15 cm tall (a print shop or the department printer).
3. With the phone, record a 10 s **video** of them turning their head left-right-left. You'll replay it.

### 6b. Record in the notebook (cell **3c**)
In cell 3c set `ROLL` to the member's roll number and `KIND` to one of the values below, then run it,
click **Start recording**, and do what the line above the camera says. **Run the cell 8 times per member**
(at least once per `KIND`; running a `KIND` again adds an extra take, nothing is overwritten, and more
`liveness/real` takes make the texture model more reliable on a low-quality webcam).
When holding a photo or phone, **keep your own face out of the picture**: the real face behind it would be learnt as an attack.

| `KIND` | What is in front of the webcam |
|---|---|
| `liveness/real` | The real person, moving naturally |
| `liveness/print` | The printed photo, held by hand. Move it a bit; flat in one take, **strongly bent** (curved) in another |
| `liveness/screen` | The photo on the phone screen, full brightness |
| `liveness/video` | The head-turn video from 6a, playing on the phone |
| `challenge/real` | The real person turns **Left → centre → Right → centre → Left → centre** (their own left) |
| `challenge/print` | The printed photo, tilted left, right, left |
| `challenge/screen` | The phone photo, tilted left, right, left |
| `challenge/video` | The head-turn video playing on the phone |

The clips are saved straight into the private folder, already encrypted and with the right names.
4 members × 3 attack types × about 30 samples per clip ≈ 360 spoof samples, well over the 100 required.

> Only attack your own group's test accounts, never a real university system.

---

## Step 7: Make the two small files (Google Sheets)

1. Open **sheets.google.com** → blank sheet. Type:

   | roll_no | name |
   |---|---|
   | 01-134231-001 | Ali Khan |
   | 01-134231-002 | Sara Ahmed |

2. **File → Download → Comma-separated values (.csv)**.
3. Upload it to `AI Assignment 4 - PRIVATE/data/own/` in Drive and rename it to exactly **`roster.csv`**.
   Then delete the downloaded copy from the laptop's Downloads folder.
4. Do the same for **`metadata.csv`** (only people who ticked "fairness details"; leave a cell empty if they didn't):

   | roll_no | gender | skin_tone | glasses |
   |---|---|---|---|
   | 01-134231-001 | M | III-IV | yes |
   | 01-134231-002 | F | I-II | no |

   `skin_tone` groups: `I-II` (light), `III-IV` (medium), `V-VI` (dark). Each person chooses their own group.

---

## Step 8: Run everything in the notebook (one evening, mostly waiting)

Run cells **1**, **1b** and **2**, then in order:

1. **Cell 4a**: enrolls everyone from the `enroll/` videos. It prints a line per person; each should say `OK`.
   If one says `NOT ENROLLED` or `ENROLLED with only N templates`, record that person's enrollment video again
   with better light (and a slow, full head movement), upload, run 3d, then 4a again.
2. **Section 5, first cell**: trains the anti-spoof (texture) model and makes the spoof tables. It downloads free public spoof samples once (~2 GB, a few minutes) and adds your own spoof clips from Step 6, so it also works before you have recorded any. Run 7a again afterwards.
3. **Section 5, second cell**: recognition results on your test sessions (a few minutes).
4. **Section 5, third cell**: the threshold check. If it prints `OK`, go on.
   If it says *Raise T_ACCEPT to 0.xx*:
   - Click the **folder icon** on the left of Colab → `drive` → `MyDrive` → `AI Assignment 4` → double-click `config.py`.
   - Change the line `T_ACCEPT = 0.45` to the printed number, then press **Ctrl + S**.
   - Menu **Runtime → Restart session**, run cells 1, 1b and 2 again, then rerun the second and third cells of section 5.
5. **Cell 6**: builds `AI Assignment 4 - PRIVATE/report/Report.docx` with all your results written in.
   It is in the private folder because it shows face crops of your volunteers (error cases).

> **Important:** cell 6 **overwrites** `Report.docx`. Do all the runs first.
> Then, in Drive, right-click `AI Assignment 4 - PRIVATE/report/Report.docx` → **Make a copy** → rename it `Report_FINAL.docx`, and write only in the copy.

---

## Step 9: Try the live system and take screenshots

1. **Enroll your group members live** (optional, if they weren't in Step 4): cell **4b**.
   Set `ROLL` and `NAME`, run it, and click **Capture** for each of the 12 poses shown.
2. **Cell 7a**: set `COURSE` (e.g. `CSC-325`) and run it once (and again after enrolling someone new).
3. **Cell 7b**: the **live camera**. Run it once and leave it running; people come in front of the camera one after another.
   - Allow the camera when the browser asks. A box with the name appears on each face.
   - **Adaptive (default, `LIVENESS = 'adaptive'` in 7a):** just look at the camera for about a second. No instructions.
     After 3 frames you are marked **PRESENT** if at least 2 of them confidently match you and the anti-spoof (texture) check is confident.
     **Only if that check is unsure** does it ask *you* to turn your head (the turn meter appears in the grey line). A real person
     passes in a few seconds; a photo or phone screen cannot. The better the check is trained (your enrollment videos, your
     own spoof clips), the fewer real people are asked.
   - The result appears in red above the video: **PRESENT**, **ALREADY MARKED**, **REVIEW**, **UNKNOWN** or **SPOOF?**, with the reason after the dash.
   - **REVIEW instead of PRESENT?** The reason says why:
     - `image problems: blurry` / `too_dark`: more light on your face, sit closer, clean the webcam lens.
     - `low confidence` (score 0.30-0.45): your enrollment is weak. Enroll yourself again with **4b** in the same place and light, then run 7a again.
   - **Train the anti-spoof model before using 7b** (first cell of section 5; it works with the public samples alone, no
     recording needed). Until it is trained there is **no** spoof protection: a photo of an enrolled student will be marked. 7a warns you.
     Run it again after uploading your classmates' enrollment videos (they teach it what real faces of your class look like),
     and again if you record own spoof clips (Step 6, optional but they help most for *your* webcam).
   - **Strict mode** (`LIVENESS = 'both'` in 7a): head turns for everyone.
     The grey line is then a turn meter (`turn 1/3 LEFT: now +0.07, need +0.18`): turn until "now" passes "need", then back to the centre.
     If your real face gets SPOOF? there, the reason says what happened (timeout, turned the wrong way, discontinuous motion).
   - Click **Stop** when finished. After any change to `config.py`: Restart session, then cells 1, 1b, 2, 7a.
4. **Cell 7c** (class photo): upload a group photo; every face gets a box and a result.
5. **Cell 8**: prints a link. Open it and log in with your Step 1 password. This is the admin website:
   - sessions and roster
   - "Needs manual confirmation" queue
   - corrections
   - CSV export
   - delete-on-request
   - access log
6. *(Optional)* Screenshots of your own runs (Win + Shift + S) for the demo slides. The report already contains
   screenshots of the interface made with public LFW photos, so you don't have to put your faces in it.

---

## Step 10: Finish the report (`AI Assignment 4 - PRIVATE/report/Report_FINAL.docx`)

The report **writes itself**: cell 6 turns your results into the text (executive summary, dataset description with
recording dates and phone model from the video files, own-data results, liveness, fairness, error analysis,
threshold check and the deploy / pilot-only decision). Page 1 is already the assignment's front page with the CLO table.

Download `Report_FINAL.docx` from Drive and open it in **Word** (Google Docs can break the formatting), then:
1. **Page 1:** type the group number, all names and roll numbers on the three lines.
2. Press Ctrl + F and search for **ACTION NEEDED**. A yellow box only appears if some data is missing
   (for example no spoof clips, or no `metadata.csv`); it says which step to do. Do it, rerun section 5 and cell 6.
   With all data in place there are none.
3. Check the page count is **12–18** (Word status bar).
4. Every member reads the whole report. In the viva anyone can be asked about any part,
   and the numbers in it must be the ones your own runs produced.

---

## Step 11: Contribution statement

Open `docs/Individual_Contribution.docx`, edit the rows to show what each person **really** did, adjust the percentages, and get everyone to sign.

---

## Step 12: Record the demo video (max 10 minutes)

Record the screen with **Win + G** (Xbox Game Bar) or OBS Studio while you use the notebook.

| Time | Show |
|---|---|
| 0:00–1:00 | Who you are, the problem, and that it runs in Google Colab |
| 1:00–2:00 | Enroll one member live (cell 4b) |
| 2:00–3:30 | Cell 7b live camera (adaptive): a real person looks at the camera → PRESENT; stays → ALREADY MARKED |
| 3:30–4:00 | Same live view, a non-enrolled person steps in → UNKNOWN |
| 4:00–6:00 | **Live spoofing** (adaptive mode): show a printed photo and a phone photo → the system asks for head turns → the photo cannot do them → **SPOOF?**. Then a replayed video. Explain why real students are only rarely asked to turn |
| 6:00–6:30 | Cell 7c (class photo): many faces at once |
| 6:30–8:00 | Admin website (cell 8): confirm a review case, correct a record, export CSV, delete a student, access log |
| 8:00–9:30 | Results in the report: EER, ROC/DET figure, APCER/BPCER table, threshold choice, recommendation |

Rehearse once. Silence notifications. Have the printed photo and the phone video ready.

---

## Step 13: Submit

In Drive, right-click the public `AI Assignment 4` folder → **Download** (Drive makes a zip). It contains no personal data.

Submit:
1. `Report_FINAL.docx` from the private folder (or a PDF of it)
2. the code zip (it includes `README.md` and `Attendance_Colab.ipynb`)
3. `docs/Data_Collection_Protocol.md` (dataset description) + `docs/Consent_Form.docx` (blank template)
4. the demo video
5. the signed `Individual_Contribution.docx`

**Never submit or share** anything else from `AI Assignment 4 - PRIVATE` (raw faces, roster, database, keys).

---

## Step 14: After the course

In Drive, delete the whole `AI Assignment 4 - PRIVATE` folder, then open **Bin** → **Empty bin**, as promised on the consent form.
If someone asks to withdraw earlier: use the **Delete data** button on the admin website (Students page), delete their videos in
`AI Assignment 4 - PRIVATE/data/own` (the files starting with their roll number), and empty the Bin.
