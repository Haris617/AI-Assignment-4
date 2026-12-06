# Data Collection Protocol (own class dataset)

**Do this only after every participant has signed `Consent_Form.docx`.**
Keep the signed forms on paper (or as scans) with the group leader. Never upload them anywhere public.

## Targets (assignment minimums)

| Item | Minimum | Our target |
|---|---|---|
| Enrolled identities (consenting volunteers) | 30-50 | 30+ |
| Enrollment images per identity | 10 | 12 (the webcam enroll script asks for 12 poses x 2) |
| Test sessions in realistic conditions | 3 | 4: classroom, corridor, low light, occlusion (mask / glasses / cap) |
| Unknown / impostor persons (not enrolled) | 10 | 10, with consent, never enrolled |
| Spoof samples (print, phone screen, video replay) | 100 | 150+ (e.g. 10 subjects x 3 attack types x 5) |

Public supplement (allowed by the brief for pretraining / comparison): free spoof samples from
TrainingDataPro on Hugging Face (`printed_photos_attacks`, CC BY-ND 4.0, and `anti-spoofing_replay`,
CC BY-NC-ND 4.0; non-commercial use, never redistributed) train the texture model together with our
own webcam clips and give a public APCER/BPCER benchmark (`eval_liveness.py --public`).

Make the data **deliberately imperfect**: some blur, side angles, uneven light, look-alike
students, glasses on and off, and if possible a second capture a few weeks later
(haircut, beard). Note those cases in `metadata.csv`.

## Where the data lives

The project folder holds only code and public results, so it can be shared as open source.
Everything about real people is kept in a **separate private Drive folder**,
`My Drive/AI Assignment 4 - PRIVATE` (created by notebook cell 1, shared with group members only):
the raw videos, the roster, the attendance database, the keys, the own-data results and the
filled report. Raw videos and photos are stored **encrypted** (`<name>.mp4.enc`, Fernet / AES with a
key derived from the group data password, which is typed in each Colab session and never saved).

## Folder layout (the evaluation scripts expect exactly this)

```
AI Assignment 4 - PRIVATE/data/own/
  roster.csv                        roll_no,name
  metadata.csv                      roll_no,gender,skin_tone,glasses   (skin_tone: I-II / III-IV / V-VI)
  enroll/<roll_no>.mp4              10-15 s video per student -> 12 frames are used
  test/<condition>/<person>.mp4     5-10 s video -> 8 frames; condition = classroom | corridor | low_light | mask
                                    person = roll_no of an enrolled student, or unknown_01 ... unknown_10
  liveness/real/<subject>[_<take>].mp4    bona fide: the real person in front of the camera
  liveness/print/<subject>[_<take>].mp4   printed colour photo (flat, and strongly bent)
  liveness/screen/<subject>[_<take>].mp4  photo shown on a phone screen
  liveness/video/<subject>[_<take>].mp4   video of the person replayed on a phone
  challenge/<type>/<subject>[_<take>]_LRL.mp4   head-turn clip (Left, Right, Left); type = real | print | screen | video
```

`<take>` is optional (notebook cell 3c adds a timestamp so takes never overwrite each other);
all takes of one subject are kept together in the subject-disjoint cross-validation.

Any of .mp4 / .mov / .webm works (encrypted they end in `.enc`, e.g. `01-134231-001.mp4.enc`).
A folder `<roll_no>/` full of photos also works instead of one video.
Each test video should show one person. Crowded frames are tested with a class photo in the notebook.

## How to record

* Record with a phone (landscape, 1080p, no filters) and upload to `data/own/` in the private
  Drive folder. **Straight after uploading**: run notebook cell 3d (encrypts the videos and deletes
  the unencrypted originals), empty the Google Drive Bin, and delete the videos from the phone
  (also from *Recently deleted*, and from Google Photos if it backs up the camera roll).
  The report reads the recording dates and the phone model from the video files itself.
* **Enrollment**: one 10-15 s video per person: straight, slight left / right / up / down,
  smile, glasses on / off. (Or live with the webcam in the Colab notebook, cell 4b.)
* **Test sessions**: record on different days and places from enrollment. A 5-10 s video per
  person per condition is enough: the scripts take 8 frames from each test video themselves.
* **Low light**: classroom lights off with window light only, or the back row at evening.
* **Occlusion**: surgical mask, glasses / sunglasses, cap.
* **Spoofs (only on your own group's enrolled test accounts)**:
  * print: take a clear photo of the subject, print in colour on A4, hold it 30-60 cm from the camera, flat and strongly bent (curved), under both lights
  * screen: show the photo on a phone at full brightness
  * video replay: record the subject turning their head, replay it on a phone in front of the camera
  * for `challenge/`: record the real person doing the instructed sequence (LRL),
    and each attack trying to do the same (tilt the photo / phone left and right)
  * record the liveness and challenge clips with the webcam used for the demo (notebook cell 3c),
    so the texture model learns that camera's image quality; these are saved encrypted directly
* Give every file the subject id, never the student's name.

## Cleaning (the scripts do this automatically, report the counts)

* `enroll.py` / `eval_own_data.py` report per student how many images were dropped for
  no face, blur, near-duplicates and outliers (likely mislabeled).
* Check the outliers by eye and fix the label if it really was a wrong folder.

## After the course

Delete the whole `AI Assignment 4 - PRIVATE` folder from Google Drive (and empty the Drive bin)
unless participants agreed otherwise in writing. Single withdrawal requests: the Delete button on the admin website.
