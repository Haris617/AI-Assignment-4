"""Admin command line.

  python manage.py set-password          set the teacher login password
  python manage.py students              list enrolled students
  python manage.py delete <roll_no>      delete all data of one student (on request)
  python manage.py purge                 apply the retention policy
  python manage.py encrypt-raw [folder]  encrypt uploaded raw videos / photos (default data/own)
                                         and delete the unencrypted originals
"""
import getpass
import sys

from werkzeug.security import generate_password_hash

import config
from attendance.db import DB, encrypt_raw_folder
from attendance.enrollment import IMAGE_EXT, VIDEO_EXT


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return
    if sys.argv[1] == "encrypt-raw":
        root = sys.argv[2] if len(sys.argv) > 2 else str(config.DATA_DIR / "own")
        n = encrypt_raw_folder(root, IMAGE_EXT | VIDEO_EXT)
        print(f"Encrypted {n} file(s) in {root}; the unencrypted originals were deleted. "
              "In Google Drive they are in the Bin now: empty the Bin.")
        return
    db, cmd = DB(), sys.argv[1]
    if cmd == "set-password":
        pw = getpass.getpass("New teacher password: ")
        if len(pw) < 8:
            raise SystemExit("Use at least 8 characters.")
        db.set_setting("admin_hash", generate_password_hash(pw))
        db.log("cli", "set_password")
        print("Password set.")
    elif cmd == "students":
        for s in db.students():
            print(f"{s['roll_no']:>16}  {s['name']:<28} templates={s['n_templates']} "
                  f"expires={s['expires_at'][:10]}")
    elif cmd == "delete" and len(sys.argv) == 3:
        row = db.con.execute("SELECT id FROM students WHERE roll_no=?", (sys.argv[2],)).fetchone()
        if not row:
            raise SystemExit("No such roll number.")
        if input(f"Delete ALL data of {sys.argv[2]}? type yes: ") == "yes":
            db.delete_student(row[0], "cli")
            print("Deleted.")
    elif cmd == "purge":
        t, s = db.purge("cli")
        print(f"Purged {t} expired templates and {s} old sessions.")
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
