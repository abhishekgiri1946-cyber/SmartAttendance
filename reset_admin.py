
import sqlite3
from getpass import getpass
from werkzeug.security import generate_password_hash

db = sqlite3.connect("attendance.db")

username = "admin"
new_password = getpass("Enter new admin password: ")
confirm_password = getpass("Confirm new password: ")

if new_password != confirm_password:
    print("Passwords do not match!")
else:
    password_hash = generate_password_hash(new_password)

    cursor = db.execute(
        "UPDATE admins SET password_hash = ? WHERE username = ?",
        (password_hash, username)
    )

    db.commit()

    if cursor.rowcount == 1:
        print("Admin password reset successfully!")
    else:
        print("Admin account not found!")

db.close()

