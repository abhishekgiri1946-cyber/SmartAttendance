
import os
import sqlite3
from werkzeug.security import generate_password_hash

def get_db(path):
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    return connection

def init_db(path):
    db = get_db(path)

    db.executescript("""
    CREATE TABLE IF NOT EXISTS admins (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE NOT NULL,
        password_hash TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS students (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        roll_no TEXT UNIQUE NOT NULL,
        course TEXT,
        email TEXT,
        consent INTEGER NOT NULL DEFAULT 0,
        created_at TEXT DEFAULT CURRENT_TIMESTAMP
    );

    CREATE TABLE IF NOT EXISTS attendance (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        student_id INTEGER NOT NULL,
        attendance_date TEXT NOT NULL,
        attendance_time TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'Present',
        UNIQUE(student_id, attendance_date),
        FOREIGN KEY(student_id) REFERENCES students(id)
    );
    """)

    admin = db.execute(
        "SELECT id FROM admins WHERE username='admin'"
    ).fetchone()

    if not admin:
        initial_password = os.environ.get("ADMIN_INITIAL_PASSWORD")

        if not initial_password:
            db.close()
            raise RuntimeError(
                "Set ADMIN_INITIAL_PASSWORD before first database setup."
            )

        db.execute(
            "INSERT INTO admins(username, password_hash) VALUES(?,?)",
            ("admin", generate_password_hash(initial_password))
        )

    db.commit()
    db.close()
