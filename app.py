import os
from datetime import datetime, date
from functools import wraps
from flask import Flask, render_template, request, redirect, url_for, session, flash, Response
from werkzeug.security import generate_password_hash, check_password_hash
from database import init_db, get_db
from face_engine import capture_faces, train_model, recognize_from_camera

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__)
app.secret_key = os.environ["SECRET_KEY"]
app.config["DATABASE"] = os.path.join(BASE_DIR, "attendance.db")
app.config["FACE_DIR"] = os.path.join(BASE_DIR, "face_data")
app.config["MODEL_DIR"] = os.path.join(BASE_DIR, "models")
os.makedirs(app.config["FACE_DIR"], exist_ok=True)
os.makedirs(app.config["MODEL_DIR"], exist_ok=True)

init_db(app.config["DATABASE"])

def login_required(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if "admin_id" not in session:
            return redirect(url_for("login"))
        return fn(*args, **kwargs)
    return wrapper

@app.route("/", methods=["GET", "POST"])
def login():
    if "admin_id" in session:
        return redirect(url_for("dashboard"))
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        db = get_db(app.config["DATABASE"])
        admin = db.execute("SELECT * FROM admins WHERE username=?", (username,)).fetchone()
        db.close()
        if admin and check_password_hash(admin["password_hash"], password):
            session["admin_id"] = admin["id"]
            session["username"] = admin["username"]
            return redirect(url_for("dashboard"))
        flash("Invalid username or password.", "error")
    return render_template("login.html")

@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))

@app.route("/dashboard")
@login_required
def dashboard():
    db = get_db(app.config["DATABASE"])
    total = db.execute("SELECT COUNT(*) n FROM students").fetchone()["n"]
    today = db.execute("SELECT COUNT(*) n FROM attendance WHERE attendance_date=?", (date.today().isoformat(),)).fetchone()["n"]
    recent = db.execute("""SELECT a.*, s.name, s.roll_no FROM attendance a
                           JOIN students s ON s.id=a.student_id
                           ORDER BY a.id DESC LIMIT 8""").fetchall()
    db.close()
    return render_template("dashboard.html", total=total, today=today, recent=recent)

@app.route("/students", methods=["GET", "POST"])
@login_required
def students():
    db = get_db(app.config["DATABASE"])
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        roll = request.form.get("roll_no", "").strip()
        course = request.form.get("course", "").strip()
        email = request.form.get("email", "").strip()
        consent = request.form.get("consent") == "yes"
        if not name or not roll:
            flash("Name and roll number are required.", "error")
        elif not consent:
            flash("Student consent is required before face enrollment.", "error")
        else:
            try:
                cur = db.execute("INSERT INTO students(name, roll_no, course, email, consent) VALUES(?,?,?,?,?)",
                                 (name, roll, course, email, 1))
                db.commit()
                flash("Student added. Now use Face Enrollment to register face samples.", "success")
            except Exception:
                db.rollback()
                flash("Roll number already exists or data is invalid.", "error")
    rows = db.execute("SELECT * FROM students ORDER BY id DESC").fetchall()
    db.close()
    return render_template("students.html", students=rows)

@app.route("/students/<int:student_id>/delete", methods=["POST"])
@login_required
def delete_student(student_id):
    db = get_db(app.config["DATABASE"])
    db.execute("DELETE FROM attendance WHERE student_id=?", (student_id,))
    db.execute("DELETE FROM students WHERE id=?", (student_id,))
    db.commit()
    db.close()
    flash("Student and related attendance records deleted.", "success")
    return redirect(url_for("students"))

@app.route("/enroll", methods=["GET", "POST"])
@login_required
def enroll():
    db = get_db(app.config["DATABASE"])
    students_list = db.execute("SELECT * FROM students WHERE consent=1 ORDER BY name").fetchall()
    db.close()
    if request.method == "POST":
        student_id = request.form.get("student_id", type=int)
        student = next((s for s in students_list if s["id"] == student_id), None)
        if not student:
            flash("Please select a valid consented student.", "error")
        else:
            try:
                count = capture_faces(student_id, app.config["FACE_DIR"])
                if count:
                    train_model(app.config["FACE_DIR"], app.config["MODEL_DIR"])
                    flash(f"Face enrollment completed: {count} samples captured.", "success")
                else:
                    flash("No face samples captured. Check webcam and lighting.", "error")
            except Exception as exc:
                flash(f"Face enrollment error: {exc}", "error")
    return render_template("enroll.html", students=students_list)

@app.route("/mark-attendance", methods=["GET", "POST"])
@login_required
def mark_attendance():
    message = None
    if request.method == "POST":
        try:
            student_id, confidence = recognize_from_camera(app.config["MODEL_DIR"])
            if student_id is None:
                message = "No enrolled face was confidently recognized. Attendance was NOT marked."
            else:
                db = get_db(app.config["DATABASE"])
                student = db.execute("SELECT * FROM students WHERE id=? AND consent=1", (student_id,)).fetchone()
                if student:
                    today = date.today().isoformat()
                    now = datetime.now().strftime("%H:%M:%S")
                    db.execute("""INSERT OR IGNORE INTO attendance(student_id, attendance_date, attendance_time, status)
                                  VALUES(?,?,?,'Present')""", (student_id, today, now))
                    db.commit()
                    message = f"Recognized {student['name']} ({student['roll_no']}). If already marked today, duplicate was prevented."
                else:
                    message = "Recognized ID is not an active consented student. No attendance marked."
                db.close()
        except Exception as exc:
            message = f"Recognition error: {exc}"
    return render_template("mark_attendance.html", message=message)

@app.route("/attendance")
@login_required
def attendance():
    selected_date = request.args.get("date", date.today().isoformat())
    db = get_db(app.config["DATABASE"])
    rows = db.execute("""SELECT a.*, s.name, s.roll_no FROM attendance a
                         JOIN students s ON s.id=a.student_id
                         WHERE a.attendance_date=? ORDER BY a.attendance_time DESC""",
                      (selected_date,)).fetchall()
    db.close()
    return render_template("attendance.html", records=rows, selected_date=selected_date)

@app.route("/health")
def health():
    return {"status": "ok", "application": "Smart Attendance Management System"}

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
