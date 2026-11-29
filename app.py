
import uuid
import os
import cv2
import numpy as np
import base64

from datetime import datetime, date
from functools import wraps

from flask import (
    Flask, render_template, request, redirect,
    url_for, session, flash, jsonify
)

from werkzeug.security import check_password_hash

from database import init_db, get_db

from face_engine import (
    capture_faces,
    train_model,
    recognize_frame
)


# ==========================================
# APPLICATION CONFIGURATION
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(__name__)

app.secret_key = os.environ.get(
    "SECRET_KEY",
    "development-only-change-this-secret-key"
)

app.config["DATABASE"] = os.path.join(
    BASE_DIR, "attendance.db"
)

app.config["FACE_DIR"] = os.path.join(
    BASE_DIR, "face_data"
)

app.config["MODEL_DIR"] = os.path.join(
    BASE_DIR, "models"
)

os.makedirs(app.config["FACE_DIR"], exist_ok=True)
os.makedirs(app.config["MODEL_DIR"], exist_ok=True)

init_db(app.config["DATABASE"])


# ==========================================
# LOGIN REQUIRED DECORATOR
# ==========================================

def login_required(fn):

    @wraps(fn)
    def wrapper(*args, **kwargs):

        if "admin_id" not in session:
            return redirect(url_for("login"))

        return fn(*args, **kwargs)

    return wrapper


# ==========================================
# ADMIN LOGIN
# ==========================================

@app.route("/", methods=["GET", "POST"])
def login():

    if "admin_id" in session:
        return redirect(url_for("dashboard"))

    if request.method == "POST":

        username = request.form.get(
            "username", ""
        ).strip()

        password = request.form.get(
            "password", ""
        )

        db = get_db(app.config["DATABASE"])

        try:
            admin = db.execute(
                "SELECT * FROM admins WHERE username=?",
                (username,)
            ).fetchone()

        finally:
            db.close()

        if admin and check_password_hash(
            admin["password_hash"], password
        ):

            session["admin_id"] = admin["id"]
            session["username"] = admin["username"]

            return redirect(url_for("dashboard"))

        flash(
            "Invalid username or password.",
            "error"
        )

    return render_template("login.html")


# ==========================================
# LOGOUT
# ==========================================

@app.route("/logout")
def logout():

    session.clear()

    return redirect(url_for("login"))


# ==========================================
# DASHBOARD
# ==========================================

@app.route("/dashboard")
@login_required
def dashboard():

    db = get_db(app.config["DATABASE"])

    try:

        total = db.execute(
            "SELECT COUNT(*) n FROM students"
        ).fetchone()["n"]

        today = db.execute(
            """SELECT COUNT(*) n
            FROM attendance
            WHERE attendance_date=?""",
            (date.today().isoformat(),)
        ).fetchone()["n"]

        recent = db.execute("""
            SELECT a.*, s.name, s.roll_no
            FROM attendance a
            JOIN students s ON s.id=a.student_id
            ORDER BY a.id DESC
            LIMIT 8
        """).fetchall()

    finally:
        db.close()

    return render_template(
        "dashboard.html",
        total=total,
        today=today,
        recent=recent
    )


# ==========================================
# STUDENT MANAGEMENT
# ==========================================

@app.route("/students", methods=["GET", "POST"])
@login_required
def students():

    db = get_db(app.config["DATABASE"])

    try:

        if request.method == "POST":

            name = request.form.get(
                "name", ""
            ).strip()

            roll = request.form.get(
                "roll_no", ""
            ).strip()

            course = request.form.get(
                "course", ""
            ).strip()

            email = request.form.get(
                "email", ""
            ).strip()

            consent = (
                request.form.get("consent") == "yes"
            )

            if not name or not roll:

                flash(
                    "Name and roll number are required.",
                    "error"
                )

            elif not consent:

                flash(
                    "Student consent is required before face enrollment.",
                    "error"
                )

            else:

                try:

                    db.execute(
                        """INSERT INTO students
                        (name, roll_no, course, email, consent)
                        VALUES (?, ?, ?, ?, ?)""",
                        (name, roll, course, email, 1)
                    )

                    db.commit()

                    flash(
                        "Student added successfully.",
                        "success"
                    )

                except Exception:

                    db.rollback()

                    flash(
                        "Roll number already exists or data is invalid.",
                        "error"
                    )

        rows = db.execute(
            "SELECT * FROM students ORDER BY id DESC"
        ).fetchall()

    finally:
        db.close()

    return render_template(
        "students.html",
        students=rows
    )


# ==========================================
# DELETE STUDENT
# ==========================================

@app.route(
    "/students/<int:student_id>/delete",
    methods=["POST"]
)
@login_required
def delete_student(student_id):

    db = get_db(app.config["DATABASE"])

    try:

        db.execute(
            "DELETE FROM attendance WHERE student_id=?",
            (student_id,)
        )

        db.execute(
            "DELETE FROM students WHERE id=?",
            (student_id,)
        )

        db.commit()

        flash(
            "Student and related attendance records deleted.",
            "success"
        )

    finally:
        db.close()

    return redirect(url_for("students"))


# ==========================================
# FACE ENROLLMENT
# WEBCAM + MANUAL PHOTO UPLOAD
# ==========================================

@app.route("/enroll", methods=["GET", "POST"])
@login_required
def enroll():

    db = get_db(app.config["DATABASE"])

    try:

        students_list = db.execute(
            """SELECT * FROM students
            WHERE consent=1
            ORDER BY name"""
        ).fetchall()

    finally:
        db.close()

    if request.method == "POST":

        student_id = request.form.get(
            "student_id",
            type=int
        )

        enrollment_type = request.form.get(
            "enrollment_type",
            "webcam"
        )

        student = next(
            (
                s for s in students_list
                if s["id"] == student_id
            ),
            None
        )

        if not student:

            flash(
                "Please select a valid consented student.",
                "error"
            )

        else:

            try:

                # WEBCAM ENROLLMENT

                if enrollment_type == "webcam":

                    count = capture_faces(
                        student_id,
                        app.config["FACE_DIR"]
                    )

                    if count:

                        train_model(
                            app.config["FACE_DIR"],
                            app.config["MODEL_DIR"]
                        )

                        flash(
                            f"Webcam enrollment completed: {count} samples.",
                            "success"
                        )

                    else:

                        flash(
                            "No face samples captured. Check webcam.",
                            "error"
                        )

                # MANUAL PHOTO UPLOAD

                elif enrollment_type == "upload":

                    uploaded_files = request.files.getlist(
                        "face_photo"
                    )

                    if not uploaded_files or all(
                        not f.filename for f in uploaded_files
                    ):

                        flash(
                            "Please select at least one photo.",
                            "error"
                        )

                    else:

                        student_folder = os.path.join(
                            app.config["FACE_DIR"],
                            str(student_id)
                        )

                        os.makedirs(
                            student_folder,
                            exist_ok=True
                        )

                        detector = cv2.CascadeClassifier(
                            cv2.data.haarcascades
                            + "haarcascade_frontalface_default.xml"
                        )

                        if detector.empty():

                            raise RuntimeError(
                                "Face detector could not load."
                            )

                        saved_count = 0
                        rejected_count = 0

                        for photo in uploaded_files:

                            if not photo.filename:
                                continue

                            image_bytes = photo.read()

                            if len(image_bytes) > 5 * 1024 * 1024:

                                rejected_count += 1
                                continue

                            image = cv2.imdecode(
                                np.frombuffer(
                                    image_bytes,
                                    np.uint8
                                ),
                                cv2.IMREAD_COLOR
                            )

                            if image is None:

                                rejected_count += 1
                                continue

                            gray = cv2.cvtColor(
                                image,
                                cv2.COLOR_BGR2GRAY
                            )

                            faces = detector.detectMultiScale(
                                gray,
                                scaleFactor=1.1,
                                minNeighbors=5,
                                minSize=(80, 80)
                            )

                            if len(faces) != 1:

                                rejected_count += 1
                                continue

                            x, y, w, h = faces[0]

                            face = gray[
                                y:y+h,
                                x:x+w
                            ]

                            face = cv2.resize(
                                face,
                                (200, 200)
                            )

                            filename = (
                                "upload_"
                                + uuid.uuid4().hex
                                + ".jpg"
                            )

                            save_path = os.path.join(
                                student_folder,
                                filename
                            )

                            if cv2.imwrite(save_path, face):

                                saved_count += 1

                            else:

                                rejected_count += 1

                        if saved_count > 0:

                            train_model(
                                app.config["FACE_DIR"],
                                app.config["MODEL_DIR"]
                            )

                            flash(
                                f"{saved_count} photos enrolled. "
                                f"{rejected_count} photos rejected.",
                                "success"
                            )

                        else:

                            flash(
                                "No valid face photo found. "
                                "Upload clear front-facing photos.",
                                "error"
                            )

                else:

                    flash(
                        "Invalid enrollment method.",
                        "error"
                    )

            except Exception as exc:

                flash(
                    f"Face enrollment error: {exc}",
                    "error"
                )

    return render_template(
        "enroll.html",
        students=students_list
    )


# ==========================================
# MARK ATTENDANCE PAGE
# ==========================================

@app.route("/mark-attendance")
@login_required
def mark_attendance():

    return render_template(
        "mark_attendance.html"
    )


# ==========================================
# LIVE WEBCAM FACE RECOGNITION API
# ==========================================

@app.route(
    "/api/recognize-frame",
    methods=["POST"]
)
@login_required
def recognize_frame_api():

    db = None

    try:

        data = request.get_json(silent=True) or {}

        image_data = data.get("image", "")

        if not image_data or "," not in image_data:

            return jsonify({
                "success": False,
                "message": "Webcam image not received."
            }), 400

        # DECODE IMAGE

        image_bytes = base64.b64decode(
            image_data.split(",", 1)[1],
            validate=True
        )

        image_array = np.frombuffer(
            image_bytes,
            dtype=np.uint8
        )

        frame = cv2.imdecode(
            image_array,
            cv2.IMREAD_COLOR
        )

        if frame is None:

            return jsonify({
                "success": False,
                "message": "Invalid webcam image."
            }), 400

        # FACE RECOGNITION

        annotated_frame, result = recognize_frame(
            frame,
            app.config["MODEL_DIR"]
        )

        if not isinstance(result, dict):

            raise RuntimeError(
                "Invalid face recognition result."
            )

        # ENCODE IMAGE

        success, buffer = cv2.imencode(
            ".jpg",
            annotated_frame
        )

        if not success:

            raise RuntimeError(
                "Could not encode webcam frame."
            )

        encoded_image = base64.b64encode(
            buffer
        ).decode("utf-8")

        image_url = (
            "data:image/jpeg;base64,"
            + encoded_image
        )

        student_id = result.get("student_id")

        if student_id is None:

            return jsonify({
                "success": True,
                "recognized": False,
                "status": result.get(
                    "status", "Unknown"
                ),
                "image": image_url
            })

        # FIND CONSENTED STUDENT

        db = get_db(app.config["DATABASE"])

        student = db.execute(
            """SELECT id, name, roll_no
            FROM students
            WHERE id=? AND consent=1""",
            (student_id,)
        ).fetchone()

        if not student:

            return jsonify({
                "success": True,
                "recognized": False,
                "status": "Student not found or consent unavailable",
                "image": image_url
            })

        # MARK ATTENDANCE

        today = date.today().isoformat()

        now = datetime.now().strftime(
            "%H:%M:%S"
        )

        cursor = db.execute(
            """INSERT OR IGNORE INTO attendance
            (student_id, attendance_date, attendance_time, status)
            VALUES (?, ?, ?, 'Present')""",
            (student_id, today, now)
        )

        db.commit()

        if cursor.rowcount == 1:

            attendance_message = (
                "Attendance Marked Successfully"
            )

        else:

            attendance_message = (
                "Attendance Already Marked Today"
            )

        return jsonify({
            "success": True,
            "recognized": True,
            "status": "Recognized",
            "student_name": student["name"],
            "roll_no": student["roll_no"],
            "attendance_message": attendance_message,
            "image": image_url
        })

    except Exception as exc:

        return jsonify({
            "success": False,
            "message": str(exc)
        }), 500

    finally:

        if db is not None:
            db.close()


# ==========================================
# ATTENDANCE RECORDS
# ==========================================

@app.route("/attendance")
@login_required
def attendance():

    selected_date = request.args.get(
        "date",
        date.today().isoformat()
    )

    db = get_db(app.config["DATABASE"])

    try:

        rows = db.execute(
            """SELECT a.*, s.name, s.roll_no
            FROM attendance a
            JOIN students s ON s.id=a.student_id
            WHERE a.attendance_date=?
            ORDER BY a.attendance_time DESC""",
            (selected_date,)
        ).fetchall()

    finally:
        db.close()

    return render_template(
        "attendance.html",
        records=rows,
        selected_date=selected_date
    )


# ==========================================
# HEALTH CHECK
# ==========================================

@app.route("/health")
def health():

    return jsonify({
        "status": "ok",
        "application": "Smart Attendance Management System"
    })


# ==========================================
# RUN APPLICATION
# ==========================================

if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )
