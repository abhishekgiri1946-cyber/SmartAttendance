# Smart Attendance Management System Using Face Recognition

A student-level B.Tech CSE project built with Python, Flask, SQLite and OpenCV LBPH.

## Features
- Admin login
- Add/list/delete students
- Explicit consent field before face enrollment
- Webcam-based face sample enrollment
- OpenCV LBPH model training
- Face recognition and attendance marking
- One attendance record per student per day
- Date-wise attendance view
- Unknown faces are not marked

## Requirements
- Windows 10/11
- Python 3.10 or 3.11 recommended
- VS Code
- Working webcam

## Setup (PowerShell)
Open PowerShell in this project folder:

```powershell
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py
```

If PowerShell blocks activation, run:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
```

Open: http://127.0.0.1:5000

## Demo login
- Username: `admin`
- Password: `Admin@123`

Change demo credentials and SECRET_KEY before any real deployment. This project is intended for a local academic demonstration, not production identity verification.

## How to use
1. Login.
2. Open Students and add a student. Obtain the student's informed permission before selecting the consent checkbox.
3. Open Face Enrollment, select that student, and click Capture & Train. Keep one person in front of the webcam. Press `q` to stop early.
4. Open Mark Attendance and click Start Recognition. A recognized enrolled student can be marked once per day.
5. Open Attendance to view records for a selected date.

## Important notes
- LBPH is a basic classroom demonstration method. It is sensitive to lighting, camera angle and image quality; it is not a secure biometric identity system.
- Do not enroll people without their informed permission. Keep the local `face_data/` directory private.
- Unknown or low-confidence faces are not marked.
- For real institutional use, get formal approval, define retention/deletion rules, secure the database and provide manual review/appeal.
- The webcam window opens on the desktop while the Flask server is running in the terminal.
- If `cv2.face` is missing, uninstall conflicting packages and reinstall only `opencv-contrib-python`:
  `pip uninstall opencv-python opencv-contrib-python -y`
  `pip install opencv-contrib-python==4.10.0.84`
