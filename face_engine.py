"""
OpenCV LBPH face module.
Requires opencv-contrib-python (not opencv-python).
Only use with informed consent and enrolled student samples.
"""
import os
import cv2
import numpy as np

def _face_detector():
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(cascade_path)
    if detector.empty():
        raise RuntimeError("OpenCV face detector could not be loaded.")
    return detector

def _lbph():
    if not hasattr(cv2, "face") or not hasattr(cv2.face, "LBPHFaceRecognizer_create"):
        raise RuntimeError("OpenCV contrib face module missing. Install opencv-contrib-python.")
    return cv2.face.LBPHFaceRecognizer_create()

def capture_faces(student_id, face_dir, samples_needed=20):
    student_dir = os.path.join(face_dir, str(student_id))
    os.makedirs(student_dir, exist_ok=True)
    detector = _face_detector()
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        raise RuntimeError("Webcam not found or busy.")
    saved = 0
    print("Camera opened. Look at the camera; press q to stop.")
    try:
        while saved < samples_needed:
            ok, frame = camera.read()
            if not ok:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = detector.detectMultiScale(gray, 1.2, 5, minSize=(90, 90))
            for (x, y, w, h) in faces[:1]:
                face = cv2.resize(gray[y:y+h, x:x+w], (200, 200))
                cv2.imwrite(os.path.join(student_dir, f"{saved:03d}.jpg"), face)
                saved += 1
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 220, 0), 2)
                cv2.putText(frame, f"Samples: {saved}/{samples_needed}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 0), 2)
            cv2.imshow("Face Enrollment - press q to stop", frame)
            if cv2.waitKey(120) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()
    return saved

def train_model(face_dir, model_dir):
    recognizer = _lbph()
    images, labels = [], []
    for folder in os.listdir(face_dir):
        folder_path = os.path.join(face_dir, folder)
        if not os.path.isdir(folder_path) or not folder.isdigit():
            continue
        for filename in os.listdir(folder_path):
            path = os.path.join(folder_path, filename)
            image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if image is not None:
                images.append(cv2.resize(image, (200, 200)))
                labels.append(int(folder))
    if not images:
        raise RuntimeError("No face samples found. Enroll at least one student first.")
    recognizer.train(images, np.array(labels, dtype=np.int32))
    os.makedirs(model_dir, exist_ok=True)
    recognizer.write(os.path.join(model_dir, "lbph_model.yml"))

def recognize_from_camera(model_dir, max_distance=65):
    model_path = os.path.join(model_dir, "lbph_model.yml")
    if not os.path.exists(model_path):
        raise RuntimeError("Face model not found. Enroll students first.")
    recognizer = _lbph()
    recognizer.read(model_path)
    detector = _face_detector()
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        raise RuntimeError("Webcam not found or busy.")
    result = (None, None)
    print("Recognition active. Press q to finish.")
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = detector.detectMultiScale(gray, 1.2, 5, minSize=(90, 90))
            for (x, y, w, h) in faces:
                face = cv2.resize(gray[y:y+h, x:x+w], (200, 200))
                label, distance = recognizer.predict(face)
                if distance <= max_distance:
                    result = (int(label), float(distance))
                    text = f"Enrolled match (score {distance:.1f})"
                    color = (0, 200, 0)
                else:
                    text = "Unknown - not marked"
                    color = (0, 0, 220)
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                cv2.putText(frame, text, (x, max(25, y-10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            cv2.imshow("Face Recognition - press q", frame)
            if result[0] is not None or (cv2.waitKey(1) & 0xFF == ord("q")):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()
    return result
