
import os
import cv2
import numpy as np


# FACE DETECTOR
def _face_detector():

    cascade_path = os.path.join(
        cv2.data.haarcascades,
        "haarcascade_frontalface_default.xml"
    )

    detector = cv2.CascadeClassifier(cascade_path)

    if detector.empty():
        raise RuntimeError("Face detector could not be loaded.")

    return detector


# LBPH RECOGNIZER
def _lbph():

    if not hasattr(cv2, "face"):
        raise RuntimeError(
            "OpenCV Contrib is required. Install opencv-contrib-python."
        )

    return cv2.face.LBPHFaceRecognizer_create()


# CAPTURE FACE SAMPLES
def capture_faces(student_id, face_dir, samples_needed=30):

    os.makedirs(face_dir, exist_ok=True)

    detector = _face_detector()

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        raise RuntimeError("Webcam could not be opened.")

    student_folder = os.path.join(
        face_dir,
        str(student_id)
    )

    os.makedirs(student_folder, exist_ok=True)

    count = 0

    try:

        while count < samples_needed:

            ret, frame = camera.read()

            if not ret:
                continue

            gray = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2GRAY
            )

            faces = detector.detectMultiScale(
                gray,
                scaleFactor=1.2,
                minNeighbors=5,
                minSize=(90, 90)
            )

            for (x, y, w, h) in faces[:1]:

                face = cv2.resize(
                    gray[y:y+h, x:x+w],
                    (200, 200)
                )

                count += 1

                file_path = os.path.join(
                    student_folder,
                    f"{count}.jpg"
                )

                cv2.imwrite(file_path, face)

                cv2.rectangle(
                    frame,
                    (x, y),
                    (x+w, y+h),
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    f"Samples: {count}/{samples_needed}",
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )

                break

            cv2.imshow("Face Enrollment - Press Q to stop", frame)

            if cv2.waitKey(100) & 0xFF == ord("q"):
                break

    finally:

        camera.release()
        cv2.destroyAllWindows()

    return count


# TRAIN LBPH MODEL
def train_model(face_dir, model_dir):

    os.makedirs(model_dir, exist_ok=True)

    faces = []
    labels = []

    if not os.path.exists(face_dir):
        raise RuntimeError("Face data folder not found.")

    for student_folder in os.listdir(face_dir):

        folder_path = os.path.join(
            face_dir,
            student_folder
        )

        if not os.path.isdir(folder_path):
            continue

        if not student_folder.isdigit():
            continue

        student_id = int(student_folder)

        for filename in os.listdir(folder_path):

            if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
                continue

            image_path = os.path.join(
                folder_path,
                filename
            )

            image = cv2.imread(
                image_path,
                cv2.IMREAD_GRAYSCALE
            )

            if image is None:
                continue

            image = cv2.resize(image, (200, 200))

            faces.append(image)
            labels.append(student_id)

    if not faces:
        raise RuntimeError("No face samples available for training.")

    recognizer = _lbph()

    recognizer.train(
        faces,
        np.array(labels, dtype=np.int32)
    )

    model_path = os.path.join(
        model_dir,
        "lbph_model.yml"
    )

    recognizer.save(model_path)

    return len(faces)


# RECOGNIZE FROM DESKTOP CAMERA
def recognize_from_camera(model_dir, max_distance=65):

    model_path = os.path.join(
        model_dir,
        "lbph_model.yml"
    )

    if not os.path.exists(model_path):
        raise RuntimeError("Face model not found.")

    recognizer = _lbph()
    recognizer.read(model_path)

    detector = _face_detector()

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        raise RuntimeError("Webcam could not be opened.")

    recognized_id = None

    try:

        while True:

            ret, frame = camera.read()

            if not ret:
                continue

            gray = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2GRAY
            )

            faces = detector.detectMultiScale(
                gray,
                scaleFactor=1.2,
                minNeighbors=5,
                minSize=(90, 90)
            )

            for (x, y, w, h) in faces[:1]:

                face = cv2.resize(
                    gray[y:y+h, x:x+w],
                    (200, 200)
                )

                label, distance = recognizer.predict(face)

                if distance <= max_distance:

                    recognized_id = int(label)

                    cv2.putText(
                        frame,
                        "Recognized",
                        (x, max(25, y-10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2
                    )

                else:

                    cv2.putText(
                        frame,
                        "Unknown",
                        (x, max(25, y-10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 0, 255),
                        2
                    )

                cv2.rectangle(
                    frame,
                    (x, y),
                    (x+w, y+h),
                    (0, 255, 0) if recognized_id else (0, 0, 255),
                    2
                )

            cv2.imshow("Face Recognition - Press Q to cancel", frame)

            if recognized_id is not None:
                break

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:

        camera.release()
        cv2.destroyAllWindows()

    return recognized_id, None


# BROWSER WEBCAM FRAME RECOGNITION
def recognize_frame(frame, model_dir, max_distance=65):

    model_path = os.path.join(
        model_dir,
        "lbph_model.yml"
    )

    if not os.path.exists(model_path):
        raise RuntimeError(
            "Face model not found. Enroll students first."
        )

    recognizer = _lbph()
    recognizer.read(model_path)

    detector = _face_detector()

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    faces = detector.detectMultiScale(
        gray,
        scaleFactor=1.2,
        minNeighbors=5,
        minSize=(90, 90)
    )

    result = {
        "student_id": None,
        "status": "No face detected"
    }

    for (x, y, w, h) in faces[:1]:

        face = cv2.resize(
            gray[y:y+h, x:x+w],
            (200, 200)
        )

        label, distance = recognizer.predict(face)

        if distance <= max_distance:

            result["student_id"] = int(label)
            result["status"] = "Recognized"

            box_color = (0, 200, 0)
            display_text = "Recognized"

        else:

            result["status"] = "Unknown face"

            box_color = (0, 0, 220)
            display_text = "Unknown"

        cv2.rectangle(
            frame,
            (x, y),
            (x+w, y+h),
            box_color,
            2
        )

        cv2.putText(
            frame,
            display_text,
            (x, max(25, y-10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            box_color,
            2
        )

    return frame, result
