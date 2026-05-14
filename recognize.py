import cv2
import numpy as np
from deepface import DeepFace
from datetime import datetime
import csv
import os

# Load face database
db = np.load("face_db.npy", allow_pickle=True).item()

cam = cv2.VideoCapture(0)

# Haar Cascade face detector
face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# Attendance file
attendance_file = "attendance.csv"

if not os.path.exists(attendance_file):
    with open(attendance_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Name", "Date", "Time"])

marked_people = set()

# Cosine similarity
def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

while True:

    ret, frame = cam.read()

    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces
    faces = face_detector.detectMultiScale(gray, 1.1, 5)

    for (x, y, w, h) in faces:

        # Crop face
        face = frame[y:y+h, x:x+w]

        try:

            # Generate embedding
            embedding = DeepFace.represent(
                img_path=face,
                model_name="Facenet",
                enforce_detection=False
            )[0]["embedding"]

            best_match = "Unknown"
            best_score = -1

            # Compare with database
            for name, db_embedding in db.items():

                score = cosine_similarity(embedding, db_embedding)

                if score > best_score:
                    best_score = score
                    best_match = name

            # Unknown threshold
            if best_score < 0.65:
                best_match = "Unknown"

            # Attendance marking
            if best_match != "Unknown" and best_match not in marked_people:

                now = datetime.now()

                date = now.strftime("%Y-%m-%d")
                time = now.strftime("%H:%M:%S")

                with open(attendance_file, "a", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow([best_match, date, time])

                marked_people.add(best_match)

                print(f"Attendance marked for {best_match}")

            # Draw rectangle
            cv2.rectangle(
                frame,
                (x, y),
                (x+w, y+h),
                (0, 255, 0),
                2
            )

            # Display name + confidence
            text = f"{best_match} ({best_score:.2f})"

            cv2.putText(
                frame,
                text,
                (x, y-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

        except Exception as e:
            print(e)

    cv2.imshow("AI Attendance System", frame)

    if cv2.waitKey(1) == ord("q"):
        break

cam.release()
cv2.destroyAllWindows()