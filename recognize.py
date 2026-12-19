# Face Attendance System
# Module: Face Recognition and Attendance Marking

import cv2
import csv
import os
import pandas as pd
from datetime import datetime

ATTENDANCE_FILE = "attendance.csv"
CONFIDENCE_THRESHOLD = 70   # LBPH: lower value = better match

marked_students = set()


def mark_attendance(student_id, student_name):
    today = datetime.now().strftime("%d-%m-%Y")
    current_time = datetime.now().strftime("%H:%M:%S")

    # Create file with header if it doesn't exist
    if not os.path.exists(ATTENDANCE_FILE):
        with open(ATTENDANCE_FILE, "w", newline="") as f:
            csv.writer(f).writerow(
                ["StudentID", "StudentName", "Date", "Time", "Status"])

    # Prevent duplicate attendance for the same day
    with open(ATTENDANCE_FILE, "r", newline="") as f:
        for row in csv.reader(f):
            if len(row) >= 3 and row[0] == str(student_id) and row[2] == today:
                return

    # Append new attendance
    with open(ATTENDANCE_FILE, "a", newline="") as f:
        csv.writer(f).writerow(
            [student_id, student_name, today, current_time, "Present"])

    print(f"Attendance marked for {student_name}")


# Load face recognizer
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read("trainer/trainer.yml")

# Load Haar Cascade
face_cascade = cv2.CascadeClassifier(
    "haarcascade/haarcascade_frontalface_default.xml"
)

# Load student details
students = pd.read_csv("students.csv")

# Open webcam
camera = cv2.VideoCapture(0)
if not camera.isOpened():
    print("Cannot open webcam")
    exit()

while True:
    ret, frame = camera.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

    for (x, y, w, h) in faces:
        student_id, confidence = recognizer.predict(gray[y:y + h, x:x + w])
        text = "Unknown"
        

        if confidence < CONFIDENCE_THRESHOLD:
            student = students[students["StudentID"] == student_id]

            if not student.empty:
                name = student.iloc[0]["StudentName"]
                text = f"{student_id} - {name}"

                if student_id not in marked_students:
                    mark_attendance(student_id, name)
                    marked_students.add(student_id)

        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(frame, text, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.imshow("Face Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

camera.release()
cv2.destroyAllWindows()
