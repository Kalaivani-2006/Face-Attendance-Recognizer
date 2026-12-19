# Face Attendance System
# Module: Student Registration (Face Capture)
#
# Steps:
# 1. Enter Student ID (number) and Name
# 2. Open webcam and detect face
# 3. Capture face images
# 4. Save images in dataset/<student_id>/
# 5. Save student details in students.csv
# 6. Close webcam

import cv2
import csv
import os

NUM_IMAGES = 10     # total images to capture per student
FRAME_GAP = 5        # save one image every 5 frames for variety

# Get student details
student_id = input("Enter Student ID (number only): ")
student_name = input("Enter Student Name: ")

if not student_id.isdigit():
    print("Student ID must be a number.")
    exit()

# Create folder for the student
path = os.path.join("dataset", student_id)
os.makedirs(path, exist_ok=True)

# Load face detector
face_cascade = cv2.CascadeClassifier(
    "haarcascade/haarcascade_frontalface_default.xml"
)

# Open webcam
camera = cv2.VideoCapture(0)
if not camera.isOpened():
    print("Cannot open webcam")
    exit()

count = 0
frame_no = 0

while True:
    ret, frame = camera.read()
    if not ret:
        print("Failed to capture frame")
        break

    frame_no += 1
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

    for (x, y, w, h) in faces:
        # Draw rectangle around face
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # Save a face image every FRAME_GAP frames
        if frame_no % FRAME_GAP == 0 and count < NUM_IMAGES:
            count += 1
            face = gray[y:y + h, x:x + w]
            cv2.imwrite(os.path.join(path, f"{count}.jpg"), face)
            print(f"Image {count}/{NUM_IMAGES} saved")

    cv2.putText(frame, f"Captured: {count}/{NUM_IMAGES}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.imshow("Capture Faces", frame)

    # Stop when enough images are captured, or press q to quit
    if count >= NUM_IMAGES or (cv2.waitKey(1) & 0xFF == ord('q')):
        break

camera.release()
cv2.destroyAllWindows()

# Save student details in students.csv (used by recognize.py)
if count > 0:
    file_exists = os.path.exists("students.csv")

    # Check if this ID is already in the file
    already_saved = False
    if file_exists:
        with open("students.csv", "r", newline="") as f:
            for row in csv.reader(f):
                if row and row[0] == student_id:
                    already_saved = True
                    break

    if not already_saved:
        with open("students.csv", "a", newline="") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(["StudentID", "StudentName"])
            writer.writerow([student_id, student_name])

print(f"\nFace images captured successfully for {student_name}!")
