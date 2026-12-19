# Face Attendance System
# Module: Train Model (LBPH Face Recognizer)

import cv2
import os
import numpy as np

dataset_path = "dataset"
model_folder = "trainer"
model_path = os.path.join(model_folder, "trainer.yml")

# Create the LBPH face recognizer
recognizer = cv2.face.LBPHFaceRecognizer_create()

faces = []
ids = []

if not os.path.exists(dataset_path):
    print("Dataset folder not found. Run capture_faces.py first.")
    exit()

# Read all student folders
for student_id in os.listdir(dataset_path):
    student_folder = os.path.join(dataset_path, student_id)

    if not os.path.isdir(student_folder):
        continue

    # LBPH needs numeric IDs
    if not student_id.isdigit():
        print(f"Skipping '{student_id}': student ID must be a number")
        continue

    # Read all images inside the student's folder
    for image_name in os.listdir(student_folder):
        image_path = os.path.join(student_folder, image_name)
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

        if img is None:
            continue

        faces.append(img)
        ids.append(int(student_id))

if len(faces) == 0:
    print("No face images found. Run capture_faces.py first.")
    exit()

# Train the recognizer
recognizer.train(faces, np.array(ids))

# Save the trained model
os.makedirs(model_folder, exist_ok=True)
recognizer.save(model_path)

print(f"Training completed successfully! {len(faces)} images, "
      f"{len(set(ids))} student(s).")
