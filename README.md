# Face Attendance Recognizer

An automatic attendance system built with Python and OpenCV. It recognizes students' faces through a webcam and records their name, date and time in a CSV file.

## Features
- Register students by capturing face images
- Train an LBPH face recognizer
- Real-time face recognition with "Unknown" detection
- Automatic attendance marking (once per student per day)

## Tech Stack
Python, OpenCV, NumPy, Pandas

## Setup
pip install -r requirements.txt

## How to Run
1. python capture_faces.py : register a student (ID must be a number)
2. python train_model.py : train the model
3. python recognize.py : start attendance, press q to quit

Note: close attendance.csv before running recognize.py.

## Project Structure
- capture_faces.py : captures face images and saves student details
- train_model.py : trains the LBPH recognizer
- recognize.py : recognizes faces and marks attendance
- haarcascade/ : Haar Cascade face detector
- students_sample.csv : sample format of students.csv

## Future Improvements
- GUI / web interface
- Database storage
- Anti-spoofing