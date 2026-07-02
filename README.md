# FaceID Attendance System
A redesigned Face Recognition Based Attendance Monitoring System with a modern dark UI.

## Requirements
- Python 3.7–3.9 recommended
- A working webcam

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

> ⚠️ Must use `opencv-contrib-python` (not `opencv-python`) for face recognition support.

### 2. Run the app
```bash
python main.py
```

## How to Use

### Registering a Student
1. Click **◉ Register Student** in the sidebar
2. Enter the student **ID** and **Full Name**
3. Click **▶ Capture Images** — webcam opens, captures 100 face images
4. Press **Q** to stop early if needed
5. Click **⚙ Save & Train** and enter your password to train the model

### Taking Attendance
1. Click **▶ Take Attendance** in the sidebar
2. The webcam opens and recognises faces in real time
3. Press **Q** to stop — attendance is saved automatically to `Attendance/Attendance_DD-MM-YYYY.csv`

### Viewing Attendance
The home screen shows today's attendance log in a table.

## Project Structure
```
attendance_system/
├── main.py                              # Main application
├── requirements.txt
├── haarcascade_frontalface_default.xml  # Face detector
├── TrainingImage/                       # Captured face images
├── TrainingImageLabel/
│   ├── Trainner.yml                     # Trained LBPH model
│   └── psd.txt                          # Password file
├── StudentDetails/
│   └── StudentDetails.csv               # Student registry
└── Attendance/
    └── Attendance_DD-MM-YYYY.csv        # Daily attendance logs
```

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `cv2.face not found` | `pip install opencv-contrib-python` |
| "Model Missing" error | Register students and train the model first |
| Poor recognition | Ensure good lighting during capture |
| Confidence too strict | Lower threshold in `_take_attendance()`: `if conf < 50` → `if conf < 65` |
