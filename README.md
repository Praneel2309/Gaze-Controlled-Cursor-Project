# Gaze-Controlled Cursor Interface

![Gaze Cursor Demo](assets/demo.gif)

A Python-based gaze-controlled cursor interface that allows you to control your mouse pointer using eye movements. This project also includes **face recognition** for user-specific calibration and **blink detection** for left/right clicks.

---

## Features

- Track gaze using **MediaPipe Face Mesh**.
- Smooth cursor movement with **dynamic calibration**.
- **Blink-based clicks**:  
  - Left eye blink → Left click  
  - Right eye blink → Right click
- **Face recognition** for personalized settings.
- **Head gestures** to confirm saving a new user:
  - Nod to save
  - Shake to cancel
- Real-time visual feedback on cursor position, gaze coordinates, and active status.
- Customizable **sensitivity, smoothing, and deadzone** for precise control.

---

## Installation

### 1. Clone this repository:
Using:
- git clone https://github.com/yourusername/gaze-controlled-cursor.git
- cd gaze-controlled-cursor

### 2.Install dependencies (Python 3.9+ recommended):

pip install opencv-python mediapipe pyautogui keyboard numpy

## Usage
## 1. Run the main script:

python gaze_controller.py


## 2. Follow the on-screen instructions:

- Initial face scan at startup.

- If new, nod twice to save or shake twice to continue as Guest.

- Calibration: Look around in all directions until 100% progress.

- Active gaze control: Move your eyes to control the cursor and blink to click.

## 3. Keyboard controls:

- ESC → Quit

- R → Recalibrate

## Code Overview

The script uses:

- MediaPipe Face Mesh for detecting facial landmarks.

- Eye Aspect Ratio (EAR) for blink detection.

- PyAutoGUI to move the cursor and perform clicks.

- Deque buffers for smoothing gaze movements.

- Face encoding for simple face recognition.

## Core Logic Example:

### Calculate gaze position
left_iris = face[468]
right_iris = face[473]
raw_gaze_x = (left_iris.x + right_iris.x) / 2
raw_gaze_y = (left_iris.y + right_iris.y) / 2

### Smooth and map to screen
target_x = map_range(raw_gaze_x, min_x, max_x, 0, screen_w-1)
target_y = map_range(raw_gaze_y, min_y, max_y, 0, screen_h-1)
smooth_x = apply_smoothing(int(target_x), x_buffer)
smooth_y = apply_smoothing(int(target_y), y_buffer)

### Move cursor
pyautogui.moveTo(smooth_x, smooth_y)

## Customization

Adjust SENSITIVITY_X / SENSITIVITY_Y for cursor responsiveness.

Adjust EAR_THRESHOLD for blink detection.

Change SMOOTHING_FRAMES to make cursor movement smoother or more reactive.

Change DEADZONE to reduce jitter for minor eye movements.

## If you found this project interesting, feel free to star this repository.
