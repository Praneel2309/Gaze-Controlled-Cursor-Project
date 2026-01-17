import cv2
import mediapipe as mp
import numpy as np
import pyautogui
import time
import keyboard
from collections import deque
import pickle
import os
from pathlib import Path

print("[INFO] Initializing MediaPipe Face Mesh...")
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)
print("[INFO] MediaPipe initialized!")

# Face recognition storage
FACE_DATA_FILE = "face_data.pkl"
face_database = {}
if os.path.exists(FACE_DATA_FILE):
    with open(FACE_DATA_FILE, 'rb') as f:
        face_database = pickle.load(f)
    print(f"[INFO] Loaded {len(face_database)} stored users")

print("[INFO] Opening camera...")
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    cap = cv2.VideoCapture(0)
    
if not cap.isOpened():
    print("[ERROR] Could not open camera!")
    input("Press Enter to exit...")
    exit()

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

print("[INFO] Camera opened successfully!")

screen_w, screen_h = pyautogui.size()
pyautogui.FAILSAFE = False
print(f"[INFO] Screen size: {screen_w}x{screen_h}")

# Enhanced smoothing for stability
SMOOTHING_FRAMES = 8
x_buffer = deque(maxlen=SMOOTHING_FRAMES)
y_buffer = deque(maxlen=SMOOTHING_FRAMES)

# Gaze position smoothing
gaze_x_buffer = deque(maxlen=5)
gaze_y_buffer = deque(maxlen=5)

# Enhanced sensitivity
SENSITIVITY_X = 1.8
SENSITIVITY_Y = 1.8
DEADZONE = 0.025

# Blink detection
EAR_THRESHOLD = 0.20
CONSEC_FRAMES = 2
left_counter = 0
right_counter = 0

LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_IDX = [263, 387, 385, 362, 380, 373]

# Calibration
min_x, max_x = float('inf'), float('-inf')
min_y, max_y = float('inf'), float('-inf')
center_x, center_y = 0.5, 0.5
calibration_samples = []
calibrated = False

# Face recognition state - SIMPLIFIED
face_scan_complete = False
face_encoding_samples = []
current_face_encoding = None
awaiting_save_confirmation = False
gesture_samples = []
nod_count = 0
shake_count = 0
current_user_id = None
head_motion_history = deque(maxlen=15)  # Reduced for faster detection
gesture_cooldown = 0  # Prevent double-counting

print("\n" + "="*60)
print("[INFO] GAZE CONTROLLER WITH FACE RECOGNITION")
print("[INFO] Starting initial face scan...")
print("[INFO] Press 'ESC' to quit")
print("="*60 + "\n")


def extract_face_encoding(landmarks):
    """Extract unique face encoding from landmarks"""
    key_points = [1, 4, 33, 133, 263, 362, 61, 291, 199]
    encoding = []
    for idx in key_points:
        encoding.extend([landmarks[idx].x, landmarks[idx].y, landmarks[idx].z])
    return np.array(encoding)


def compare_faces(encoding1, encoding2, threshold=0.15):
    """Compare two face encodings"""
    if encoding1 is None or encoding2 is None:
        return False, 1.0
    distance = np.linalg.norm(encoding1 - encoding2)
    return distance < threshold, distance


def detect_nod(landmarks, history, threshold=0.015):
    """Detect vertical head nod - IMPROVED"""
    nose_y = landmarks[4].y
    history.append(nose_y)
    
    if len(history) < 15:
        return False
    
    recent = list(history)[-15:]
    
    # Find peaks (up and down movements)
    peaks = []
    valleys = []
    for i in range(1, len(recent) - 1):
        if recent[i] < recent[i-1] and recent[i] < recent[i+1]:
            peaks.append(recent[i])
        if recent[i] > recent[i-1] and recent[i] > recent[i+1]:
            valleys.append(recent[i])
    
    # Check if we have up-down motion
    if len(peaks) > 0 and len(valleys) > 0:
        movement_range = max(valleys) - min(peaks)
        if movement_range > threshold:
            return True
    
    return False


def detect_shake(landmarks, history, threshold=0.015):
    """Detect horizontal head shake - IMPROVED"""
    nose_x = landmarks[4].x
    history.append(nose_x)
    
    if len(history) < 15:
        return False
    
    recent = list(history)[-15:]
    
    # Find peaks (left and right movements)
    left_peaks = []
    right_peaks = []
    for i in range(1, len(recent) - 1):
        if recent[i] < recent[i-1] and recent[i] < recent[i+1]:
            left_peaks.append(recent[i])
        if recent[i] > recent[i-1] and recent[i] > recent[i+1]:
            right_peaks.append(recent[i])
    
    # Check if we have left-right motion
    if len(left_peaks) > 0 and len(right_peaks) > 0:
        movement_range = max(right_peaks) - min(left_peaks)
        if movement_range > threshold:
            return True
    
    return False


def eye_aspect_ratio(landmarks, eye_idx, w, h):
    pts = np.array([[landmarks[i].x * w, landmarks[i].y * h] for i in eye_idx])
    A = np.linalg.norm(pts[1] - pts[5])
    B = np.linalg.norm(pts[2] - pts[4])
    C = np.linalg.norm(pts[0] - pts[3])
    return (A + B) / (2.0 * C)


def apply_smoothing(value, buffer):
    buffer.append(value)
    weights = np.linspace(0.5, 1.5, len(buffer))
    return int(np.average(buffer, weights=weights))


def apply_gaze_smoothing(value, buffer):
    buffer.append(value)
    return np.mean(buffer)


def map_range(value, in_min, in_max, out_min, out_max):
    range_padding = 0.15
    in_range = (in_max - in_min) * (1 + range_padding)
    in_center = (in_min + in_max) / 2
    in_min_padded = in_center - in_range / 2
    in_max_padded = in_center + in_range / 2
    
    if in_max_padded - in_min_padded == 0:
        return (out_min + out_max) / 2
    
    normalized = (value - in_min_padded) / (in_max_padded - in_min_padded)
    normalized = max(0, min(1, normalized))
    return out_min + normalized * (out_max - out_min)


frame_count = 0
fps_time = time.time()
fps = 0
last_valid_x, last_valid_y = screen_w // 2, screen_h // 2

while True:
    frame_count += 1
    if frame_count % 30 == 0:
        current_time = time.time()
        fps = 30 / (current_time - fps_time)
        fps_time = current_time

    if keyboard.is_pressed('esc'):
        print("\n[INFO] ESC pressed — exiting.")
        break
    
    if keyboard.is_pressed('r'):
        calibrated = False
        calibration_samples = []
        min_x, max_x = float('inf'), float('-inf')
        min_y, max_y = float('inf'), float('-inf')
        x_buffer.clear()
        y_buffer.clear()
        gaze_x_buffer.clear()
        gaze_y_buffer.clear()
        print("\n[INFO] Recalibrating... Look around in all directions!")
        time.sleep(0.5)

    ret, frame = cap.read()
    if not ret:
        print("[WARNING] Failed to grab frame, retrying...")
        time.sleep(0.1)
        continue

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    if results.multi_face_landmarks:
        face = results.multi_face_landmarks[0].landmark

        # PHASE 1: INITIAL FACE SCAN (happens ONCE at startup)
        if not face_scan_complete:
            face_encoding_samples.append(extract_face_encoding(face))
            
            progress = min(100, len(face_encoding_samples) * 100 // 30)
            cv2.rectangle(frame, (50, h - 60), (50 + int(progress * 5.4), h - 30), (255, 165, 0), -1)
            cv2.rectangle(frame, (50, h - 60), (590, h - 30), (255, 255, 255), 2)
            cv2.putText(frame, f"SCANNING FACE: {progress}%", (190, h - 35), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, "Please look at the camera", (150, h - 80), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            
            if len(face_encoding_samples) >= 30:
                current_face_encoding = np.mean(face_encoding_samples, axis=0)
                
                # Check if face exists in database
                recognized = False
                for user_id, stored_encoding in face_database.items():
                    is_match, distance = compare_faces(current_face_encoding, stored_encoding)
                    if is_match:
                        recognized = True
                        current_user_id = user_id
                        print(f"\n[INFO] ✓ WELCOME {user_id.upper()}!")
                        print(f"       Match confidence: {(1 - distance) * 100:.1f}%\n")
                        face_scan_complete = True
                        break
                
                if not recognized:
                    # New face - ask for confirmation
                    awaiting_save_confirmation = True
                    face_scan_complete = True
                    print("\n[INFO] New face detected - awaiting save confirmation...")

        # PHASE 2: SAVE CONFIRMATION (only for new faces)
        elif awaiting_save_confirmation:
            # Cooldown counter to prevent double detection
            if gesture_cooldown > 0:
                gesture_cooldown -= 1
            
            # Detect nod or shake
            if gesture_cooldown == 0:
                if detect_nod(face, head_motion_history):
                    nod_count += 1
                    gesture_cooldown = 20  # Wait 20 frames before next detection
                    head_motion_history.clear()
                    print(f"[INFO] 👆 NOD DETECTED ({nod_count}/2)")
                    
                    if nod_count >= 2:
                        # Save face
                        user_number = len(face_database) + 1
                        user_id = f"user_{user_number}"
                        face_database[user_id] = current_face_encoding
                        
                        with open(FACE_DATA_FILE, 'wb') as f:
                            pickle.dump(face_database, f)
                        
                        current_user_id = user_id
                        print(f"\n[INFO] ✓ Face saved as {user_id.upper()}!")
                        print(f"       Total users: {len(face_database)}\n")
                        
                        awaiting_save_confirmation = False
                        nod_count = 0
                        
                elif detect_shake(face, head_motion_history):
                    shake_count += 1
                    gesture_cooldown = 20  # Wait 20 frames before next detection
                    head_motion_history.clear()
                    print(f"[INFO] 👈👉 SHAKE DETECTED ({shake_count}/2)")
                    
                    if shake_count >= 2:
                        print("\n[INFO] Face not saved - continuing as Guest\n")
                        awaiting_save_confirmation = False
                        shake_count = 0
                        current_user_id = "Guest"
            
            # Display confirmation UI with better instructions
            cv2.rectangle(frame, (50, h - 150), (590, h - 30), (50, 50, 50), -1)
            cv2.rectangle(frame, (50, h - 150), (590, h - 30), (255, 255, 255), 3)
            cv2.putText(frame, "SAVE THIS FACE?", (180, h - 115), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            cv2.putText(frame, "NOD UP/DOWN twice = YES", (120, h - 75), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.putText(frame, "SHAKE LEFT/RIGHT twice = NO", (120, h - 45), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
            
            # Show gesture counts with visual feedback
            if nod_count > 0:
                color = (0, 255, 0)
                cv2.circle(frame, (550, h - 115), 15, color, -1)
                cv2.putText(frame, f"{nod_count}", (544, h - 108), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            if shake_count > 0:
                color = (0, 165, 255)
                cv2.circle(frame, (550, h - 115), 15, color, -1)
                cv2.putText(frame, f"{shake_count}", (544, h - 108), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # PHASE 3: CALIBRATION (after face recognition is done)
        elif not calibrated:
            left_ear = eye_aspect_ratio(face, LEFT_EYE_IDX, w, h)
            right_ear = eye_aspect_ratio(face, RIGHT_EYE_IDX, w, h)
            eyes_open = left_ear > EAR_THRESHOLD and right_ear > EAR_THRESHOLD

            if eyes_open:
                left_iris = face[468]
                right_iris = face[473]
                raw_gaze_x = (left_iris.x + right_iris.x) / 2
                raw_gaze_y = (left_iris.y + right_iris.y) / 2
                gaze_x = apply_gaze_smoothing(raw_gaze_x, gaze_x_buffer)
                gaze_y = apply_gaze_smoothing(raw_gaze_y, gaze_y_buffer)

                calibration_samples.append((gaze_x, gaze_y))
                min_x = min(min_x, gaze_x)
                max_x = max(max_x, gaze_x)
                min_y = min(min_y, gaze_y)
                max_y = max(max_y, gaze_y)
                
                progress = min(100, len(calibration_samples) * 100 // 90)
                cv2.rectangle(frame, (50, h - 60), (50 + int(progress * 5.4), h - 30), (0, 255, 0), -1)
                cv2.rectangle(frame, (50, h - 60), (590, h - 30), (255, 255, 255), 2)
                cv2.putText(frame, f"CALIBRATING: {progress}%", (200, h - 35), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(frame, "Look LEFT, RIGHT, UP, DOWN", (120, h - 80), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                
                if len(calibration_samples) >= 90:
                    calibrated = True
                    center_x = np.median([s[0] for s in calibration_samples])
                    center_y = np.median([s[1] for s in calibration_samples])
                    print(f"\n[INFO] ✓ Calibrated!")
                    print(f"       Center: ({center_x:.3f}, {center_y:.3f})")
                    print(f"       X Range: {min_x:.3f} to {max_x:.3f}")
                    print(f"       Y Range: {min_y:.3f} to {max_y:.3f}\n")

        # PHASE 4: ACTIVE GAZE CONTROL
        else:
            left_ear = eye_aspect_ratio(face, LEFT_EYE_IDX, w, h)
            right_ear = eye_aspect_ratio(face, RIGHT_EYE_IDX, w, h)
            eyes_open = left_ear > EAR_THRESHOLD and right_ear > EAR_THRESHOLD

            if eyes_open:
                left_iris = face[468]
                right_iris = face[473]
                raw_gaze_x = (left_iris.x + right_iris.x) / 2
                raw_gaze_y = (left_iris.y + right_iris.y) / 2
                gaze_x = apply_gaze_smoothing(raw_gaze_x, gaze_x_buffer)
                gaze_y = apply_gaze_smoothing(raw_gaze_y, gaze_y_buffer)

                if len(x_buffer) > 0:
                    prev_gaze_x = list(gaze_x_buffer)[-2] if len(gaze_x_buffer) >= 2 else gaze_x
                    prev_gaze_y = list(gaze_y_buffer)[-2] if len(gaze_y_buffer) >= 2 else gaze_y
                    
                    gaze_dx = abs(gaze_x - prev_gaze_x)
                    gaze_dy = abs(gaze_y - prev_gaze_y)
                    
                    if gaze_dx < DEADZONE and gaze_dy < DEADZONE:
                        gaze_x = prev_gaze_x
                        gaze_y = prev_gaze_y
                
                target_x = map_range(gaze_x, min_x, max_x, 0, screen_w - 1)
                target_y = map_range(gaze_y, min_y, max_y, 0, screen_h - 1)
                smooth_x = apply_smoothing(int(target_x), x_buffer)
                smooth_y = apply_smoothing(int(target_y), y_buffer)

                try:
                    pyautogui.moveTo(smooth_x, smooth_y, _pause=False)
                    last_valid_x, last_valid_y = smooth_x, smooth_y
                except Exception as e:
                    pass

            # Blink detection
            if left_ear < EAR_THRESHOLD and right_ear > EAR_THRESHOLD:
                left_counter += 1
            else:
                if left_counter >= CONSEC_FRAMES:
                    pyautogui.click(button='left')
                    print("👁️  Left blink → LEFT CLICK")
                left_counter = 0

            if right_ear < EAR_THRESHOLD and left_ear > EAR_THRESHOLD:
                right_counter += 1
            else:
                if right_counter >= CONSEC_FRAMES:
                    pyautogui.click(button='right')
                    print("👁️  Right blink → RIGHT CLICK")
                right_counter = 0

            # Visual feedback
            cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            if current_user_id:
                cv2.putText(frame, f"User: {current_user_id.upper()}", (10, 60), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 165, 0), 2)
            
            cv2.putText(frame, f"Gaze: ({gaze_x:.3f}, {gaze_y:.3f})", 
                       (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.putText(frame, f"Cursor: ({last_valid_x}, {last_valid_y})", 
                       (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            
            cv2.circle(frame, (w - 30, 30), 10, (0, 255, 0), -1)
            cv2.putText(frame, "ACTIVE", (w - 90, 35), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    else:
        cv2.putText(frame, "NO FACE DETECTED", (w//2 - 150, h//2), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
        cv2.circle(frame, (w - 30, 30), 10, (0, 0, 255), -1)

    cv2.imshow("Gaze Controller", frame)
    cv2.setWindowProperty("Gaze Controller", cv2.WND_PROP_TOPMOST, 1)
    
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break

print("\n[INFO] Cleaning up...")
cap.release()
cv2.destroyAllWindows()
print("[INFO] Goodbye!")
