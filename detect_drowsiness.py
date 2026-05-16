import cv2
import dlib
from scipy.spatial import distance
from imutils import face_utils
import numpy as np
import pygame

# --- 1. EAR FUNCTION ---
def calculate_ear(eye):
    A = distance.euclidean(eye[1], eye[5])
    B = distance.euclidean(eye[2], eye[4])
    C = distance.euclidean(eye[0], eye[3])
    ear = (A + B) / (2.0 * C)
    return ear

# --- 2. SETUP & CONFIG ---
THRESH = 0.25        
FRAME_CHECK = 20     
flag = 0
alarm_on = False     

print("[INFO] Initializing audio alarm...")
pygame.mixer.init()
# ---> CHANGED: Using the flexible music module for MP3 formats <---
pygame.mixer.music.load("alarm.mp3.wav")

print("[INFO] Loading facial landmark predictor...")
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

(lStart, lEnd) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
(rStart, rEnd) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]

print("[INFO] Starting video stream...")
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("[ERROR] Could not access the camera.")
    exit()

# --- 3. MAIN LOOP ---
while True:
    ret, frame = cap.read()
    if not ret: break

    frame = cv2.resize(frame, (640, 480))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    rects = detector(gray, 0)

    for rect in rects:
        shape = predictor(gray, rect)
        shape = face_utils.shape_to_np(shape)

        leftEye = shape[lStart:lEnd]
        rightEye = shape[rStart:rEnd]

        leftEAR = calculate_ear(leftEye)
        rightEAR = calculate_ear(rightEye)
        avgEAR = (leftEAR + rightEAR) / 2.0

        leftEyeHull = cv2.convexHull(leftEye)
        rightEyeHull = cv2.convexHull(rightEye)
        cv2.drawContours(frame, [leftEyeHull], -1, (0, 255, 0), 1)
        cv2.drawContours(frame, [rightEyeHull], -1, (0, 255, 0), 1)

        # Check drowsiness threshold
        if avgEAR < THRESH:
            flag += 1
            if flag >= FRAME_CHECK:
                cv2.putText(frame, "DROWSINESS DETECTED!", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                
                # ---> CHANGED: Play using the music module <---
                if not alarm_on:
                    alarm_on = True
                    pygame.mixer.music.play(-1) 
        else:
            flag = 0
            # ---> CHANGED: Stop using the music module <---
            if alarm_on:
                pygame.mixer.music.stop()
                alarm_on = False

    cv2.imshow("Frame", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q") or cv2.getWindowProperty("Frame", cv2.WND_PROP_VISIBLE) < 1:
        break

# --- 4. CLEANUP ---
if alarm_on:
    pygame.mixer.music.stop()
    
cv2.destroyAllWindows()
cap.release()
pygame.mixer.quit()
print("[INFO] Program exited cleanly.")