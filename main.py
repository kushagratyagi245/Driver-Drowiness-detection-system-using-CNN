import cv2
import dlib
import numpy as np
from scipy.spatial import distance as dist
from imutils import face_utils
from playsound import playsound
import threading

# Alarm settings
ALARM_ON = False

def sound_alarm():
    playsound("alarm.wav")

# Eye Aspect Ratio Function
def eye_aspect_ratio(eye):
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    C = dist.euclidean(eye[0], eye[3])

    ear = (A + B) / (2.0 * C)
    return ear

# Thresholds
EYE_AR_THRESH = 0.25
EYE_AR_CONSEC_FRAMES = 20

COUNTER = 0

# Load detector and predictor
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

# Eye indexes
(lStart, lEnd) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
(rStart, rEnd) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]

# Start webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    if not ret:
        break

    frame = cv2.resize(frame, (640, 480))

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces
    faces = detector(gray)

    for face in faces:

        # Face box
        x1 = face.left()
        y1 = face.top()
        x2 = face.right()
        y2 = face.bottom()

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Predict landmarks
        shape = predictor(gray, face)
        shape = face_utils.shape_to_np(shape)

        # Create second window with camera
        landmark_window = frame.copy()

        # Draw all 68 landmarks
        for (x, y) in shape:
            cv2.circle(landmark_window, (x, y), 2, (0, 0, 255), -1)

        # Show landmark window
        cv2.imshow("68 Face Landmarks", landmark_window)

        # Eye points
        leftEye = shape[lStart:lEnd]
        rightEye = shape[rStart:rEnd]

        # Calculate EAR
        leftEAR = eye_aspect_ratio(leftEye)
        rightEAR = eye_aspect_ratio(rightEye)

        ear = (leftEAR + rightEAR) / 2.0

        # Draw eye contours
        leftHull = cv2.convexHull(leftEye)
        rightHull = cv2.convexHull(rightEye)

        cv2.drawContours(frame, [leftHull], -1, (0, 255, 0), 1)
        cv2.drawContours(frame, [rightHull], -1, (0, 255, 0), 1)

        # Detect drowsiness
        if ear < EYE_AR_THRESH:

            COUNTER += 1

            if COUNTER >= EYE_AR_CONSEC_FRAMES:

                cv2.putText(frame, "DROWSINESS ALERT!", (140, 50),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1, (0, 0, 255), 2)

                if not ALARM_ON:
                    ALARM_ON = True

                    t = threading.Thread(target=sound_alarm)
                    t.daemon = True
                    t.start()

        else:
            COUNTER = 0
            ALARM_ON = False

        # Show EAR
        cv2.putText(frame, f"EAR: {ear:.2f}",
                    (30, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2)

    # Main window
    cv2.imshow("Driver Drowsiness Detection", frame)

    # Exit key
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()