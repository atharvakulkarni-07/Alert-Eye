import streamlit as st
import cv2
from scipy.spatial import distance
import dlib
import imutils
from imutils import face_utils
from pygame import mixer
import numpy as np
import time

# Initialize mixer for alarm
mixer.init()
mixer.music.load("/Users/atharvakulkarni/myfiles/Projects/sleep_detection_system/music.wav")  # Ensure the correct path to your alarm file

# Dlib setup
shape_predictor_path = "/Users/atharvakulkarni/myfiles/Projects/sleep_detection_system/shape_predictor_68_face_landmarks.dat"
predictor = dlib.shape_predictor(shape_predictor_path)
detector = dlib.get_frontal_face_detector()

(lstart, lend) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
(rstart, rend) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]

# Parameters for EAR (Eye Aspect Ratio)
thresh = 0.3
frame_check = 20
flag = 0

# Function to calculate Eye Aspect Ratio (EAR)
def eye_aspect_ratio(eye):
    A = distance.euclidean(eye[1], eye[5])
    B = distance.euclidean(eye[2], eye[4])
    C = distance.euclidean(eye[0], eye[3])
    ear = (A + B) / (2.0 * C)
    return ear

# Start video capture
cap = cv2.VideoCapture(0)

st.title("Alert-Eye: Driver Drowsiness Detection System")

# Streamlit container for the video feed
frame_window = st.image([])

# Streamlit container for the drowsiness alert text
alert_placeholder = st.empty()

# Run the app in real-time
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Resize the frame for faster processing
    frame = imutils.resize(frame, width=600)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    subjects = detector(gray, 0)

    # Process detected faces
    for subject in subjects:
        shape = predictor(gray, subject)
        shape = face_utils.shape_to_np(shape)

        leftEye = shape[lstart:lend]
        rightEye = shape[rstart:rend]

        leftEAR = eye_aspect_ratio(leftEye)
        rightEAR = eye_aspect_ratio(rightEye)

        ear = (leftEAR + rightEAR) / 2.0

        # Draw contours around the eyes
        leftEyeHull = cv2.convexHull(leftEye)
        rightEyeHull = cv2.convexHull(rightEye)
        cv2.drawContours(frame, [leftEyeHull], -1, (0, 255, 0), 1)
        cv2.drawContours(frame, [rightEyeHull], -1, (0, 255, 0), 1)

        # Check if EAR is below the threshold and raise an alert
        if ear < thresh:
            flag += 1
            if flag >= frame_check:
                cv2.putText(frame, "DROWSINESS ALERT!", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                alert_placeholder.error("DROWSINESS ALERT!")  # Display alert in Streamlit
                mixer.music.play()
        else:
            flag = 0
            alert_placeholder.empty()  # Clear the alert in Streamlit

    # Convert frame for display in Streamlit
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame_window.image(frame)  # Update the frame in the Streamlit app

    # Break the loop if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the video capture object and close windows
cap.release()
cv2.destroyAllWindows()
