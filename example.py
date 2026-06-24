"""
Demonstration of the GazeTracking library.
Check the README.md for complete documentation.
"""

import sys

import cv2

from gaze_tracking import GazeTracking

gaze = GazeTracking()
webcam = cv2.VideoCapture(0)

if not webcam.isOpened():
    sys.exit("Could not open the webcam. Check that it is connected and that camera permissions are granted.")

frame_count = 0

while True:
    ret, frame = webcam.read()
    if not ret or frame is None:
        sys.exit("Lost the webcam stream. Check that no other app is using the camera.")

    # Skip first 60 frames to allow webcam auto-exposure to settle
    if frame_count < 60:
        frame_count += 1
        cv2.putText(frame, "Waiting for camera to adjust...", (90, 60), cv2.FONT_HERSHEY_DUPLEX, 1.0, (0, 0, 255), 2)
        cv2.imshow("Demo", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break
        continue

    # We send this frame to GazeTracking to analyze it
    gaze.refresh(frame)

    frame = gaze.annotated_frame()
    text = ""

    if gaze.is_blinking():
        text = "Blinking"
    elif gaze.is_right():
        text = "Looking right"
    elif gaze.is_left():
        text = "Looking left"
    elif gaze.is_up():
        text = "Looking up"
    elif gaze.is_down():
        text = "Looking down"
    elif gaze.is_center():
        text = "Looking center"

    cv2.putText(frame, text, (90, 60), cv2.FONT_HERSHEY_DUPLEX, 1.6, (147, 58, 31), 2)

    ratio = gaze.horizontal_ratio()
    if ratio is not None:
        cv2.putText(frame, f"Horiz Ratio: {ratio:.3f}", (90, 100), cv2.FONT_HERSHEY_DUPLEX, 0.9, (147, 58, 31), 1)

    left_pupil = gaze.pupil_left_coords()
    right_pupil = gaze.pupil_right_coords()
    cv2.putText(frame, f"Left pupil:  {left_pupil}", (90, 130), cv2.FONT_HERSHEY_DUPLEX, 0.9, (147, 58, 31), 1)
    cv2.putText(frame, f"Right pupil: {right_pupil}", (90, 165), cv2.FONT_HERSHEY_DUPLEX, 0.9, (147, 58, 31), 1)

    if gaze.pupils_located:
        # Show the binarized eye images to visualize calibration
        left_eye_binarized = gaze.eye_left.pupil.iris_frame
        right_eye_binarized = gaze.eye_right.pupil.iris_frame
        
        # Resize them by a factor of 5 to make them easier to see while preserving aspect ratio
        left_eye_resized = cv2.resize(left_eye_binarized, None, fx=5, fy=5)
        right_eye_resized = cv2.resize(right_eye_binarized, None, fx=5, fy=5)
        
        cv2.imshow("Left Eye Binarized (Calibration)", left_eye_resized)
        cv2.imshow("Right Eye Binarized (Calibration)", right_eye_resized)

    cv2.imshow("Demo", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

webcam.release()
cv2.destroyAllWindows()
