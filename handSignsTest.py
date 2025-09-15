import cv2 as cv
import numpy as np
import mediapipe as mp
import PoseTrackingModule as ptm
import HandTrackingModule as htm
import time 

capture = cv.VideoCapture(0)
pTime = 0
handDetector = htm.HandDetector()

while True:
    success, img = capture.read()
    if not success:
        break

    cv.imshow("Image", img)

    if cv.waitKey(1) & 0xFF == ord('q'):
        break

capture.release()
cv.destroyAllWindows()