import cv2 as cv
import numpy as np
import mediapipe as mp
import time
import math
import PoseTrackingModule as ptm
import HandTrackingModule as htm

capture = cv.VideoCapture(1)
pTime = 0
detector = ptm.PoseDetector()
handDetector = htm.HandDetector(detectionCon=0.7)




while True:
    success, img = capture.read()
    if not success:
        print("Video capture failed or ended.")
        break

    img = detector.findPose(img)
    lmList = detector.findPosition(img, draw=False)

    #TEXTOS
    finalText = "Not absolute"
    finalColor = (0, 0, 255)

    if len(lmList) != 0:
        isLeftArmAbsolute = False
        isRightArmAbsolute = False

        if lmList[14][3] > 0.3: #braço direito visivel
            angRightLower = detector.findAngle(img, 24, 12, 14, draw=False)
            angRightMiddle = detector.findAngle(img, 12, 14, 16, draw=False)
            angRightUpper = detector.findAngle(img, 24, 12, 16, draw=False)
            if angRightLower > 40 and angRightLower < 110:
                if(angRightUpper > angRightMiddle-10): #tirando 10 graus de tolerancia
                    if not(angRightLower > 75) or not(angRightMiddle < 75):
                        isRightArmAbsolute = True
                        finalText = "Absolute Right"
                        finalColor = (255, 0, 0)

        if lmList[13][3] > 0.3: #braço esquerdo visivel
            angLeftLower = detector.findAngle(img, 23, 11, 13, draw=False)
            angLeftMiddle = detector.findAngle(img, 11, 13, 15, draw=False)
            angLeftUpper = detector.findAngle(img, 23, 11, 15, draw=False)
            if angLeftLower > 40 and angLeftLower < 110:
                if(angLeftUpper > angLeftMiddle-10):
                    if (angLeftLower < 75) or (angLeftMiddle > 75):
                        isLeftArmAbsolute = True
                        finalText = "Absolute Left"
                        finalColor = (255, 0, 0)

        if isLeftArmAbsolute and isRightArmAbsolute:
            finalText = "Absolute cinema"
            finalColor = (0, 255, 0)

    img = handDetector.findHands(img)
    lmListHands = handDetector.findPosition(img, draw=False)

    cTime = time.time()
    fps = 1 / (cTime - pTime)
    pTime = cTime

    #flip IMG
    #img = cv.flip(img, 1)

    cv.putText(img, str(int(fps)), (img.shape[1]-50, 40), cv.FONT_HERSHEY_PLAIN,
               2, (255, 0, 0), 2)

    cv.putText(img, finalText, (10, 60), cv.FONT_HERSHEY_PLAIN,
               3, finalColor, 3)

    cv.imshow("Image", img)

    if cv.waitKey(1) & 0xFF == ord('q'):
        break

capture.release()
cv.destroyAllWindows()