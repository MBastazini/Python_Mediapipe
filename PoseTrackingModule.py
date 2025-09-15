import cv2 as cv
import numpy as np
import mediapipe as mp
import time
import math


class PoseDetector:
    def __init__(self, mode=False, upBody=False, smooth=True,
                 detectionCon=0.5, trackCon=0.5):

        self.mode = mode
        self.upBody = upBody
        self.smooth = smooth
        self.detectionCon = detectionCon
        self.trackCon = trackCon

        self.mpPose = mp.solutions.pose

        self.pose = self.mpPose.Pose(static_image_mode = self.mode, smooth_landmarks = self.smooth,
                                     min_detection_confidence = self.detectionCon, min_tracking_confidence = self.trackCon)

        self.mpDraw = mp.solutions.drawing_utils


    def findPose(self, img, draw=True):
        imgRGB = cv.cvtColor(img, cv.COLOR_BGR2RGB)
        self.results = self.pose.process(imgRGB)

        if self.results.pose_landmarks and draw:
            self.mpDraw.draw_landmarks(img, self.results.pose_landmarks,
                                       self.mpPose.POSE_CONNECTIONS)
        return img

    def findPosition(self, img, draw=True):
        self.lmList = []
        if self.results.pose_landmarks:
            for id, lm in enumerate(self.results.pose_landmarks.landmark):
                h, w, c = img.shape
                cx, cy = int(lm.x * w), int(lm.y * h)
                self.lmList.append((id, cx, cy, lm.visibility))
                if draw:
                    cv.circle(img, (cx, cy), 5, (255, 0, 0), cv.FILLED)
        return self.lmList

    def findAngle(self, img, p1, p2, p3, draw=True):
        x1, y1 = self.lmList[p1][1], self.lmList[p1][2]
        x2, y2 = self.lmList[p2][1], self.lmList[p2][2]
        x3, y3 = self.lmList[p3][1], self.lmList[p3][2]

        angle = math.degrees(math.atan2(y3 - y2, x3 - x2) -
                             math.atan2(y1 - y2, x1 - x2))
        angle = abs(angle)
        if angle > 180:
            angle = 360 - angle

        if draw:
            cv.line(img, (x1, y1), (x2, y2), (255, 255, 0), 3)
            cv.line(img, (x3, y3), (x2, y2), (255, 255, 0), 3)
            cv.circle(img, (x1, y1), 10, (0, 0, 255), cv.FILLED)
            cv.circle(img, (x1, y1), 15, (0, 0, 255), 2)
            cv.circle(img, (x2, y2), 10, (0, 0, 255), cv.FILLED)
            cv.circle(img, (x2, y2), 15, (0, 0, 255), 2)
            cv.circle(img, (x3, y3), 10, (0, 0, 255), cv.FILLED)
            cv.circle(img, (x3, y3), 15, (0, 0, 255), 2)
            cv.putText(img, str(int(angle)), (x2 - 50, y2 + 50),
                       cv.FONT_HERSHEY_PLAIN, 2, (0, 0, 255), 2)    
        return angle

    def findDistanceXY(self, p1, p2, img=None, debug=False, r=15, t=3):
        x1, y1 = self.lmList[p1][1], self.lmList[p1][2]
        x2, y2 = self.lmList[p2][1], self.lmList[p2][2]
        dx, dy = x2 - x1, y2 - y1
        #draw a line on X axis and Y axis
        if debug:
            print(f"dx: {dx}, dy: {dy}")

        return (dx, dy)

def main():
    print("Starting Pose Tracking Module...")
    capture = cv.VideoCapture(0)
    pTime = 0
    detector = PoseDetector()

    while True:
        success, img = capture.read()
        if not success:
            print("Video capture failed or ended.")
            break

        img = detector.findPose(img)
        lmList = detector.findPosition(img, draw=False)

        if len(lmList) != 0:
            angle = detector.findAngle(img, 11, 13, 15)

        cTime = time.time()
        fps = 1 / (cTime - pTime)
        pTime = cTime

        cv.putText(img, str(int(fps)), (10, 70), cv.FONT_HERSHEY_PLAIN,
                   3, (255, 0, 0), 3)

        cv.imshow("Image", img)

        if cv.waitKey(1) & 0xFF == ord('q'):
            break

    capture.release()
    cv.destroyAllWindows()

if __name__ == "__main__":
    main()