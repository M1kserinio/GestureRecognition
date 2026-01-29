import cv2
import mediapipe as mp
import time

import math

class handDetector():
    def __init__(self,mode=False,maxHands=2,detectionCon=0.5,trackCon=0.5):
        self.mode = mode
        self.maxHands = maxHands
        self.detectionCon = detectionCon
        self.trackCon = trackCon

        self.mpHands =mp.solutions.hands
        self.hands = self.mpHands.Hands(
            static_image_mode=self.mode,
            max_num_hands=self.maxHands,
            model_complexity=1,
            min_detection_confidence=self.detectionCon,
            min_tracking_confidence=self.trackCon
        )

        self.mpDraw = mp.solutions.drawing_utils

    def findHands(self,img,draw=True):
        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.results = self.hands.process(imgRGB)
       # print(results.multi_hand_landmarks)


        if self.results.multi_hand_landmarks:
            for handLandmarks in self.results.multi_hand_landmarks:
                if draw:
                    self.mpDraw.draw_landmarks(img, handLandmarks, self.mpHands.HAND_CONNECTIONS)
        return img

    def findAllHandsPosition(self, img, draw=True):
        allHands = []

        if self.results.multi_hand_landmarks:
            for hand in self.results.multi_hand_landmarks:
                landmarkList = []
                for id, lm in enumerate(hand.landmark):
                    h, w, c = img.shape
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    landmarkList.append([id, cx, cy])

                    if draw:
                        cv2.circle(img, (cx, cy), 8, (255, 0, 255), cv2.FILLED)

                allHands.append(landmarkList)

        return allHands

    def findPosition(self,img,hadnNumber=0,draw=True): 
        landmarkList = []

        if self.results.multi_hand_landmarks:
            myHand = self.results.multi_hand_landmarks[hadnNumber]

            for id, lm in enumerate(myHand.landmark):
                #  print(id,lm)
                height, width, channel = img.shape
                cx, cy = int(lm.x * width), int(lm.y * height)

                landmarkList.append([id, cx, cy])
                if draw:
                    cv2.circle(img, (cx, cy), 10, (255, 0, 255), cv2.FILLED)


        return landmarkList

    def detectGesture(self, landmarkList):
        if len(landmarkList) == 0:
            return None

        wrist = landmarkList[0]

        fingers = [4, 8, 12, 16, 20]
        distances = []

        for i in fingers:
            x = landmarkList[i][1] - wrist[1]
            y = landmarkList[i][2] - wrist[2]
            dist = math.sqrt(x * x + y * y)
            distances.append(dist)

        avgDist = sum(distances) / len(distances)

        if avgDist > 120:  # kalibruj
            return "OPEN HAND"
        else:
            return "FIST"



def main():
    pTime = 0
    cTime = 0
    cap = cv2.VideoCapture(0)
    detector = handDetector()
    while True:

        success, img = cap.read()
        img = detector.findHands(img)
        hands = detector.findAllHandsPosition(img)

        for i, hand in enumerate(hands):
            gesture = detector.detectGesture(hand)
            if gesture:
                cv2.putText(img, f"Hand {i + 1}: {gesture}",
                            (10, 80 + i * 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 2)
        cTime = time.time()
        fps = 1 / (cTime - pTime)
        pTime = cTime

        cv2.putText(img, str(int(fps)), (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)

        cv2.imshow("Image", img)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break


if __name__ == '__main__':
    main()