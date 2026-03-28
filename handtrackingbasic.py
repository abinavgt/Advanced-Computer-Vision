#Hand Tracking Basic
import cv2
import mediapipe as mp
import time

cap  = cv2.VideoCapture(0) # 0 for default webcam , and 1 for external devices

mpHands = mp.solutions.hands # this module has palm detection and hand landmarks
hands = mpHands.Hands() # Hands() is a class ( a tempelate for creating the class)
mpDraw = mp.solutions.drawing_utils # it connects the dots on the hand

# Framerate
pTime = 0
cTime = 0

while True:
    success, img = cap.read()
    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) #convert an image from one color space to another
    results = hands.process(imgRGB)
    # print(results.multi_hand_landmarks)

    if results.multi_hand_landmarks: #for detecting the multiple hands
        for handLms in results.multi_hand_landmarks: #handLms detects the 21 landmarks
            for id, lm in enumerate(handLms.landmark):
                h, w, c = img.shape  # c for channels (RGB)
                cx, cy = int(lm.x *w), int(lm.y *h)
                print(id, cx, cy)

                if id ==1:
                    # (img, location, radius, color, fillshape)
                    cv2.circle(img, (cx,cy), 10, (255,0,255), cv2.FILLED)
                
            mpDraw.draw_landmarks(img, handLms, mpHands.HAND_CONNECTIONS)

    cTime = time.time()
    fps = 1/(cTime-pTime)
    pTime = cTime

    #(img, text, org(position), font, fontScale, color, thickness)
    cv2.putText(img, str(int(fps)), (10,70), cv2.FONT_HERSHEY_PLAIN, 3, (255,0,255), 3)

    cv2.imshow("Image", img) # displays the frame
    cv2.waitKey(1) #real time video for 1 , and 0 for static image