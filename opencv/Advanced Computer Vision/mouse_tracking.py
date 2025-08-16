import cv2
import mediapipe as mp
import time
import pyautogui as g

class BodyDetection:
    def __init__(self, mode=False,uppe=False, sm=True, detection_confidence=0.5, tracking_confidence=0.5):
        self.mp_poses = mp.solutions.pose
        self.poses = self.mp_poses.Pose()
        self.mp_draw = mp.solutions.drawing_utils

    def find_Body(self, img, draw=True):
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.results = self.poses.process(img_rgb)

        if self.results.pose_landmarks:
                    self.mp_draw.draw_landmarks(
                        img,self.results.pose_landmarks, self.mp_poses.POSE_CONNECTIONS
                    )
        return img

class HandDetection:
    def __init__(self, mode=False, max_hands=2, detection_confidence=0.5, tracking_confidence=0.5):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=mode,
            max_num_hands=max_hands,
            min_detection_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence
        )
        self.mp_draw = mp.solutions.drawing_utils

    def find_hands(self, img, draw=True):
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.results = self.hands.process(img_rgb)

        if self.results.multi_hand_landmarks:
            for hand_landmarks in self.results.multi_hand_landmarks:
                if draw:
                    self.mp_draw.draw_landmarks(
                        img, hand_landmarks, self.mp_hands.HAND_CONNECTIONS
                    )
        return img
    
    def locate_and_Move_mouse(self,img,hand = 0) :
        imlist = []
        if self.results.multi_hand_landmarks :
            hands = self.results.multi_hand_landmarks[hand]
            for id,land in enumerate(hands.landmark) :
                h,w,c = img.shape
                cx,cy = int(land.x * w),int(land.y * h) 
                imlist.append([id,cx,cy])
                #cv2.circle(img,(cx,cy),25,(255,0,255),cv2.FILLED)

        return imlist        


if __name__ == '__main__':
    cap = cv2.VideoCapture(0)
    face = cv2.CascadeClassifier('C:\Mymatplotlibpratice\opencv\contents\haarcascade_frontalface_default.xml')
    smile_cascade = cv2.CascadeClassifier('C:\\Mymatplotlibpratice\\opencv\\contents\\haarcascade_smile.xml')
    eye_cascade = cv2.CascadeClassifier('C:\\Mymatplotlibpratice\\opencv\\contents\\haarcascade_eye.xml')

    p_time = 0
    detector = BodyDetection()

    while True:
        success, frame = cap.read()
        if not success:
            print("Failed to capture image")
            break

        frame = cv2.flip(frame,1)    
        frame = detector.find_Body(frame)
        gray_image = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        faces = face.detectMultiScale(gray_image,scaleFactor=1.1,minNeighbors=5)
        for (x,y,w,h) in faces :
            cv2.rectangle(frame,(x,y),(x+w,y+h),(235, 206, 135),2)
            cv2.putText(frame,'FACE DETECTED',(x+10,y-10),cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)

            crop = gray_image[y:y+h,x:x+w]

            smile = smile_cascade.detectMultiScale(crop,1.1,5)
            eyes = eye_cascade.detectMultiScale(crop,1.1,5)

            if len(smile) > 0 :
                cv2.putText(frame,'SMILE',(x+10,y-35),cv2.FONT_HERSHEY_SIMPLEX,1,(255,0,0),2)
           
            
            if len(eyes) > 0 :
                cv2.putText(frame,'Opened',(x+10,y-60),cv2.FONT_HERSHEY_SIMPLEX,1,(255,0,0),2)
            else :
                cv2.putText(frame,'Closed',(x+10,y-60),cv2.FONT_HERSHEY_SIMPLEX,1,(255,0,0),2)
        # imlist = detector.locate_and_Move_mouse(frame)

        # if imlist :
        #     listoftip = imlist[8]
        #     g.moveTo(listoftip[1],listoftip[2])

        # FPS calculation
        c_time = time.time()
        fps = 1 / (c_time - p_time) if c_time != p_time else 0
        p_time = c_time

        cv2.putText(frame, f'FPS: {int(fps)}', (10, 40), cv2.FONT_HERSHEY_SIMPLEX,
                    1, (255, 0, 255), 2)

        cv2.imshow("Hand Tracking", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
