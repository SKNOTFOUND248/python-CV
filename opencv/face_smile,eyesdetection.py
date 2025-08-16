import cv2 

cam =cv2.VideoCapture(0)
face_cascade = cv2.CascadeClassifier('C:\\Mymatplotlibpratice\\opencv\\contents\\haarcascade_frontalface_default.xml')
smile_cascade = cv2.CascadeClassifier('C:\\Mymatplotlibpratice\\opencv\\contents\\haarcascade_smile.xml')
eye_cascade = cv2.CascadeClassifier('C:\\Mymatplotlibpratice\\opencv\\contents\\haarcascade_eye.xml')

while True :
    ret,frame = cam.read()
    if ret:
        frame = cv2.flip(frame,1)
        gray_image = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray_image,scaleFactor=1.1,minNeighbors=5)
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


                

        cv2.imshow('Face Detection',frame)
    else :
        break    

    if cv2.waitKey(1) & 0xFF == ord('q') :
        break

cam.release()
cv2.destroyAllWindows()        



