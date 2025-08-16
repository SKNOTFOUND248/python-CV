import cv2
import numpy as np
import math as m

distance_threshold=0.06912

class Point:
    def __init__(self,point,lb):
        self.point = point
        self.neg = []
        self.le = lb

    def Add_neg(self,p) :
        self.neg.append(p) 

    def get_neg_point(self):
        for n in self.neg :
            yield n

    def get_Point(self):
        return self.point     
    def get_lb(self) :
        return self.le   

def DrawLines(img,i):
    pre_neg_dist =[]
    pre_neg = []
    theta = 0
    for p in i.get_neg_point():

            x1,y1=i.get_Point()
            x2,y2=p.get_Point()
            pre_neg_dist.append([x2,y2])
            distance=m.sqrt((x2-x1)**2+(y2-y1)**2)
            tx=(x1+x2)//2
            ty=(y1+y2)//2
            s =  f'{((y2-y1) / (x2-x1)):.2f}' if (x1-x2) else 'INF'

            pre_neg.append(distance)  
            cv2.line(img,(x1,y1),(x2,y2),(255,0,255),2)
            if len(pre_neg) == 2:
                x_1,y_1 = pre_neg_dist[0]
                x_2,y_2  = pre_neg_dist[1]
                v1 = ((x_1 - x1),(y_1-y1))
                v2 = ((x_2 - x1),(y_2-y1)) 
                dot = v1[0] * v2[0] + v1[1] * v2[1]
                theta = m.degrees(m.acos((dot/(pre_neg[0] * pre_neg[1]))))
                cv2.putText(img,f'{i.get_lb()} : {theta:.2f}',(x1,y1-10),cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,255),2)
                theta = 0
                pre_neg.pop(0)
                pre_neg_dist.pop(0)


            cv2.putText(img,f'{distance*(distance_threshold):.2f} cm & m = {s}',(tx,ty),cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,255),2)
            
    return img

frame=cv2.VideoCapture(0)
frame.set(cv2.CAP_PROP_FRAME_WIDTH,1280)
frame.set(cv2.CAP_PROP_FRAME_HEIGHT,720)

cv2.namedWindow('Camera',cv2.WINDOW_NORMAL)



while True:
    ok,img=frame.read()
    img = cv2.flip(img,1)
    hsv=cv2.cvtColor(img,cv2.COLOR_BGR2HSV)

    lower_yellow=np.array([100,150,0])
    upper_yellow=np.array([140,255,255])

    mask=cv2.inRange(src=hsv,lowerb=lower_yellow,upperb=upper_yellow)

    result=cv2.bitwise_and(src1=img,src2=img,mask=mask)

    contors,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)

    le=65
    XY=[]

    for i in contors:
        if cv2.contourArea(i)>500:
            text=chr(le)
            le=le+1
            x,y,w,h=(cv2.boundingRect(i))
    
            cx=x+(w)//2
            cy=y+(h)//2
            pp = Point([cx,cy],str(text))

            for point in XY :
                pp.Add_neg(point)
                point.Add_neg(pp)

            XY.append(pp)
        
            cv2.rectangle(img,(x,y),((x+w),(y+h)),(0,255,0),3)
            cv2.circle(img,(cx,cy),(5),(0,0,255),-1)
        
    

            cv2.putText(img,f'{text}',((cx-50),(cy+10)),cv2.FONT_HERSHEY_SIMPLEX,1,(255,0,0),3)
    

    
    for i in XY:
        img = DrawLines(img,i)
        
    #cv2.imshow("hsv",hsv)

    #cv2.imshow("mask",mask)


    #cv2.imshow("result",result)
    #cv2.drawContours(img,contors,-1,(0,255,0),3)
    cv2.imshow("Camera",img)



    if cv2.waitKey(1)==ord("q"):
        break
    

cv2.destroyAllWindows()