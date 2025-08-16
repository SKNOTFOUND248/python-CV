
import cv2
import os
from math import floor
from time import sleep

cam = cv2.VideoCapture(0)

def constrac(pixcel,key,contract = 255) :

    contract = max(1,contract)

    index = min(len(key)-1,pixcel * (len(key)-1) * contract)

    return key[index] 

def process(pig,width = 100):

    key = '@$&*+=-:. '
    h = int(pig.shape[0] * width/pig.shape[1] * 0.55)
    pig = cv2.resize(pig,(width,h))
    pig = cv2.cvtColor(pig,cv2.COLOR_BGR2GRAY)
    pig= cv2.flip(pig,1)
    pig = cv2.normalize(pig,None,0,255,cv2.NORM_MINMAX)
    frame = ''
    for r in pig:
        for c in r :
            frame += constrac(c,key,255)

        frame+='\n'    

    return frame    

def clear_terminal() :
    os.system('cls' if os.name == 'nt' else 'clear')

while(1) :
    _,frame = cam.read()
    fps = cam.get(cv2.CAP_PROP_FPS)
    delay = 1.0/fps if fps > 0 else 0.03

    clear_terminal()
    print(process(frame))
    sleep(0.03)

cam.release()
cv2.destroyAllWindows()