#!/usr/bin/env python3

''' A simple Program for grabbing video from webcam and converting it to opencv stream.
'''

import cProfile
import sys
import cv2
from ultralytics import YOLO


# output_file = sys.argv[1]
# print(output_file)

model = YOLO("./output/detect_flaws_2_v4.pt")
line = [200,0,200,1400]
counter = 0
unactive_frames = 0
# font
font = cv2.FONT_HERSHEY_SIMPLEX
# org
org = (20, 20)
# fontScale
fontScale = 1
# Blue color in BGR
color = (0, 255, 0)
  
# Line thickness of 2 px
thickness = 2

   


# get images, display and store stream (opencv_cap)
result = 0
camera = cv2.VideoCapture(0)

while True:
    
    print(f"{counter=}")
    ret, img = camera.read()
    img = cv2.flip(img,1)
    res = model(img, verbose=False)
    if res[0].boxes:
        for box in res[0].boxes.xyxy:
            cx, cy = (int(box[0]) + int(box[2])) // 2, (int(box[1]) + int(box[3])) //2
            cv2.circle(img, (cx, cy), 10, (255,0,255), 10)
            
            if line[1] < cy < line[3] and line[2] - 200 < cx < line[2] +20:
                if unactive_frames == 0:
                    counter += 1
                unactive_frames += 1
                if unactive_frames == 10:
                    unactive_frames = 0

            
    img2display = res[0].plot()
    # Using cv2.putText() method
    img2display = cv2.putText(img2display, f"Counter:{counter}", org, font, 
                fontScale, color, thickness, cv2.LINE_AA)
    cv2.line(img2display, (line[0], line[1]), (line[2], line[3]), (0,255,255), 10)

    
    title = 'press ESC to exit ..'
    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    cv2.imshow(title, img2display)
    # video.write(img)

    if cv2.waitKey(1) == 27:
        break

cv2.destroyAllWindows()
# video.release()


sys.exit(result)
