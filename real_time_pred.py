#!/usr/bin/env python3

''' A simple Program for grabbing video from Baumer camera and converting it to opencv stream.
'''

import cProfile
import sys
import cv2
import neoapi
from ultralytics import YOLO


# output_file = sys.argv[1]
# print(output_file)

model = YOLO("detect_flaws_3.pt")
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
try:
    camera = neoapi.Cam()
    camera.Connect()

    isColor = True
    if camera.f.PixelFormat.GetEnumValueList().IsReadable('BGR8'):
        camera.f.PixelFormat.SetString('BGR8')
    elif camera.f.PixelFormat.GetEnumValueList().IsReadable('Mono8'):
        camera.f.PixelFormat.SetString('Mono8')
        isColor = False
    else:
        print('no supported pixelformat')
        sys.exit(0)

    # camera.f.ExposureTime.Set(10000)
    camera.f.ExposureTime.Set(60000)
    # camera.f.ExposureTime.Set(100000)
    camera.f.AcquisitionFrameRateEnable.value = True
    camera.f.AcquisitionFrameRate.value = 60


    while True:
        
        print(f"{counter=}")
        img = camera.GetImage().GetNPArray()
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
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

except (neoapi.NeoException, Exception) as exc:
    print('error: ', exc)
    result = 1

sys.exit(result)
