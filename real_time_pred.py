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

model = YOLO("detect_flaws_2.pt")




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
        img = camera.GetImage().GetNPArray()
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        res = model(img)
        img2display = res[0].plot()
        

        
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
