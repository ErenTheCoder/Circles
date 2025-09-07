import cv2
import numpy as ny

img = cv2.imread('eyes.jpg', cv2.IMREAD_COLOR)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
gray_blurred = cv2.blur(gray, (3,3))

detected_circles = cv2.HoughCircles(gray_blurred, cv2.HOUGH_GRADIENT, 1, 20, param1 = 50, param2 = 30, minradius = 1, maxradius = 40)


if detected_circles is not None:
    detected_circles = np.unit16(np.around(detected_circles))
    for pt in detected_circles[0,:]:
        a, b, r = pt[0], pt[1], pt[2]
        cv2.circle(img,(a,b), r (0,255,0), 2)
        cv2.circle(img,(a,b), 1 (0,0,255), 3)
        cv2.imshow("Dectected_Circles")
        cv2.waitKey

cv2.destroyAllWindows()


import cv2
import numpy as np
image = cv2.imread('blobs.jpg')


params = cv2.SimpleBlobDetector_params()

params.filterByArea = True
params.minArea = 100

params.filterByCurcularity = True
params.minCurcularity = 0.9

params.filterByConvexity = True
params.minConvexity = 0.2

params.filterByInertia = True
params.minInertiaRatio = 0.01

detector = cv2.SimpleBlobDetector_create(params)

keypoints = detector.detect(image)

blank = np.zeros((1,1))
blobs = cv2.drawKeypoints(image, keypoints, blank, (0,0,255), cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)

number_of_blobs = len(keypoints)
text = "Number Of Circular Blobs: " + str(len(keypoints))

cv2.putText(blobs, text, (20,550), cv2.FONT_HERSHEY_SIMPLEX, 1,(0,100,255), 2)


cv2.imshow("Filtering Circular Blobs Only", blobs)
cv2.waitKey(0)
cv2.destroyAllWindows()




