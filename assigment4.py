import cv2
import numpy as np

image_path = "C:1000_F_136063185_aDKnWVbsEyfbg3OXZVyYHqSj7N6uS25t.jpg"
img = cv2.imread(image_path)

if img is None:
    raise FileNotFoundError(f"Cannot load image: {image_path}")

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
gray = gray.astype(np.float32)

harris = cv2.cornerHarris(gray, 2, 3, 0.04)
harris = cv2.dilate(harris, None)

threshold = 0.01 * harris.max()
img[harris > threshold] = (0, 0, 255)

cv2.imshow("Harris corners", img)
cv2.waitKey(0)
cv2.destroyAllWindows()
