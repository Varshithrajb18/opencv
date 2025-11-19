import cv2 as cv

img= cv.imread('photos/women.jpeg')
gray=cv.cvtColor(img, cv.COLOR_BGR2GRAY)
haarcascade=cv.CascadeClassifier('haar_face.xml')
faces_rect=haarcascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3)
print(len(faces_rect))

for (x,y,w,h) in faces_rect:
    cv.rectangle(img, (x,y), (x+w, y+h), (0, 255, 0), thickness=2)

cv.imshow("Detected_FAces", img)
cv.waitKey(0)