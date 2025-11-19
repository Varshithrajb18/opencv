import numpy as np
import cv2 as cv

haarcascade=cv.CascadeClassifier('haar_face.xml')

people=['sudeep','virat']
# features=np.load('features.npy', allow_pickle=True)
# labels=np.load('labels.npy')

face_reco= cv.face.LBPHFaceRecognizer_create()
face_reco.read('face_trained.yml')

img=cv.imread(r'C:\Users\varsh\OneDrive\Desktop\VS_Code\opencv\face\virat\images.jpeg')

gray=cv.cvtColor(img,cv.COLOR_BGR2GRAY)
# cv.imshow('per',gray)

#detect the face
face_rect=haarcascade.detectMultiScale(gray, 1.1, 12)

for (x,y,w,h) in face_rect:
    faces_roi=gray[y:y+h, x:x+h]

    label, confi=face_reco.predict(faces_roi)
    print(f'Label ={people[label]} with a confidance of {confi}')

    cv.putText(img, str(people[label]), (20,20), cv.FONT_HERSHEY_COMPLEX, 1.0, (255,0,0), thickness=2)
    cv.rectangle(img, (x,y), (x+w, y+h), (0,255,0), 2)

cv.imshow("Detected img", img)
cv.waitKey(0)