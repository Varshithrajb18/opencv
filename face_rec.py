import os
import cv2 as cv
import numpy as np
people=['sudeep','virat']
haarcascade=cv.CascadeClassifier('haar_face.xml')
dir=r'C:\Users\varsh\OneDrive\Desktop\VS_Code\opencv\face'

features=[]
labels=[]

def train_():
    for person in people:
        path= os.path.join(dir, person)
        label=people.index(person)

        for img in os.listdir(path):
            img_path= os.path.join(path, img)

            img_arr=cv.imread(img_path)
            gray= cv.cvtColor(img_arr, cv.COLOR_BGR2GRAY)

            faces_reat=haarcascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=10)

            for (x,y,w,h) in faces_reat:
                faces_roi=gray[y:y+h, x:x+w]
                features.append(faces_roi)
                labels.append(label)

train_()
print("training done")

features=np.array(features, dtype='object')
labels=np.array(labels)

face_reco= cv.face.LBPHFaceRecognizer_create()

#train the recognizer
face_reco.train(features, labels)
face_reco.save('face_trained.yml')

np.save('features.npy', features)
np.save('labels.npy', labels)