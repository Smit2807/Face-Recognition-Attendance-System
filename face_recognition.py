import cv2
import os
from deepface import DeepFace

dataset = "dataset"

if not os.path.exists(dataset):
    os.makedirs(dataset)

cam = cv2.VideoCapture(0)

name = input("Enter name: ")
person_path = os.path.join(dataset, name)

if not os.path.exists(person_path):
    os.makedirs(person_path)

count = 0

while count < 20:

    ret, frame = cam.read()
    if not ret:
        break

    cv2.imshow("Registering Face", frame)

    img_path = f"{person_path}/{count}.jpg"
    cv2.imwrite(img_path, frame)

    print("Saved:", img_path)

    count += 1

    if cv2.waitKey(1) == ord('q'):
        break

cam.release()
cv2.destroyAllWindows()