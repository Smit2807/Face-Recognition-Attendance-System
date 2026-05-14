import os
import numpy as np
from deepface import DeepFace

dataset = "dataset"

db = {}

for person in os.listdir(dataset):

    person_path = os.path.join(dataset, person)

    embeddings = []

    for img_name in os.listdir(person_path):

        img_path = os.path.join(person_path, img_name)

        try:

            embedding = DeepFace.represent(
                img_path=img_path,
                model_name="Facenet",
                enforce_detection=False
            )[0]["embedding"]

            embeddings.append(embedding)

            print(f"Processed: {img_name}")

        except Exception as e:
            print("Error:", e)

    if embeddings:
        db[person] = np.mean(embeddings, axis=0)

np.save("face_db.npy", db)

print("Face database created successfully!")