#create dataset

import mediapipe as mp
import cv2
import os
import pickle

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# same as the tutorial, but using the Tasks API
# (mp.solutions.hands doesn't exist in new mediapipe)
model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models', 'hand_landmarker.task')

hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path=model_path),
    num_hands=1,
    min_hand_detection_confidence=0.3,
))

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')

data = []
labels = []
for dir_ in os.listdir(DATA_DIR):
    for img_path in os.listdir(os.path.join(DATA_DIR, dir_)):
        data_aux = []
        img = cv2.imread(os.path.join(DATA_DIR, dir_, img_path))
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        results = hands.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb))
        for hand_landmarks in results.hand_landmarks:
            for i in range(len(hand_landmarks)):
                x = hand_landmarks[i].x
                y = hand_landmarks[i].y
                data_aux.append(x)
                data_aux.append(y)

        # skip images where no hand was detected (they'd break the array shape later)
        if len(data_aux) == 42:
            data.append(data_aux)
            labels.append(dir_)

f = open('data.pickle', 'wb')
pickle.dump({'data': data, 'labels': labels}, f)
f.close()
print('saved', len(data), 'samples')
