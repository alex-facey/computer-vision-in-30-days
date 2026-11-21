import os
import pickle

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model_dict = pickle.load(open(os.path.join(BASE_DIR, 'model.p'), 'rb'))
model = model_dict['model']

# same as the tutorial, but using the Tasks API
# (mp.solutions.hands doesn't exist in new mediapipe)
hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path=os.path.join(BASE_DIR, 'models', 'hand_landmarker.task')),
    num_hands=1,
    min_hand_detection_confidence=0.3,
))

labels_dict = {0: 'A', 1: 'B', 2: 'L'}

cap = cv2.VideoCapture(0)

while True:
    data_aux = []
    x_ = []
    y_ = []

    ret, frame = cap.read()
    if not ret:
        break

    H, W, _ = frame.shape

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb))
    if results.hand_landmarks:
        for hand_landmarks in results.hand_landmarks:
            for lm in hand_landmarks:
                x_.append(lm.x)
                y_.append(lm.y)
                data_aux.append(lm.x)
                data_aux.append(lm.y)
                cv2.circle(frame, (int(lm.x * W), int(lm.y * H)), 4, (0, 255, 0), -1)

        x1 = int(min(x_) * W) - 10
        y1 = int(min(y_) * H) - 10
        x2 = int(max(x_) * W) - 10
        y2 = int(max(y_) * H) - 10

        prediction = model.predict([np.asarray(data_aux)])
        predicted_character = labels_dict[int(prediction[0])]

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 0), 4)
        cv2.putText(frame, predicted_character, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 3,
                    cv2.LINE_AA)

    cv2.imshow('frame', frame)
    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
