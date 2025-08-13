import cv2
import numpy as np
from keras.models import load_model
import pygame
import random

# ------------------------------
# 1. Load the pre-trained model & face detector
# ------------------------------
model = load_model("models/model.h5", compile=False)
face_cascade = cv2.CascadeClassifier("haarcascade_files/haarcascade_frontalface_default.xml")

# Emotion labels (must match the model's training order)
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

# ------------------------------
# 2. Music mapping for each emotion
# ------------------------------
music_dict = {
    "Happy": ["songs/happy_song.mp3"],
    "Sad": ["songs/sad_song.mp3"],
    "Angry": ["songs/angry_song.mp3"],
    "Neutral": ["songs/neutral_song.mp3"],
    "Surprise": ["songs/surprise_song.mp3"],
    "Fear": ["songs/fear_song.mp3"],
    "Disgust": ["songs/disgust_song.mp3"]
}

# ------------------------------
# 3. Function to play music
# ------------------------------
pygame.mixer.init()
last_emotion = None  # Store last played emotion

def play_music(emotion):
    global last_emotion
    if emotion != last_emotion:  # Only play if emotion changes
        song_list = music_dict.get(emotion, music_dict["Neutral"])
        song = random.choice(song_list)
        print(f"Playing: {song}")
        pygame.mixer.music.load(song)
        pygame.mixer.music.play()
        last_emotion = emotion

# ------------------------------
# 4. Open webcam and detect emotion
# ------------------------------
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (64, 64))  # Resize to match model input
        face = np.expand_dims(face, axis=-1)  # Add channel dimension -> (64, 64, 1)
        face = np.expand_dims(face, axis=0)   # Add batch dimension -> (1, 64, 64, 1)
        face = face / 255.0  # Normalize

        prediction = model.predict(face)
        emotion_index = np.argmax(prediction)
        emotion = emotion_labels[emotion_index]

        cv2.putText(frame, emotion, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)

        play_music(emotion)
        break  # Only use the first detected face for this frame

    cv2.imshow('Emotion Detection', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
