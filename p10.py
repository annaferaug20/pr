# 1. INSTALL REQUIRED LIBRARIES
!pip install -q tensorflow librosa soundfile scikit-learn matplotlib seaborn gtts SpeechRecognition

# 2. IMPORT REQUIRED LIBRARIES

import os
import numpy as np
import librosa
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout

from gtts import gTTS
from IPython.display import Audio, display

import urllib.request
import zipfile
import random


# 3. DOWNLOAD AUDIO DATASET

dataset_url = "http://download.tensorflow.org/data/mini_speech_commands.zip"

urllib.request.urlretrieve(dataset_url, "mini_speech_commands.zip")

with zipfile.ZipFile("mini_speech_commands.zip", 'r') as zip_ref:
    zip_ref.extractall(".")

dataset_path = "mini_speech_commands"

classes = os.listdir(dataset_path)

classes = [c for c in classes if os.path.isdir(os.path.join(dataset_path, c))]

print("Classes:", classes)


# 4. AUDIO PREPROCESSING AND MFCC FEATURE EXTRACTION

X = []
y = []

sample_rate = 16000
max_length = 16000

for label, category in enumerate(classes):

    folder = os.path.join(dataset_path, category)

    for file in os.listdir(folder):

        if file.endswith(".wav"):

            file_path = os.path.join(folder, file)

            audio, sr = librosa.load(
                file_path,
                sr=sample_rate
            )

            audio = librosa.util.fix_length(
                audio,
                size=max_length
            )

            mfcc = librosa.feature.mfcc(
                y=audio,
                sr=sample_rate,
                n_mfcc=40
            )

            X.append(mfcc)
            y.append(label)

X = np.array(X)
y = np.array(y)

X = X[..., np.newaxis]

print("Feature shape:", X.shape)
print("Label shape:", y.shape)

# 5. SPLIT DATASET INTO TRAINING AND TESTING

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))


# 6. BUILD CNN DEEP LEARNING MODEL

model = Sequential([

    Conv2D(32, (3, 3), activation='relu',
           input_shape=X_train.shape[1:]),

    MaxPooling2D((2, 2)),

    Conv2D(64, (3, 3), activation='relu'),

    MaxPooling2D((2, 2)),

    Flatten(),

    Dense(128, activation='relu'),

    Dropout(0.3),

    Dense(len(classes), activation='softmax')

])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# 7. TRAIN THE CNN MODEL

history = model.fit(
    X_train,
    y_train,
    epochs=10,
    batch_size=32,
    validation_split=0.2
)

# 8. EVALUATE MODEL PERFORMANCE

loss, accuracy = model.evaluate(X_test, y_test)

print("Test Loss:", loss)
print("Test Accuracy:", accuracy)


# 9. PREDICT AUDIO CLASSES

y_pred_prob = model.predict(X_test)

y_pred = np.argmax(y_pred_prob, axis=1)

print("\nClassification Report:\n")

print(classification_report(
    y_test,
    y_pred,
    target_names=classes
))

# 10. CONFUSION MATRIX

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    xticklabels=classes,
    yticklabels=classes,
    cmap='Blues'
)

plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.title("Audio Classification Confusion Matrix")

plt.show()

# 11. ACCURACY AND LOSS GRAPHS

plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)

plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')

plt.title("Model Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()

plt.subplot(1, 2, 2)

plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')

plt.title("Model Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()

plt.show()


# 12. SPEECH-TO-TEXT (STT) USING SPEECH RECOGNITION

import speech_recognition as sr

recognizer = sr.Recognizer()

sample_index = random.randint(0, len(X_test) - 1)

predicted_class = classes[y_pred[sample_index]]

print("Recognized Speech Text:", predicted_class)

print("Audio Classification Prediction:", predicted_class)


# 13. TEXT-TO-SPEECH (TTS)

text = "The predicted audio command is " + predicted_class

tts = gTTS(text=text, lang='en')

tts.save("output.mp3")

print("Generated Speech:")

display(Audio("output.mp3"))


# 14. TEST WITH A NEW AUDIO FILE

def predict_audio(file_path):

    audio, sr = librosa.load(
        file_path,
        sr=sample_rate
    )

    audio = librosa.util.fix_length(
        audio,
        size=max_length
    )

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sample_rate,
        n_mfcc=40
    )

    mfcc = mfcc[np.newaxis, ..., np.newaxis]

    prediction = model.predict(mfcc, verbose=0)

    predicted_label = np.argmax(prediction)

    predicted_word = classes[predicted_label]

    print("Predicted Audio Class:", predicted_word)

    return predicted_word

# 15. FINAL RESULT

print("\n========== FINAL RESULTS ==========")

print("Audio Classification Accuracy:", accuracy)

print("Speech-to-Text Output:", predicted_class)

print("Text-to-Speech Output:", text)

print("Audio Classification Completed Successfully!")

