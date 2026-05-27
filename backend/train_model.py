
import os
import numpy as np
import cv2
from tqdm import tqdm
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from tensorflow.keras.optimizers import Adam

# Configuration
DATASET_DIR = "../dataset"
CATEGORIES = ["violence", "non_violence"]
IMG_SIZE = 224
INIT_LR = 1e-4
EPOCHS = 20
BS = 32
MAX_FRAMES = 10  # Lowered to reduce memory usage

# Data containers
data = []
labels = []

def extract_frames(video_path, max_frames=MAX_FRAMES):
    """Extracts up to `max_frames` frames from a video."""
    cap = cv2.VideoCapture(video_path)
    frames = []
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_interval = max(1, total_frames // max_frames)
    count, collected = 0, 0

    while cap.isOpened() and collected < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        if count % frame_interval == 0:
            frame = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
            frame = img_to_array(frame)
            frames.append(frame)
            collected += 1
        count += 1

    cap.release()
    return frames

print("[INFO] Loading and processing videos...")
for category in CATEGORIES:
    category_path = os.path.join(DATASET_DIR, category)
    class_num = CATEGORIES.index(category)

    for file in tqdm(os.listdir(category_path)):
        file_path = os.path.join(category_path, file)
        if file.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
            try:
                frames = extract_frames(file_path)
                data.extend(frames)
                labels.extend([class_num] * len(frames))
            except Exception as e:
                print(f"[WARN] Could not process file {file}: {e}")

# Normalize and convert to arrays
data = np.array(data, dtype="float32") / 255.0
labels = to_categorical(np.array(labels), num_classes=2)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(data, labels, test_size=0.2, random_state=42)

# Build model
print("[INFO] Building model...")
baseModel = MobileNetV2(weights="imagenet", include_top=False, input_tensor=Input(shape=(IMG_SIZE, IMG_SIZE, 3)))
x = baseModel.output
x = GlobalAveragePooling2D()(x)
x = Dropout(0.5)(x)
x = Dense(128, activation="relu")(x)
x = Dropout(0.3)(x)
predictions = Dense(2, activation="softmax")(x)

model = Model(inputs=baseModel.input, outputs=predictions)

# Freeze base model layers
for layer in baseModel.layers:
    layer.trainable = False

# Compile model
print("[INFO] Compiling model...")
opt = Adam(learning_rate=INIT_LR, decay=INIT_LR / EPOCHS)
model.compile(loss="binary_crossentropy", optimizer=opt, metrics=["accuracy"])

# Train model
print("[INFO] Training model...")
model.fit(X_train, y_train, batch_size=BS, epochs=EPOCHS, validation_data=(X_test, y_test))

# Save model
print("[INFO] Saving model...")
os.makedirs("model", exist_ok=True)
model.save("model/violence_model_mobilenet.h5")

print("✅ Model trained and saved successfully!")
