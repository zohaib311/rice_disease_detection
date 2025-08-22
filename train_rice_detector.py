import os
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers, models
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint
from PIL import Image

IMG_H, IMG_W = 224, 224
BATCH = 32
DATA_DIR = "rice_vs_not_rice"

folders = ["rice_vs_not_rice/train/rice_leaf",
           "rice_vs_not_rice/train/not_rice",
           "rice_vs_not_rice/val/rice_leaf",
           "rice_vs_not_rice/val/not_rice"]

for folder in folders:
    print(f"Checking folder: {folder}")
    for filename in os.listdir(folder):
        filepath = os.path.join(folder, filename)
        try:
            img = Image.open(filepath)
            img.verify()  # check if image can be opened
        except (IOError, SyntaxError):
            print(f"Corrupt file removed: {filepath}")
            os.remove(filepath)


train_gen = ImageDataGenerator(rescale=1./255, rotation_range=15, zoom_range=0.15, horizontal_flip=True)
val_gen = ImageDataGenerator(rescale=1./255)

train_data = train_gen.flow_from_directory(
    os.path.join(DATA_DIR, "train"),
    target_size=(IMG_H, IMG_W), batch_size=BATCH, class_mode="binary"
)
val_data = val_gen.flow_from_directory(
    os.path.join(DATA_DIR, "val"),
    target_size=(IMG_H, IMG_W), batch_size=BATCH, class_mode="binary"
)

base = MobileNetV2(input_shape=(IMG_H, IMG_W, 3), include_top=False, weights="imagenet")
base.trainable = False

model = models.Sequential([
    base,
    layers.GlobalAveragePooling2D(),
    layers.Dense(64, activation="relu"),
    layers.Dropout(0.4),
    layers.Dense(1, activation="sigmoid")
])

model.compile(optimizer=Adam(1e-4), loss="binary_crossentropy", metrics=["accuracy"])
os.makedirs("model", exist_ok=True)
ckpt = ModelCheckpoint("model/rice_detector.h5", monitor="val_accuracy", save_best_only=True)

model.fit(train_data, validation_data=val_data, epochs=8, callbacks=[ckpt])
print("Saved rice vs not-rice model to model/rice_detector.h5")
