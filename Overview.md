## **1st file:**

# Python Script: Dataset Splitter Documentation

This documentation explains how the Python script works for splitting image datasets into **train**, **validation**, and **test** sets.

---

## Imports (Lines 1–3)

- **`import os`** — Handles filesystem operations like listing directories, joining paths, and creating directories.
- **`import shutil`** — Provides high-level file operations such as copying files.
- **`import random`** — Used to shuffle the image list before splitting to ensure randomness.

---

## Function Definition (Line 5)

```python
def split_data(source_dir, dest_dir, train_ratio=0.7, val_ratio=0.2):
```

The function `split_data` takes the following parameters:

- **`source_dir`** → Path where the class subfolders are located (each class folder contains images).
- **`dest_dir`** → Path where new folders `train/`, `val/`, and `test/` will be created.
- **`train_ratio`** → Fraction of images assigned to the training split (default = `0.7`).
- **`val_ratio`** → Fraction of images assigned to the validation split (default = `0.2`).

> **Note:** The **test ratio** is calculated implicitly as:
>
> ```python
> test_ratio = 1 - (train_ratio + val_ratio)
> ```

---

## Ensure Destination Directory Exists (Line 7)

```python
os.makedirs(dest_dir, exist_ok=True)
```

- Creates `dest_dir` if it doesn't exist.
- `exist_ok=True` prevents errors if the directory already exists.

---

## Iterate Over Classes (Lines 9–13)

```python
for class_name in os.listdir(source_dir):
    class_path = os.path.join(source_dir, class_name)
    if not os.path.isdir(class_path):
        continue
```

- Loops through each **class folder** inside `source_dir`.
- **Skips non-directory files** like `README.md`.

---

## List and Shuffle Images (Lines 15–17)

```python
images = [img for img in os.listdir(class_path) if not img.startswith('.')]
random.shuffle(images)
```

- Lists all files in the class folder, **excluding hidden files** (those starting with `.`).
- Randomly shuffles the list **in-place** for unbiased splitting.

> ⚠ **Note:** The script does NOT check file extensions, so non-image files could be included accidentally.

---

## Handle Empty Classes (Lines 19–21)

If a class folder has **no images**, the script prints a warning and skips it.

---

## Compute Split Indices (Lines 23–24)

```python
train_end = int(train_ratio * len(images))
val_end = train_end + int(val_ratio * len(images))
```

- **Training split**: `images[:train_end]`
- **Validation split**: `images[train_end:val_end]`
- **Test split**: `images[val_end:]`

Example with 10 images:

- Train → 7
- Val → 2
- Test → 1

> ⚠ **Rounding behavior:** Uses `int()` which **floors values**, potentially leaving extra images in the test set.

---

## Define Split Names and Ranges (Lines 26–27)

```python
split_names = ['train', 'val', 'test']
split_ranges = [images[:train_end], images[train_end:val_end], images[val_end:]]
```

---

## Copy Files Into Split Folders (Lines 29–35)

```python
for split, split_images in zip(split_names, split_ranges):
    dest_class_dir = os.path.join(dest_dir, split, class_name)
    os.makedirs(dest_class_dir, exist_ok=True)

    for img in split_images:
        src = os.path.join(class_path, img)
        dst = os.path.join(dest_class_dir, img)
        shutil.copyfile(src, dst)
```

- Creates folders like `dataset/train/ClassName/`.
- Copies files to their respective split folder.

---

## Print Summary Per Class (Lines 37–38)

After processing each class, the script prints a summary showing how many images went into each split.

---

## Main Script Execution (Lines 40–45)

```python
source = 'rice_leaf_diseases'
destination = 'dataset'

split_data(source, destination)
print("🎯 Dataset splitting complete!")
```

- **Input Folder:** `rice_leaf_diseases/` (must contain class subfolders).
- **Output Folder:** `dataset/`.
- Calls the function with default split ratios.

---

## **Example Folder Structure**

Before running the script:

```
rice_leaf_diseases/
├── Healthy/
│   ├── img1.jpg
│   ├── img2.jpg
│   └── ...
└── BrownSpot/
    ├── img1.jpg
    ├── img2.jpg
    └── ...
```

After running the script:

```
dataset/
├── train/
│   ├── Healthy/
│   └── BrownSpot/
├── val/
│   ├── Healthy/
│   └── BrownSpot/
└── test/
    ├── Healthy/
    └── BrownSpot/
```

---

## Improvements to Consider

- Add file extension filtering to include **only images**.
- Handle rounding more accurately for better split ratios.
- Add logging instead of just `print` statements for better tracking.
- Include error handling for missing directories or permissions issues.

---

## **Final Notes**

This script provides a **simple, reproducible way** to split datasets for machine learning projects.

<!-- ==================================================-->

---

## **2nd file:**

# Rice Leaf Disease Classification - Model Building and Training Documentation

This document explains the step-by-step process of building and training a deep learning model using **MobileNetV2** for rice leaf disease detection.

---

## Lines 1–5: Import Required Libraries

```python
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt
import os
```

**Explanation:**

- **`tensorflow`** → Main library for deep learning.
- **`ImageDataGenerator`** → Utility to:
  - Load images directly from folders.
  - Apply real-time augmentation during training.
- **`matplotlib.pyplot`** → Used for plotting training metrics like accuracy.
- **`os`** → Handles paths and directory operations.

---

## Lines 7–11: Define Constants

```python
IMG_HEIGHT = 224
IMG_WIDTH = 224
BATCH_SIZE = 32
DATASET_DIR = "dataset"
```

- **`IMG_HEIGHT` & `IMG_WIDTH`** → Target image size (MobileNetV2 default is 224×224).
- **`BATCH_SIZE`** → Number of images processed at once.
- **`DATASET_DIR`** → Location of the split dataset created earlier.

---

## Lines 13–18: Define ImageDataGenerators

```python
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True
)
```

**Purpose: Preprocess & Augment Training Images**

- **`rescale=1./255`** → Normalizes pixel values to [0,1].
- **`rotation_range=20`** → Randomly rotates images up to 20°.
- **`zoom_range=0.2`** → Random zoom up to 20%.
- **`horizontal_flip=True`** → Random horizontal flips to simulate variation.

💡 _Data augmentation helps prevent overfitting by simulating real-world variations._

**Validation & Test Data Generator:**

```python
val_test_datagen = ImageDataGenerator(rescale=1./255)
```

- No augmentation applied here, only normalization.

---

## Lines 21–38: Load Training, Validation, and Testing Sets

The dataset is loaded using the folder structure created earlier.

### **Training Data Loader**

```python
train_data = train_datagen.flow_from_directory(
    os.path.join(DATASET_DIR, 'train'),
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)
```

- Loads images from `dataset/train/`.
- **`class_mode='categorical'`** → One-hot encoded labels for multi-class classification.

### **Validation Data Loader**

```python
val_data = val_test_datagen.flow_from_directory(
    os.path.join(DATASET_DIR, 'val'),
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)
```

- No augmentation for validation data.

### **Test Data Loader**

```python
test_data = val_test_datagen.flow_from_directory(
    os.path.join(DATASET_DIR, 'test'),
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)
```

- **`shuffle=False`** → Maintains original order for accurate predictions.

---

## Lines 40–43: Automatically Detect Classes

```python
num_classes = len(train_data.class_indices)
print("Detected Classes:", train_data.class_indices)
print(f"Number of classes: {num_classes}")
```

- Dynamically detects class names and counts, avoiding hardcoding.

Example output:

```python
{'BrownSpot': 0, 'Healthy': 1, 'LeafSmut': 2}
```

---

## STEP 4: Model Building with MobileNetV2

We now build a custom CNN using **MobileNetV2** as the base model.

### Lines 46–48: Import Required Keras Components

```python
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers, models
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint
```

- **`MobileNetV2`** → Lightweight pre-trained model.
- **`layers` & `models`** → Build custom layers.
- **`Adam`** → Optimizer for stable and efficient training.
- **`ModelCheckpoint`** → Saves the best model automatically.

---

## Lines 50–54: Load Pre-Trained MobileNetV2

```python
base_model = MobileNetV2(
    input_shape=(IMG_HEIGHT, IMG_WIDTH, 3),
    include_top=False,
    weights='imagenet'
)
```

- **`weights='imagenet'`** → Loads pre-trained weights.
- **`include_top=False`** → Excludes final classification layers.

---

## Line 56: Freeze Base Model Layers

```python
base_model.trainable = False
```

- Freezes base model layers to preserve learned features.

---

## Lines 58–63: Build Custom Model

```python
model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(num_classes, activation='softmax')
])
```

**Explanation:**

- **`GlobalAveragePooling2D`** → Reduces feature maps while preventing overfitting.
- **`Dense(128, activation='relu')`** → Fully connected layer.
- **`Dropout(0.5)`** → Prevents overfitting.
- **`Dense(num_classes, activation='softmax')`** → Output layer.

---

## Lines 65–69: Compile the Model

```python
model.compile(
    optimizer=Adam(learning_rate=0.0001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)
```

- **Optimizer**: Adam with a low learning rate.
- **Loss**: `categorical_crossentropy` for multi-class tasks.
- **Metrics**: Accuracy.

---

## Line 71: Model Summary

```python
model.summary()
```

Prints details about the model's architecture.

---

## Lines 74–75: Save Best Model During Training

```python
os.makedirs('model', exist_ok=True)
checkpoint = ModelCheckpoint("model/rice_model.h5", monitor='val_accuracy', save_best_only=True)
```

- Saves the best model based on validation accuracy.

---

## Lines 78–82: Train the Model

```python
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=10,
    callbacks=[checkpoint]
)
```

- **`epochs=10`** → Runs 10 complete training cycles.

---

## Lines 85–90: Plot Training Accuracy

```python
plt.plot(history.history['accuracy'], label='Train Acc')
plt.plot(history.history['val_accuracy'], label='Val Acc')
plt.title('Model Accuracy')
plt.ylabel('Accuracy')
plt.xlabel('Epoch')
plt.legend(loc='lower right')
plt.show()
```

- Visualizes performance and helps identify overfitting.

---

## **Final Notes**

This step completes building and training the MobileNetV2 model for rice leaf disease classification.
