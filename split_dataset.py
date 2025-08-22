import os
import shutil
import random

def split_data(source_dir, dest_dir, train_ratio=0.7, val_ratio=0.2):
    # Ensure the destination folder exists
    os.makedirs(dest_dir, exist_ok=True)

    for class_name in os.listdir(source_dir):
        class_path = os.path.join(source_dir, class_name)

        if not os.path.isdir(class_path):
            continue  # Skip non-folder files

        # List all image files (skip hidden files)
        images = [img for img in os.listdir(class_path) if not img.startswith('.')]
        random.shuffle(images)

        if len(images) == 0:
            print(f"⚠️ No images found for class: {class_name}")
            continue

        train_end = int(train_ratio * len(images))
        val_end = train_end + int(val_ratio * len(images))

        split_names = ['train', 'val', 'test']
        split_ranges = [images[:train_end], images[train_end:val_end], images[val_end:]]

        for split, split_images in zip(split_names, split_ranges):
            dest_class_dir = os.path.join(dest_dir, split, class_name)
            os.makedirs(dest_class_dir, exist_ok=True)
            for img in split_images:
                src = os.path.join(class_path, img)
                dst = os.path.join(dest_class_dir, img)
                shutil.copyfile(src, dst)

        print(f"✅ {class_name}: {len(images)} images → "
              f"{len(split_ranges[0])} train / {len(split_ranges[1])} val / {len(split_ranges[2])} test")

# Paths
source = 'rice_leaf_diseases'   # Folder with 4 subfolders (including Healthy leaf)
destination = 'dataset'

split_data(source, destination)
print("🎯 Dataset splitting complete!")
