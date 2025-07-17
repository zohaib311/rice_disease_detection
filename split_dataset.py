import os
import shutil
import random

def split_data(source_dir, dest_dir, train_ratio=0.7, val_ratio=0.2):
    for class_name in os.listdir(source_dir):
        class_path = os.path.join(source_dir, class_name)
        if not os.path.isdir(class_path):
            continue

        images = os.listdir(class_path)
        random.shuffle(images)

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

source = 'rice_leaf_diseases'
destination = 'dataset'

split_data(source, destination)
