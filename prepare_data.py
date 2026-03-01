import os
import shutil
import random
from PIL import Image
from tqdm import tqdm

def is_valid_image(path):
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except:
        return False

def prepare_data():
    raw_data_dir = os.path.join("data", "PetImages")
    base_dir = os.path.join("data", "processed")
    os.makedirs(base_dir, exist_ok=True)
    
    for split in ['train', 'val', 'test']:
        for label in ['Cat', 'Dog']:
            os.makedirs(os.path.join(base_dir, split, label), exist_ok=True)
            
    categories = ['Cat', 'Dog']
    
    for category in categories:
        print(f"Processing {category}...")
        src_dir = os.path.join(raw_data_dir, category)
        images = [f for f in os.listdir(src_dir) if f.endswith('.jpg')]
        
        # Filter valid images
        valid_images = []
        for img_name in tqdm(images, desc=f"Verifying {category}"):
            img_path = os.path.join(src_dir, img_name)
            if is_valid_image(img_path):
                valid_images.append(img_name)
        
        random.shuffle(valid_images)
        
        # 80/10/10 split
        n = len(valid_images)
        train_end = int(n * 0.8)
        val_end = int(n * 0.9)
        
        splits = {
            'train': valid_images[:train_end],
            'val': valid_images[train_end:val_end],
            'test': valid_images[val_end:]
        }
        
        for split_name, split_images in splits.items():
            dst_dir = os.path.join(base_dir, split_name, category)
            for img_name in tqdm(split_images, desc=f"Copying {category} to {split_name}"):
                src_path = os.path.join(src_dir, img_name)
                dst_path = os.path.join(dst_dir, img_name)
                # We will resize during loading in the training script to keep raw data flexible,
                # but here we just copy valid files.
                shutil.copy(src_path, dst_path)

if __name__ == "__main__":
    prepare_data()
