import os
import shutil
import random

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_dir = os.path.join(base_dir, "dataset")
    test_dir = os.path.join(base_dir, "test_images")
    
    os.makedirs(test_dir, exist_ok=True)
    
    classes = ["COVID19", "Normal", "Pneumonia", "Tuberculosis"]
    num_samples = 5 # Coping 5 images per class for testing
    
    for cls in classes:
        cls_dir = os.path.join(dataset_dir, cls)
        if not os.path.exists(cls_dir):
            print(f"Skipping {cls}, directory not found.")
            continue
            
        images = [f for f in os.listdir(cls_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        if not images:
            continue
            
        # Select random images
        selected = random.sample(images, min(len(images), num_samples))
        
        for idx, img in enumerate(selected):
            src = os.path.join(cls_dir, img)
            # Rename the file to clearly indicate what it is supposed to be
            ext = os.path.splitext(img)[1]
            dest_name = f"TEST_{cls}_sample{idx+1}{ext}"
            dest = os.path.join(test_dir, dest_name)
            shutil.copy2(src, dest)
            print(f"Copied {dest_name} into test_images/")
            
    print(f"\nSuccess! You can find the sample test images in: {test_dir}")

if __name__ == '__main__':
    main()
