import os
import shutil
import random

def create_dataset():
    base_dir = r"c:\Users\DANIEL\Downloads\PChestXray"
    dest_dir = os.path.join(base_dir, "chest_xray_project", "dataset")

    classes = ["Normal", "Pneumonia", "COVID19", "Tuberculosis"]
    
    # Create destination directories
    for cls in classes:
        os.makedirs(os.path.join(dest_dir, cls), exist_ok=True)

    # Source directories
    covid_src = os.path.join(base_dir, "Covid19_Chest", "COVID-19_Radiography_Dataset", "COVID", "images")
    pneumonia_src = os.path.join(base_dir, "Pneumonia_Chest", "chest_xray", "train", "PNEUMONIA")
    tb_src = os.path.join(base_dir, "TB_CHEST", "TB_Chest_Radiography_Database", "Tuberculosis")
    normal_src = os.path.join(base_dir, "Pneumonia_Chest", "chest_xray", "train", "NORMAL")

    # No limit, use the entire dataset
    LIMIT = None

    def copy_images(src, cls):
        if not os.path.exists(src):
            print(f"Warning: {src} does not exist.")
            return
        
        images = [f for f in os.listdir(src) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]
        # Shuffle for randomness
        random.seed(42)
        random.shuffle(images)
        
        selected = images[:LIMIT]
        print(f"Copying {len(selected)} images for class {cls}...")
        
        for img in selected:
            src_path = os.path.join(src, img)
            dst_path = os.path.join(dest_dir, cls, img)
            try:
                shutil.copy2(src_path, dst_path)
            except Exception as e:
                print(f"Error copying {src_path}: {e}")

    print("Starting dataset preparation...")
    copy_images(covid_src, "COVID19")
    copy_images(pneumonia_src, "Pneumonia")
    copy_images(tb_src, "Tuberculosis")
    copy_images(normal_src, "Normal")
    print("Dataset preparation complete.")

if __name__ == "__main__":
    create_dataset()
