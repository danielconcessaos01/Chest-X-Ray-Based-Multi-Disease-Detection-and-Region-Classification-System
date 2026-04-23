import os
import cv2
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix

def evaluate_model():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_dir = os.path.join(base_dir, "dataset")
    models_dir = os.path.join(base_dir, "models")
    
    # Load Model
    model_path = os.path.join(models_dir, "densenet121_chest.h5")
    print(f"Loading model from {model_path}...")
    model = tf.keras.models.load_model(model_path)
    
    def apply_clahe(img):
        img_uint8 = np.clip(img, 0, 255).astype(np.uint8)
        lab = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        cl = clahe.apply(l)
        limg = cv2.merge((cl,a,b))
        final = cv2.cvtColor(limg, cv2.COLOR_LAB2RGB)
        return final.astype(np.float32)
    
    # Validation data generator
    print("Loading validation dataset...")
    datagen = ImageDataGenerator(
        preprocessing_function=apply_clahe,
        rescale=1./255,
        validation_split=0.2
    )

    val_generator = datagen.flow_from_directory(
        dataset_dir,
        target_size=(224, 224),
        batch_size=32,
        class_mode='categorical',
        subset='validation',
        shuffle=False # IMPORTANT: Must not shuffle to match true labels to predictions
    )
    
    # Get true labels and class names
    y_true = val_generator.classes
    class_names = list(val_generator.class_indices.keys())
    
    # Predict
    print("Running predictions on validation set...")
    y_pred_probs = model.predict(val_generator)
    y_pred = np.argmax(y_pred_probs, axis=1)
    
    # Print report
    print("\n" + "="*60)
    print("CLASSIFICATION REPORT (Per-Disease Accuracy)")
    print("="*60)
    report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
    print(report)
    
    print("\n" + "="*60)
    print("CONFUSION MATRIX")
    print("="*60)
    cm = confusion_matrix(y_true, y_pred)
    # format cm heavily
    print(f"{'':>15} " + " ".join([f"{c:>10}" for c in class_names]))
    for i, class_name in enumerate(class_names):
        print(f"{class_name:>15} " + " ".join([f"{val:>10}" for val in cm[i]]))

if __name__ == "__main__":
    evaluate_model()
