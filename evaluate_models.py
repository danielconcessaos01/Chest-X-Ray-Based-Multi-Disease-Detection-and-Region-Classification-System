import os
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
MODELS_DIR = os.path.join(BASE_DIR, "models")

IMG_SIZE = (224, 224)
BATCH_SIZE = 32

# Validation data (same split as training)
datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)
val_gen = datagen.flow_from_directory(
    DATASET_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation',
    shuffle=False,
)

class_names = list(val_gen.class_indices.keys())
y_true = val_gen.classes

models_to_eval = [
    ("ConvNeXt (best .keras)", os.path.join(MODELS_DIR, "convnext_chest.keras")),
    ("ConvNeXt (.h5 legacy)",  os.path.join(MODELS_DIR, "convnext_chest.h5")),
    ("DenseNet121 (.h5)",      os.path.join(MODELS_DIR, "densenet121_chest.h5")),
]

for name, path in models_to_eval:
    if not os.path.exists(path):
        print(f"\n{'='*60}")
        print(f"  {name}: FILE NOT FOUND — skipping")
        print(f"{'='*60}")
        continue

    print(f"\n{'='*60}")
    print(f"  Evaluating: {name}")
    print(f"  Path: {path}")
    print(f"{'='*60}")

    try:
        model = tf.keras.models.load_model(path, safe_mode=False, compile=False)
    except Exception as e:
        print(f"  ERROR loading model: {e}")
        continue

    # Evaluate using predict
    val_gen.reset()

    # Per-class report
    val_gen.reset()
    y_pred_probs = model.predict(val_gen, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)

    print(f"\n  Classification Report:")
    print(classification_report(y_true, y_pred, target_names=class_names, digits=3))

    cm = confusion_matrix(y_true, y_pred)
    print(f"  Confusion Matrix:")
    # Header
    header = "            " + "  ".join(f"{c[:6]:>6}" for c in class_names)
    print(header)
    for i, row in enumerate(cm):
        row_str = "  ".join(f"{v:>6}" for v in row)
        print(f"  {class_names[i][:10]:<10} {row_str}")

print("\n✅ Evaluation complete.")
