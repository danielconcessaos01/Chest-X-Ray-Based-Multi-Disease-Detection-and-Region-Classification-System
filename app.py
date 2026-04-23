import os
import io
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from flask import Flask, request, jsonify, render_template, send_from_directory
from werkzeug.utils import secure_filename
import cv2

# import gradcam functions
from gradcam import make_gradcam_heatmap, overlay_gradcam, draw_bounding_box

from tensorflow.keras.applications.densenet import preprocess_input as densenet_preprocess

app = Flask(__name__)

# Basic Config
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# For static files (images)
UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Load Model - priority: densenet > v2 (improved) > v1 .keras > v1 .h5 > DenseNet fallback
MODEL_PATH_DENSENET = os.path.join(BASE_DIR, "models", "densenet_best.keras")
MODEL_PATH_V2 = os.path.join(BASE_DIR, "models", "convnext_chest_v2.keras")
MODEL_PATH_KERAS = os.path.join(BASE_DIR, "models", "convnext_chest.keras")
MODEL_PATH_H5 = os.path.join(BASE_DIR, "models", "convnext_chest.h5")
FALLBACK_MODEL_PATH = os.path.join(BASE_DIR, "models", "densenet121_chest.h5")

if os.path.exists(MODEL_PATH_DENSENET):
    model_to_load = MODEL_PATH_DENSENET
elif os.path.exists(MODEL_PATH_V2):
    model_to_load = MODEL_PATH_V2
elif os.path.exists(MODEL_PATH_KERAS):
    model_to_load = MODEL_PATH_KERAS
elif os.path.exists(MODEL_PATH_H5):
    model_to_load = MODEL_PATH_H5
elif os.path.exists(FALLBACK_MODEL_PATH):
    model_to_load = FALLBACK_MODEL_PATH
else:
    model_to_load = None

LAST_CONV_LAYER = 'relu'
model = None

if model_to_load:
    try:
        model = tf.keras.models.load_model(model_to_load, safe_mode=False, compile=False)
        print(f"Model loaded successfully from: {model_to_load}")
        for layer in reversed(model.layers):
            try:
                if hasattr(layer, 'output_shape') and isinstance(layer.output_shape, tuple) and len(layer.output_shape) == 4:
                    LAST_CONV_LAYER = layer.name
                    break
            except Exception:
                pass
        print(f"Using Grad-CAM layer: {LAST_CONV_LAYER}")
    except Exception as e:
        print(f"Error loading model: {e}")
        model = None
else:
    print("No model file found. Please run train.py first.")

# Load Class Indices
CLASS_INDICES_PATH = os.path.join(BASE_DIR, "models", "class_indices.json")
if os.path.exists(CLASS_INDICES_PATH):
    with open(CLASS_INDICES_PATH, 'r') as f:
        class_indices = json.load(f)
    print(class_indices)
    classes = {v: k for k, v in class_indices.items()}
else:
    classes = {0: 'COVID19', 1: 'Normal', 2: 'Pneumonia', 3: 'Tuberculosis'}


def apply_clahe(img):
    img_uint8 = np.clip(img, 0, 255).astype(np.uint8)
    lab = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    cl = clahe.apply(l)
    limg = cv2.merge((cl,a,b))
    final = cv2.cvtColor(limg, cv2.COLOR_LAB2RGB)
    return final.astype(np.float32)

def is_ood_image(img_path):
    """
    Heuristically checks if an image is likely Out-Of-Distribution (not an X-ray).
    Medical X-rays are grayscale; natural images have higher color saturation.
    """
    img = cv2.imread(img_path)
    if img is None: return True
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mean_sat = np.mean(hsv[:, :, 1])
    # High saturation generally means a colorful photo, not an X-ray
    if mean_sat > 40:
        return True
    return False

def prepare_image(img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    
    if model_to_load == MODEL_PATH_DENSENET:
        img_array = densenet_preprocess(img_array)
    else:
        img_array /= 255.0  # Default rescale for ConvNeXt legacy models
        
    return img_array


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({'error': 'Model is not trained yet. Please wait.'}), 500
        
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'})

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'})

    if file:
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        try:
            # OOD Check 1: Color Heuristic
            if is_ood_image(filepath):
                return jsonify({'error': 'OUT_OF_DISTRIBUTION', 'message': 'Image does not appear to be a Chest X-Ray. Color photos are not supported.'}), 400

            # Predict
            img_array = prepare_image(filepath)
            preds = model.predict(img_array)
            pred_idx = np.argmax(preds[0])
            confidence = preds[0][pred_idx]
            
            # OOD Check 2: Confidence Threshold
            if confidence < 0.45:
                return jsonify({'error': 'LOW_CONFIDENCE', 'message': f'Model confidence is too low ({confidence*100:.1f}%). Image may be out of distribution.'}), 400
                
            label = classes.get(pred_idx, "Unknown")
            
            # Safe Native OOD Check from the explicitly trained model
            if label.lower() == 'non-xray' or label.lower() == 'non_xray':
                return jsonify({'error': 'OUT_OF_DISTRIBUTION', 'message': 'The model recognized this image as an Out-Of-Distribution image (e.g. Cat or Dog). Please upload a valid Chest X-Ray.'}), 400
            
            # Grad-CAM
            heatmap = make_gradcam_heatmap(img_array, model, LAST_CONV_LAYER, pred_idx)
            
            # Overlay
            superimposed_img = overlay_gradcam(filepath, heatmap)
            
            # Bounding Box (YOLO-style)
            bbox_img = draw_bounding_box(filepath, heatmap, threshold_ratio=0.5)
            
            gradcam_filename = f"heatmap_{filename}"
            gradcam_filepath = os.path.join(app.config['UPLOAD_FOLDER'], gradcam_filename)
            cv2.imwrite(gradcam_filepath, superimposed_img)
            
            bbox_filename = f"bbox_{filename}"
            bbox_filepath = os.path.join(app.config['UPLOAD_FOLDER'], bbox_filename)
            cv2.imwrite(bbox_filepath, bbox_img)
            
            return jsonify({
                'label': label,
                'confidence': f"{confidence * 100:.2f}%",
                'original_image': f"/static/uploads/{filename}",
                'heatmap_image': f"/static/uploads/{gradcam_filename}",
                'bbox_image': f"/static/uploads/{bbox_filename}"
            })
            
        except Exception as e:
            return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)
