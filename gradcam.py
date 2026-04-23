import numpy as np
import tensorflow as tf
import cv2

def make_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index=None):
    """
    Generate a Grad-CAM heatmap for a given image and model.
    """
    # First, we create a model that maps the input image to the activations
    # of the last conv layer as well as the output predictions
    grad_model = tf.keras.models.Model(
        [model.inputs], [model.get_layer(last_conv_layer_name).output, model.output]
    )

    # Then, we compute the gradient of the top predicted class for our input image
    # with respect to the activations of the last conv layer
    with tf.GradientTape() as tape:
        last_conv_layer_output, preds = grad_model(img_array)
        if pred_index is None:
            pred_index = tf.argmax(preds[0])
        class_channel = preds[:, pred_index]

    # This is the gradient of the output neuron (top predicted or chosen)
    # with regard to the output feature map of the last conv layer
    grads = tape.gradient(class_channel, last_conv_layer_output)

    # This is a vector where each entry is the mean intensity of the gradient
    # over a specific feature map channel
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    # We multiply each channel in the feature map array
    # by "how important this channel is" with regard to the top predicted class
    # then sum all the channels to obtain the heatmap class activation
    last_conv_layer_output = last_conv_layer_output[0]
    heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    # For visualization purpose, we will also normalize the heatmap between 0 & 1
    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    heatmap = heatmap.numpy()
    
    # Handle NaN values explicitly
    if np.isnan(heatmap).any():
        heatmap = np.nan_to_num(heatmap)
        
    return heatmap

def overlay_gradcam(img_path, heatmap, alpha=0.4):
    """
    Overlay Grad-CAM heatmap on the original image.
    """
    # Load the original image
    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(f"Image not found at {img_path}")
        
    # Resize heatmap to match original image dimensions
    heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    
    # Convert heatmap to RGB heatmap
    heatmap_uint8 = np.uint8(255 * heatmap)
    colored_heatmap = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    
    # Superimpose heatmap
    superimposed_img = colored_heatmap * alpha + img
    superimposed_img = np.clip(superimposed_img, 0, 255).astype(np.uint8)
    
    return superimposed_img

def draw_bounding_box(img_path, heatmap, threshold_ratio=0.5):
    """
    Calculate bounding boxes from the hottest regions of the GradCAM heatmap
    and draw YOLO-style boxes directly over the original image.
    """
    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(f"Image not found at {img_path}")
        
    h, w = img.shape[:2]
    # Resize heatmap to original image dimensions
    heatmap_resized = cv2.resize(heatmap, (w, h))
    
    # Threshold the heatmap to find the most intense regions
    # threshold_ratio=0.5 means any region above 50% max heat is considered part of the bbox
    max_val = np.max(heatmap_resized)
    thresh_val = max_val * threshold_ratio
    _, binary_map = cv2.threshold(heatmap_resized, thresh_val, 1.0, cv2.THRESH_BINARY)
    binary_map = np.uint8(255 * binary_map)
    
    # Find contours
    contours, _ = cv2.findContours(binary_map, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    output_img = img.copy()
    
    # Draw a bounding box for each significant contour
    for c in contours:
        # Ignore very small contours
        if cv2.contourArea(c) < (w * h * 0.01): # Smaller than 1% of the image
            continue
            
        x, y, w_box, h_box = cv2.boundingRect(c)
        
        # YOLO-style clinical green/red box
        color = (0, 255, 0) # Green box
        thickness = max(2, int(h * 0.005))
        
        cv2.rectangle(output_img, (x, y), (x + w_box, y + h_box), color, thickness)
        
        # Optional: Add a label background
        label = "Anomaly"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = max(0.5, h * 0.001)
        font_thickness = max(1, int(h * 0.002))
        
        (label_w, label_h), baseline = cv2.getTextSize(label, font, font_scale, font_thickness)
        cv2.rectangle(output_img, (x, y - label_h - baseline), (x + label_w, y), color, -1)
        cv2.putText(output_img, label, (x, y - baseline), font, font_scale, (0, 0, 0), font_thickness)

    return output_img
