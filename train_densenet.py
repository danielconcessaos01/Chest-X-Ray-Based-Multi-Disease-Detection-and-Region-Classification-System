import os
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import DenseNet121
from tensorflow.keras.applications.densenet import preprocess_input
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

def train_model():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_dir = os.path.join(base_dir, "dataset")
    models_dir = os.path.join(base_dir, "models")
    model_save_path = os.path.join(models_dir, 'densenet_best.keras')
    os.makedirs(models_dir, exist_ok=True)

    img_size = (224, 224)
    batch_size = 32

    print("=" * 60)
    print("  Chest X-Ray Training: DenseNet121")
    print("=" * 60)

    # ── Data Generators ─────────────────────────────────────────────────────
    print("\n[1/5] Loading dataset with augmentation...")

    # DenseNet requires specific preprocessing, so we use its preprocess_input
    train_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input,
        validation_split=0.2,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.15,
        horizontal_flip=True,
        fill_mode='nearest',
    )

    val_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input,
        validation_split=0.2,
    )

    train_generator = train_datagen.flow_from_directory(
        dataset_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode='categorical',
        subset='training',
        shuffle=True,
    )

    val_generator = val_datagen.flow_from_directory(
        dataset_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode='categorical',
        subset='validation',
        shuffle=False,
    )

    num_classes = len(train_generator.class_indices)
    print(f"   Classes: {train_generator.class_indices}")

    # Save class indices
    with open(os.path.join(models_dir, 'class_indices.json'), 'w') as f:
        json.dump(train_generator.class_indices, f)

    # ── Class Weights ───────────────────────────────────────────────────────
    print("\n[2/5] Computing class weights...")
    classes_arr = train_generator.classes
    class_counts = np.bincount(classes_arr)
    total_samples = np.sum(class_counts)
    
    class_weight_dict = {}
    for i, count in enumerate(class_counts):
        class_weight_dict[i] = total_samples / (num_classes * count)
    
    # Custom adjustments for Chest X-Rays to tackle class imbalance
    class_names = {v: k for k, v in train_generator.class_indices.items()}
    for idx, name in class_names.items():
        if name == 'Tuberculosis':
            class_weight_dict[idx] *= 3.0   
        elif name == 'Pneumonia':
            class_weight_dict[idx] *= 1.5   
        elif name == 'Normal':
            class_weight_dict[idx] *= 0.5   
            
    print("Class weights:")
    for idx in sorted(class_weight_dict.keys()):
        print(f"  {class_names[idx]}: {class_weight_dict[idx]:.3f}")

    # ── Build Model ─────────────────────────────────────────────────────────
    print("\n[3/5] Building DenseNet121 model...")
    base_model = DenseNet121(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    
    for layer in base_model.layers:
        layer.trainable = False

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = BatchNormalization()(x)
    x = Dropout(0.4)(x)
    x = Dense(256, activation='relu')(x)
    x = BatchNormalization()(x)
    x = Dropout(0.3)(x)
    predictions = Dense(num_classes, activation='softmax')(x)

    model = Model(inputs=base_model.input, outputs=predictions)

    # Callbacks
    checkpoint = ModelCheckpoint(model_save_path, monitor='val_accuracy', save_best_only=True, mode='max', verbose=1)
    early_stop = EarlyStopping(monitor='val_accuracy', patience=4, restore_best_weights=True, verbose=1)
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.3, patience=2, min_lr=1e-7, verbose=1)

    # PHASE 1
    print("\n=== PHASE 1: Training top layers ===")
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3), loss='categorical_crossentropy', metrics=['accuracy'])
    model.fit(train_generator, epochs=10, validation_data=val_generator, class_weight=class_weight_dict, callbacks=[checkpoint, early_stop, reduce_lr])

    # PHASE 2
    print("\n=== PHASE 2: Fine-tuning last 30 base layers ===")
    if os.path.exists(model_save_path):
        model = tf.keras.models.load_model(model_save_path)
        
    for layer in model.layers[-30:]:
        if not isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = True

    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5), loss='categorical_crossentropy', metrics=['accuracy'])
    early_stop_2 = EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=True, verbose=1)
    model.fit(train_generator, epochs=15, validation_data=val_generator, class_weight=class_weight_dict, callbacks=[checkpoint, early_stop_2, reduce_lr])

    # Final Evaluation
    print("\n=== EVALUATION ===")
    if os.path.exists(model_save_path):
        model = tf.keras.models.load_model(model_save_path)
    
    results = model.evaluate(val_generator, verbose=0)
    print(f"\n✅ Best Validation Accuracy: {results[1]*100:.2f}%")
    
    val_generator.reset()
    y_pred = np.argmax(model.predict(val_generator, verbose=0), axis=1)
    from sklearn.metrics import classification_report
    print("\n" + classification_report(val_generator.classes, y_pred, target_names=list(train_generator.class_indices.keys())))

    print("\n✅ Training complete. Model saved to:", model_save_path)

if __name__ == "__main__":
    train_model()
