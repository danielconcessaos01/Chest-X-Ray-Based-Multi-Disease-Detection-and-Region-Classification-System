import os
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import ConvNeXtTiny
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

def train_model():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_dir = os.path.join(base_dir, "dataset")
    models_dir = os.path.join(base_dir, "models")
    model_save_path = os.path.join(models_dir, 'convnext_chest.keras')
    os.makedirs(models_dir, exist_ok=True)

    # Parameters
    img_size = (224, 224)
    batch_size = 32
    epochs_phase1 = 10   # Frozen base — train top layers
    epochs_phase2 = 10   # Fine-tune last 30 layers of base

    print("Loading dataset...")
    datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=0.2,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True,
        brightness_range=[0.8, 1.2],
    )

    train_generator = datagen.flow_from_directory(
        dataset_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode='categorical',
        subset='training',
        shuffle=True,
    )

    val_generator = datagen.flow_from_directory(
        dataset_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode='categorical',
        subset='validation',
        shuffle=False,
    )

    print("Class indices:", train_generator.class_indices)

    # Save class indices for inference
    with open(os.path.join(models_dir, 'class_indices.json'), 'w') as f:
        json.dump(train_generator.class_indices, f)

    # Compute Class Weights
    classes_arr = train_generator.classes
    class_counts = np.bincount(classes_arr)
    total_samples = np.sum(class_counts)
    class_weight_dict = {i: total_samples / (len(class_counts) * count) for i, count in enumerate(class_counts)}
    tb_idx = train_generator.class_indices.get('Tuberculosis')
    if tb_idx is not None:
        class_weight_dict[tb_idx] *= 2.5
    print(f"Computed Class Weights: {class_weight_dict}")

    # --- Build / Resume Model ---
    # NOTE: Only .keras format is supported for resume. The legacy .h5 format
    # cannot deserialize ConvNeXt's LayerScale custom layer.
    if os.path.exists(model_save_path):
        print(f"Resuming training (fine-tune) from {model_save_path}...")
        model = tf.keras.models.load_model(model_save_path)
        # Skip Phase 1, go straight to fine-tuning
        skip_phase1 = True
    else:
        print("Starting training from scratch (Phase 1 — frozen base)...")
        base_model = ConvNeXtTiny(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
        for layer in base_model.layers:
            layer.trainable = False

        x = base_model.output
        x = GlobalAveragePooling2D()(x)
        x = BatchNormalization()(x)
        x = Dropout(0.4)(x)
        num_classes = len(train_generator.class_indices)
        predictions = Dense(num_classes, activation='softmax')(x)
        model = Model(inputs=base_model.input, outputs=predictions)
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        skip_phase1 = False

    checkpoint = ModelCheckpoint(
        filepath=model_save_path,
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        verbose=1,
    )
    early_stop = EarlyStopping(monitor='val_accuracy', patience=4, restore_best_weights=True, verbose=1)
    reduce_lr  = ReduceLROnPlateau(monitor='val_loss', factor=0.3, patience=2, min_lr=1e-7, verbose=1)

    # ── Phase 1: Train top layers only ──────────────────────────────────────
    if not skip_phase1:
        print("\n=== Phase 1: Training top layers (base frozen) ===")
        model.fit(
            train_generator,
            epochs=epochs_phase1,
            validation_data=val_generator,
            class_weight=class_weight_dict,
            callbacks=[checkpoint, early_stop, reduce_lr],
        )

    # ── Phase 2: Fine-tune last 30 layers of base ────────────────────────────
    print("\n=== Phase 2: Fine-tuning last 30 base layers ===")
    # Reload best checkpoint before fine-tuning
    if os.path.exists(model_save_path):
        model = tf.keras.models.load_model(model_save_path)

    # Unfreeze last 30 layers
    for layer in model.layers[-30:]:
        if not isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = True

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    print(f"Trainable layers: {sum(1 for l in model.layers if l.trainable)}")

    model.fit(
        train_generator,
        epochs=epochs_phase2,
        validation_data=val_generator,
        class_weight=class_weight_dict,
        callbacks=[checkpoint, early_stop, reduce_lr],
    )

    print("\nTraining complete. Best model saved to:", model_save_path)


if __name__ == "__main__":
    train_model()
