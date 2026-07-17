"""
train_model.py
Tugas 13 - Penerapan Transfer Learning MobileNet pada Aplikasi Berbasis Web (Flask)
Studi Kasus: Klasifikasi Jenis Sampah (Waste Classification)
Penulis: Muhammad Fadillah Ramadhan - 301240051

Arsitektur: MobileNetV2 (ImageNet pretrained) + custom classification head
6 kelas: cardboard, glass, metal, paper, plastic, trash

Dataset yang direkomendasikan (unduh manual dari Kaggle lalu taruh di folder dataset/):
  Kaggle: "Garbage Classification" (asdasdasasdas/garbage-classification)
  atau "Garbage Classification 12 classes" - sesuaikan class_names di bawah jika berbeda.

Struktur folder dataset yang diharapkan:
  dataset/
    cardboard/*.jpg
    glass/*.jpg
    metal/*.jpg
    paper/*.jpg
    plastic/*.jpg
    trash/*.jpg

Cara pakai:
  1. python -m venv venv && source venv/bin/activate  (Windows: venv\\Scripts\\activate)
  2. pip install -r requirements.txt
  3. Unduh dataset dari Kaggle, ekstrak ke folder dataset/ sesuai struktur di atas
  4. python train_model.py
  5. Model akan tersimpan di model/mobilenet_waste.h5 dan model/class_indices.json
"""

import os
import json
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

# ---------------------------------------------------------------------------
# Konfigurasi
# ---------------------------------------------------------------------------
DATASET_DIR = "dataset"
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS_STAGE1 = 12   # training head, base frozen
EPOCHS_STAGE2 = 8    # fine-tuning lapisan atas MobileNetV2
MODEL_DIR = "model"
os.makedirs(MODEL_DIR, exist_ok=True)


def build_generators():
    train_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input,
        rotation_range=25,
        width_shift_range=0.15,
        height_shift_range=0.15,
        shear_range=0.1,
        zoom_range=0.2,
        horizontal_flip=True,
        validation_split=0.2,
    )

    train_gen = train_datagen.flow_from_directory(
        DATASET_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="training",
        shuffle=True,
    )

    val_gen = train_datagen.flow_from_directory(
        DATASET_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="validation",
        shuffle=False,
    )
    return train_gen, val_gen


def build_model(num_classes):
    base_model = MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False  # tahap 1: freeze seluruh base

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(256, activation="relu")(x)
    x = Dropout(0.3)(x)
    outputs = Dense(num_classes, activation="softmax")(x)

    model = Model(inputs=base_model.input, outputs=outputs)
    return model, base_model


def main():
    train_gen, val_gen = build_generators()
    num_classes = len(train_gen.class_indices)
    print("Kelas terdeteksi:", train_gen.class_indices)

    # simpan mapping index -> label untuk dipakai di app.py
    idx_to_class = {v: k for k, v in train_gen.class_indices.items()}
    with open(os.path.join(MODEL_DIR, "class_indices.json"), "w") as f:
        json.dump(idx_to_class, f, indent=2)

    model, base_model = build_model(num_classes)

    # -----------------------------------------------------------------
    # Stage 1: train classification head, base MobileNetV2 dibekukan
    # -----------------------------------------------------------------
    model.compile(
        optimizer=Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2),
        ModelCheckpoint(
            os.path.join(MODEL_DIR, "mobilenet_waste_stage1.h5"),
            save_best_only=True,
            monitor="val_accuracy",
        ),
    ]

    print("\n=== STAGE 1: Training classification head (base frozen) ===")
    model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS_STAGE1,
        callbacks=callbacks,
    )

    # -----------------------------------------------------------------
    # Stage 2: fine-tuning - unfreeze lapisan atas MobileNetV2
    # -----------------------------------------------------------------
    base_model.trainable = True
    fine_tune_at = len(base_model.layers) - 30  # hanya 30 layer teratas dibuka
    for layer in base_model.layers[:fine_tune_at]:
        layer.trainable = False

    model.compile(
        optimizer=Adam(learning_rate=1e-5),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks_ft = [
        EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
        ModelCheckpoint(
            os.path.join(MODEL_DIR, "mobilenet_waste.h5"),
            save_best_only=True,
            monitor="val_accuracy",
        ),
    ]

    print("\n=== STAGE 2: Fine-tuning top layers of MobileNetV2 ===")
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS_STAGE2,
        callbacks=callbacks_ft,
    )

    # simpan model final (fallback jika checkpoint tidak sempat tersimpan)
    model.save(os.path.join(MODEL_DIR, "mobilenet_waste_final.h5"))

    final_val_acc = max(history.history.get("val_accuracy", [0]))
    print(f"\nSelesai training. Val accuracy terbaik (stage 2): {final_val_acc:.4f}")
    print(f"Model tersimpan di: {MODEL_DIR}/mobilenet_waste.h5")


if __name__ == "__main__":
    main()
