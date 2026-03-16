"""
src/train_model.py
------------------
Improved CNN Training with MobileNetV2 Transfer Learning.
Achieves much better accuracy than training from scratch.

Usage:
    py -3.11 -m src.train_model
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import tensorflow as tf
    from tensorflow.keras.models import Model
    from tensorflow.keras.layers import (
        Dense, Dropout, GlobalAveragePooling2D, BatchNormalization
    )
    from tensorflow.keras.applications import MobileNetV2
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    from tensorflow.keras.callbacks import (
        EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
    )
    from tensorflow.keras.optimizers import Adam
    print(f"✅ TensorFlow {tf.__version__} loaded.")
except ImportError as e:
    sys.exit(f"❌ TensorFlow not found.\nRun: py -3.11 -m pip install tensorflow")

from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
MODEL_DIR   = os.path.join(BASE_DIR, "model")
MODEL_PATH  = os.path.join(MODEL_DIR, "currency_model.h5")
os.makedirs(MODEL_DIR, exist_ok=True)

IMG_SIZE   = (224, 224)
BATCH_SIZE = 16
EPOCHS     = 30


# ── Model: MobileNetV2 Transfer Learning ──────────────────────────────────────
def build_model():
    """
    MobileNetV2 pretrained on ImageNet as feature extractor.
    We add custom classification head on top.
    Much better accuracy than training from scratch!
    """
    # Load pretrained MobileNetV2 (no top classifier)
    base = MobileNetV2(
        weights='imagenet',
        include_top=False,
        input_shape=(224, 224, 3)
    )

    # Phase 1: Freeze base — only train new head
    base.trainable = False

    # Custom head
    x = base.output
    x = GlobalAveragePooling2D()(x)
    x = BatchNormalization()(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.4)(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.3)(x)
    out = Dense(1, activation='sigmoid')(x)  # 0=fake, 1=real

    model = Model(inputs=base.input, outputs=out)

    model.compile(
        optimizer=Adam(learning_rate=1e-3),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    return model, base


# ── Data generators ────────────────────────────────────────────────────────────
def get_generators():
    train_aug = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        zoom_range=0.20,
        width_shift_range=0.15,
        height_shift_range=0.15,
        brightness_range=[0.7, 1.3],
        horizontal_flip=True,
        fill_mode='nearest',
        validation_split=0.20,
    )

    common = dict(
        directory=DATASET_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='binary',
        seed=42,
    )

    train_gen = train_aug.flow_from_directory(**common, subset='training',   shuffle=True)
    val_gen   = train_aug.flow_from_directory(**common, subset='validation', shuffle=False)
    return train_gen, val_gen


# ── Training ───────────────────────────────────────────────────────────────────
def train():
    # Dataset check
    for cls in ('real', 'fake'):
        folder = os.path.join(DATASET_DIR, cls)
        if not os.path.isdir(folder) or not os.listdir(folder):
            sys.exit(
                f"❌ '{folder}' empty or missing.\n"
                "Run: py -3.11 generate_dummy_data.py"
            )

    train_gen, val_gen = get_generators()

    print(f"\n📂 Classes  : {train_gen.class_indices}")
    print(f"🖼️  Train    : {train_gen.samples}")
    print(f"🖼️  Validate : {val_gen.samples}")
    print(f"🧠 Model    : MobileNetV2 Transfer Learning\n")

    model, base_model = build_model()
    model.summary()

    callbacks = [
        EarlyStopping(
            monitor='val_loss', patience=6,
            restore_best_weights=True, verbose=1
        ),
        ModelCheckpoint(
            MODEL_PATH, monitor='val_accuracy',
            save_best_only=True, verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss', factor=0.5,
            patience=3, min_lr=1e-7, verbose=1
        ),
    ]

    # ── Phase 1: Train head only ───────────────────────────────────────────────
    print("\n" + "="*50)
    print("PHASE 1: Training classification head (15 epochs)")
    print("="*50)
    history1 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=15,
        callbacks=callbacks,
    )

    # ── Phase 2: Fine-tune top layers of base model ────────────────────────────
    print("\n" + "="*50)
    print("PHASE 2: Fine-tuning MobileNetV2 top layers (15 epochs)")
    print("="*50)

    # Unfreeze last 30 layers of MobileNetV2
    base_model.trainable = True
    for layer in base_model.layers[:-30]:
        layer.trainable = False

    # Lower learning rate for fine-tuning
    model.compile(
        optimizer=Adam(learning_rate=1e-5),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    history2 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=15,
        callbacks=callbacks,
    )

    # ── Combine histories ──────────────────────────────────────────────────────
    combined = {
        'accuracy'    : history1.history['accuracy']     + history2.history['accuracy'],
        'val_accuracy': history1.history['val_accuracy']  + history2.history['val_accuracy'],
        'loss'        : history1.history['loss']          + history2.history['loss'],
        'val_loss'    : history1.history['val_loss']      + history2.history['val_loss'],
    }
    _save_history_chart(combined)

    # ── Evaluate ───────────────────────────────────────────────────────────────
    val_gen.reset()
    y_pred = (model.predict(val_gen, verbose=0) > 0.5).astype(int).flatten()
    y_true = val_gen.classes
    labels = list(train_gen.class_indices.keys())

    print("\n📊 Classification Report:")
    print(classification_report(y_true, y_pred, target_names=labels))
    _save_confusion_matrix(y_true, y_pred, labels)

    # Final accuracy
    acc = np.mean(y_pred == y_true) * 100
    print(f"\n🎯 Final Validation Accuracy: {acc:.1f}%")
    print(f"✅ Model saved → {MODEL_PATH}")
    print("▶️  Now run:  py -3.11 app.py\n")


# ── Chart helpers ──────────────────────────────────────────────────────────────
def _save_history_chart(history: dict):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history['accuracy'],     label='Train', color='#3b82f6')
    axes[0].plot(history['val_accuracy'], label='Val',   color='#22c55e')
    axes[0].axvline(x=15, color='orange', linestyle='--', label='Fine-tune start')
    axes[0].set_title('Accuracy'); axes[0].legend(); axes[0].set_xlabel('Epoch')
    axes[0].set_ylim(0, 1)

    axes[1].plot(history['loss'],     label='Train', color='#3b82f6')
    axes[1].plot(history['val_loss'], label='Val',   color='#22c55e')
    axes[1].axvline(x=15, color='orange', linestyle='--', label='Fine-tune start')
    axes[1].set_title('Loss'); axes[1].legend(); axes[1].set_xlabel('Epoch')

    plt.suptitle('MobileNetV2 Transfer Learning — Training History', fontsize=13)
    plt.tight_layout()
    out = os.path.join(MODEL_DIR, 'training_history.png')
    plt.savefig(out, dpi=100); plt.close()
    print(f"📈 Training chart → {out}")


def _save_confusion_matrix(y_true, y_pred, labels):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(
        cm, annot=True, fmt='d',
        xticklabels=labels, yticklabels=labels,
        cmap='Blues', linewidths=0.5
    )
    plt.title('Confusion Matrix')
    plt.ylabel('Actual'); plt.xlabel('Predicted')
    plt.tight_layout()
    out = os.path.join(MODEL_DIR, 'confusion_matrix.png')
    plt.savefig(out, dpi=100); plt.close()
    print(f"🔢 Confusion matrix → {out}")


if __name__ == '__main__':
    train()