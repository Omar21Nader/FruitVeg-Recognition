"""
Fruits and Vegetables Image Recognition
Transfer Learning — MobileNetV2
20 Classes: 10 Fruits + 10 Vegetables
Compare with Custom CNN results
"""

# ============================================================
# SECTION 1: IMPORTS
# ============================================================
import os
import json
import random
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from PIL import Image

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

from sklearn.metrics import (classification_report, confusion_matrix,
                              precision_score, recall_score, f1_score, accuracy_score)

print("TensorFlow version:", tf.__version__)
print("All imports successful!")

# ============================================================
# SECTION 2: CONFIGURATION
# ============================================================
DATASET_PATH = "./dataset"
TRAIN_DIR    = os.path.join(DATASET_PATH, "train")
VAL_DIR      = os.path.join(DATASET_PATH, "validation")
TEST_DIR     = os.path.join(DATASET_PATH, "test")

IMG_SIZE    = (224, 224)   # MobileNetV2 standard input size
BATCH_SIZE  = 32
EPOCHS_FROZEN    = 15      # Phase 1: train only top layers
EPOCHS_FINETUNE  = 25      # Phase 2: fine-tune last conv layers
NUM_CLASSES = 20

SELECTED_CLASSES = [
    "apple", "banana", "grapes", "kiwi", "mango",
    "orange", "pear", "pineapple", "pomegranate", "watermelon",
    "beetroot", "cabbage", "carrot", "corn", "cucumber",
    "garlic", "onion", "potato", "spinach", "tomato"
]

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)
random.seed(SEED)

print(f"\nSelected {NUM_CLASSES} classes:")
print("Fruits:     ", SELECTED_CLASSES[:10])
print("Vegetables: ", SELECTED_CLASSES[10:])

# ============================================================
# SECTION 3: DATA LOADING WITH AUGMENTATION
# ============================================================
print("\n=== SECTION 3: LOADING DATASET ===")

# MobileNetV2 uses its own preprocessing
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=15,
    width_shift_range=0.15,
    height_shift_range=0.15,
    shear_range=0.15,
    zoom_range=0.15,
    horizontal_flip=True,
    fill_mode='nearest'
)

val_test_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input
)

training_set = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    classes=SELECTED_CLASSES,
    seed=SEED
)

validation_set = val_test_datagen.flow_from_directory(
    VAL_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    classes=SELECTED_CLASSES
)

test_set = val_test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    classes=SELECTED_CLASSES,
    shuffle=False
)

print(f"Training samples:   {training_set.samples}")
print(f"Validation samples: {validation_set.samples}")
print(f"Test samples:       {test_set.samples}")

# ============================================================
# SECTION 4: BUILD MOBILENETV2 MODEL
# ============================================================
print("\n=== SECTION 4: BUILDING MOBILENETV2 MODEL ===")

# Load MobileNetV2 without top classification layer
base_model = MobileNetV2(
    weights='imagenet',          # Pre-trained on ImageNet
    include_top=False,           # Remove final FC layers
    input_shape=(224, 224, 3)
)

# Freeze all base model layers (Phase 1)
base_model.trainable = False

print(f"MobileNetV2 base layers: {len(base_model.layers)}")
print(f"Trainable layers (frozen): 0")

# Build the complete model
inputs = keras.Input(shape=(224, 224, 3))
x = base_model(inputs, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dense(256, activation='relu')(x)
x = layers.BatchNormalization()(x)
x = layers.Dropout(0.5)(x)
x = layers.Dense(128, activation='relu')(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(NUM_CLASSES, activation='softmax')(x)

mobilenet_model = keras.Model(inputs, outputs, name="MobileNetV2_Transfer")

mobilenet_model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

mobilenet_model.summary()

total_params = mobilenet_model.count_params()
trainable_params = sum([tf.size(w).numpy() for w in mobilenet_model.trainable_weights])
print(f"\nTotal parameters:     {total_params:,}")
print(f"Trainable parameters: {trainable_params:,} (top layers only)")
print(f"Frozen parameters:    {total_params - trainable_params:,} (MobileNetV2 base)")

# ============================================================
# SECTION 5: PHASE 1 — TRAIN TOP LAYERS (FROZEN BASE)
# ============================================================
print("\n=== SECTION 5: PHASE 1 — TRAINING TOP LAYERS ===")
print("Base MobileNetV2 is FROZEN — only training new classification head")

callbacks_phase1 = [
    EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6, verbose=1),
    ModelCheckpoint('mobilenet_phase1.h5', monitor='val_loss', save_best_only=True, verbose=1)
]

history_phase1 = mobilenet_model.fit(
    training_set,
    validation_data=validation_set,
    epochs=EPOCHS_FROZEN,
    callbacks=callbacks_phase1
)

print("Phase 1 complete!")

# ============================================================
# SECTION 6: PHASE 2 — FINE-TUNE LAST LAYERS
# ============================================================
print("\n=== SECTION 6: PHASE 2 — FINE-TUNING ===")

# Unfreeze the last 30 layers of MobileNetV2
base_model.trainable = True
fine_tune_from = len(base_model.layers) - 30

for layer in base_model.layers[:fine_tune_from]:
    layer.trainable = False
for layer in base_model.layers[fine_tune_from:]:
    layer.trainable = True

trainable_now = sum([tf.size(w).numpy() for w in mobilenet_model.trainable_weights])
print(f"Trainable parameters after unfreezing last 30 layers: {trainable_now:,}")

# Recompile with lower learning rate for fine-tuning
mobilenet_model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.0001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

callbacks_phase2 = [
    EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=4, min_lr=1e-7, verbose=1),
    ModelCheckpoint('mobilenet_best.h5', monitor='val_loss', save_best_only=True, verbose=1)
]

# Reset generators
training_set.reset()
validation_set.reset()

history_phase2 = mobilenet_model.fit(
    training_set,
    validation_data=validation_set,
    epochs=EPOCHS_FINETUNE,
    callbacks=callbacks_phase2
)

# Save final model
mobilenet_model.save('mobilenet_trained.h5')
print("Model saved: mobilenet_trained.h5")

# Save combined history
combined_history = {
    'phase1_accuracy': history_phase1.history['accuracy'],
    'phase1_val_accuracy': history_phase1.history['val_accuracy'],
    'phase1_loss': history_phase1.history['loss'],
    'phase1_val_loss': history_phase1.history['val_loss'],
    'phase2_accuracy': history_phase2.history['accuracy'],
    'phase2_val_accuracy': history_phase2.history['val_accuracy'],
    'phase2_loss': history_phase2.history['loss'],
    'phase2_val_loss': history_phase2.history['val_loss'],
}
with open('mobilenet_history.json', 'w') as f:
    json.dump(combined_history, f)
print("History saved: mobilenet_history.json")

# ============================================================
# SECTION 7: TRAINING VISUALIZATION
# ============================================================
print("\n=== SECTION 7: TRAINING VISUALIZATION ===")

# Combine both phases for plotting
all_acc     = history_phase1.history['accuracy']     + history_phase2.history['accuracy']
all_val_acc = history_phase1.history['val_accuracy'] + history_phase2.history['val_accuracy']
all_loss    = history_phase1.history['loss']          + history_phase2.history['loss']
all_val_loss= history_phase1.history['val_loss']     + history_phase2.history['val_loss']
phase1_end  = len(history_phase1.history['accuracy'])

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Accuracy
axes[0].plot(all_acc, color='blue', label='Train Accuracy')
axes[0].plot(all_val_acc, color='orange', label='Val Accuracy')
axes[0].axvline(x=phase1_end, color='red', linestyle='--', alpha=0.7, label=f'Fine-tune starts (epoch {phase1_end})')
axes[0].set_title('MobileNetV2 Accuracy', fontsize=13, fontweight='bold')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Accuracy')
axes[0].legend()
axes[0].grid(True)

# Loss
axes[1].plot(all_loss, color='blue', label='Train Loss')
axes[1].plot(all_val_loss, color='orange', label='Val Loss')
axes[1].axvline(x=phase1_end, color='red', linestyle='--', alpha=0.7, label=f'Fine-tune starts (epoch {phase1_end})')
axes[1].set_title('MobileNetV2 Loss', fontsize=13, fontweight='bold')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Loss')
axes[1].legend()
axes[1].grid(True)

plt.suptitle('MobileNetV2 Training History (Phase 1 + Phase 2)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('mobilenet_training_history.png', dpi=120)
plt.show()
print("Saved: mobilenet_training_history.png")

# ============================================================
# SECTION 8: EVALUATION
# ============================================================
print("\n=== SECTION 8: MODEL EVALUATION ===")

test_set.reset()
test_loss, test_acc = mobilenet_model.evaluate(test_set, verbose=1)
print(f"\nTest Loss:     {test_loss:.4f}")
print(f"Test Accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)")

test_set.reset()
y_pred_probs = mobilenet_model.predict(test_set, verbose=1)
y_pred = np.argmax(y_pred_probs, axis=1)
y_true = test_set.classes
class_labels = list(test_set.class_indices.keys())

precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)
recall    = recall_score(y_true, y_pred, average='weighted', zero_division=0)
f1        = f1_score(y_true, y_pred, average='weighted', zero_division=0)
accuracy  = accuracy_score(y_true, y_pred)

print(f"\n{'='*50}")
print(f"  MobileNetV2 Results:")
print(f"  Accuracy:  {accuracy*100:.2f}%")
print(f"  Precision: {precision*100:.2f}%")
print(f"  Recall:    {recall*100:.2f}%")
print(f"  F1-Score:  {f1*100:.2f}%")
print(f"{'='*50}")

print("\nDetailed Classification Report:")
print(classification_report(y_true, y_pred, target_names=class_labels, zero_division=0))

# Confusion Matrix
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(14, 11))
sns.heatmap(cm, annot=True, fmt='d', cmap='Greens',
            xticklabels=class_labels, yticklabels=class_labels, linewidths=0.5)
plt.xlabel('Predicted Label', fontsize=13)
plt.ylabel('True Label', fontsize=13)
plt.title('MobileNetV2 Confusion Matrix', fontsize=15, fontweight='bold')
plt.xticks(rotation=45, ha='right', fontsize=10)
plt.yticks(rotation=0, fontsize=10)
plt.tight_layout()
plt.savefig('mobilenet_confusion_matrix.png', dpi=120)
plt.show()
print("Saved: mobilenet_confusion_matrix.png")

# Per-class F1
per_class_f1 = f1_score(y_true, y_pred, average=None, zero_division=0)
bar_colors = ['green' if s >= 0.9 else 'orange' if s >= 0.7 else 'red' for s in per_class_f1]
plt.figure(figsize=(14, 5))
plt.bar(class_labels, per_class_f1, color=bar_colors)
plt.axhline(y=0.9, color='gray', linestyle='--', alpha=0.7, label='0.90 threshold')
plt.xlabel('Class', fontsize=12)
plt.ylabel('F1-Score', fontsize=12)
plt.title('MobileNetV2 Per-Class F1-Score', fontsize=14, fontweight='bold')
plt.xticks(rotation=45, ha='right', fontsize=10)
plt.legend()
plt.tight_layout()
plt.savefig('mobilenet_per_class_f1.png', dpi=120)
plt.show()
print("Saved: mobilenet_per_class_f1.png")

# ============================================================
# SECTION 9: COMPARISON WITH CUSTOM CNN
# ============================================================
print("\n=== SECTION 9: COMPARISON — MobileNetV2 vs Custom CNN ===")

# Custom CNN results (from previous training)
cnn_results = {
    'accuracy':  81.41,
    'precision': 86.19,
    'recall':    81.41,
    'f1':        80.76
}

mobilenet_results = {
    'accuracy':  accuracy * 100,
    'precision': precision * 100,
    'recall':    recall * 100,
    'f1':        f1 * 100
}

print(f"\n{'Metric':<15} {'Custom CNN':>15} {'MobileNetV2':>15} {'Winner':>10}")
print("-" * 55)
for metric in ['accuracy', 'precision', 'recall', 'f1']:
    cnn_val = cnn_results[metric]
    mob_val = mobilenet_results[metric]
    winner = "MobileNetV2 ✅" if mob_val > cnn_val else "Custom CNN ✅"
    print(f"{metric.capitalize():<15} {cnn_val:>14.2f}% {mob_val:>14.2f}% {winner:>10}")

# Comparison bar chart
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
cnn_vals = [cnn_results['accuracy'], cnn_results['precision'],
            cnn_results['recall'],   cnn_results['f1']]
mob_vals = [mobilenet_results['accuracy'], mobilenet_results['precision'],
            mobilenet_results['recall'],   mobilenet_results['f1']]

x = np.arange(len(metrics))
width = 0.35

fig, ax = plt.subplots(figsize=(12, 6))
bars1 = ax.bar(x - width/2, cnn_vals, width, label='Custom CNN', color='#2E75B6', alpha=0.85)
bars2 = ax.bar(x + width/2, mob_vals, width, label='MobileNetV2', color='#228B22', alpha=0.85)

ax.set_xlabel('Metric', fontsize=12)
ax.set_ylabel('Score (%)', fontsize=12)
ax.set_title('Model Comparison: Custom CNN vs MobileNetV2 Transfer Learning',
             fontsize=13, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(metrics, fontsize=11)
ax.set_ylim(0, 110)
ax.legend(fontsize=11)
ax.grid(axis='y', alpha=0.3)

# Add value labels on bars
for bar in bars1:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
            f'{bar.get_height():.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')
for bar in bars2:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
            f'{bar.get_height():.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')

plt.tight_layout()
plt.savefig('model_comparison.png', dpi=120)
plt.show()
print("Saved: model_comparison.png")

print("\n✅ MobileNetV2 Training & Evaluation Complete!")
print("Files saved:")
print("  - mobilenet_trained.h5")
print("  - mobilenet_best.h5")
print("  - mobilenet_history.json")
print("  - mobilenet_training_history.png")
print("  - mobilenet_confusion_matrix.png")
print("  - mobilenet_per_class_f1.png")
print("  - model_comparison.png")
