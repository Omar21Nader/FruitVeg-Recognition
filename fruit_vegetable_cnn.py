"""
Fruits and Vegetables Image Recognition
Custom CNN (No Transfer Learning)
20 Classes: 10 Fruits + 10 Vegetables
Objectives: Data Preprocessing, EDA, CNN, Evaluation, Augmentation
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
from PIL import Image, ImageEnhance
import cv2

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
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

IMG_SIZE    = (128, 128)
BATCH_SIZE  = 32
EPOCHS      = 80
NUM_CLASSES = 20
SAMPLE_LIMIT = 1000

# ---- 20 selected classes (10 fruits + 10 vegetables) ----
SELECTED_CLASSES = [
    # 10 Fruits
    "apple", "banana", "grapes", "kiwi", "mango",
    "orange", "pear", "pineapple", "pomegranate", "watermelon",
    # 10 Vegetables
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
# SECTION 3: DATA PREPROCESSING — Read 1000-image sample
# ============================================================
print("\n=== SECTION 3: DATA PREPROCESSING ===")

def load_sample_images(directory, selected_classes, limit=1000):
    """Load up to `limit` images from selected class subdirectories."""
    images, labels = [], []
    count = 0
    per_class = limit // len(selected_classes)
    for cls in selected_classes:
        cls_dir = os.path.join(directory, cls)
        if not os.path.isdir(cls_dir):
            print(f"  WARNING: folder not found: {cls_dir}")
            continue
        cls_count = 0
        for fname in os.listdir(cls_dir):
            if cls_count >= per_class or count >= limit:
                break
            fpath = os.path.join(cls_dir, fname)
            try:
                img = Image.open(fpath).convert("RGB").resize(IMG_SIZE)
                images.append(np.array(img))
                labels.append(cls)
                cls_count += 1
                count += 1
            except Exception:
                continue
    return np.array(images), labels

sample_images, sample_labels = load_sample_images(TRAIN_DIR, SELECTED_CLASSES, limit=SAMPLE_LIMIT)
print(f"Loaded {len(sample_images)} sample images from {NUM_CLASSES} classes.")

# ---- 3A: Contrast Enhancement ----
def apply_contrast(image_array, factor=1.5):
    img = Image.fromarray(image_array.astype(np.uint8))
    enhancer = ImageEnhance.Contrast(img)
    return np.array(enhancer.enhance(factor))

# ---- 3B: Histogram Equalization ----
def apply_histogram_eq(image_array):
    img_yuv = cv2.cvtColor(image_array.astype(np.uint8), cv2.COLOR_RGB2YUV)
    img_yuv[:, :, 0] = cv2.equalizeHist(img_yuv[:, :, 0])
    return cv2.cvtColor(img_yuv, cv2.COLOR_YUV2RGB)

# ---- 3C: Normalization ----
def normalize(image_array):
    return image_array / 255.0

# ---- Visualize preprocessing steps ----
sample_img    = sample_images[0]
contrast_img  = apply_contrast(sample_img)
histogram_img = apply_histogram_eq(sample_img)
normalized_img = normalize(sample_img)
normalized_gray = np.mean(normalized_img, axis=2)

fig, axes = plt.subplots(1, 4, figsize=(18, 5))
axes[0].imshow(sample_img)
axes[0].set_title("Original\n(Raw RGB)", fontsize=11)
axes[0].axis("off")
axes[0].text(0.5, -0.08, "Pixel range: 0 - 255", transform=axes[0].transAxes,
             ha='center', fontsize=9, color='gray')

axes[1].imshow(contrast_img)
axes[1].set_title("Contrast Enhanced\n(factor=1.5)", fontsize=11)
axes[1].axis("off")
axes[1].text(0.5, -0.08, "Pixel range: 0 - 255", transform=axes[1].transAxes,
             ha='center', fontsize=9, color='gray')

axes[2].imshow(histogram_img)
axes[2].set_title("Histogram Equalized\n(YUV channel)", fontsize=11)
axes[2].axis("off")
axes[2].text(0.5, -0.08, "Pixel range: 0 - 255", transform=axes[2].transAxes,
             ha='center', fontsize=9, color='gray')

axes[3].imshow(normalized_gray, cmap='gray')
axes[3].set_title("Normalized\n(Grayscale 0.0-1.0)", fontsize=11)
axes[3].axis("off")
axes[3].text(0.5, -0.08, "Pixel range: 0.0 - 1.0", transform=axes[3].transAxes,
             ha='center', fontsize=9, color='gray')

plt.suptitle("Data Preprocessing Steps", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("preprocessing_steps.png", dpi=120)
plt.show()
print("Saved: preprocessing_steps.png")

# ---- RGB Histogram ----
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
colors = ["red", "green", "blue"]
for i, (ax, c) in enumerate(zip(axes, colors)):
    ax.hist(sample_img[:, :, i].ravel(), bins=256, color=c, alpha=0.7)
    ax.set_title(f"{c.upper()} Channel Histogram")
    ax.set_xlabel("Pixel Intensity")
    ax.set_ylabel("Frequency")
plt.suptitle("RGB Channel Histograms", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("rgb_histograms.png", dpi=120)
plt.show()
print("Saved: rgb_histograms.png")

# ============================================================
# SECTION 4: EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================
print("\n=== SECTION 4: EDA ===")

# ---- 4A: Class Distribution ----
label_series = pd.Series(sample_labels)
class_counts = label_series.value_counts().sort_index()

# Color: orange for fruits, green for vegetables
fruit_classes = SELECTED_CLASSES[:10]
bar_colors = ['#FF8C00' if cls in fruit_classes else '#228B22' for cls in class_counts.index]

plt.figure(figsize=(16, 6))
bars = plt.bar(class_counts.index, class_counts.values, color=bar_colors)
plt.xlabel("Class", fontsize=12)
plt.ylabel("Number of Images", fontsize=12)
plt.title("Class Distribution in Sample (1000 Images)\n🍊 Orange = Fruits | 🥦 Green = Vegetables",
          fontsize=13, fontweight="bold")
plt.xticks(rotation=45, ha="right", fontsize=9)
for bar, val in zip(bars, class_counts.values):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3, str(val),
             ha="center", va="bottom", fontsize=8)
plt.tight_layout()
plt.savefig("class_distribution.png", dpi=120)
plt.show()
print("Saved: class_distribution.png")

# ---- 4B: Sample Images per class ----
num_to_show = min(8, NUM_CLASSES)
fig, axes = plt.subplots(num_to_show, 4, figsize=(12, 3*num_to_show))
shown_classes = SELECTED_CLASSES[:num_to_show]
for row, cls in enumerate(shown_classes):
    cls_images = [img for img, lbl in zip(sample_images, sample_labels) if lbl == cls]
    for col in range(4):
        if col < len(cls_images):
            axes[row, col].imshow(cls_images[col])
        axes[row, col].axis("off")
    tag = "🍎" if cls in fruit_classes else "🥦"
    axes[row, 0].set_ylabel(f"{tag} {cls}", rotation=0, labelpad=70, fontsize=9, fontweight="bold")
plt.suptitle("Sample Images per Class", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("sample_images.png", dpi=120)
plt.show()
print("Saved: sample_images.png")

# ---- 4C: Data Balance Check ----
balance_df = pd.DataFrame({"Class": class_counts.index, "Count": class_counts.values})
print("\nClass Distribution Summary:")
print(balance_df.describe())
print(f"\nMin class count: {class_counts.min()}, Max: {class_counts.max()}")
print(f"Balance ratio (min/max): {class_counts.min()/class_counts.max():.2f}")

# ---- 4D: Fruits vs Vegetables pie chart ----
fruit_total = sum(class_counts[c] for c in fruit_classes if c in class_counts)
veg_total   = sum(class_counts[c] for c in SELECTED_CLASSES[10:] if c in class_counts)
plt.figure(figsize=(6, 6))
plt.pie([fruit_total, veg_total],
        labels=['Fruits (10)', 'Vegetables (10)'],
        colors=['#FF8C00', '#228B22'],
        autopct='%1.1f%%', startangle=90,
        textprops={'fontsize': 13})
plt.title("Fruits vs Vegetables Distribution", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("fruits_vs_vegetables.png", dpi=120)
plt.show()
print("Saved: fruits_vs_vegetables.png")

# ============================================================
# SECTION 5: FULL DATASET LOADING WITH AUGMENTATION
# ============================================================
print("\n=== SECTION 5: LOADING FULL DATASET WITH AUGMENTATION ===")

train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=15,
    width_shift_range=0.15,
    height_shift_range=0.15,
    shear_range=0.15,
    zoom_range=0.15,
    horizontal_flip=True,
    fill_mode='nearest',
    validation_split=0.2
)
val_test_datagen = ImageDataGenerator(rescale=1./255)

training_set = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    classes=SELECTED_CLASSES,
    subset='training',
    seed=SEED
)
validation_set = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    classes=SELECTED_CLASSES,
    subset='validation',
    seed=SEED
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
print(f"Classes: {list(training_set.class_indices.keys())}")

# ---- Augmentation preview ----
aug_gen = ImageDataGenerator(
    rotation_range=30,
    width_shift_range=0.2,
    height_shift_range=0.2,
    zoom_range=0.3,
    horizontal_flip=True,
)
aug_it = aug_gen.flow(np.expand_dims(sample_images[0].astype(np.float32), 0), batch_size=1)
fig, axes = plt.subplots(1, 6, figsize=(18, 3))
axes[0].imshow(sample_images[0])
axes[0].set_title("Original")
axes[0].axis("off")
for i in range(1, 6):
    aug_img = next(aug_it)[0].astype(np.uint8)
    axes[i].imshow(aug_img)
    axes[i].set_title(f"Augmented {i}")
    axes[i].axis("off")
plt.suptitle("Data Augmentation Examples", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("augmentation_examples.png", dpi=120)
plt.show()
print("Saved: augmentation_examples.png")

# ============================================================
# SECTION 6: BUILD CUSTOM CNN 
# ============================================================
print("\n=== SECTION 6: BUILDING CUSTOM CNN ===")

def build_custom_cnn(num_classes=20):
    model = keras.Sequential([
        # Block 1
        layers.Conv2D(32, (3,3), padding='same', activation='relu', input_shape=(128,128,3)),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3,3), padding='same', activation='relu'),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.25),

        # Block 2
        layers.Conv2D(64, (3,3), padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3,3), padding='same', activation='relu'),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.25),

        # Block 3
        layers.Conv2D(128, (3,3), padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.Conv2D(128, (3,3), padding='same', activation='relu'),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.3),

        # Block 4
        layers.Conv2D(256, (3,3), padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.Conv2D(256, (3,3), padding='same', activation='relu'),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.4),

        # Fully Connected
        layers.Flatten(),
        layers.Dense(512, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.4),

        # Output
        layers.Dense(num_classes, activation='softmax')
    ], name="Custom_CNN_20classes")
    return model

# ---- Load existing model OR build from scratch ----
if os.path.exists('best_model.h5'):
    print("✅ Found saved model — continuing training from best checkpoint!")
    cnn = tf.keras.models.load_model('best_model.h5')
    cnn.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.0001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    print("   Using fine-tuning learning rate: 0.0001")
else:
    print("🆕 No saved model found — training from scratch!")
    cnn = build_custom_cnn(NUM_CLASSES)
    cnn.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
cnn.summary()

# ============================================================
# SECTION 7: TRAINING
# ============================================================
print("\n=== SECTION 7: TRAINING ===")

callbacks = [
    EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=4, min_lr=1e-7, verbose=1),
    ModelCheckpoint('best_model.h5', monitor='val_loss', save_best_only=True, verbose=1)
]

history = cnn.fit(
    training_set,
    validation_data=validation_set,
    epochs=EPOCHS,
    callbacks=callbacks
)

cnn.save('trained_model.h5')
print("Model saved: trained_model.h5")

with open('training_hist.json', 'w') as f:
    json.dump(history.history, f)
print("Training history saved: training_hist.json")

# ============================================================
# SECTION 8: TRAINING VISUALIZATION
# ============================================================
print("\n=== SECTION 8: TRAINING VISUALIZATION ===")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(history.history['accuracy'], color='blue', label='Train Accuracy')
axes[0].plot(history.history['val_accuracy'], color='orange', label='Val Accuracy')
axes[0].set_title('Model Accuracy', fontsize=13, fontweight='bold')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Accuracy')
axes[0].legend()
axes[0].grid(True)

axes[1].plot(history.history['loss'], color='blue', label='Train Loss')
axes[1].plot(history.history['val_loss'], color='orange', label='Val Loss')
axes[1].set_title('Model Loss', fontsize=13, fontweight='bold')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Loss')
axes[1].legend()
axes[1].grid(True)

plt.suptitle('Training History — 20 Classes', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig('training_history.png', dpi=120)
plt.show()
print("Saved: training_history.png")

# ============================================================
# SECTION 9: EVALUATION
# ============================================================
print("\n=== SECTION 9: MODEL EVALUATION ===")

test_loss, test_acc = cnn.evaluate(test_set, verbose=1)
print(f"\nTest Loss:     {test_loss:.4f}")
print(f"Test Accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)")

test_set.reset()
y_pred_probs = cnn.predict(test_set, verbose=1)
y_pred = np.argmax(y_pred_probs, axis=1)
y_true = test_set.classes
class_labels = list(test_set.class_indices.keys())

precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)
recall    = recall_score(y_true, y_pred, average='weighted', zero_division=0)
f1        = f1_score(y_true, y_pred, average='weighted', zero_division=0)
accuracy  = accuracy_score(y_true, y_pred)

print(f"\n{'='*50}")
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
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_labels, yticklabels=class_labels,
            linewidths=0.5)
plt.xlabel('Predicted Label', fontsize=13)
plt.ylabel('True Label', fontsize=13)
plt.title('Confusion Matrix — 20 Classes', fontsize=15, fontweight='bold')
plt.xticks(rotation=45, ha='right', fontsize=10)
plt.yticks(rotation=0, fontsize=10)
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=120)
plt.show()
print("Saved: confusion_matrix.png")

# Per-class F1
per_class_f1 = f1_score(y_true, y_pred, average=None, zero_division=0)
bar_colors_f1 = ['green' if s >= 0.9 else 'orange' if s >= 0.7 else 'red' for s in per_class_f1]
plt.figure(figsize=(14, 5))
plt.bar(class_labels, per_class_f1, color=bar_colors_f1)
plt.axhline(y=0.9, color='gray', linestyle='--', alpha=0.7, label='0.90 threshold')
plt.axhline(y=0.7, color='orange', linestyle='--', alpha=0.5, label='0.70 threshold')
plt.xlabel('Class', fontsize=12)
plt.ylabel('F1-Score', fontsize=12)
plt.title('Per-Class F1-Score — 20 Classes', fontsize=14, fontweight='bold')
plt.xticks(rotation=45, ha='right', fontsize=10)
plt.legend()
plt.tight_layout()
plt.savefig('per_class_f1.png', dpi=120)
plt.show()
print("Saved: per_class_f1.png")

# ============================================================
# SECTION 10: REAL-WORLD APPLICATIONS
# ============================================================
print("\n=== SECTION 10: REAL-WORLD APPLICATIONS ===")
applications = [
    "1. Smart Supermarket Checkout: Auto-identify produce at self-checkout kiosks.",
    "2. Food Nutrition Tracking Apps: Snap a photo → get nutritional info.",
    "3. Agricultural Quality Control: Automated sorting lines on farms.",
    "4. Inventory Management: Real-time stock tracking in warehouses.",
    "5. Restaurant Menu Systems: Image-based ordering and calorie estimation.",
    "6. Educational Tools: Teach children about fruits and vegetables.",
]
for app in applications:
    print(app)

print("\n✅ Project complete! All outputs saved.")
