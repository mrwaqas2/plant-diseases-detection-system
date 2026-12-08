import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2

# Optimize CPU threads for i5 8th Gen (4 cores / 8 threads)
tf.config.threading.set_intra_op_parallelism_threads(8)
tf.config.threading.set_inter_op_parallelism_threads(4)

ARTIFACTS_DIR = "artifacts"
os.makedirs(ARTIFACTS_DIR, exist_ok=True)
TRAIN_DIR = os.path.join("dataset_ready", "train")
VAL_DIR = os.path.join("dataset_ready", "val")
IMG_SIZE = 224
BATCH_SIZE = 32

assert os.path.exists(TRAIN_DIR) and os.path.exists(VAL_DIR), "dataset_ready/train or val not found!"

print("1. Loading 80% Training (43,429) & 20% Testing/Validation (10,876) Datasets...")
train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    seed=42,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    shuffle=True
)
val_ds = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR,
    seed=42,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    shuffle=False
)

class_names = train_ds.class_names
with open(os.path.join(ARTIFACTS_DIR, "class_names.json"), "w") as f:
    json.dump(class_names, f, indent=2)
print(f"Loaded {len(class_names)} classes.")

AUTOTUNE = tf.data.AUTOTUNE
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.15),
    layers.RandomZoom(0.1),
])

def prep_train(x, y):
    x = tf.cast(x, tf.float32) / 255.0
    x = data_augmentation(x, training=True)
    return x, y

def prep_val(x, y):
    return tf.cast(x, tf.float32) / 255.0, y

train_ds = train_ds.map(prep_train, num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)
val_ds = val_ds.map(prep_val, num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)

print("\n2. Building MobileNetV2 Transfer Learning Architecture...")
base_model = MobileNetV2(input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False, weights="imagenet")
base_model.trainable = False

inputs = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
x = base_model(inputs, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.BatchNormalization()(x)
x = layers.Dropout(0.3)(x)
x = layers.Dense(256, activation="relu")(x)
x = layers.Dropout(0.2)(x)
outputs = layers.Dense(len(class_names), activation="softmax")(x)
model = models.Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

callbacks = [
    tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=3, restore_best_weights=True),
    tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2)
]

print("\n--- Phase 1: Feature Extraction (8 Epochs) ---")
h1 = model.fit(train_ds, validation_data=val_ds, epochs=8, callbacks=callbacks)

print("\n--- Phase 2: Deep Fine-Tuning Top 35 Layers (6 Epochs) ---")
base_model.trainable = True
for layer in base_model.layers[:-35]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)
h2 = model.fit(train_ds, validation_data=val_ds, epochs=6, callbacks=callbacks)

model_path = os.path.join(ARTIFACTS_DIR, "leaf_disease_model.keras")
model.save(model_path)
print(f"\nModel saved to {model_path}")

print("\n3. Generating Matplotlib Accuracy & Loss Graphs...")
acc = h1.history["accuracy"] + h2.history["accuracy"]
val_acc = h1.history["val_accuracy"] + h2.history["val_accuracy"]
loss = h1.history["loss"] + h2.history["loss"]
val_loss = h1.history["val_loss"] + h2.history["val_loss"]
phase1_end = len(h1.history["accuracy"]) - 1

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
ax1.plot(acc, label="Train Accuracy", linewidth=2, color="#1b5e20")
ax1.plot(val_acc, label="Validation Accuracy", linewidth=2, color="#ff6f00")
ax1.axvline(x=phase1_end, color="gray", linestyle="--", label="Fine-Tuning Start")
ax1.set_title("Model Accuracy Across Epochs")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Accuracy")
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2.plot(loss, label="Train Loss", linewidth=2, color="#1b5e20")
ax2.plot(val_loss, label="Validation Loss", linewidth=2, color="#ff6f00")
ax2.axvline(x=phase1_end, color="gray", linestyle="--", label="Fine-Tuning Start")
ax2.set_title("Model Loss Across Epochs")
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Loss")
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(ARTIFACTS_DIR, "training_curves.png"), dpi=200)
plt.close()

print("\n4. Evaluating on 20% Test/Validation Set (Classification Report & Confusion Matrix)...")
y_true, y_pred = [], []
for batch_x, batch_y in val_ds:
    preds = model.predict(batch_x, verbose=0)
    y_true.extend(batch_y.numpy())
    y_pred.extend(np.argmax(preds, axis=1))

report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
print(report)
with open(os.path.join(ARTIFACTS_DIR, "classification_report.txt"), "w") as f:
    f.write(report)

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(18, 15))
sns.heatmap(cm, annot=False, cmap="Greens", xticklabels=class_names, yticklabels=class_names)
plt.title("38-Class Plant Disease Confusion Matrix (20% Test Set)")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.xticks(rotation=90, fontsize=7)
plt.yticks(rotation=0, fontsize=7)
plt.tight_layout()
plt.savefig(os.path.join(ARTIFACTS_DIR, "confusion_matrix.png"), dpi=200)
plt.close()

print("\nALL DONE! Model, Matplotlib Graphs, and Classification Report saved in ./artifacts/")
