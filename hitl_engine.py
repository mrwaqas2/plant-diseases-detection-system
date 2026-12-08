import os
import csv
import uuid
import shutil
from datetime import datetime
import numpy as np
from PIL import Image
import tensorflow as tf

ARTIFACTS_DIR = "artifacts"
MODEL_PATH = os.path.join(ARTIFACTS_DIR, "leaf_disease_model.keras")
BACKUP_PATH = os.path.join(ARTIFACTS_DIR, "leaf_disease_model_backup.keras")
TMP_MODEL_PATH = os.path.join(ARTIFACTS_DIR, "leaf_disease_model.tmp.keras")
HITL_DIR = os.path.join(ARTIFACTS_DIR, "hitl_feedback")
LOG_PATH = os.path.join(HITL_DIR, "feedback_log.csv")

os.makedirs(HITL_DIR, exist_ok=True)

def save_feedback_and_finetune(
    pil_img: Image.Image,
    predicted_class: str,
    true_class: str,
    class_names: list,
    steps: int = 5
) -> dict:
    class_dir = os.path.join(HITL_DIR, true_class)
    os.makedirs(class_dir, exist_ok=True)

    img_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}.jpg"
    saved_path = os.path.join(class_dir, img_id)
    resized_img = pil_img.convert("RGB").resize((224, 224))
    resized_img.save(saved_path, quality=95)

    file_exists = os.path.exists(LOG_PATH)
    with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["timestamp", "image_path", "predicted_class", "corrected_class"])
        writer.writerow([datetime.now().isoformat(timespec="seconds"), saved_path, predicted_class, true_class])

    # Load from primary model (or auto-recover from backup if needed)
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        shutil.copy2(MODEL_PATH, BACKUP_PATH)
    except Exception:
        if os.path.exists(BACKUP_PATH):
            model = tf.keras.models.load_model(BACKUP_PATH)
        else:
            raise

    for layer in model.layers:
        if isinstance(layer, tf.keras.Model) or "mobilenet" in layer.name.lower():
            layer.trainable = False
        else:
            layer.trainable = True

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=5e-5),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    base_arr = np.array(resized_img, dtype=np.float32) / 255.0
    target_idx = class_names.index(true_class)

    batch_x = [
        base_arr,
        np.fliplr(base_arr),
        np.flipud(base_arr),
        np.rot90(base_arr, k=1),
        np.clip(base_arr * 1.06, 0.0, 1.0),
        np.clip(base_arr * 0.94, 0.0, 1.0),
    ]
    batch_y = [target_idx] * len(batch_x)

    past_samples = []
    for cls_folder in os.listdir(HITL_DIR):
        cpath = os.path.join(HITL_DIR, cls_folder)
        if os.path.isdir(cpath) and cls_folder in class_names:
            for fname in os.listdir(cpath):
                if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                    past_samples.append((os.path.join(cpath, fname), class_names.index(cls_folder)))

    if past_samples:
        rng = np.random.default_rng()
        chosen = rng.choice(len(past_samples), size=min(10, len(past_samples)), replace=False)
        for idx in chosen:
            p_path, p_label = past_samples[int(idx)]
            if p_path != saved_path:
                p_arr = np.array(Image.open(p_path).convert("RGB").resize((224, 224)), dtype=np.float32) / 255.0
                batch_x.append(p_arr)
                batch_y.append(p_label)

    x_train = np.array(batch_x, dtype=np.float32)
    y_train = np.array(batch_y, dtype=np.int32)

    history = model.fit(x_train, y_train, epochs=steps, batch_size=8, verbose=0)

    # Atomic write: save to .tmp.keras first, then atomically replace MODEL_PATH
    if os.path.exists(TMP_MODEL_PATH):
        os.remove(TMP_MODEL_PATH)
    model.save(TMP_MODEL_PATH)
    os.replace(TMP_MODEL_PATH, MODEL_PATH)
    shutil.copy2(MODEL_PATH, BACKUP_PATH)

    new_preds = model.predict(np.expand_dims(base_arr, 0), verbose=0)[0]
    new_conf = float(new_preds[target_idx]) * 100.0

    return {
        "saved_path": saved_path,
        "new_confidence": round(new_conf, 2),
        "final_loss": round(float(history.history["loss"][-1]), 4),
        "total_hitl_samples": len(past_samples)
    }
