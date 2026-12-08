import json
import os
import time
from pathlib import Path
import cv2
import numpy as np
import tensorflow as tf

BUFFER_DIR = Path("self_learning_buffer")
AUDIT_LOG = Path("audit_log.json")

def run_self_tuning_pipeline(
    model: tf.keras.Model,
    preprocessed_rgb: np.ndarray,
    true_class_idx: int,
    class_names: list[str],
    model_path: str = "artifacts/leaf_disease_model.keras",
    epochs: int = 1
) -> dict:
    BUFFER_DIR.mkdir(exist_ok=True)
    true_label = class_names[true_class_idx]

    # 1. Measure BEFORE confidence
    inp = np.expand_dims(preprocessed_rgb.astype(np.float32) / 255.0, axis=0)
    before_probs = model.predict(inp, verbose=0)[0]
    before_conf = float(before_probs[true_class_idx] * 100.0)
    before_pred = class_names[int(np.argmax(before_probs))]

    # 2. Save sample to Replay Buffer so model never forgets past corrections
    sample_id = f"{int(time.time())}_{true_class_idx}.npy"
    np.save(BUFFER_DIR / sample_id, {"img": preprocessed_rgb, "label": true_class_idx})

    # 3. Build Augmented Batch (Current image + Replay Buffer)
    X_batch, y_batch = [], []
    aug_variants = [
        preprocessed_rgb,
        cv2.flip(preprocessed_rgb, 1),
        cv2.convertScaleAbs(preprocessed_rgb, alpha=1.08, beta=6),
        cv2.convertScaleAbs(preprocessed_rgb, alpha=0.92, beta=-6),
    ]
    for v in aug_variants:
        X_batch.append(v.astype(np.float32) / 255.0)
        y_batch.append(true_class_idx)

    # Mix up to 12 historical samples from replay buffer
    past_files = sorted(BUFFER_DIR.glob("*.npy"))[-12:]
    for pf in past_files:
        item = np.load(pf, allow_pickle=True).item()
        X_batch.append(item["img"].astype(np.float32) / 255.0)
        y_batch.append(int(item["label"]))

    X_train = np.array(X_batch, dtype=np.float32)
    y_train = np.array(y_batch, dtype=np.int32)

    # 4. Freeze backbone, fine-tune top classifier head safely
    for layer in model.layers[:-3]:
        layer.trainable = False
    for layer in model.layers[-3:]:
        layer.trainable = True

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=2.5e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    history = model.fit(X_train, y_train, epochs=epochs, batch_size=8, verbose=0)

    # 5. Re-evaluate AFTER self-tuning to verify confidence jump
    after_probs = model.predict(inp, verbose=0)[0]
    after_conf = float(after_probs[true_class_idx] * 100.0)
    after_pred = class_names[int(np.argmax(after_probs))]

    # 6. Persist updated weights & log audit trail
    model.save(model_path)
    record = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "target_class": true_label,
        "before_pred": before_pred,
        "before_confidence": round(before_conf, 2),
        "after_pred": after_pred,
        "after_confidence": round(after_conf, 2),
        "final_loss": round(float(history.history["loss"][-1]), 4),
        "buffer_size": len(past_files)
    }
    logs = json.loads(AUDIT_LOG.read_text(encoding="utf8")) if AUDIT_LOG.exists() else []
    logs.append(record)
    AUDIT_LOG.write_text(json.dumps(logs, indent=2), encoding="utf8")
    return record
