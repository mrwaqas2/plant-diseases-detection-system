import cv2
import numpy as np
import tensorflow as tf

TREATMENT_DB = {
    "healthy": {"status": "Healthy Leaf", "pathogen": "None", "action": "No chemical treatment needed. Maintain balanced NPK fertilization, proper spacing, and regular irrigation monitoring."},
    "Apple_scab": {"status": "Fungal Infection (Venturia inaequalis)", "pathogen": "Fungus", "action": "Prune infected leaves/twigs, remove fallen leaf litter, and apply Captan or Mancozeb fungicide during early spring."},
    "Black_rot": {"status": "Fungal Infection (Botryosphaeria obtusa)", "pathogen": "Fungus", "action": "Remove mummified fruit and dead wood. Apply sulfur or copper-based fungicides from silver-tip through petal fall."},
    "Cedar_apple_rust": {"status": "Fungal Infection (Gymnosporangium juniperi-virginianae)", "pathogen": "Fungus", "action": "Remove nearby juniper/cedar galls if possible and apply Myclobutanil or Mancozeb at pink-bud stage."},
    "Powdery_mildew": {"status": "Fungal Infection (Podosphaera / Erysiphe spp.)", "pathogen": "Fungus", "action": "Improve air circulation, avoid overhead watering, and spray wettable sulfur, potassium bicarbonate, or neem oil."},
    "Cercospora_leaf_spot": {"status": "Fungal Infection (Cercospora zeae-maydis)", "pathogen": "Fungus", "action": "Rotate crops away from corn, use resistant hybrids, and apply Azoxystrobin or Pyraclostrobin at early lesion onset."},
    "Common_rust": {"status": "Fungal Infection (Puccinia sorghi)", "pathogen": "Fungus", "action": "Plant rust-resistant varieties and apply foliar fungicides (Mancozeb or Triazoles) if pustules spread before tasseling."},
    "Northern_Leaf_Blight": {"status": "Fungal Infection (Exserohilum turcicum)", "pathogen": "Fungus", "action": "Till crop residue, practice 2-year crop rotation, and spray Propiconazole or Azoxystrobin at silking."},
    "Esca_(Black_Measles)": {"status": "Fungal Trunk Disease Complex", "pathogen": "Fungus", "action": "Prune dead cordons during dry weather, seal large pruning wounds, and remove severely declined vines."},
    "Leaf_blight_(Isariopsis_Leaf_Spot)": {"status": "Fungal Infection (Pseudocercospora vitis)", "pathogen": "Fungus", "action": "Remove infected lower leaves, improve canopy airflow, and apply Copper oxychloride or Mancozeb."},
    "Haunglongbing_(Citrus_greening)": {"status": "Bacterial Infection (Candidatus Liberibacter)", "pathogen": "Bacterium (Vector: Asian Citrus Psyllid)", "action": "No cure exists. Control psyllid vectors immediately, apply nutritional foliar sprays, and remove severely infected trees."},
    "Bacterial_spot": {"status": "Bacterial Infection (Xanthomonas spp.)", "pathogen": "Bacterium", "action": "Use certified disease-free seeds, avoid working in wet foliage, and spray Copper hydroxide + Mancozeb."},
    "Early_blight": {"status": "Fungal Infection (Alternaria solani)", "pathogen": "Fungus", "action": "Mulch soil to prevent spore splash, prune lower leaves, and apply Chlorothalonil or Mancozeb every 7-10 days."},
    "Late_blight": {"status": "Oomycete Infection (Phytophthora infestans)", "pathogen": "Oomycete (Water Mold)", "action": "Urgent action required: destroy infected plants immediately and apply Metalaxyl, Cymoxanil, or Chlorothalonil."},
    "Leaf_Scorch": {"status": "Fungal Infection (Diplocarpon earlianum)", "pathogen": "Fungus", "action": "Remove old infected foliage after harvest, improve drainage, and apply Captan or Thiram fungicides."},
    "Leaf_Mold": {"status": "Fungal Infection (Passalora fulva)", "pathogen": "Fungus", "action": "Reduce greenhouse humidity below 85%, increase ventilation, and apply Chlorothalonil or copper fungicides."},
    "Septoria_leaf_spot": {"status": "Fungal Infection (Septoria lycopersici)", "pathogen": "Fungus", "action": "Stake plants off the ground, remove infected bottom leaves, and spray Mancozeb or Chlorothalonil."},
    "Spider_mites": {"status": "Pest Infestation (Tetranychus urticae)", "pathogen": "Arachnid Pest", "action": "Spray undersides of leaves with strong water jets, insecticidal soap, neem oil, or Abamectin miticide."},
    "Target_Spot": {"status": "Fungal Infection (Corynespora cassiicola)", "pathogen": "Fungus", "action": "Improve airflow, avoid excessive nitrogen, and apply Azoxystrobin or Difenoconazole."},
    "Tomato_Yellow_Leaf_Curl_Virus": {"status": "Viral Infection (Begomovirus)", "pathogen": "Virus (Vector: Whitefly)", "action": "Control whiteflies with sticky traps/imidacloprid, use reflective mulches, and rogue infected plants early."},
    "Tomato_mosaic_virus": {"status": "Viral Infection (Tobamovirus)", "pathogen": "Virus (Mechanical Contact)", "action": "Remove and destroy infected plants; sanitize hands and pruning tools with 10% bleach or milk solution."}
}

def get_treatment_info(raw_class_name: str) -> dict:
    parts = raw_class_name.split("___")
    crop = parts[0].replace("_", " ").replace(",", "")
    condition = parts[1] if len(parts) > 1 else "Unknown"
    for key, info in TREATMENT_DB.items():
        if key.lower() in condition.lower():
            return {"crop": crop, "disease": condition.replace("_", " "), **info}
    return {"crop": crop, "disease": condition.replace("_", " "), "status": "Detected Plant Condition", "pathogen": "Fungal / Bacterial / Viral", "action": "Isolate affected foliage, avoid overhead irrigation, and consult a local agronomist for targeted treatment."}

def is_already_studio_background(rgb_image: np.ndarray) -> bool:
    hsv = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2HSV)
    if float(np.mean(hsv[:, :, 1])) < 20.0:
        return True  # Grayscale dataset image
    border = np.concatenate([
        rgb_image[0:10, :, :].reshape(-1, 3),
        rgb_image[-10:, :, :].reshape(-1, 3),
        rgb_image[:, 0:10, :].reshape(-1, 3),
        rgb_image[:, -10:, :].reshape(-1, 3)
    ], axis=0)
    if float(np.mean(border)) < 18.0:
        return True  # Segmented dataset image (black background)
    return float(np.std(border)) < 28.0

def enhance_leaf_features(rgb_image: np.ndarray) -> np.ndarray:
    # 1. Bilateral Filter: removes sensor noise while preserving leaf veins & lesion edges
    denoised = cv2.bilateralFilter(rgb_image, d=5, sigmaColor=35, sigmaSpace=35)
    # 2. CLAHE on Luminance (L) channel: boosts vein & spot contrast in grayscale & segmented leaves
    lab = cv2.cvtColor(denoised, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    enhanced = cv2.cvtColor(cv2.merge([clahe.apply(l), a, b]), cv2.COLOR_LAB2RGB)
    # 3. Unsharp Masking: sharpens subtle disease boundaries
    blur = cv2.GaussianBlur(enhanced, (0, 0), 1.2)
    sharpened = cv2.addWeighted(enhanced, 1.35, blur, -0.35, 0)
    return np.clip(sharpened, 0, 255).astype(np.uint8)

def preprocess_for_model(rgb_image: np.ndarray) -> np.ndarray:
    resized = cv2.resize(rgb_image, (224, 224))
    if is_already_studio_background(resized):
        return enhance_leaf_features(resized)
    work = cv2.resize(rgb_image, (256, 256))
    h, w = work.shape[:2]
    norm_rgb = enhance_leaf_features(work)
    hsv = cv2.cvtColor(norm_rgb, cv2.COLOR_RGB2HSV)
    botanical_mask = cv2.inRange(hsv, np.array([15, 28, 22]), np.array([98, 255, 248]))
    botanical_mask = cv2.morphologyEx(botanical_mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    botanical_mask = cv2.morphologyEx(botanical_mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    gc_mask = np.full((h, w), cv2.GC_PR_BGD, dtype=np.uint8)
    gc_mask[botanical_mask > 0] = cv2.GC_PR_FGD
    gc_mask[0:6, :] = cv2.GC_BGD; gc_mask[-6:, :] = cv2.GC_BGD
    gc_mask[:, 0:6] = cv2.GC_BGD; gc_mask[:, -6:] = cv2.GC_BGD
    gc_sub = gc_mask[32:h-32, 32:w-32]
    gc_sub[botanical_mask[32:h-32, 32:w-32] > 0] = cv2.GC_FGD
    try:
        bgd_model = np.zeros((1, 65), np.float64); fgd_model = np.zeros((1, 65), np.float64)
        cv2.grabCut(work, gc_mask, None, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_MASK)
        fg_mask = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    except Exception:
        fg_mask = botanical_mask
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return cv2.resize(norm_rgb, (224, 224))
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) / float(h * w) > 0.12:
        clean_mask = np.zeros_like(fg_mask)
        cv2.drawContours(clean_mask, [largest], -1, 255, thickness=cv2.FILLED)
        clean_mask = cv2.GaussianBlur(clean_mask, (5, 5), 0)
        alpha = (clean_mask.astype(np.float32) / 255.0)[..., None]
        studio_bg = np.full_like(norm_rgb, 118, dtype=np.float32)
        blended = (norm_rgb.astype(np.float32) * alpha + studio_bg * (1.0 - alpha)).astype(np.uint8)
        x, y, bw, bh = cv2.boundingRect(largest)
        pad = int(0.14 * max(bw, bh))
        return cv2.resize(blended[max(0, y - pad):min(h, y + bh + pad), max(0, x - pad):min(w, x + bw + pad)], (224, 224))
    return cv2.resize(norm_rgb, (224, 224))

def validate_plant_leaf(rgb_image: np.ndarray, top_confidence: float) -> tuple[bool, str]:
    hsv = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2HSV)
    is_gray = float(np.mean(hsv[:, :, 1])) < 18.0
    if not is_gray:
        botanical_mask = cv2.inRange(hsv, np.array([12, 22, 20]), np.array([98, 255, 250]))
        botanical_ratio = float(np.count_nonzero(botanical_mask)) / float(rgb_image.shape[0] * rgb_image.shape[1])
        if botanical_ratio < 0.08:
            return False, "Wrong image detected - not a proper plant leaf! No organic foliage color or leaf structure was found."
        min_conf = 45.0
    else:
        gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 25, 95)
        if float(np.count_nonzero(edges)) / float(gray.size) < 0.01:
            return False, "Wrong image detected - not a proper plant leaf! No leaf vein or contour structure was found."
        min_conf = 22.0
    if top_confidence < min_conf:
        return False, f"Wrong image detected - not a proper plant leaf! (Model certainty too low: {top_confidence:.1f}%). Please upload a clear single-leaf photo."
    return True, "Valid plant leaf"

def analyze_leaf_cv(rgb_image: np.ndarray):
    denoised = cv2.GaussianBlur(rgb_image, (5, 5), 0)
    hsv = cv2.cvtColor(denoised, cv2.COLOR_RGB2HSV)
    sat_mask = hsv[:, :, 1] > 25
    val_mask = (hsv[:, :, 2] > 20) & (hsv[:, :, 2] < 250)
    leaf_mask = (sat_mask & val_mask).astype(np.uint8) * 255
    leaf_mask = cv2.morphologyEx(leaf_mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    healthy_mask = cv2.inRange(hsv, np.array([30, 35, 25]), np.array([95, 255, 255]))
    healthy_on_leaf = cv2.bitwise_and(healthy_mask, leaf_mask)
    lesion_mask = cv2.bitwise_and(cv2.bitwise_not(healthy_on_leaf), leaf_mask)
    lesion_mask = cv2.morphologyEx(lesion_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    leaf_pixels = int(np.count_nonzero(leaf_mask))
    lesion_pixels = int(np.count_nonzero(lesion_mask))
    severity_pct = round((lesion_pixels / max(leaf_pixels, 1)) * 100.0, 2)
    segmented_overlay = rgb_image.copy()
    segmented_overlay[lesion_mask > 0] = [220, 38, 38]
    blended_seg = cv2.addWeighted(rgb_image, 0.65, segmented_overlay, 0.35, 0)
    return {"hsv_vis": cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB), "lesion_overlay": blended_seg, "severity_pct": severity_pct}

def build_fast_inference_fn(model: tf.keras.Model):
    base_model = None
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model) or "mobilenet" in layer.name.lower():
            base_model = layer; break
    last_conv_name = None
    if base_model is not None:
        for l in reversed(base_model.layers):
            if isinstance(l, tf.keras.layers.Conv2D):
                last_conv_name = l.name; break
    if base_model is None or last_conv_name is None:
        @tf.function(reduce_retracing=True)
        def fallback_fn(img_tensor):
            preds = model(img_tensor, training=False)
            return preds[0], tf.zeros((7, 7), dtype=tf.float32)
        return fallback_fn
    extractor = tf.keras.Model(base_model.inputs, [base_model.get_layer(last_conv_name).output, base_model.output])
    classifier_layers = [l for l in model.layers[1:] if l is not base_model]
    @tf.function(reduce_retracing=True)
    def fast_predict_and_cam(img_tensor):
        orig = img_tensor[0]
        flipped = tf.image.flip_left_right(orig)
        rot90 = tf.image.rot90(orig, k=1)
        zoomed = tf.image.resize(tf.image.central_crop(orig, 0.85), (224, 224))
        tta_batch = tf.stack([orig, flipped, rot90, zoomed], axis=0)
        with tf.GradientTape() as tape:
            conv_outputs, base_out = extractor(tta_batch, training=False)
            tape.watch(conv_outputs)
            x = base_out
            for l in classifier_layers:
                x = l(x, training=False)
            avg_preds = tf.reduce_mean(x, axis=0)
            top_idx = tf.argmax(avg_preds)
            class_channel = x[0:1, top_idx]
        grads = tape.gradient(class_channel, conv_outputs)
        pooled_grads = tf.reduce_mean(grads[0], axis=(0, 1))
        heatmap = tf.reduce_sum(conv_outputs[0] * pooled_grads, axis=-1)
        heatmap = tf.maximum(heatmap, 0.0) / (tf.math.reduce_max(heatmap) + 1e-8)
        return avg_preds, heatmap
    _ = fast_predict_and_cam(tf.zeros((1, 224, 224, 3), dtype=tf.float32))
    return fast_predict_and_cam

def render_gradcam_overlay(orig_uint8: np.ndarray, heatmap_np: np.ndarray) -> np.ndarray:
    heatmap_resized = cv2.resize(heatmap_np, (224, 224))
    heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(orig_uint8, 0.58, heatmap_rgb, 0.42, 0)
