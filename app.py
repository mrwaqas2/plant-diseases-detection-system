import os
import json
from collections import defaultdict
import pandas as pd
import numpy as np
import streamlit as st
from PIL import Image
import tensorflow as tf
from cv_pipeline import analyze_leaf_cv, build_fast_inference_fn, render_gradcam_overlay, get_treatment_info, validate_plant_leaf
from hitl_engine import save_feedback_and_finetune, LOG_PATH

st.set_page_config(
    page_title="PhytoScan-AI | Botanical Disease Intelligence",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    [data-testid="stHeaderActionElements"], a.header-anchor { display: none !important; }
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
        background: linear-gradient(160deg, #052e16 0%, #064e3b 45%, #14532d 100%) !important;
        color: #ecfdf5 !important;
        overflow-x: hidden;
    }
    header[data-testid="stHeader"] { background: rgba(5, 46, 22, 0.92) !important; }
    h1, h2, h3, h4, h5, h6, p, label, span, li, div { color: #ecfdf5; }
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #022c22 0%, #052e16 100%) !important;
        border-right: 1.5px solid #22c55e;
        z-index: 20;
    }
    .leaf-stage {
        position: fixed;
        inset: 0;
        width: 100vw;
        height: 100vh;
        pointer-events: none;
        z-index: 1;
        overflow: hidden;
    }
    .leaf-item {
        position: absolute;
        user-select: none;
        opacity: 0.30;
        will-change: transform;
    }
    @keyframes fallTopToBottom {
        0%   { transform: translate3d(0, -12vh, 0) rotate(0deg); opacity: 0; }
        15%  { opacity: 0.32; }
        85%  { opacity: 0.32; }
        100% { transform: translate3d(25px, 112vh, 0) rotate(360deg); opacity: 0; }
    }
    @keyframes glideLeftToRight {
        0%   { transform: translate3d(-10vw, 0, 0) rotate(-20deg); opacity: 0; }
        15%  { opacity: 0.30; }
        85%  { opacity: 0.30; }
        100% { transform: translate3d(112vw, 20px, 0) rotate(320deg); opacity: 0; }
    }
    .tb-1 { left: 12%; font-size: 25px; animation: fallTopToBottom 16s linear infinite; }
    .tb-2 { left: 38%; font-size: 27px; animation: fallTopToBottom 19s linear infinite 3s; }
    .tb-3 { left: 66%; font-size: 24px; animation: fallTopToBottom 17s linear infinite 6s; }
    .tb-4 { left: 88%; font-size: 26px; animation: fallTopToBottom 20s linear infinite 2s; }
    .lr-1 { top: 22%; font-size: 25px; animation: glideLeftToRight 19s linear infinite 1s; }
    .lr-2 { top: 62%; font-size: 27px; animation: glideLeftToRight 22s linear infinite 5s; }

    .block-container { position: relative; z-index: 5; }
    .hero-banner {
        background: linear-gradient(135deg, #15803d 0%, #16a34a 55%, #22c55e 100%);
        padding: 1.3rem 1.7rem;
        border-radius: 16px;
        border: 1.5px solid #86efac;
        box-shadow: 0 10px 28px rgba(0, 0, 0, 0.35);
        margin-bottom: 1.1rem;
    }
    .hero-banner h1 { margin: 0; font-size: 1.85rem; font-weight: 800; color: #ffffff !important; }
    .hero-banner p { margin: 0.3rem 0 0 0; font-size: 0.96rem; color: #f0fdf4 !important; }
    .green-card {
        background: rgba(6, 78, 59, 0.82);
        border: 1.5px solid #4ade80;
        border-radius: 14px;
        padding: 1.1rem 1.3rem;
        margin-bottom: 1rem;
    }
    section[data-testid="stFileUploaderDropzone"] {
        background-color: rgba(20, 83, 45, 0.72) !important;
        border: 2px dashed #4ade80 !important;
        border-radius: 14px !important;
    }
    section[data-testid="stFileUploaderDropzone"] button {
        background-color: #16a34a !important;
        color: #ffffff !important;
        border: 1px solid #86efac !important;
    }
    input {
        background-color: #064e3b !important;
        color: #ecfdf5 !important;
        border: 1px solid #4ade80 !important;
    }
    div.stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #22c55e 0%, #16a34a 100%) !important;
        color: #022c22 !important;
        border: 1.5px solid #bbf7d0 !important;
        border-radius: 10px;
        padding: 0.65rem 1.4rem;
        font-weight: 800;
        font-size: 1.03rem;
    }
    div.stButton > button[kind="secondary"] {
        background-color: rgba(6, 78, 59, 0.88) !important;
        color: #ecfdf5 !important;
        border: 1.5px solid #4ade80 !important;
        border-radius: 10px;
        font-weight: 600;
    }
    div[data-testid="stMetric"] {
        background: rgba(6, 78, 59, 0.88) !important;
        border: 1.5px solid #4ade80 !important;
        padding: 0.75rem 1rem;
        border-radius: 12px;
    }
    div[data-testid="stMetricValue"] { color: #86efac !important; }
    button[data-baseweb="tab"] {
        background-color: rgba(6, 78, 59, 0.7) !important;
        border-radius: 10px 10px 0 0 !important;
        padding: 0.5rem 1.1rem !important;
        margin-right: 0.3rem !important;
        border: 1px solid #22c55e !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        background-color: #16a34a !important;
        color: #ffffff !important;
    }
    div[data-testid="stProgress"] > div > div > div > div { background-color: #4ade80 !important; }
    .plant-group {
        background: rgba(20, 83, 45, 0.62);
        border-left: 3.5px solid #4ade80;
        padding: 0.5rem 0.75rem;
        border-radius: 8px;
        margin-bottom: 0.5rem;
        font-size: 0.84rem;
    }
    .plant-title { font-weight: 700; color: #86efac !important; font-size: 0.92rem; margin-bottom: 0.15rem; }
</style>

<div class="leaf-stage" aria-hidden="true">
    <div class="leaf-item tb-1">🍃</div>
    <div class="leaf-item tb-2">🌿</div>
    <div class="leaf-item tb-3">🍀</div>
    <div class="leaf-item tb-4">🍃</div>
    <div class="leaf-item lr-1">🍃</div>
    <div class="leaf-item lr-2">🌿</div>
</div>
""", unsafe_allow_html=True)

ARTIFACTS_DIR = "artifacts"
SAMPLES_DIR = "sample_leaves"
MODEL_PATH = os.path.join(ARTIFACTS_DIR, "leaf_disease_model.keras")
CLASSES_PATH = os.path.join(ARTIFACTS_DIR, "class_names.json")

@st.cache_resource
def load_assets():
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(CLASSES_PATH, "r") as f:
        class_names = json.load(f)
    fast_fn = build_fast_inference_fn(model)
    return class_names, fast_fn

if not os.path.exists(MODEL_PATH):
    st.error("Model file not found in `./artifacts/leaf_disease_model.keras`.")
    st.stop()

class_names, fast_predict_and_cam = load_assets()

plant_catalog = defaultdict(list)
for raw in class_names:
    parts = raw.split("___")
    plant = parts[0].replace("_", " ").replace(",", "")
    disease = parts[1].replace("_", " ") if len(parts) > 1 else "Unknown"
    plant_catalog[plant].append(disease)

with st.sidebar:
    st.markdown("## 🌱 Supported Flora & Classes")
    st.caption(f"14 Crop Species • {len(class_names)} Classes")
    search_plant = st.text_input("🔎 Filter plant or disease...", placeholder="e.g., Tomato, Blight, Apple")
    for plant, diseases in plant_catalog.items():
        matched = [d for d in diseases if not search_plant or search_plant.lower() in plant.lower() or search_plant.lower() in d.lower()]
        if matched:
            bullets = "".join([f"<div>• {d}</div>" for d in matched])
            st.markdown(f'<div class="plant-group"><div class="plant-title">🌿 {plant} ({len(matched)})</div>{bullets}</div>', unsafe_allow_html=True)

st.markdown("""
<div class="hero-banner">
    <h1>🌿 PhytoScan-AI — Smart Plant Leaf Disease Diagnosis</h1>
    <p>Instant AI Plant Health & Leaf Disease Detection</p>
</div>
""", unsafe_allow_html=True)

@st.fragment
def render_feedback_fragment(active_pil, best_class, fallback_class):
    st.markdown("---")
    st.markdown("#### Is this answer accurate?")
    yn1, yn2, _ = st.columns([0.8, 0.8, 3.4])

    if yn1.button("✅ Yes", type="primary", width="stretch"):
        st.session_state["feedback_msg"] = ("yes", "Thank you! Diagnosis confirmed.")

    if yn2.button("❌ No", type="secondary", width="stretch"):
        with st.spinner("Self-tuning model in background..."):
            save_feedback_and_finetune(
                pil_img=active_pil,
                predicted_class=best_class,
                true_class=fallback_class,
                class_names=class_names,
                steps=5
            )
            st.cache_resource.clear()
        st.session_state["feedback_msg"] = ("no", "Thank you for your feedback! The model has self-tuned and learned in the background.")

    if st.session_state.get("feedback_msg"):
        kind, msg = st.session_state["feedback_msg"]
        if kind == "yes":
            st.success(msg)
        else:
            st.info(msg)

tab_diag, tab_metrics, tab_hitl = st.tabs([
    "🔬 Leaf Diagnosis & Self-Tuning",
    "📊 Viva Graphs & Model Metrics",
    "🧠 Self-Learning Audit Log"
])

with tab_diag:
    up_col, act_col = st.columns([1.25, 1], gap="large")

    with up_col:
        st.markdown("### 1. Upload Leaf Image (or Pick a Sample Below)")
        uploaded = st.file_uploader(
            "Select a leaf photo",
            type=["jpg", "jpeg", "png", "webp", "bmp", "jfif", "tiff", "gif"],
            label_visibility="collapsed"
        )
        if uploaded is not None:
            st.session_state["selected_sample"] = None

    active_pil = None
    active_sig = None

    if uploaded is not None:
        active_pil = Image.open(uploaded).convert("RGB")
        active_sig = f"upload_{uploaded.name}_{uploaded.size}"
    elif st.session_state.get("selected_sample") and os.path.exists(st.session_state["selected_sample"]):
        active_pil = Image.open(st.session_state["selected_sample"]).convert("RGB")
        active_sig = f"sample_{os.path.basename(st.session_state['selected_sample'])}"

    with act_col:
        st.markdown("### 2. Run AI Diagnosis")
        if active_pil is not None:
            prev_c, btn_c = st.columns([1, 1.2])
            prev_c.image(active_pil, caption="Selected Leaf Specimen", width="stretch")
            with btn_c:
                st.write("")
                st.write("")
                diagnose_clicked = st.button("🔬 Diagnose Leaf", type="primary", width="stretch")
        else:
            diagnose_clicked = False
            st.info("👈 Upload a leaf image or click any sample leaf below.")

    if os.path.exists(SAMPLES_DIR):
        sample_files = sorted([f for f in os.listdir(SAMPLES_DIR) if f.lower().endswith((".jpg", ".jpeg", ".png"))])
        if sample_files:
            st.markdown("#### 🍃 Quick-Test Built-in Leaf Samples")
            s_cols = st.columns(len(sample_files))
            for idx, sfile in enumerate(sample_files):
                spath = os.path.join(SAMPLES_DIR, sfile)
                clean_title = os.path.splitext(sfile)[0].replace("___", "\n").replace("_", " ")
                with s_cols[idx]:
                    st.image(spath, width="stretch")
                    if st.button(clean_title, key=f"samp_{idx}", width="stretch"):
                        st.session_state["selected_sample"] = spath
                        st.session_state["diagnosed_file"] = f"sample_{sfile}"
                        st.session_state.pop("cached_result", None)
                        st.session_state.pop("feedback_msg", None)
                        st.rerun()

    if active_pil is not None:
        if diagnose_clicked:
            st.session_state["diagnosed_file"] = active_sig
            st.session_state.pop("cached_result", None)
            st.session_state.pop("feedback_msg", None)

        if st.session_state.get("diagnosed_file") == active_sig:
            if "cached_result" not in st.session_state or st.session_state["cached_result"]["sig"] != active_sig:
                resized = active_pil.resize((224, 224))
                rgb_arr = np.array(resized, dtype=np.uint8)
                img_tensor = tf.convert_to_tensor(np.expand_dims(rgb_arr.astype(np.float32) / 255.0, axis=0))

                preds_t, heatmap_t = fast_predict_and_cam(img_tensor)
                preds = preds_t.numpy()
                top3_idx = np.argsort(preds)[::-1][:3]
                best_idx = int(top3_idx[0])
                best_class = class_names[best_idx]
                best_conf = float(preds[best_idx]) * 100.0

                is_plant, reject_reason = validate_plant_leaf(rgb_arr, best_conf)
                info = get_treatment_info(best_class)
                cv_out = analyze_leaf_cv(rgb_arr)
                gradcam_img = render_gradcam_overlay(rgb_arr, heatmap_t.numpy())

                st.session_state["cached_result"] = {
                    "sig": active_sig,
                    "is_plant": is_plant,
                    "reject_reason": reject_reason,
                    "rgb_arr": rgb_arr,
                    "preds": preds,
                    "top3_idx": top3_idx,
                    "best_class": best_class,
                    "best_conf": best_conf,
                    "info": info,
                    "cv_out": cv_out,
                    "gradcam_img": gradcam_img
                }

            res_data = st.session_state["cached_result"]
            if not res_data.get("is_plant", True):
                st.divider()
                st.error(f"🚫 **{res_data['reject_reason']}**")
                st.stop()

            rgb_arr = res_data["rgb_arr"]
            preds = res_data["preds"]
            top3_idx = res_data["top3_idx"]
            best_class = res_data["best_class"]
            best_conf = res_data["best_conf"]
            info = res_data["info"]
            cv_out = res_data["cv_out"]
            gradcam_img = res_data["gradcam_img"]

            st.divider()
            st.markdown("## 🩺 Diagnostic Result & Visual Explanation")

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("🌱 Plant Species", info["crop"])
            m2.metric("🦠 Detected Condition", info["disease"])
            m3.metric("🎯 Model Confidence", f"{best_conf:.2f}%")
            m4.metric("🍂 Infected Leaf Area", f"{cv_out['severity_pct']}%")

            if "healthy" in best_class.lower():
                st.success(f"**Healthy Specimen Confirmed:** {info['crop']} — {info['disease']} ({info['status']})")
            else:
                st.warning(f"**Disease Detected:** {info['crop']} — **{info['disease']}** | *{info['status']}*")

            st.markdown(f'<div class="green-card"><strong>💊 Recommended Agronomic Treatment:</strong><br>{info["action"]}</div>', unsafe_allow_html=True)

            left_prob, right_vis = st.columns([1, 1.8], gap="large")
            with left_prob:
                st.markdown("#### Top-3 Model Predictions")
                for rank, idx in enumerate(top3_idx, start=1):
                    label_clean = class_names[int(idx)].replace("___", " — ").replace("_", " ")
                    prob = float(preds[int(idx)])
                    st.write(f"**#{rank} {label_clean}** (`{prob*100:.2f}%`)")
                    st.progress(min(max(prob, 0.0), 1.0))

            with right_vis:
                st.markdown("#### Computer Vision & Grad-CAM XAI Breakdown")
                v1, v2, v3, v4 = st.columns(4)
                v1.image(rgb_arr, caption="1. Input (224×224)", width="stretch")
                v2.image(cv_out["hsv_vis"], caption="2. HSV Transform", width="stretch")
                v3.image(cv_out["lesion_overlay"], caption=f"3. Lesion Mask ({cv_out['severity_pct']}%)", width="stretch")
                v4.image(gradcam_img, caption="4. Grad-CAM Focus", width="stretch")

            render_feedback_fragment(active_pil, best_class, class_names[int(top3_idx[1])])

with tab_metrics:
    st.subheader("📊 Model Evaluation & Viva Presentation Graphs")
    st.markdown("Evaluated on the held-out **20% Stratified Validation/Test Split (10,876 unseen images)** across all 38 PlantVillage classes.")
    g1, g2 = st.columns(2)
    curves_path = os.path.join(ARTIFACTS_DIR, "training_curves.png")
    dist_path = os.path.join(ARTIFACTS_DIR, "class_distribution.png")
    cm_path = os.path.join(ARTIFACTS_DIR, "confusion_matrix.png")
    report_path = os.path.join(ARTIFACTS_DIR, "classification_report.txt")

    if os.path.exists(curves_path):
        g1.image(curves_path, caption="2-Phase MobileNetV2 Accuracy & Loss Curves", width="stretch")
    if os.path.exists(dist_path):
        g2.image(dist_path, caption="Cleaned Dataset Class Distribution (54,305 Images)", width="stretch")
    if os.path.exists(cm_path):
        st.image(cm_path, caption="38-Class Confusion Matrix (10,876 Unseen Test Images)", width="stretch")
    if os.path.exists(report_path):
        with st.expander("📄 Full 38-Class Classification Report (Precision, Recall, F1-Score)", expanded=True):
            with open(report_path, "r") as f:
                st.code(f.read(), language="text")

with tab_hitl:
    st.subheader("🧠 Human-in-the-Loop (HITL) Self-Learning History")
    if os.path.exists(LOG_PATH):
        df_log = pd.read_csv(LOG_PATH)
        st.metric("Total Self-Tuned Corrections", len(df_log))
        st.dataframe(df_log.iloc[::-1], width="stretch")
    else:
        st.info("No self-tuning corrections logged yet.")
