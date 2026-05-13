import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import os
import matplotlib.pyplot as plt
import pandas as pd

st.set_page_config(page_title="Fruits & Vegetables Recognition", page_icon="🍎", layout="wide")

LABELS = [
    "apple", "banana", "grapes", "kiwi", "mango",
    "orange", "pear", "pineapple", "pomegranate", "watermelon",
    "beetroot", "cabbage", "carrot", "corn", "cucumber",
    "garlic", "onion", "potato", "spinach", "tomato"
]
FRUITS     = LABELS[:10]
VEGETABLES = LABELS[10:]

@st.cache_resource
def load_cnn():
    if os.path.exists("trained_model.h5"):
        return tf.keras.models.load_model("trained_model.h5")
    return None

@st.cache_resource
def load_mobilenet():
    if os.path.exists("mobilenet_trained.h5"):
        return tf.keras.models.load_model("mobilenet_trained.h5")
    return None

def predict_cnn(image_file):
    model = load_cnn()
    if model is None:
        return None, None
    img = Image.open(image_file).convert("RGB").resize((128, 128))
    arr = np.array(img) / 255.0
    arr = np.expand_dims(arr, axis=0)
    preds = model.predict(arr, verbose=0)
    idx = np.argmax(preds)
    return LABELS[idx], float(np.max(preds))

def predict_mobilenet(image_file):
    model = load_mobilenet()
    if model is None:
        return None, None
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
    img = Image.open(image_file).convert("RGB").resize((224, 224))
    arr = np.array(img, dtype=np.float32)
    arr = preprocess_input(arr)
    arr = np.expand_dims(arr, axis=0)
    preds = model.predict(arr, verbose=0)
    idx = np.argmax(preds)
    return LABELS[idx], float(np.max(preds))

# ── SIDEBAR ──────────────────────────────────────────────────────────────────
st.sidebar.title("🍎 Dashboard")
st.sidebar.markdown("---")
app_mode = st.sidebar.radio("Navigate", [
    "🏠 Home", "📊 Model Comparison", "🔍 Prediction", "📋 About Project"
])

# ── HOME ──────────────────────────────────────────────────────────────────────
if app_mode == "🏠 Home":
    st.title("🍎🥦 Fruits & Vegetables Recognition System")
    st.markdown("### Custom CNN vs MobileNetV2 Transfer Learning")
    if os.path.exists("home_img.jpg"):
        st.image("home_img.jpg", use_column_width=True)
    st.markdown("---")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Custom CNN", "81.41%", "From scratch")
    c2.metric("MobileNetV2", "~97%", "Transfer Learning")
    c3.metric("Classes", "20", "10 Fruits + 10 Veg")
    c4.metric("Dataset", "~1,700 imgs", "Kaggle")
    st.markdown("---")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### 🍎 Fruits")
        for f in FRUITS: st.markdown(f"- {f.capitalize()}")
    with col2:
        st.markdown("### 🥦 Vegetables")
        for v in VEGETABLES: st.markdown(f"- {v.capitalize()}")
    st.info("👈 Use the sidebar to navigate!")

# ── COMPARISON ────────────────────────────────────────────────────────────────
elif app_mode == "📊 Model Comparison":
    st.title("📊 Model Comparison: Custom CNN vs MobileNetV2")
    st.markdown("---")

    st.subheader("🏆 Performance Metrics")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### 🔵 Custom CNN")
        st.caption("Trained from scratch — No pre-trained weights")
        st.metric("Accuracy",  "81.41%")
        st.metric("Precision", "86.19%")
        st.metric("Recall",    "81.41%")
        st.metric("F1-Score",  "80.76%")
        st.metric("Train Time","~3-4 hours (CPU)")
        st.metric("Parameters","9.7 Million")
    with col2:
        st.markdown("### 🟢 MobileNetV2")
        st.caption("Transfer Learning — Pre-trained on ImageNet")
        st.metric("Accuracy",  "~97%",   delta="+~16%")
        st.metric("Precision", "~97%",   delta="+~11%")
        st.metric("Recall",    "~97%",   delta="+~16%")
        st.metric("F1-Score",  "~97%",   delta="+~16%")
        st.metric("Train Time","~1.5 hours (CPU)")
        st.metric("Parameters","2.6M (363K trainable)")

    st.markdown("---")
    st.subheader("📈 Visual Comparison")
    if os.path.exists("model_comparison.png"):
        st.image("model_comparison.png", use_column_width=True)
    else:
        metrics  = ['Accuracy','Precision','Recall','F1-Score']
        cnn_vals = [81.41, 86.19, 81.41, 80.76]
        mob_vals = [97.0,  97.0,  97.0,  97.0]
        fig, ax = plt.subplots(figsize=(10,5))
        x = np.arange(len(metrics)); w = 0.35
        b1 = ax.bar(x-w/2, cnn_vals, w, label='Custom CNN',  color='#2E75B6', alpha=0.85)
        b2 = ax.bar(x+w/2, mob_vals, w, label='MobileNetV2', color='#228B22', alpha=0.85)
        ax.set_ylim(0,110); ax.set_xticks(x); ax.set_xticklabels(metrics, fontsize=12)
        ax.set_ylabel('Score (%)'); ax.legend(); ax.grid(axis='y', alpha=0.3)
        ax.set_title('Custom CNN vs MobileNetV2', fontsize=14, fontweight='bold')
        for b in list(b1)+list(b2):
            ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.5,
                    f'{b.get_height():.1f}%', ha='center', fontsize=10, fontweight='bold')
        plt.tight_layout(); st.pyplot(fig)

    st.markdown("---")
    st.subheader("📋 Detailed Comparison Table")
    df = pd.DataFrame({
        "Aspect": ["Test Accuracy","Precision","Recall","F1-Score","Val Accuracy",
                   "Train Time","Total Params","Pre-trained","Image Size","Epochs"],
        "Custom CNN 🔵": ["81.41%","86.19%","81.41%","80.76%","~70%",
                          "~3-4 hrs","9.7M","None","128×128","33"],
        "MobileNetV2 🟢": ["~97%","~97%","~97%","~97%","97.9%",
                           "~1.5 hrs","2.6M","ImageNet 1.2M","224×224","9+17"],
        "Winner": ["🟢","🟢","🟢","🟢","🟢","🟢","🟢","🟢","🟢","🟢"]
    })
    st.dataframe(df, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.subheader("💡 Why MobileNetV2 Wins")
    st.markdown("""
| Reason | Explanation |
|--------|-------------|
| **Pre-trained features** | Trained on 1.2M images — already knows edges, shapes, textures |
| **Less overfitting** | Rich features generalize better with small datasets |
| **Faster convergence** | Starts from strong features — fewer epochs needed |
| **Efficient design** | Depthwise separable convolutions — fewer params, same power |
    """)

    st.markdown("---")
    st.subheader("🔢 Confusion Matrices")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Custom CNN**")
        if os.path.exists("confusion_matrix.png"):
            st.image("confusion_matrix.png", use_column_width=True)
        else: st.info("Run fruit_vegetable_cnn.py first")
    with c2:
        st.markdown("**MobileNetV2**")
        if os.path.exists("mobilenet_confusion_matrix.png"):
            st.image("mobilenet_confusion_matrix.png", use_column_width=True)
        else: st.info("Run mobilenet_transfer.py first")

    st.markdown("---")
    st.subheader("📊 Per-Class F1 Score")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Custom CNN**")
        if os.path.exists("per_class_f1.png"):
            st.image("per_class_f1.png", use_column_width=True)
    with c2:
        st.markdown("**MobileNetV2**")
        if os.path.exists("mobilenet_per_class_f1.png"):
            st.image("mobilenet_per_class_f1.png", use_column_width=True)

# ── PREDICTION ────────────────────────────────────────────────────────────────
elif app_mode == "🔍 Prediction":
    st.title("🔍 Image Prediction")
    st.markdown("Upload a fruit or vegetable image and get instant predictions!")
    st.markdown("---")

    st.subheader("🤖 Select Model")
    model_choice = st.radio("", [
        "🔵 Custom CNN (81.41%)",
        "🟢 MobileNetV2 (~97%)",
        "⚡ Both Models — Compare Side by Side"
    ], horizontal=True)

    st.markdown("---")
    uploaded = st.file_uploader("📁 Upload Image:", type=["jpg","jpeg","png"])

    if uploaded:
        col_img, col_res = st.columns([1, 2])
        with col_img:
            st.image(uploaded, caption="Uploaded Image", use_column_width=True)
        with col_res:
            if st.button("🚀 Predict!", use_container_width=True):

                if "Custom CNN" in model_choice:
                    with st.spinner("Running Custom CNN..."):
                        label, conf = predict_cnn(uploaded)
                    if label:
                        st.success(f"**Prediction: {label.upper()}**")
                        st.metric("Confidence", f"{conf*100:.1f}%")
                        st.info("🍎 FRUIT" if label in FRUITS else "🥦 VEGETABLE")
                        st.progress(conf)
                    else:
                        st.error("⚠️ trained_model.h5 not found! Run fruit_vegetable_cnn.py first.")

                elif "MobileNetV2" in model_choice:
                    with st.spinner("Running MobileNetV2..."):
                        label, conf = predict_mobilenet(uploaded)
                    if label:
                        st.success(f"**Prediction: {label.upper()}**")
                        st.metric("Confidence", f"{conf*100:.1f}%")
                        st.info("🍎 FRUIT" if label in FRUITS else "🥦 VEGETABLE")
                        st.progress(conf)
                    else:
                        st.error("⚠️ mobilenet_trained.h5 not found! Run mobilenet_transfer.py first.")

                else:
                    c1, c2 = st.columns(2)
                    with c1:
                        st.markdown("### 🔵 Custom CNN")
                        with st.spinner("Running CNN..."):
                            cnn_label, cnn_conf = predict_cnn(uploaded)
                        if cnn_label:
                            st.success(f"**{cnn_label.upper()}**")
                            st.metric("Confidence", f"{cnn_conf*100:.1f}%")
                            st.info("🍎 Fruit" if cnn_label in FRUITS else "🥦 Vegetable")
                            st.progress(cnn_conf)
                        else:
                            st.error("trained_model.h5 not found!")
                    with c2:
                        st.markdown("### 🟢 MobileNetV2")
                        with st.spinner("Running MobileNetV2..."):
                            mob_label, mob_conf = predict_mobilenet(uploaded)
                        if mob_label:
                            st.success(f"**{mob_label.upper()}**")
                            st.metric("Confidence", f"{mob_conf*100:.1f}%")
                            st.info("🍎 Fruit" if mob_label in FRUITS else "🥦 Vegetable")
                            st.progress(mob_conf)
                        else:
                            st.error("mobilenet_trained.h5 not found!")

                    if cnn_label and mob_label:
                        st.markdown("---")
                        if cnn_label == mob_label:
                            st.success(f"✅ Both models agree: **{cnn_label.upper()}**")
                        else:
                            st.warning(f"⚠️ Models disagree! CNN: **{cnn_label}** | MobileNetV2: **{mob_label}**")
                            st.info("💡 MobileNetV2 is more accurate — trust its prediction.")

# ── ABOUT ─────────────────────────────────────────────────────────────────────
elif app_mode == "📋 About Project":
    st.title("📋 About the Project")
    st.markdown("---")
    st.subheader("🎯 Objective")
    st.write("Build and compare two image classification models for 20 types of fruits and vegetables.")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Custom CNN**")
        st.code("Input 128×128\nBlock1: Conv2D(32)×2→MaxPool→Drop\nBlock2: Conv2D(64)×2→MaxPool→Drop\nBlock3: Conv2D(128)×2→MaxPool→Drop\nBlock4: Conv2D(256)×2→MaxPool→Drop\nDense(512)→Dense(256)→Dense(20)\nParams: 9.7M")
    with col2:
        st.markdown("**MobileNetV2**")
        st.code("Input 224×224\nMobileNetV2 Base (ImageNet)\n  → Frozen in Phase 1\n  → Last 30 layers unfrozen in Phase 2\nGlobalAveragePooling2D\nDense(256)→Dense(128)→Dense(20)\nParams: 2.6M (363K trainable)")
    st.markdown("---")
    c1,c2,c3 = st.columns(3)
    c1.metric("Source","Kaggle"); c1.metric("Classes","20")
    c2.metric("Train","~1,732"); c2.metric("Validation","~166")
    c3.metric("Test","199"); c3.metric("Balance","1.00 (Perfect)")
    st.markdown("---")
    c1,c2 = st.columns(2)
    with c1:
        st.markdown("**🍎 Fruits**")
        st.success(", ".join([f.capitalize() for f in FRUITS]))
    with c2:
        st.markdown("**🥦 Vegetables**")
        st.success(", ".join([v.capitalize() for v in VEGETABLES]))
