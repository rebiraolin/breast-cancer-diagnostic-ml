# ============================================================
# Breast Cancer Diagnostic System — Streamlit Dashboard
# ============================================================
# Phase 4: Interactive ML-powered diagnostic tool
# Uses 4 trained models to predict Malignant vs Benign tumors
# ============================================================

import os
import numpy as np
import joblib
import streamlit as st
from sklearn.datasets import load_breast_cancer

# ────────────────────────────────────────────────────────────
# SECTION 1 — Page Setup
# ────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Breast Cancer Diagnostic System",
    page_icon="🎗️",
    layout="wide",
)

# Custom CSS for a cleaner look
st.markdown("""
<style>
    /* Header styling */
    .main-header {
        text-align: center;
        padding: 1rem 0 0.5rem 0;
    }
    .main-header h1 {
        color: #2c3e50;
        font-size: 2.2rem;
        margin-bottom: 0.3rem;
    }
    .main-header p {
        color: #636e72;
        font-size: 1.05rem;
        max-width: 700px;
        margin: 0 auto;
        line-height: 1.6;
    }
    /* Divider */
    .divider {
        border-top: 2px solid #dfe6e9;
        margin: 1.5rem 0;
    }
    /* Disclaimer */
    .disclaimer {
        text-align: center;
        color: #b2bec3;
        font-size: 0.85rem;
        padding: 2rem 0 1rem 0;
        border-top: 1px solid #dfe6e9;
        margin-top: 3rem;
    }
    /* Model card styling */
    .model-card {
        background: #f8f9fa;
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
        border: 1px solid #e9ecef;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown("""
<div class="main-header">
    <h1>🎗️ Breast Cancer Diagnostic System</h1>
    <p>
        This diagnostic tool uses Machine Learning to predict whether 
        a tumor is <strong>Malignant</strong> or <strong>Benign</strong> 
        based on clinical features. Built using the Wisconsin Breast 
        Cancer Dataset.
    </p>
</div>
<div class="divider"></div>
""", unsafe_allow_html=True)

# ────────────────────────────────────────────────────────────
# SECTION 2 — Sidebar (User Inputs)
# ────────────────────────────────────────────────────────────

st.sidebar.title("🔬 Patient Feature Input")
st.sidebar.markdown(
    "Adjust the sliders to match the patient's clinical measurements."
)
st.sidebar.markdown("---")

# Define the 10 input features with their slider ranges
# Each tuple: (display_name, feature_index_in_30_cols, min, max, default, format)
SLIDER_CONFIG = [
    ("Mean Radius",            0,   6.0,    28.0,    14.0,   "%.1f"),
    ("Mean Texture",           1,   9.0,    40.0,    19.0,   "%.1f"),
    ("Mean Perimeter",         2,  40.0,   190.0,    92.0,   "%.1f"),
    ("Mean Area",              3, 140.0,  2500.0,   655.0,   "%.0f"),
    ("Mean Smoothness",        4,   0.05,    0.16,    0.096, "%.4f"),
    ("Worst Radius",          20,   7.0,    36.0,    16.0,   "%.1f"),
    ("Worst Texture",         21,  12.0,    50.0,    25.0,   "%.1f"),
    ("Worst Perimeter",       22,  50.0,   250.0,   107.0,   "%.1f"),
    ("Worst Area",            23, 185.0,  4250.0,   880.0,   "%.0f"),
    ("Worst Concave Points",  27,   0.0,     0.30,    0.114, "%.4f"),
]

# Collect slider values
slider_values = {}
for name, idx, min_val, max_val, default, fmt in SLIDER_CONFIG:
    slider_values[idx] = st.sidebar.slider(
        name,
        min_value=min_val,
        max_value=max_val,
        value=default,
        format=fmt,
    )

st.sidebar.markdown("---")
st.sidebar.info(
    "💡 **Tip:** These 10 features are the most diagnostically "
    "significant. The remaining 20 features are filled with "
    "population mean values."
)

# ────────────────────────────────────────────────────────────
# SECTION 3 — Prediction Engine
# ────────────────────────────────────────────────────────────

# Resolve paths relative to this script
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")


@st.cache_resource
def load_models():
    """Load scaler and all 6 trained models from disk (cached)."""
    scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))
    model_dict = {
        "Logistic Regression": joblib.load(
            os.path.join(MODELS_DIR, "logistic_regression.pkl")
        ),
        "Naive Bayes": joblib.load(
            os.path.join(MODELS_DIR, "naive_bayes.pkl")
        ),
        "SVM (RBF)": joblib.load(
            os.path.join(MODELS_DIR, "svm.pkl")
        ),
        "Neural Network (MLP)": joblib.load(
            os.path.join(MODELS_DIR, "neural_network.pkl")
        ),
        "Decision Tree": joblib.load(
            os.path.join(MODELS_DIR, "decision_tree.pkl")
        ),
        "Random Forest": joblib.load(
            os.path.join(MODELS_DIR, "random_forest.pkl")
        ),
    }
    return scaler, model_dict


@st.cache_data
def get_feature_means():
    """Get the mean of each feature from the original dataset."""
    cancer = load_breast_cancer()
    return cancer.data.mean(axis=0)  # shape: (30,)


# Load everything
scaler, models = load_models()
feature_means = get_feature_means()

# Build the full 30-feature input vector:
# Start with dataset means, then overwrite the 10 slider positions
input_array = feature_means.copy()
for idx, value in slider_values.items():
    input_array[idx] = value

# Reshape to (1, 30) and scale
input_scaled = scaler.transform(input_array.reshape(1, -1))

# ────────────────────────────────────────────────────────────
# SECTION 4 — Results Display
# ────────────────────────────────────────────────────────────

st.subheader("📋 Model Predictions")

# Model icons for visual variety
model_icons = {
    "Logistic Regression": "📐",
    "Naive Bayes": "🎲",
    "SVM (RBF)": "🧠",
    "Neural Network (MLP)": "⚡",
    "Decision Tree": "🌲",
    "Random Forest": "🌳",
}

# Display models in 2 rows of 3
model_items = list(models.items())
predictions = {}  # store predictions for consensus

for row_start in range(0, len(model_items), 3):
    row_models = model_items[row_start:row_start + 3]
    cols = st.columns(len(row_models))

    for col, (name, model) in zip(cols, row_models):
        with col:
            # Predict
            pred = model.predict(input_scaled)[0]
            predictions[name] = pred

            # Get confidence
            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(input_scaled)[0]
                confidence = proba[pred] * 100
            elif hasattr(model, "decision_function"):
                # SVM: convert decision function to pseudo-confidence
                decision = model.decision_function(input_scaled)[0]
                # Sigmoid approximation for interpretability
                confidence = 1 / (1 + np.exp(-abs(decision))) * 100
            else:
                confidence = 0.0

            # Display
            label = "BENIGN 🟢" if pred == 1 else "MALIGNANT 🔴"
            icon = model_icons.get(name, "🤖")

            st.markdown(f"### {icon} {name}")

            if pred == 1:
                st.success(f"**{label}**")
            else:
                st.error(f"**{label}**")

            st.metric(
                label="Confidence",
                value=f"{confidence:.1f}%",
            )

# ── Consensus Verdict ──
st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
st.subheader("🏛️ Consensus Verdict")

total_models = len(predictions)
pred_values = list(predictions.values())
malignant_count = pred_values.count(0)
benign_count = pred_values.count(1)

if malignant_count >= 4:
    st.error(
        f"🔴 **MALIGNANT** — {malignant_count}/{total_models} models agree this tumor "
        f"is likely **malignant**. Immediate further clinical evaluation "
        f"is strongly recommended."
    )
elif benign_count >= 4:
    st.success(
        f"🟢 **BENIGN** — {benign_count}/{total_models} models agree this tumor "
        f"is likely **benign**. Routine follow-up is recommended."
    )
else:
    st.warning(
        f"⚠️ **INCONCLUSIVE** — Models are split ({malignant_count} vs {benign_count}). "
        "The results are not decisive. Additional clinical testing and specialist "
        "consultation are strongly recommended."
    )

# Show vote breakdown
vote_col1, vote_col2 = st.columns(2)
with vote_col1:
    st.metric("Malignant Votes", f"{malignant_count} / {total_models}")
with vote_col2:
    st.metric("Benign Votes", f"{benign_count} / {total_models}")

# ────────────────────────────────────────────────────────────
# SECTION 5 — Disclaimer
# ────────────────────────────────────────────────────────────

st.markdown("""
<div class="disclaimer">
    ⚠️ <strong>Disclaimer:</strong> This tool is for educational purposes 
    only and is not a substitute for professional medical diagnosis. 
    Always consult a qualified healthcare provider for medical decisions.
</div>
""", unsafe_allow_html=True)
