import os
import json
from pathlib import Path
import streamlit as st
import requests
from PIL import Image

API_URL = os.environ.get("SKIN_API_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="Skin Lesion Screening",
    page_icon="🔬",
    layout="wide"
)

# -----------------------------
# Header
# -----------------------------

st.title("🔬 Skin Cancer Detection Using Deep Learning")

st.caption(
       "AI-based analysis of dermoscopic skin lesion images using "
       "MobileNetV3Large trained on the HAM10000 dataset."
)
st.warning(
      "⚠️ This system is intended for research and educational screening only. "
      "It does not provide a medical diagnosis."
)

st.divider()

# -----------------------------
# Main layout
# -----------------------------

left_col, right_col = st.columns([1, 1])

with left_col:

    st.subheader("Upload Lesion Image")

    st.info(
       "📷 Please upload only a dermoscopic skin lesion image. "
       "Images of objects, animals, scenery, or other non-skin content are not supported."
    )

    uploaded_file = st.file_uploader(
        "Choose a dermoscopic image",
        type=["jpg", "jpeg", "png"]
    )
    if uploaded_file is not None:

        image = Image.open(uploaded_file)

        st.image(
            image,
            caption="Uploaded Image",
            use_container_width=True
        )

with right_col:

    st.subheader("Screening Result")

    if uploaded_file is None:

        st.info(
            "Upload a skin lesion image to begin analysis."
        )

    else:

        if st.button(
            "Analyze Image",
            type="primary",
            use_container_width=True
        ):

            with st.spinner("Analyzing image..."):

                try:

                    files = {
                        "file": (
                            uploaded_file.name,
                            uploaded_file.getvalue(),
                            uploaded_file.type
                        )
                    }

                    response = requests.post(
                        f"{API_URL}/predict",
                        files=files,
                        timeout=60
                    )

                    if response.status_code != 200:

                        st.error(
                            f"API Error: {response.text}"
                        )

                    else:

                        result = response.json()

                        score = float(result["risk_score"])
                        percentage = float(
                            result["risk_percentage"]
                        )
                        threshold = float(
                            result["threshold"]
                        )

                        suspicious = result.get("suspicious", score >= threshold)

                        # -----------------------------
                        # Result card
                        # -----------------------------

                        if suspicious:

                            st.error(
                                f"### ⚠️ {result['classification']}"
                            )

                        else:

                            st.success(
                                f"### ✅ {result['classification']}"
                            )

                        # -----------------------------
                        # Metrics
                        # -----------------------------

                        metric_col1, metric_col2 = st.columns(2)

                        metric_col1.metric(
                            "AI Risk Score",
                            f"{percentage:.2f}%"
                        )

                        metric_col2.metric(
                            "Decision Threshold",
                            f"{threshold * 100:.0f}%"
                        )

                        st.progress(
                            min(max(score, 0.0), 1.0)
                        )

                        # -----------------------------
                        # Risk interpretation
                        # -----------------------------

                        if percentage < 20:

                            st.write(
                                "**Risk Level:** Low model score"
                            )

                        elif percentage < 35:

                            st.write(
                                "**Risk Level:** Moderate model score"
                            )

                        else:

                            st.write(
                                "**Risk Level:** Higher model score"
                            )

                        st.divider()

                        # -----------------------------
                        # Recommendation
                        # -----------------------------

                        st.subheader("Recommendation")

                        st.info(
                            result["recommendation"]
                        )

                        # -----------------------------
                        # Technical details
                        # -----------------------------

                        with st.expander(
                            "Technical Details"
                        ):

                            st.write(
                                "**Model:**",
                                result["model"]
                            )

                            st.write(
                                "**Risk Score:**",
                                round(score, 4)
                            )

                            st.write(
                                "**Threshold:**",
                                threshold
                            )

                            st.write(
                                "**Input Size:** 224 × 224"
                            )

                            st.write(
                                "**Dataset:** HAM10000"
                            )

                            st.write(
                                "**Task:** Binary skin lesion screening"
                            )

                except requests.exceptions.ConnectionError:

                    st.error(
                        "Cannot connect to the FastAPI backend. "
                        "Make sure the API is running on port 8000."
                    )

                except Exception as e:

                    st.error(
                        f"Unexpected error: {e}"
                    )

# -----------------------------
# Model comparison
# -----------------------------

st.divider()

st.subheader("Model Comparison")

results_dir = Path(__file__).resolve().parent / "outputs"
comparison_rows = []
for run, label in [
    ("mobilenetv3large_auc_schedule", "MobileNetV3Large (selected)"),
    ("mobilenetv3large_30epochs", "MobileNetV3Large (new training)"),
    ("densenet121", "DenseNet121"),
]:
    metrics_path = results_dir / f"{run}_metrics.json"
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text())
        comparison_rows.append({
            "Model": label,
            "Cutoff": metrics["threshold"],
            "Accuracy": f"{metrics['accuracy']:.2%}",
            "Sensitivity": f"{metrics['sensitivity_recall']:.2%}",
            "Specificity": f"{metrics['specificity']:.2%}",
            "F1 Score": f"{metrics['f1']:.3f}",
            "ROC-AUC": f"{metrics['roc_auc']:.3f}",
        })
if comparison_rows:
    st.dataframe(comparison_rows, use_container_width=True, hide_index=True)
else:
    st.info("Saved model evaluation results are not available.")
st.caption(
    "The selected MobileNetV3Large uses cutoff 0.35. All rows show saved test "
    "results at their stated cutoffs; accuracy and recall across different "
    "cutoffs are not a like-for-like comparison."
)
validation_path = results_dir / "mobilenetv3large_auc_schedule_validation.json"
if validation_path.exists():
    selected = json.loads(validation_path.read_text())["metrics_by_threshold"]["0.35"]
    st.caption(
        f"Selected model at cutoff 0.35 on validation data: accuracy "
        f"{selected['accuracy']:.2%}, sensitivity {selected['sensitivity_recall']:.2%}, "
        f"specificity {selected['specificity']:.2%}."
    )

# -----------------------------
# Disclaimer
# -----------------------------

st.divider()

st.warning(
    "Medical Disclaimer: This application is a research prototype. "
    "Its predictions must not be used as a substitute for diagnosis, "
    "medical advice, or professional dermatological evaluation."
)