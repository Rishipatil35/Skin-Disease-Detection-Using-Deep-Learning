import json
import os
from io import BytesIO
from pathlib import Path

import requests
import streamlit as st
from PIL import Image


API_URL = os.environ.get("SKIN_API_URL", "http://127.0.0.1:8000")
RESULTS_DIR = Path(__file__).resolve().parent / "outputs"

st.set_page_config(
    page_title="Skin Lesion Screening",
    page_icon="🔬",
    layout="wide",
)


def clear_screening_result():
    st.session_state.pop("screening_result", None)


def analyze_image(uploaded_file):
    files = {
        "file": (
            uploaded_file.name,
            uploaded_file.getvalue(),
            uploaded_file.type,
        )
    }
    response = requests.post(f"{API_URL}/predict", files=files, timeout=60)
    response.raise_for_status()
    result = response.json()
    score = float(result["risk_score"])
    threshold = float(result["threshold"])
    return {
        "score": score,
        "threshold": threshold,
        "suspicious": result.get("suspicious", score >= threshold),
        "model": result.get("model", "MobileNetV3Large"),
    }


st.title("🔬 Skin Lesion Screening")
st.caption("Deep learning demo using MobileNetV3Large and the HAM10000 dataset.")
st.warning(
    "For research and education only. This tool does not provide a medical diagnosis."
)

upload_col, result_col = st.columns([1, 1.2], gap="large")

with upload_col:
    with st.container(border=True):
        st.subheader("1. Upload an image")
        st.caption("Choose a dermoscopic skin-lesion image in JPG or PNG format.")
        uploaded_file = st.file_uploader(
            "Choose an image",
            type=["jpg", "jpeg", "png"],
            key="lesion_upload",
            on_change=clear_screening_result,
        )

        if uploaded_file is not None:
            try:
                # Resize only the preview. The API receives the original image.
                with Image.open(BytesIO(uploaded_file.getvalue())) as image:
                    preview = image.copy()
                preview.thumbnail((240, 170))
                st.image(preview, caption="Image preview", width=preview.width)
            except (OSError, ValueError):
                st.error("This file could not be opened as an image. Please choose another.")
                uploaded_file = None
                clear_screening_result()

        if uploaded_file is not None:
            if st.button("Analyze image", type="primary"):
                clear_screening_result()
                with st.spinner("Analyzing image..."):
                    try:
                        st.session_state["screening_result"] = analyze_image(uploaded_file)
                    except requests.exceptions.Timeout:
                        st.error("The analysis took too long. Please try again.")
                    except requests.exceptions.ConnectionError:
                        st.error("Cannot connect to the API. Make sure FastAPI is running.")
                    except requests.exceptions.HTTPError:
                        st.error("The API could not process this image. Check the API and try again.")
                    except (requests.exceptions.RequestException, KeyError, TypeError, ValueError):
                        st.error("The API response could not be read. Please try again.")

with result_col:
    with st.container(border=True):
        st.subheader("2. Screening result")
        result = st.session_state.get("screening_result")

        if result is None:
            st.info("Upload an image and select Analyze image to see the result.")
        else:
            if result["suspicious"]:
                st.warning("Suspicious pattern flagged")
            else:
                st.info("No suspicious pattern flagged")

            score_col, cutoff_col = st.columns(2)
            score_col.metric("Model score", f"{result['score']:.2%}")
            cutoff_col.metric("Decision cutoff", f"{result['threshold']:.0%}")
            st.caption(
                "The score is a model output, not a calibrated probability of cancer. "
                "A result cannot rule out disease."
            )

            st.markdown("**Next steps**")
            st.write("Consult a qualified healthcare professional about any lesion that concerns you.")

            with st.expander("Technical details"):
                st.write("**Model:**", result["model"])
                st.write("**Input size:** 224 × 224")
                st.write("**Dataset:** HAM10000")
                st.write("**Task:** Binary skin-lesion screening")


st.divider()

with st.expander("Model comparison"):
    st.caption("Saved test results at each model's stated cutoff.")
    comparison_rows = []
    for run, label in [
        ("mobilenetv3large_auc_schedule", "MobileNetV3Large (selected)"),
        ("mobilenetv3large_30epochs", "MobileNetV3Large (30 epochs)"),
        ("densenet121", "DenseNet121"),
    ]:
        metrics_path = RESULTS_DIR / f"{run}_metrics.json"
        if metrics_path.exists():
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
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
        st.dataframe(comparison_rows, hide_index=True)
        st.caption(
            "Results at different cutoffs are not directly comparable. "
            "The selected model uses a cutoff of 0.35."
        )
    else:
        st.info("Saved model evaluation results are not available.")

    validation_path = RESULTS_DIR / "mobilenetv3large_auc_schedule_validation.json"
    if validation_path.exists():
        selected = json.loads(validation_path.read_text(encoding="utf-8"))["metrics_by_threshold"]["0.35"]
        st.caption(
            f"Selected model on validation data at cutoff 0.35: "
            f"accuracy {selected['accuracy']:.2%}, "
            f"sensitivity {selected['sensitivity_recall']:.2%}, "
            f"specificity {selected['specificity']:.2%}."
        )

st.caption("Research prototype. Predictions should not be used as medical advice.")
