import streamlit as st
import requests
from PIL import Image

API_URL = "http://127.0.0.1:8000"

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

                        suspicious = score >= threshold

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

comparison_data = {
    "Model": [
        "EfficientNetB0",
        "EfficientNetV2B0",
        "MobileNetV3Large"
    ],
    "Accuracy": [
        "77.18%",
        "75.23%",
        "77.71%"
    ],
    "Sensitivity": [
        "84.28%",
        "82.08%",
        "83.02%"
    ],
    "Specificity": [
        "75.26%",
        "73.38%",
        "76.28%"
    ],
    "F1 Score": [
        "61.12%",
        "58.52%",
        "61.32%"
    ],
    "ROC-AUC": [
        "88.89%",
        "86.84%",
        "89.15%"
    ]
}

st.dataframe(
    comparison_data,
    use_container_width=True,
    hide_index=True
)

st.caption(
    "MobileNetV3Large was selected for deployment because it achieved "
    "the best overall ROC-AUC, accuracy, specificity, and F1 score "
    "while remaining lightweight."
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