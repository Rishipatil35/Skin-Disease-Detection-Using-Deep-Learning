from pathlib import Path

import tensorflow as tf
from fastapi import FastAPI, UploadFile, File, HTTPException

app = FastAPI(
    title="Skin Lesion Screening API",
    description="Research/educational skin lesion screening system",
    version="1.0"
)

# -------------------------------------------------
# Configuration
# -------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT_DIR / "models" / "mobilenetv3large_auc_schedule.keras"

IMG_SIZE = (224, 224)

# Threshold selected using validation set
THRESHOLD = 0.35
MODEL_RUN = "mobilenetv3large_auc_schedule"


# -------------------------------------------------
# Load model
# -------------------------------------------------

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found at: {MODEL_PATH}"
    )

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

print(f"MobileNetV3Large model loaded: {MODEL_RUN}")
print("Threshold:", THRESHOLD)


# -------------------------------------------------
# Image preprocessing
# -------------------------------------------------

def prepare_image(image_bytes):
    # Decode image using TensorFlow
    image = tf.io.decode_image(
        image_bytes,
        channels=3,
        expand_animations=False
    )

    # Same resize approach used during training
    image = tf.image.resize(
        image,
        IMG_SIZE
    )

    image = tf.cast(image, tf.float32)

    # Add batch dimension: (224, 224, 3) -> (1, 224, 224, 3)
    image = tf.expand_dims(image, axis=0)

    return image

# -------------------------------------------------
# Routes
# -------------------------------------------------

@app.get("/")
def root():
    return {
        "message": "Skin Lesion Screening API is running",
        "model": "MobileNetV3Large",
        "model_run": MODEL_RUN,
        "threshold": THRESHOLD
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": True,
        "model": "MobileNetV3Large",
        "model_run": MODEL_RUN,
        "threshold": THRESHOLD
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    if file.content_type not in [
        "image/jpeg",
        "image/jpg",
        "image/png"
    ]:
        raise HTTPException(
            status_code=400,
            detail="Please upload a JPG, JPEG, or PNG image."
        )

    try:
        image_bytes = await file.read()

        image = prepare_image(image_bytes)

        # Probability of suspicious class
        probability = float(
            model.predict(image, verbose=0)[0][0]
        )

        suspicious = probability >= THRESHOLD

        if suspicious:
            classification = "Cancerous / Precancerous Suspicious Pattern"

            recommendation = (
              "The model detected features associated with a cancerous or "
              "precancerous suspicious pattern. Please consult a qualified "
              "dermatologist for professional evaluation."
            )

        else:
            classification = "Likely Benign Pattern"
            recommendation = (
                 "The model detected a likely benign pattern. If the lesion changes, "
                 "causes concern, or symptoms persist, consult a qualified dermatologist."
            )

        return {
            "classification": classification,
            "suspicious": suspicious,
            "risk_score": round(probability, 4),
            "risk_percentage": round(probability * 100, 2),
            "threshold": THRESHOLD,
            "model": "MobileNetV3Large",
            "model_run": MODEL_RUN,
            "recommendation": recommendation,
            "disclaimer": (
                "This system is intended for research and educational "
                "screening purposes only. It is not a medical diagnosis "
                "and does not replace evaluation by a healthcare professional."
            )
        }

    except (tf.errors.InvalidArgumentError, ValueError) as e:
        raise HTTPException(status_code=400, detail="Please upload a valid JPG or PNG image.") from e
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail="Prediction failed. Please try another image."
        )
