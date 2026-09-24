import pandas as pd
import requests
from pathlib import Path

API_URL = "http://127.0.0.1:8000/predict"

df = pd.read_csv("data/processed/test.csv")

samples = pd.concat([
    df[df["label"] == 1].head(10),
    df[df["label"] == 0].head(10)
])

print("\nTesting 20 images through FastAPI...\n")

for _, row in samples.iterrows():

    image_path = Path(row["image_path"])

    with open(image_path, "rb") as f:
        response = requests.post(
            API_URL,
            files={"file": (image_path.name, f, "image/jpeg")}
        )

    result = response.json()

    score = result["risk_percentage"]

    predicted = 1 if result["risk_score"] >= 0.35 else 0
    actual = int(row["label"])

    status = "✅" if predicted == actual else "❌"

    print(
        f"{status} "
        f"{row['image_id']} | "
        f"dx={row['dx']} | "
        f"actual={actual} | "
        f"predicted={predicted} | "
        f"risk={score:.2f}%"
    )