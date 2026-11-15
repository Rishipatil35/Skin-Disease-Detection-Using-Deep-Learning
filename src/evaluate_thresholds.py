import argparse
import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

from src.config import MODEL_DIR, PROCESSED_DIR, BATCH_SIZE
from src.data import make_dataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="efficientnetb0")
    args = parser.parse_args()

    val_df = pd.read_csv(PROCESSED_DIR / "val.csv")
    val_ds = make_dataset(val_df, BATCH_SIZE)
    model = tf.keras.models.load_model(MODEL_DIR / f"{args.model}.keras")
    probs = model.predict(val_ds, verbose=0).reshape(-1)
    y = val_df["label"].to_numpy(dtype=int)

    rows = []
    for threshold in np.arange(0.10, 0.91, 0.05):
        pred = (probs >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        rows.append({
            "threshold": round(float(threshold), 2),
            "sensitivity": recall_score(y, pred, zero_division=0),
            "specificity": tn / max(tn + fp, 1),
            "precision": precision_score(y, pred, zero_division=0),
            "f1": f1_score(y, pred, zero_division=0),
        })

    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    out.to_csv(f"outputs/{args.model}_validation_thresholds.csv", index=False)


if __name__ == "__main__":
    main()
