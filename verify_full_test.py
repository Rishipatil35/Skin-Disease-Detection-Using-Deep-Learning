import pandas as pd
import numpy as np
import tensorflow as tf

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from src.config import MODEL_DIR, PROCESSED_DIR, BATCH_SIZE
from src.data import make_dataset

THRESHOLD = 0.35

test_df = pd.read_csv(PROCESSED_DIR / "test.csv")
test_ds = make_dataset(test_df, BATCH_SIZE)

model = tf.keras.models.load_model(
    MODEL_DIR / "mobilenetv3large.keras",
    compile=False
)

probs = model.predict(test_ds, verbose=1).reshape(-1)

y_true = test_df["label"].to_numpy(dtype=int)
y_pred = (probs >= THRESHOLD).astype(int)

tn, fp, fn, tp = confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1]
).ravel()

accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred, zero_division=0)
sensitivity = recall_score(y_true, y_pred, zero_division=0)
specificity = tn / (tn + fp)
f1 = f1_score(y_true, y_pred, zero_division=0)
auc = roc_auc_score(y_true, probs)

print("\nFULL LOCAL TEST RESULTS")
print("-----------------------")
print("Threshold:", THRESHOLD)
print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Sensitivity:", round(sensitivity, 4))
print("Specificity:", round(specificity, 4))
print("F1:", round(f1, 4))
print("ROC-AUC:", round(auc, 4))

print()
print("TN:", tn)
print("FP:", fp)
print("FN:", fn)
print("TP:", tp)