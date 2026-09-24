import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.utils.class_weight import compute_class_weight

from src.config import BATCH_SIZE, MODEL_DIR, OUTPUT_DIR, PROCESSED_DIR, SEED
from src.data import make_dataset
from src.models import build_model, compile_model


def class_weights(labels):
    classes = np.array([0, 1])
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=labels)
    return {0: float(weights[0]), 1: float(weights[1])}


def callbacks(model_name):
    return [
        tf.keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=4, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2, min_lr=1e-7),
        tf.keras.callbacks.ModelCheckpoint(
            MODEL_DIR / f"{model_name}.keras", monitor="val_auc", mode="max", save_best_only=True
        ),
    ]


def evaluate(model, test_ds, test_df, threshold=0.5):
    probs = model.predict(test_ds, verbose=1).reshape(-1)
    y_true = test_df["label"].to_numpy(dtype=int)
    y_pred = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = tn / max(tn + fp, 1)
    metrics = {
        "threshold": threshold,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "sensitivity_recall": recall_score(y_true, y_pred, zero_division=0),
        "specificity": specificity,
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, probs),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["efficientnetb0", "efficientnetv2b0", "mobilenetv3large"], default="efficientnetb0")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--fine-tune-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(SEED)
    train_df = pd.read_csv(PROCESSED_DIR / "train.csv")
    val_df = pd.read_csv(PROCESSED_DIR / "val.csv")
    test_df = pd.read_csv(PROCESSED_DIR / "test.csv")

    train_ds = make_dataset(train_df, args.batch_size, training=True)
    val_ds = make_dataset(val_df, args.batch_size)
    test_ds = make_dataset(test_df, args.batch_size)

    model, backbone = build_model(args.model, augment=True)
    compile_model(model, 1e-3)
    cw = class_weights(train_df["label"].to_numpy())
    print("Class weights:", cw)

    print("Stage 1: training classifier head")
    model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, class_weight=cw, callbacks=callbacks(args.model))

    print("Stage 2: fine-tuning top backbone layers")
    backbone.trainable = True
    freeze_until = int(len(backbone.layers) * 0.75)
    for layer in backbone.layers[:freeze_until]:
        layer.trainable = False
    for layer in backbone.layers[freeze_until:]:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False

    compile_model(model, 1e-5)
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.fine_tune_epochs,
        class_weight=cw,
        callbacks=callbacks(args.model),
    )

    model.save(MODEL_DIR / f"{args.model}.keras")
    results = evaluate(model, test_ds, test_df)
    metrics_path = OUTPUT_DIR / f"{args.model}_metrics.json"
    metrics_path.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
    print(f"Saved model: {MODEL_DIR / f'{args.model}.keras'}")
    print(f"Saved metrics: {metrics_path}")


if __name__ == "__main__":
    main()
