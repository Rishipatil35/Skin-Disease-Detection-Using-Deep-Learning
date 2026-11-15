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


def callbacks(model_name, stage, patience, previous_best=None):
    return [
        tf.keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=patience, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2, min_lr=1e-7),
        tf.keras.callbacks.ModelCheckpoint(
            MODEL_DIR / f"{model_name}_{stage}.keras", monitor="val_auc", mode="max", save_best_only=True,
            initial_value_threshold=previous_best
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
    parser.add_argument("--model", choices=["efficientnetb0", "efficientnetv2b0", "mobilenetv3large", "densenet121"], default="efficientnetb0")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--fine-tune-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--resume-head", action="store_true",
                        help="Continue from the best head checkpoint; epochs are additional, callback counters restart.")
    parser.add_argument("--run-name", help="Separate output name; keeps existing models intact.")
    args = parser.parse_args()
    run_name = args.run_name or args.model
    import re
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_name):
        parser.error("Run name may contain only letters, numbers, underscores and hyphens.")
    if min(args.epochs, args.fine_tune_epochs, args.batch_size, args.patience) < 1:
        parser.error("Epochs, batch size and patience must be positive.")
    if (MODEL_DIR / f"{run_name}.keras").exists():
        parser.error("A saved model already exists. Back it up or rename it before retraining.")

    if not args.resume_head and any((MODEL_DIR / f"{run_name}_{stage}.keras").exists() for stage in ("head", "fine")):
        parser.error("Checkpoints already exist for this run. Choose another --run-name or resume.")

    tf.keras.utils.set_random_seed(SEED)
    train_df = pd.read_csv(PROCESSED_DIR / "train.csv")
    val_df = pd.read_csv(PROCESSED_DIR / "val.csv")
    test_df = pd.read_csv(PROCESSED_DIR / "test.csv")

    train_ds = make_dataset(train_df, args.batch_size, training=True)
    val_ds = make_dataset(val_df, args.batch_size)
    test_ds = make_dataset(test_df, args.batch_size)

    previous_head_auc = None
    if args.resume_head:
        checkpoint = MODEL_DIR / f"{run_name}_head.keras"
        if not checkpoint.exists():
            parser.error(f"Checkpoint not found: {checkpoint}")
        # Preserve the original recovery point before continuing training.
        import shutil
        from datetime import datetime
        backup = checkpoint.with_name(f"{run_name}_head_backup_{datetime.now():%Y%m%d_%H%M%S}.keras")
        shutil.copy2(checkpoint, backup)
        model = tf.keras.models.load_model(checkpoint)
        previous_head_auc = float(model.evaluate(val_ds, return_dict=True, verbose=0)["auc"])
        print(f"Resumed head checkpoint; validation AUC: {previous_head_auc:.4f}")
        print("Epoch count below is additional; early-stopping and LR-reduction counters restart.")
    else:
        model, backbone = build_model(args.model, augment=True)
        compile_model(model, 1e-3)
    cw = class_weights(train_df["label"].to_numpy())
    print("Class weights:", cw)

    print("Stage 1: training classifier head")
    head_history = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, class_weight=cw, callbacks=callbacks(run_name, "head", args.patience, previous_head_auc))

    # Reload the best checkpoint, including the pre-interruption candidate.
    model = tf.keras.models.load_model(MODEL_DIR / f"{run_name}_head.keras")
    backbones = [layer for layer in model.layers
                 if isinstance(layer, tf.keras.Model) and layer.name != "augmentation"]
    if len(backbones) != 1:
        raise ValueError("Expected one backbone model in the checkpoint")
    backbone = backbones[0]
    print("Stage 2: fine-tuning top backbone layers")
    backbone.trainable = True
    freeze_until = int(len(backbone.layers) * 0.75)
    for layer in backbone.layers[:freeze_until]:
        layer.trainable = False
    for layer in backbone.layers[freeze_until:]:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False

    compile_model(model, 1e-5)
    fine_history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.fine_tune_epochs,
        class_weight=cw,
        callbacks=callbacks(run_name, "fine", args.patience),
    )

    # Choose the stage using validation AUC only, before test evaluation.
    head_auc = max(head_history.history["val_auc"] + ([previous_head_auc] if previous_head_auc is not None else []))
    fine_auc = max(fine_history.history["val_auc"])
    best_stage = "fine" if fine_auc > head_auc else "head"
    model = tf.keras.models.load_model(MODEL_DIR / f"{run_name}_{best_stage}.keras")
    history = {"head": head_history.history, "fine": fine_history.history,
               "selected_stage": best_stage, "arguments": vars(args)}
    (OUTPUT_DIR / f"{run_name}_history.json").write_text(json.dumps(history, indent=2))
    print(f"Selected {best_stage} stage using validation AUC")
    model.save(MODEL_DIR / f"{run_name}.keras")
    results = evaluate(model, test_ds, test_df)
    metrics_path = OUTPUT_DIR / f"{run_name}_metrics.json"
    metrics_path.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
    print(f"Saved model: {MODEL_DIR / f'{run_name}.keras'}")
    print(f"Saved metrics: {metrics_path}")


if __name__ == "__main__":
    main()
