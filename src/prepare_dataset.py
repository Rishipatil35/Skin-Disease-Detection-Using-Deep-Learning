from pathlib import Path
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from src.config import IMAGE_DIR, METADATA_PATH, PROCESSED_DIR, SEED, SUSPICIOUS_DX


def locate_image(image_id: str) -> str | None:
    for ext in (".jpg", ".jpeg", ".png"):
        path = IMAGE_DIR / f"{image_id}{ext}"
        if path.exists():
            return str(path.resolve())
    return None


def stratified_split(df: pd.DataFrame):
    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        random_state=SEED,
        stratify=df["label"],
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=SEED,
        stratify=temp_df["label"],
    )
    return train_df, val_df, test_df


def group_aware_split(df: pd.DataFrame):
    outer = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=SEED)
    train_idx, temp_idx = next(outer.split(df, groups=df["lesion_id"]))
    train_df = df.iloc[train_idx].copy()
    temp_df = df.iloc[temp_idx].copy()

    inner = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=SEED)
    val_idx, test_idx = next(inner.split(temp_df, groups=temp_df["lesion_id"]))
    val_df = temp_df.iloc[val_idx].copy()
    test_df = temp_df.iloc[test_idx].copy()
    return train_df, val_df, test_df


def report_split(name: str, frame: pd.DataFrame):
    suspicious = int(frame["label"].sum())
    total = len(frame)
    print(f"{name:>5}: {total:5d} images | suspicious={suspicious:4d} | non-suspicious={total-suspicious:4d}")


def main():
    if not METADATA_PATH.exists():
        raise FileNotFoundError(f"Metadata not found: {METADATA_PATH}")

    df = pd.read_csv(METADATA_PATH)
    required = {"image_id", "dx"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Metadata is missing columns: {sorted(missing)}")

    df["image_path"] = df["image_id"].astype(str).map(locate_image)
    missing_images = df["image_path"].isna().sum()
    if missing_images:
        print(f"Warning: {missing_images} metadata rows have no matching image and will be removed.")
        df = df.dropna(subset=["image_path"]).copy()

    df["label"] = df["dx"].isin(SUSPICIOUS_DX).astype("int32")

    if "lesion_id" in df.columns and df["lesion_id"].notna().all():
        print("Using lesion-level group-aware split to reduce train/test leakage.")
        train_df, val_df, test_df = group_aware_split(df)
    else:
        print("lesion_id unavailable; using image-level stratified split.")
        train_df, val_df, test_df = stratified_split(df)

    # Ensure no lesion overlap where lesion IDs exist.
    if "lesion_id" in df.columns:
        a, b, c = set(train_df["lesion_id"]), set(val_df["lesion_id"]), set(test_df["lesion_id"])
        assert not (a & b or a & c or b & c), "Lesion leakage detected between splits."

    for name, frame in (("train", train_df), ("val", val_df), ("test", test_df)):
        out = PROCESSED_DIR / f"{name}.csv"
        frame.to_csv(out, index=False)
        report_split(name, frame)
        print(f"Saved: {out}")


if __name__ == "__main__":
    main()
