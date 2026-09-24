import pandas as pd

df = pd.read_csv("data/processed/test.csv")

print("\nSUSPICIOUS SAMPLES")
print(
    df[df["label"] == 1][
        ["image_id", "dx", "image_path"]
    ].head(3)
)

print("\nNON-SUSPICIOUS SAMPLES")
print(
    df[df["label"] == 0][
        ["image_id", "dx", "image_path"]
    ].head(3)
)