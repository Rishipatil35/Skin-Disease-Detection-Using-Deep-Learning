import pandas as pd
import matplotlib.pyplot as plt

results = [
    {
        "Model": "EfficientNetB0",
        "Accuracy": 0.7718,
        "Precision": 0.4794,
        "Sensitivity": 0.8428,
        "Specificity": 0.7526,
        "F1": 0.6112,
        "ROC_AUC": 0.8889,
        "Parameters_M": 5.3
    },
    {
        "Model": "EfficientNetV2B0",
        "Accuracy": 0.7523,
        "Precision": 0.4547,
        "Sensitivity": 0.8208,
        "Specificity": 0.7338,
        "F1": 0.5852,
        "ROC_AUC": 0.8684,
        "Parameters_M": 5.9
    },
    {
        "Model": "MobileNetV3Large",
        "Accuracy": 0.7771,
        "Precision": 0.4862,
        "Sensitivity": 0.8302,
        "Specificity": 0.7628,
        "F1": 0.6132,
        "ROC_AUC": 0.8915,
        "Parameters_M": 3.0
    }
]

df = pd.DataFrame(results)

print("\nFINAL MODEL COMPARISON")
print(df.to_string(index=False))

df.to_csv(
    "outputs/model_comparison.csv",
    index=False
)

metrics = [
    "Accuracy",
    "Sensitivity",
    "Specificity",
    "F1",
    "ROC_AUC"
]

ax = df.set_index("Model")[metrics].plot(
    kind="bar",
    figsize=(11, 6)
)

plt.title("Skin Lesion Screening Model Comparison")
plt.ylabel("Score")
plt.ylim(0, 1)
plt.xticks(rotation=0)
plt.legend(loc="lower right")
plt.tight_layout()

plt.savefig(
    "outputs/model_comparison.png",
    dpi=300
)

print("\n✅ Saved:")
print("outputs/model_comparison.csv")
print("outputs/model_comparison.png")