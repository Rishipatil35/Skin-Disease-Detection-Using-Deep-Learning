# Skin Lesion Screening — BTech Major Project

A research/educational binary skin-lesion screening prototype using HAM10000 and transfer learning.

## Important scope

This is **not a medical diagnostic system**. The output should be described as a suspicious-pattern screening result, not as a confirmed cancer diagnosis.

Academic binary mapping used in this implementation:

- Suspicious (`1`): `mel`, `bcc`, `akiec`
- Non-suspicious (`0`): `nv`, `bkl`, `df`, `vasc`

Discuss this mapping with your project guide before final submission.

## Project structure

```text
skin_cancer_screening/
├── api/main.py
├── data/
│   ├── HAM10000_images/
│   ├── HAM10000_metadata.csv
│   └── processed/
├── models/
├── outputs/
├── src/
│   ├── config.py
│   ├── data.py
│   ├── evaluate_thresholds.py
│   ├── models.py
│   ├── prepare_dataset.py
│   └── train.py
├── streamlit_app.py
└── requirements.txt
```

## 1. Add HAM10000

Place metadata here:

```text
data/HAM10000_metadata.csv
```

Place all HAM10000 `.jpg` images here:

```text
data/HAM10000_images/
```

If you downloaded the official dataset in two image folders, copy the images from both folders into `HAM10000_images`.

## 2. Create environment

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 3. Create train / validation / test split

```powershell
python -m src.prepare_dataset
```

This creates:

- `data/processed/train.csv` (~70%)
- `data/processed/val.csv` (~15%)
- `data/processed/test.csv` (~15%)

When `lesion_id` exists, the split is lesion-group-aware so images from the same lesion do not leak across train/validation/test sets.

## 4. Train the first model

Start with EfficientNetB0:

```powershell
python -m src.train --model efficientnetb0 --epochs 10 --fine-tune-epochs 5 --batch-size 8
```

For low-memory CPU training, use `--batch-size 4`.

Comparison models:

```powershell
python -m src.train --model efficientnetv2b0 --epochs 10 --fine-tune-epochs 5 --batch-size 8
python -m src.train --model mobilenetv3large --epochs 10 --fine-tune-epochs 5 --batch-size 8
```

Do not claim an accuracy until training and the independent test evaluation are complete.

## 5. Check decision thresholds

```powershell
python -m src.evaluate_thresholds --model efficientnetb0
```

For a screening project, pay close attention to sensitivity/recall of the suspicious class, while also reporting specificity, precision, F1, ROC-AUC, and the confusion matrix.

## 6. Start backend

```powershell
uvicorn api.main:app --reload
```

Health check:

```text
http://127.0.0.1:8000/health
```

FastAPI docs:

```text
http://127.0.0.1:8000/docs
```

## 7. Start Streamlit frontend

Open another terminal in the project folder:

```powershell
.venv\Scripts\Activate.ps1
streamlit run streamlit_app.py
```

The Streamlit app sends the uploaded image to the FastAPI `/predict` endpoint.

## Recommended experiment plan

Train and compare exactly three architectures:

1. EfficientNetB0 — primary/deployment candidate
2. EfficientNetV2B0 — stronger comparison model
3. MobileNetV3Large — lightweight comparison

Pick the final deployed model using held-out test performance, emphasizing sensitivity, specificity, F1, ROC-AUC, and practical inference cost rather than accuracy alone.
