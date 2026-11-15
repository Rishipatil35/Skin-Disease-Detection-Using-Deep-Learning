# Skin Disease Detection Using Deep Learning

An educational dermoscopic skin-lesion screening application using TensorFlow,
FastAPI and Streamlit. Predictions are suspicious/non-suspicious screening outputs,
not medical diagnoses.

## Selected model
- Checkpoint: `models/mobilenetv3large_auc_schedule.keras`
- Decision cutoff: **0.35**
- Input: 224 x 224 RGB dermoscopic images
- Test set: 1,494 images; accuracy **79.38%**, sensitivity **80.19%**,
  specificity **79.17%**, F1 **0.6235**, ROC-AUC **0.8926**
- The previous 82.66% accuracy belongs to a different MobileNet run at cutoff 0.50.

[Detailed results and limitations](docs/results/Results.md)

![Selected model confusion matrix](docs/results/confusion_matrix.png)

## Setup on Windows
Use Python 3.11. From this project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The trained `.keras` checkpoints and HAM10000 images are excluded from Git.
For inference, place the selected checkpoint at the path above; a fresh clone
cannot make predictions without it. Do not use another architecture under that name.

Start the backend:

```powershell
.\.venv\Scripts\python.exe -m uvicorn api.main:app --reload
```

In a second terminal, start the interface:

```powershell
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

Open http://localhost:8501. Backend health: http://127.0.0.1:8000/health.
Upload a dermoscopic JPG or PNG, then select **Analyze Image**. The result shows
the category, model score and decision cutoff. Scores are not calibrated cancer
probabilities. Non-skin images are unsupported and are not automatically detected.

## Data and training
Place `HAM10000_metadata.csv` in `data/` and JPG images in
`data/HAM10000_images/`. If the dataset arrives in two image folders, place images
from both into this directory. Create splits only for a new dataset setup:

```powershell
.\.venv\Scripts\python.exe -m src.prepare_dataset
```

For existing experiments, keep `data/processed/train.csv`, `val.csv` and `test.csv`
unchanged. An audit of the current splits found 7,002 / 1,519 / 1,494 images and
no shared image IDs or lesion IDs between splits.

Binary mapping: suspicious = `mel`, `bcc`, `akiec`; non-suspicious = `nv`, `bkl`,
`df`, `vasc`. Discuss this academic mapping with your project guide.

The initial models use ImageNet weights and learn from HAM10000. A classifier-head
stage is followed by fine-tuning with batch normalization frozen. Class weighting
and image augmentation are enabled.

```powershell
.\.venv\Scripts\python.exe -m src.train --model mobilenetv3large --run-name mobilenetv3large_30epochs --epochs 30 --fine-tune-epochs 30 --batch-size 8 --patience 7
```

The selected schedule experiment requires the head checkpoint from that run:

```powershell
.\.venv\Scripts\python.exe -m src.finetune_auc_schedule
```

It restores 35% dropout, monitors validation AUC for learning-rate reduction and
early stopping, and uses a 0.001 minimum improvement. It ran 14 fine-tuning epochs.
Existing run outputs are protected; use a new `--run-name` when repeating an
experiment. The schedule experiment evaluates validation data only. Choose the
candidate and cutoff using validation data before reporting its test performance.

A 50% dropout experiment performed worse overall on validation data and was not
selected. DenseNet121 was also evaluated. Saved comparisons retain their cutoffs.

## Rebuild report figures

```powershell
.\.venv\Scripts\python.exe compare_models.py
```

This reads saved metrics and writes the comparison CSV, chart, confusion matrix,
training curves and report to `docs/results/`. Legacy manually entered scores are
excluded. The test set has been examined for earlier experiments, so these results
are not an untouched external validation. Further tuning should use validation
or new data, not these test scores.

## Repository contents
- `api/main.py`: selected checkpoint, upload endpoint and cutoff.
- `streamlit_app.py`: image-upload interface and saved results.
- `src/`: dataset preparation, model definitions, training and experiments.
- `outputs/`: selected aggregate metrics and training history; raw data ignored.
- `docs/results/`: reproducible report and figures.

## Limitations
This is a research prototype for dermoscopic images, not an assessment of ordinary
phone photos or all skin diseases. The selected test evaluation missed 63 of 318
suspicious cases and flagged 245 benign cases. External clinical validation has
not been performed. Do not use the app to make medical decisions.
