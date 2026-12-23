# Skin Lesion Screening with Deep Learning

An educational project that explores how a deep learning model can flag suspicious patterns in dermoscopic skin-lesion images. The demo uses TensorFlow, FastAPI and Streamlit.

**Research prototype only.** The output is not a medical diagnosis. It cannot assess ordinary phone photos or all skin diseases, and it should not be used to make medical decisions.

## How it works

1. Upload a dermoscopic JPG or PNG in the Streamlit demo.
2. FastAPI sends the image to the selected MobileNetV3Large model.
3. The demo shows a screening category, model score and decision cutoff.

The score is not a calibrated cancer probability. The app does not automatically detect non-skin images.

## Selected model and results

The selected checkpoint is `models/mobilenetv3large_auc_schedule.keras`. It uses 224 × 224 RGB images and a cutoff of **0.35**.

The reported test set contains 1,494 images.

| Metric | Result |
| --- | --- |
| Accuracy | 79.38% |
| Sensitivity | 80.19% |
| Specificity | 79.17% |
| F1 | 0.6235 |
| ROC-AUC | 0.8926 |

The model missed 63 of 318 suspicious cases and flagged 245 benign cases in this test set. External clinical validation has not been performed. The test set was examined in earlier experiments, so it is not an untouched external validation set.

The earlier 82.66% accuracy was from a different MobileNet run at cutoff 0.50.

[Detailed results and limitations](docs/results/Results.md)

![Selected model confusion matrix](docs/results/confusion_matrix.png)

## Run the demo

Use Python 3.11. The trained checkpoint and HAM10000 images are not included in Git. For predictions, place the selected checkpoint at `models/mobilenetv3large_auc_schedule.keras`. If you do not have the checkpoint, follow the training steps below. A fresh clone cannot make predictions without it.

### Windows

From the project folder, create the environment and install the dependencies.

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
~~~

Start the API in one terminal.

~~~powershell
.\.venv\Scripts\python.exe -m uvicorn api.main:app --reload
~~~

Start the interface in a second terminal.

~~~powershell
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
~~~

Open [http://localhost:8501](http://localhost:8501) and select **Analyze Image** after uploading a dermoscopic image. The [API health page](http://127.0.0.1:8000/health) is available while the backend is running.

### macOS or Linux

Create and activate the environment, then install the dependencies.

~~~bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
~~~

Run `python -m uvicorn api.main:app --reload` in one terminal and `python -m streamlit run streamlit_app.py` in another with the environment activated.

## Data and training

On macOS or Linux, activate the environment and use `python` in place of the Windows Python path in the commands below.

The project uses the [HAM10000 dataset](https://doi.org/10.7910/DVN/DBW86T). Review its terms before using the data. Place `HAM10000_metadata.csv` in `data/` and the JPG files from both image folders in `data/HAM10000_images/`.

Create splits only for a new dataset setup.

~~~powershell
.\.venv\Scripts\python.exe -m src.prepare_dataset
~~~

For existing experiments, keep `data/processed/train.csv`, `val.csv` and `test.csv` unchanged. The previous audit found 7,002 training, 1,519 validation and 1,494 test images, with no shared image or lesion IDs across splits.

The project groups `mel`, `bcc` and `akiec` as suspicious and `nv`, `bkl`, `df` and `vasc` as non-suspicious for this academic experiment. Discuss this mapping with your project guide.

The training process starts with ImageNet weights, trains a classifier head and then fine-tunes the model with batch normalization frozen. Class weighting and image augmentation are enabled.

To reproduce the MobileNet head run on Windows.

~~~powershell
.\.venv\Scripts\python.exe -m src.train --model mobilenetv3large --run-name mobilenetv3large_30epochs --epochs 30 --fine-tune-epochs 30 --batch-size 8 --patience 7
~~~

The selected schedule experiment needs that run's head checkpoint.

~~~powershell
.\.venv\Scripts\python.exe -m src.finetune_auc_schedule
~~~

This experiment uses 35% dropout and monitors validation AUC for learning-rate changes and early stopping, with a minimum improvement of 0.001. The selected run used 14 fine-tuning epochs. Use a new `--run-name` when repeating an experiment because existing outputs are protected.

Choose the model and cutoff using validation data. The schedule experiment evaluates validation data only. A 50% dropout run was not selected, and DenseNet121 was also evaluated. Saved comparisons retain their cutoffs.

## Rebuild the report

~~~powershell
.\.venv\Scripts\python.exe compare_models.py
~~~

This reads saved metrics and writes the comparison CSV, charts, confusion matrix, training curves and report to `docs/results/`. Legacy manually entered scores are excluded. Use validation or new data for further tuning.

## Repository guide

- `api/main.py` serves predictions using the selected checkpoint and cutoff.
- `streamlit_app.py` provides the upload interface and displays saved results.
- `src/` contains dataset preparation, model definitions and training experiments.
- `outputs/` contains saved metrics and training history.
- `docs/results/` contains the report and figures.
