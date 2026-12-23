# 🔬 Skin Lesion Screening with Deep Learning

An educational app that screens dermoscopic skin-lesion images for suspicious patterns. It uses **TensorFlow**, **FastAPI** and **Streamlit**.

![Streamlit screening screen](docs/screenshots/streamlit-screening.png)

> **Research prototype only.** The output is not a medical diagnosis and should not be used to make medical decisions.

## How it works

1. Upload a dermoscopic JPG or PNG.
2. The API sends the image to the MobileNetV3Large model.
3. The app shows the screening result, model score and decision cutoff.

The score is not a calibrated cancer probability. The app does not automatically detect non-skin images.

## Model results

The selected model uses a cutoff of **0.35**. The reported test set contains **1,494 images**.

| Metric | Result |
| --- | --- |
| Accuracy | 79.38% |
| Sensitivity | 80.19% |
| Specificity | 79.17% |
| F1 score | 0.6235 |
| ROC-AUC | 0.8926 |

The model missed 63 of 318 suspicious cases and flagged 245 benign cases in this test set. The test set was examined in earlier experiments. External clinical validation has not been performed.

[Full results and limitations](docs/results/Results.md)

## Run locally

Use **Python 3.11**. The trained model is not included in Git. Before running predictions, place the selected checkpoint at `models/mobilenetv3large_auc_schedule.keras`. See the training section below if you need to train it.

**1. Install dependencies**

From the project folder on Windows

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
~~~

On macOS or Linux, use `python3 -m venv .venv` and replace `.\.venv\Scripts\python.exe` with `./.venv/bin/python` in the commands below.

**2. Start the API**

~~~powershell
.\.venv\Scripts\python.exe -m uvicorn api.main:app --reload
~~~

**3. Start Streamlit in a second terminal**

~~~powershell
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
~~~

Open [http://localhost:8501](http://localhost:8501), upload an image and select **Analyze image**.

## Training and data

<details>
<summary>Show training steps</summary>

The project uses the [HAM10000 dataset](https://doi.org/10.7910/DVN/DBW86T). Place `HAM10000_metadata.csv` in `data/` and the JPG images from both image folders in `data/HAM10000_images/`. The dataset is not included in Git.

For a new dataset setup, create the splits

~~~powershell
.\.venv\Scripts\python.exe -m src.prepare_dataset
~~~

Keep the existing `data/processed/` splits unchanged when reproducing the saved experiments.

Train the MobileNet run

~~~powershell
.\.venv\Scripts\python.exe -m src.train --model mobilenetv3large --run-name mobilenetv3large_30epochs --epochs 30 --fine-tune-epochs 30 --batch-size 8 --patience 7
~~~

Then run the selected fine-tuning experiment using that run's head checkpoint

~~~powershell
.\.venv\Scripts\python.exe -m src.finetune_auc_schedule
~~~

Use a new `--run-name` when repeating training. Choose models and cutoffs using validation data.

</details>

## Project files

- `streamlit_app.py` — web interface
- `api/` — FastAPI prediction service
- `src/` — data preparation and training
- `outputs/` — saved metrics and training history
- `docs/results/` — report and figures
