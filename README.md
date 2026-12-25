# SignSpeak-Lite

Recognizing 20 everyday American Sign Language (ASL) words from a normal webcam.
Machine Learning course project, Team 6 (CADT / IDT).

- **Task:** multi-class classification. Input: hand, shoulder and face landmarks from one short clip. Output: one of 20 words.
- **Data:** Kaggle *Google - Isolated Sign Language Recognition* (`asl-signs`), 20-word subset: 7,674 clips from 21 signers, [hosted on Hugging Face](https://huggingface.co/datasets/vrithea/signspeak-lite)
- **Models:** logistic regression (baseline), SVM with RBF kernel, artificial neural network (ANN)
- **Evaluation:** accuracy, macro precision, recall and F1, and confusion matrix on 4 signers the models never trained on
- **Demo:** a web app that recognizes a sign from the webcam or a video

**Words:** hello, bye, please, thank you, yes, no, where, who, drink, food, hungry, sick, mom, dad, happy, sad, like, now, later, tomorrow

## Results

| Model | Main settings | CV accuracy | Test accuracy | Macro precision | Macro recall | Macro F1 |
|---|---|---|---|---|---|---|
| Logistic regression | C = 0.1 | 80.6% | 84.45% | 0.8605 | 0.8454 | 0.8489 |
| SVM (RBF) | C = 10, gamma = 0.0003 | 78.7% | 84.30% | 0.8628 | 0.8420 | 0.8461 |
| **ANN** | 1,120 → 128 → 64 → 20 | **82.6%** | **85.21%** | **0.8759** | **0.8494** | **0.8552** |

Precision, recall and F1 are measured on the test set.

- CV is the mean of 5 folds, split by signer, on the 17 training signers (5,837 clips). The test set is 4 other signers (1,325 clips).
- Always guessing one word would give about 5%.
- The ANN scored highest in both cross-validation and the test, but the test gap is under one point, so the three models perform about the same.
- Accuracy depends a lot on the person: the ANN gets about 94% on three test signers and 49% on the fourth.

## Repository structure

```
notebooks/
  00_kaggle_extract.ipynb       make the 20-word subset (runs on Kaggle)
  01_eda.ipynb                  explore the data
  02_preprocess_check.ipynb     check each preprocessing step
  03_logistic_regression.ipynb  baseline model
  04_svm.ipynb                  SVM: tuning and test
  05_ann.ipynb                  ANN: cross-validation, training, test, comparison
  test.ipynb                    draw the 86 landmarks of one frame
src/                            shared code: settings, download, data loading, preprocessing, plots
train_svm.py                    train the SVM file used by the web demo
models/                         trained models
data/raw/                       dataset from Hugging Face (not in git, see "Dataset")
data/processed/                 preprocessed clips (not in git, made by src/preprocess.py)
reports/figures/                plots saved by the notebooks (not in git)
ssl-web/api/                    prediction API (FastAPI)
ssl-web/web/                    web app (Vue)
```

## Setup

You need [Python](https://www.python.org/) 3.12 or newer. For the web app you also need [Node.js](https://nodejs.org/) 22.18 or newer (24.12 or newer for version 24).

Run all commands in this README from the repository folder.

```bash
git clone https://github.com/JamJam126/signspeak-lite.git
cd signspeak-lite
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
```

## Dataset

The data is not in this repository because it is large. Download it from [Hugging Face](https://huggingface.co/datasets/vrithea/signspeak-lite) (about 178 MB, no account needed):

```bash
python -m src.download_data
```

This puts two files in `data/raw/`:

| File | Content |
|---|---|
| `islr_subset.npz` | Array `landmarks` with shape `(total_frames, 86, 3)`: all clips stacked, x/y/z of 86 MediaPipe points per frame |
| `islr_subset_meta.csv` | One row per clip: sign, signer, number of frames, and where the clip starts in `landmarks` |

The 86 points are left hand (21), right hand (21), pose (33) and face (11). A hand that was not detected is `NaN`. The dataset contains landmarks, not videos. `src/data.py` has the functions for loading the data and reading one clip.

**Manual download:** if the script doesn't work, download both files from the [Files tab](https://huggingface.co/datasets/vrithea/signspeak-lite/tree/main) and put them in `data/raw/`.

**From the original source:** join the [Kaggle competition](https://www.kaggle.com/competitions/asl-signs) and run `notebooks/00_kaggle_extract.ipynb` on Kaggle with the `asl-signs` data added. We only selected 20 words and fewer landmarks from the original data.

## Run the project

**1. Preprocess the clips** (writes `data/processed/`):

```bash
python -m src.preprocess
```

This keeps the signing hand, nose, shoulders and 11 face points, fills missing frames by linear interpolation, centers and scales by the shoulders, mirrors left-handed clips, and resamples every clip to 16 frames. It keeps 7,162 clips, each with 16 × 35 × 2 = 1,120 numbers.

**2. Run the notebooks** in order, 01 to 05 (skip 00, the download replaces it):

```bash
jupyter notebook notebooks
```

Notebooks 03, 04 and 05 train the models and save them in `models/`, replacing the included ones. The SVM tuning in notebook 04 takes several minutes.

**3. Train the SVM for the demo.** Do this after notebook 04, which saves an SVM without the word probabilities that the demo needs:

```bash
python train_svm.py
```

The random seed is fixed (42), so the signer split is always the same. ANN results can change slightly between computers and TensorFlow versions.

## Trained models

The trained models are included, so you can run the demo without the dataset. Only the landmark preview of example signs needs the preprocessed clips.

| File                              | Model                                           |
| --------------------------------- | ----------------------------------------------- |
| `models/logreg.joblib`          | Logistic regression, with its scaler            |
| `models/svm.joblib`             | SVM, with its scaler (made by `train_svm.py`) |
| `models/ann_landmark_mlp.keras` | ANN                                             |
| `models/ann_scaler.pkl`         | Scaler for the ANN                              |
| `models/ann_classes.json`       | Order of the 20 words for the ANN               |

Keep `scikit-learn==1.8.0`: the `.joblib` and `.pkl` files were saved with this version.

## Run the web demo

**1. Start the API** (terminal 1, with the virtual environment active):

```bash
python -m uvicorn main:app --app-dir ssl-web/api
```

Open http://localhost:8000/health to check that all three models are ready.

**2. Start the web app** (terminal 2):

```bash
cd ssl-web/web
npm ci
npm run dev
```

**3.** Open http://localhost:5173, allow the camera, select **Capture sign** and perform one word for about two seconds. You can also upload a short video.

More details: [API](ssl-web/api/README.md), [web app and test videos](ssl-web/web/README.md).

## References

1. A. Chow et al. (2023). [Google - Isolated Sign Language Recognition](https://www.kaggle.com/competitions/asl-signs). Kaggle.
2. C. Lugaresi et al. (2019). [MediaPipe: A Framework for Building Perception Pipelines](https://arxiv.org/abs/1906.08172).
3. F. Pedregosa et al. (2011). [Scikit-learn: Machine Learning in Python](https://jmlr.org/papers/v12/pedregosa11a.html). JMLR 12.
4. F. Chollet et al. (2015). [Keras](https://keras.io).

The example videos in `ssl-web/web/public/examples/` come from [PopSign ASL v1.0](https://signdata.cc.gatech.edu/view/datasets/popsign_v1_0/) (CC BY 4.0).
