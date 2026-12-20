# SignSpeak-Lite

Recognizing everyday sign-language words from a normal webcam.
Machine Learning course project, Team 6 (CADT / IDT).

- **Task:** multi-class classification, hand landmarks from one short clip -> one of 20 words
- **Data:** Kaggle *Google Isolated Sign Language Recognition* (`asl-signs`), 20-word subset
- **Models:** logistic regression, k-NN, SVM, random forest
- **Evaluation:** accuracy, F1, confusion matrix, signer-independent split

## Structure

```
data/raw/          Kaggle subset (not in git)
data/processed/    preprocessed arrays (not in git)
notebooks/         00 extract (runs on Kaggle), 01 EDA, 02 training, 03 evaluation
src/               shared code: config, preprocessing, features
demo/              live webcam demo
ssl-web/api/       prediction API for the web demo (see its README)
ssl-web/web/       Vue web app
models/            saved models (not in git)
reports/figures/   plots for the report
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
```
