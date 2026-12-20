"""Train the saved SVM used by the live demo with the notebook's settings."""

import numpy as np
import joblib
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src import config
from src.preprocess import load_processed


def main() -> None:
    clips, meta = load_processed()
    signers = np.array(sorted(meta["participant_id"].unique()))
    rng = np.random.RandomState(config.RANDOM_STATE)
    test_signers = rng.choice(signers, size=4, replace=False)
    training_rows = ~meta["participant_id"].isin(test_signers)

    features = clips[training_rows].reshape(int(training_rows.sum()), -1)
    labels = meta.loc[training_rows, "sign"]

    model = make_pipeline(
        StandardScaler(),
        SVC(C=10, gamma=0.0003, probability=True, random_state=config.RANDOM_STATE),
    )
    model.fit(features, labels)

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = config.MODELS_DIR / "svm.joblib"
    joblib.dump(model, model_path)
    print(f"Saved SVM trained on {len(features)} clips from {len(set(meta.loc[training_rows, 'participant_id']))} signers: {model_path}")


if __name__ == "__main__":
    main()
