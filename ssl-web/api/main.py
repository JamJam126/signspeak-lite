from pathlib import Path

import joblib
import numpy as np
import csv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel


ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "models" / "logreg.joblib"
SVM_MODEL_PATH = ROOT / "models" / "svm.joblib"
ANN_MODEL_PATH = ROOT / "models" / "ann_landmark_mlp.keras"
ANN_SCALER_PATH = ROOT / "models" / "ann_scaler.pkl"
ANN_CLASSES_PATH = ROOT / "models" / "ann_classes.json"
REFERENCE_CLIPS_PATH = ROOT / "data" / "processed" / "clips.npz"
REFERENCE_META_PATH = ROOT / "data" / "processed" / "clips_meta.csv"
TEST_VIDEOS_DIR = ROOT / "data" / "test-videos"
WORDS = [
    "hello", "bye", "please", "thankyou", "yes", "no", "where", "who",
    "drink", "food", "hungry", "sick", "mom", "dad", "happy", "sad",
    "like", "now", "later", "tomorrow",
]
FACE_INDICES = [10, 1, 152, 33, 263, 61, 291, 13, 14, 234, 454]
POSE_INDICES = [0, 11, 12]

# Width / height of the videos the models were trained on (Kaggle / PopSign phone videos, 3:4 portrait).
TRAINING_ASPECT = 0.75


class Frame(BaseModel):
    leftHand: list[list[float] | None]
    rightHand: list[list[float] | None]
    pose: list[list[float] | None]
    face: list[list[float] | None]
    # Size of the image MediaPipe ran on. Older clients don't send it.
    width: float | None = None
    height: float | None = None


class PredictRequest(BaseModel):
    frames: list[Frame]


app = FastAPI(title="SignSpeak Recognition API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
        "https://signspeak-lite.rithea.live",
    ],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None
svm_model = joblib.load(SVM_MODEL_PATH) if SVM_MODEL_PATH.exists() else None
ann_model = None
ann_scaler = joblib.load(ANN_SCALER_PATH) if ANN_SCALER_PATH.exists() else None
ann_classes = None
if ANN_MODEL_PATH.exists() and ANN_CLASSES_PATH.exists():
    import json
    import tensorflow as tf

    ann_model = tf.keras.models.load_model(ANN_MODEL_PATH)
    with ANN_CLASSES_PATH.open(encoding="utf-8") as classes_file:
        ann_classes = json.load(classes_file)
    if not isinstance(ann_classes, list) or len(ann_classes) != 20:
        raise ValueError(f"Expected 20 ordered class labels in {ANN_CLASSES_PATH}")
reference_clips = None
reference_words = None


@app.get("/health")
def health():
    models = {
        "logistic_regression": model is not None,
        "svm": svm_model is not None,
        "ann": ann_model is not None and ann_scaler is not None and ann_classes is not None,
    }
    return {"ready": all(models.values()), "models": models}


@app.get("/examples/{word}")
def sign_example(word: str):
    global reference_clips, reference_words
    if word not in WORDS:
        raise HTTPException(status_code=404, detail="No training example exists for this word.")
    if not REFERENCE_CLIPS_PATH.exists() or not REFERENCE_META_PATH.exists():
        raise HTTPException(status_code=503, detail="Training examples are not installed on this server.")

    if reference_clips is None or reference_words is None:
        with np.load(REFERENCE_CLIPS_PATH) as dataset:
            reference_clips = dataset["X"]
        with REFERENCE_META_PATH.open(newline="", encoding="utf-8") as metadata_file:
            reference_words = [row["sign"] for row in csv.DictReader(metadata_file)]

    matches = [index for index, label in enumerate(reference_words) if label == word]
    if not matches:
        raise HTTPException(status_code=404, detail="No training example exists for this word.")

    # Pick a stable sample from the processed clips used to train the classifiers.
    clip = reference_clips[matches[len(matches) // 2]]
    return {"word": word, "frames": clip.tolist()}


@app.get("/test-videos")
def list_test_videos():
    videos = []
    for word in WORDS:
        for path in sorted(TEST_VIDEOS_DIR.glob(f"{word}_*.mp4")):
            clip_number = path.stem.removeprefix(f"{word}_")
            if not clip_number.isdigit():
                continue
            videos.append({
                "filename": path.name,
                "label": word.upper(),
            })
    return {"videos": videos}


@app.get("/test-videos/{filename}")
def get_test_video(filename: str):
    if Path(filename).name != filename or not filename.endswith(".mp4"):
        raise HTTPException(status_code=404, detail="Test video not found.")
    stem = Path(filename).stem
    word, separator, clip_number = stem.rpartition("_")
    if not separator or word not in WORDS or not clip_number.isdigit():
        raise HTTPException(status_code=404, detail="Test video not found.")
    video_path = TEST_VIDEOS_DIR / filename
    if not video_path.is_file():
        raise HTTPException(status_code=404, detail="Test video not found.")
    return FileResponse(video_path, media_type="video/mp4", headers={"Content-Disposition": "inline"})


def _as_array(points: list[list[float] | None], size: int) -> np.ndarray:
    values = np.full((size, 2), np.nan, dtype=np.float32)
    for i, point in enumerate(points[:size]):
        if point is not None and len(point) >= 2:
            values[i] = point[:2]
    return values


def _match_training_aspect(points: np.ndarray, width: float, height: float) -> np.ndarray:
    """Make the clip look like it was filmed on a 3:4 portrait phone, like the training videos.

    MediaPipe gives x as a fraction of the image width and y as a fraction of the height,
    so on a landscape webcam every shape looks about 1.8x taller than in training.
    Portrait frames are left alone: the 9:16 PopSign test videos are 3:4 recordings
    stretched to 9:16, so their landmarks already match training.
    """
    aspect = width / height
    if aspect > TRAINING_ASPECT:
        points[:, :, 1] *= TRAINING_ASPECT / aspect
    return points


def _preprocess(frames: list[Frame]) -> np.ndarray:
    left = [_as_array(frame.leftHand, 21) for frame in frames]
    right = [_as_array(frame.rightHand, 21) for frame in frames]
    left_count = sum(np.isfinite(hand[0, 0]) for hand in left)
    right_count = sum(np.isfinite(hand[0, 0]) for hand in right)
    side = "left" if left_count > right_count else "right"
    hands = left if side == "left" else right

    keep = [i for i, hand in enumerate(hands) if np.isfinite(hand[0, 0])]
    if len(keep) < 3:
        raise HTTPException(status_code=422, detail="Could not track your signing hand. Keep it visible and try again.")
    first, last = keep[0], keep[-1]
    selected = []
    for i in range(first, last + 1):
        pose = _as_array(frames[i].pose, 3)
        face = _as_array(frames[i].face, 11)
        selected.append(np.concatenate([hands[i], pose, face], axis=0))
    points = np.stack(selected)

    width, height = frames[0].width, frames[0].height
    if width and height:
        points = _match_training_aspect(points, width, height)

    if not np.isfinite(points[:, 24:, :]).any():
        raise HTTPException(status_code=422, detail="Face landmarks were not found. Make sure your face is visible and try again.")

    # Match src/features.py: interpolate missing landmarks within the clip.
    times = np.arange(len(points))
    for point in range(points.shape[1]):
        for coord in range(2):
            values = points[:, point, coord]
            valid = np.isfinite(values)
            if valid.any():
                points[:, point, coord] = np.interp(times, times[valid], values[valid])

    normalized = np.zeros_like(points)
    for i, frame in enumerate(points):
        shoulder_center = (frame[22] + frame[23]) / 2
        shoulder_width = np.linalg.norm(frame[22] - frame[23])
        if not np.isfinite(shoulder_width) or shoulder_width < 1e-5:
            raise HTTPException(status_code=422, detail="Shoulders were not tracked clearly. Step back and try again.")
        normalized[i] = (frame - shoulder_center) / shoulder_width

    if side == "left":
        normalized[:, :, 0] *= -1
        # Match the left/right swaps used in the training preprocessing.
        for a, b in [(22, 23), (27, 28), (29, 30), (33, 34)]:
            normalized[:, [a, b]] = normalized[:, [b, a]]

    old_times = np.arange(len(normalized))
    new_times = np.linspace(0, len(normalized) - 1, 16)
    sampled = np.empty((16, 35, 2), dtype=np.float32)
    for point in range(35):
        for coord in range(2):
            sampled[:, point, coord] = np.interp(new_times, old_times, normalized[:, point, coord])
    return sampled.reshape(1, -1)


@app.post("/predict")
def predict(request: PredictRequest):
    if model is None:
        raise HTTPException(status_code=503, detail=f"Model file not found: {MODEL_PATH}")
    if svm_model is None:
        raise HTTPException(status_code=503, detail=f"Model file not found: {SVM_MODEL_PATH}")
    if ann_model is None or ann_scaler is None or ann_classes is None:
        raise HTTPException(status_code=503, detail="ANN artifacts are missing. Install the .keras model, scaler, and class list under models.")
    if len(request.frames) < 8:
        raise HTTPException(status_code=422, detail="Capture a sign for a little longer, then try again.")
    features = _preprocess(request.frames)
    def summarize(classifier):
        probabilities = classifier.predict_proba(features)[0]
        order = np.argsort(probabilities)[::-1][:3]
        classes = [str(label) for label in classifier.classes_]
        top = int(order[0])
        return {
            "label": classes[top].upper(),
            "confidence": float(probabilities[top]),
            "alternatives": [
                {"label": classes[int(i)].upper(), "confidence": float(probabilities[int(i)])}
                for i in order
            ],
            "wordProbabilities": [
                {"label": classes[int(i)].upper(), "confidence": float(probabilities[int(i)])}
                for i in np.argsort(probabilities)[::-1]
            ],
        }

    logistic_prediction = summarize(model)
    ann_features = ann_scaler.transform(features).astype(np.float32)
    ann_probabilities = ann_model.predict(ann_features, verbose=0)[0]
    ann_order = np.argsort(ann_probabilities)[::-1][:3]
    ann_prediction = {
        "label": str(ann_classes[int(ann_order[0])]).upper(),
        "confidence": float(ann_probabilities[int(ann_order[0])]),
        "alternatives": [
            {"label": str(ann_classes[int(i)]).upper(), "confidence": float(ann_probabilities[int(i)])}
            for i in ann_order
        ],
        "wordProbabilities": [
            {"label": str(ann_classes[int(i)]).upper(), "confidence": float(ann_probabilities[int(i)])}
            for i in np.argsort(ann_probabilities)[::-1]
        ],
    }
    return {
        **logistic_prediction,
        "svm": summarize(svm_model),
        "ann": ann_prediction,
    }
