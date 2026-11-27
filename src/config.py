"""Shared settings used by training notebooks AND the live demo."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
FIGURES_DIR = ROOT / "reports" / "figures"

# The 20 words from the proposal, spelled as the Kaggle labels
# (verify against sign_to_prediction_index_map.json -- e.g. "thank you" is "thankyou").
WORDS = [
    "hello", "bye", "please", "thankyou", "yes", "no", "where", "who",
    "drink", "food", "hungry", "sick", "mom", "dad", "happy", "sad",
    "like", "now", "later", "tomorrow",
]

# Every clip is resampled to this many frames.
N_FRAMES = 16

# Kaggle parquet layout: each frame has 543 landmarks of these types.
N_FACE, N_HAND, N_POSE = 468, 21, 33

# Layout of data/raw/islr_subset.npz (written by notebooks/00_kaggle_extract.ipynb):
# landmarks[frame, point, xyz] with 86 points per frame, sliced like this:
LAYOUT = {"left_hand": (0, 21), "right_hand": (21, 42), "pose": (42, 75), "face": (75, 86)}
N_POINTS = 86
# MediaPipe FaceMesh indices of the 11 face points kept (same order as in the file)
FACE_KEEP = {
    "forehead": 10, "nose_tip": 1, "chin": 152,
    "left_eye_outer": 33, "right_eye_outer": 263,
    "mouth_left": 61, "mouth_right": 291, "upper_lip": 13, "lower_lip": 14,
    "left_cheek": 234, "right_cheek": 454,
}

# Upper-body pose points used for normalization / "with shoulders" experiment
# (MediaPipe pose indices: 0 nose, 11 left shoulder, 12 right shoulder,
#  13/14 elbows, 15/16 wrists).
POSE_KEEP = [0, 11, 12, 13, 14, 15, 16]

RANDOM_STATE = 42
