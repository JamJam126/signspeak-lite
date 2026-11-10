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

# Upper-body pose points used for normalization / "with shoulders" experiment
# (MediaPipe pose indices: 0 nose, 11 left shoulder, 12 right shoulder,
#  13/14 elbows, 15/16 wrists).
POSE_KEEP = [0, 11, 12, 13, 14, 15, 16]

RANDOM_STATE = 42
