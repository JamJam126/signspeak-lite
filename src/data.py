"""Load the 20-word subset made by notebooks/00_kaggle_extract.ipynb.

All clips are stacked in one big array, landmarks, of shape (total_frames, 86, 3).
The table meta has one row per clip: clip i starts at row meta.start[i] and has meta.n_frames[i] frames.

The 86 points of each frame:
    0-20   left hand
    21-41  right hand
    42-74  pose (33 body points)
    75-85  face (11 points, see config.FACE_KEEP)

Example:
    landmarks, meta = load_raw()
    clip = get_clip(landmarks, meta, 0)
    right_hand = get_body_part(clip, "right_hand")
    has_right = frames_with_hand(clip, "right")
"""
import numpy as np
import pandas as pd

from . import config

NPZ_PATH = config.DATA_RAW / "islr_subset.npz"
META_PATH = config.DATA_RAW / "islr_subset_meta.csv"


def load_raw():
    """Load the landmark array and the metadata table. Returns (landmarks, meta)."""
    if not NPZ_PATH.exists() or not META_PATH.exists():
        raise FileNotFoundError(
            f"Missing {NPZ_PATH.name} or {META_PATH.name} in {config.DATA_RAW}. "
            "Get both files from the Kaggle notebook (or a teammate) and put them in data/raw/."
        )

    with np.load(NPZ_PATH) as npz_file:
        landmarks = npz_file["landmarks"]
    meta = pd.read_csv(META_PATH)

    total_frames_in_meta = meta["n_frames"].sum()
    if total_frames_in_meta != len(landmarks):
        raise ValueError("The npz and csv files don't match. Download both again.")

    return landmarks, meta


def get_clip(landmarks, meta, i):
    """Return clip number i, shape (n_frames, 86, 3)."""
    start = meta["start"].iloc[i]
    n_frames = meta["n_frames"].iloc[i]
    end = start + n_frames
    return landmarks[start:end]


def get_body_part(points, part):
    """Keep only one body part: "left_hand", "right_hand", "pose" or "face".

    points can be one frame (86, 3) or many frames (n_frames, 86, 3).
    Pose points keep their MediaPipe numbers, so get_body_part(frame, "pose")[11] is the left shoulder.
    """
    first, last = config.LAYOUT[part]

    if points.ndim == 2:
        one_frame = points
        return one_frame[first:last]
    else:
        many_frames = points
        return many_frames[:, first:last]


def frames_with_hand(clip, side):
    """True/False for each frame: was this hand ("left" or "right") detected?

    A missing hand is stored as NaN, and a hand is always either fully found or fully missing,
    so looking at the wrist (point 0) is enough.
    """
    hand = get_body_part(clip, f"{side}_hand")

    has_hand = []
    for frame in hand:
        wrist_x = frame[0, 0]
        hand_found = not np.isnan(wrist_x)
        has_hand.append(hand_found)

    return np.array(has_hand)
