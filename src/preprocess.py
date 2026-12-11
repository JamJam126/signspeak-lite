import numpy as np
import pandas as pd

from . import config
from .data import load_raw, get_clip, get_body_part, frames_with_hand

PROCESSED_NPZ = config.DATA_PROCESSED / "clips.npz"
PROCESSED_META = config.DATA_PROCESSED / "clips_meta.csv"

# Positions in the 35 processed points (see config.PROCESSED_LAYOUT)
NOSE = 21
LEFT_SHOULDER = 22
RIGHT_SHOULDER = 23
FACE_START = 24


def face_point(name):
    """Position of a face point in the 35 processed points: face_point("chin") -> 26."""
    return FACE_START + list(config.FACE_KEEP).index(name)


# Points that swap places when a clip is mirrored
MIRROR_PAIRS = [
    (LEFT_SHOULDER, RIGHT_SHOULDER),
    (face_point("left_eye_outer"), face_point("right_eye_outer")),
    (face_point("mouth_left"), face_point("mouth_right")),
    (face_point("left_cheek"), face_point("right_cheek")),
]


# --------------------------------------------------------------------------------------
# One clip: raw clip -> processed clip
# --------------------------------------------------------------------------------------

def find_dominant_hand(clip):
    """The hand found in more frames: "left" or "right"."""
    left_count = frames_with_hand(clip, "left").sum()
    right_count = frames_with_hand(clip, "right").sum()
    if left_count > right_count:
        return "left"
    return "right"


def trim_to_hand(clip, has_hand):
    """Keep the frames from the first to the last frame with the hand: [F, T, F, T, F] -> frames 1 to 3."""
    found_frames = [i for i in range(len(has_hand)) if has_hand[i]]
    first = found_frames[0]
    last = found_frames[-1]
    return clip[first : last + 1]


def is_good_clip(clip):
    """A clip is usable if the signing hand is found in at least 3 frames, and the face at least once."""
    side = find_dominant_hand(clip)
    has_hand = frames_with_hand(clip, side)
    if has_hand.sum() < config.MIN_HAND_FRAMES:
        return False

    face = get_body_part(trim_to_hand(clip, has_hand), "face")
    return not np.isnan(face).all()


def select_points(clip, side):
    """Keep the 35 points we use, x and y only: (n_frames, 86, 3) -> (n_frames, 35, 2)."""
    hand = get_body_part(clip, f"{side}_hand")
    pose = get_body_part(clip, "pose")[:, config.POSE_KEEP]
    face = get_body_part(clip, "face")
    points = np.concatenate([hand, pose, face], axis=1)
    return points[:, :, :2]


def fill_missing(points):
    """Fill missing values with a straight line between the frames around them: [nan, 1, nan, 3, nan] -> [1, 1, 2, 3, 3]."""
    n_frames, n_points, n_coords = points.shape
    frames = np.arange(n_frames)
    filled = points.copy()

    for point in range(n_points):
        for coord in range(n_coords):
            values = points[:, point, coord]
            found = np.isfinite(values)
            filled[:, point, coord] = np.interp(frames, frames[found], values[found])
    return filled


def normalize(points):
    """Measure every point from the middle of the shoulders, in shoulder widths.

    Afterwards the left shoulder is at about (+0.5, 0) and the right shoulder at (-0.5, 0), in every frame.
    """
    normalized = np.zeros_like(points)

    for f in range(len(points)):
        frame = points[f]
        shoulder_center = (frame[LEFT_SHOULDER] + frame[RIGHT_SHOULDER]) / 2
        shoulder_width = np.linalg.norm(frame[LEFT_SHOULDER] - frame[RIGHT_SHOULDER])
        normalized[f] = (frame - shoulder_center) / shoulder_width
    return normalized


def mirror(points):
    """Flip a normalized clip left <-> right, so a left-handed clip looks right-handed."""
    mirrored = points.copy()
    mirrored[:, :, 0] = -mirrored[:, :, 0]

    for left, right in MIRROR_PAIRS:
        left_copy = mirrored[:, left].copy()
        mirrored[:, left] = mirrored[:, right]
        mirrored[:, right] = left_copy
    return mirrored


def resample(points, n_frames=config.N_FRAMES):
    """Stretch or squeeze a clip to n_frames frames: 3 frames [0, 10, 20] -> 5 frames [0, 5, 10, 15, 20]."""
    old_n_frames, n_points, n_coords = points.shape
    old_times = np.arange(old_n_frames)
    new_times = np.linspace(0, old_n_frames - 1, n_frames)
    resampled = np.zeros((n_frames, n_points, n_coords), dtype=np.float32)

    for point in range(n_points):
        for coord in range(n_coords):
            resampled[:, point, coord] = np.interp(new_times, old_times, points[:, point, coord])
    return resampled


def preprocess_clip(clip, n_frames=config.N_FRAMES):
    """Turn one raw clip (n, 86, 3) into (n_frames, 35, 2). Check is_good_clip(clip) first.

    The training data and the live demo both go through this function.
    """
    side = find_dominant_hand(clip)
    has_hand = frames_with_hand(clip, side)

    clip = trim_to_hand(clip, has_hand)
    points = select_points(clip, side)
    points = fill_missing(points)
    points = normalize(points)
    if side == "left":
        points = mirror(points)
    return resample(points, n_frames)


def get_processed_part(points, part):
    """Keep one part of processed points: "hand", "pose" or "face". Works on one frame or many frames."""
    first, last = config.PROCESSED_LAYOUT[part]
    if points.ndim == 2:
        return points[first:last]
    return points[:, first:last]


# --------------------------------------------------------------------------------------
# All clips: process, save, load
# --------------------------------------------------------------------------------------

def preprocess_all(landmarks, meta, n_frames=config.N_FRAMES):
    """Process every usable clip. Returns X (n_kept_clips, n_frames, 35, 2) and a table with one row per kept clip."""
    processed_clips = []
    kept_rows = []
    dominant_hands = []

    for i in range(len(meta)):
        clip = get_clip(landmarks, meta, i)
        if not is_good_clip(clip):
            continue
        processed_clips.append(preprocess_clip(clip, n_frames))
        kept_rows.append(i)
        dominant_hands.append(find_dominant_hand(clip))

    X = np.array(processed_clips, dtype=np.float32)
    kept_meta = meta.iloc[kept_rows][["sequence_id", "participant_id", "sign", "n_frames"]]
    kept_meta = kept_meta.reset_index(drop=True)
    kept_meta["dominant"] = dominant_hands
    return X, kept_meta


def save_processed(X, kept_meta):
    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(PROCESSED_NPZ, X=X)
    kept_meta.to_csv(PROCESSED_META, index=False)


def load_processed():
    """Load the processed clips. Returns X (n_clips, 16, 35, 2) and a table with one row per clip."""
    if not PROCESSED_NPZ.exists() or not PROCESSED_META.exists():
        raise FileNotFoundError(f"No processed data in {config.DATA_PROCESSED}. Run `python -m src.preprocess` first.")

    with np.load(PROCESSED_NPZ) as npz_file:
        X = npz_file["X"]
    meta = pd.read_csv(PROCESSED_META)
    return X, meta


# --------------------------------------------------------------------------------------
# Command line: process all clips, save them, print a summary
# --------------------------------------------------------------------------------------

def main():
    landmarks, meta = load_raw()
    X, kept_meta = preprocess_all(landmarks, meta)
    save_processed(X, kept_meta)

    dropped = len(meta) - len(kept_meta)
    left_handed = (kept_meta["dominant"] == "left").sum()
    print(f"Raw clips     : {len(meta)}")
    print(f"Kept          : {len(kept_meta)}")
    print(f"Dropped       : {dropped} ({dropped / len(meta):.1%})")
    print(f"Left-handed   : {left_handed} (mirrored)")
    print(f"X shape       : {X.shape}  (clips, frames, points, x/y)")
    print(f"Saved to      : {PROCESSED_NPZ}")


if __name__ == "__main__":
    main()
