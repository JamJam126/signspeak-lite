"""Plot helpers shared by the notebooks: drawing a skeleton, saving figures."""
import numpy as np

from . import config
from .data import get_body_part

# Pairs of hand points to connect with a line.
# MediaPipe hand: 0 wrist, 1-4 thumb, 5-8 index, 9-12 middle, 13-16 ring, 17-20 pinky
HAND_LINES = [
    (0, 1), (1, 2), (2, 3), (3, 4),            # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),            # index finger
    (5, 9), (9, 10), (10, 11), (11, 12),       # middle finger
    (9, 13), (13, 14), (14, 15), (15, 16),     # ring finger
    (13, 17), (17, 18), (18, 19), (19, 20),    # pinky
    (0, 17),                                   # palm
]

# Pairs of pose points to connect: 11/12 shoulders, 13/14 elbows, 15/16 wrists
POSE_LINES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]

BODY_COLOR = "darkgray"
FACE_COLOR = "dimgray"
HAND_COLORS = {"left": "tab:blue", "right": "tab:red"}


def draw_lines(ax, points, lines, color, width):
    """Draw a line between each pair of point numbers in lines."""
    for start, end in lines:
        xs = [points[start, 0], points[end, 0]]
        ys = [points[start, 1], points[end, 1]]
        ax.plot(xs, ys, color=color, linewidth=width)


def draw_frame(ax, frame):
    """Draw one frame (86, 3): body in gray, face as dots, each detected hand in its color."""
    pose = get_body_part(frame, "pose")
    draw_lines(ax, pose, POSE_LINES, color=BODY_COLOR, width=2.5)

    face = get_body_part(frame, "face")
    ax.scatter(face[:, 0], face[:, 1], s=8, color=FACE_COLOR)

    for side in ["left", "right"]:
        hand = get_body_part(frame, f"{side}_hand")
        hand_missing = np.isnan(hand).all()
        if hand_missing:
            continue

        color = HAND_COLORS[side]
        draw_lines(ax, hand, HAND_LINES, color=color, width=1.4)
        ax.scatter(hand[:, 0], hand[:, 1], s=5, color=color)

    style_as_image(ax)


def draw_processed_frame(ax, frame):
    """Draw one processed frame (35, 2): shoulders in gray, nose and face as dots, the hand in red."""
    hand = frame[0:21]
    nose_and_shoulders = frame[21:24]
    face = frame[24:35]

    left_shoulder = nose_and_shoulders[1]
    right_shoulder = nose_and_shoulders[2]
    ax.plot([left_shoulder[0], right_shoulder[0]], [left_shoulder[1], right_shoulder[1]],
            color=BODY_COLOR, linewidth=2.5)

    ax.scatter(face[:, 0], face[:, 1], s=8, color=FACE_COLOR)
    nose = nose_and_shoulders[0]
    ax.scatter(nose[0], nose[1], s=20, color=FACE_COLOR)

    draw_lines(ax, hand, HAND_LINES, color=HAND_COLORS["right"], width=1.4)
    ax.scatter(hand[:, 0], hand[:, 1], s=5, color=HAND_COLORS["right"])

    style_as_image(ax)


def style_as_image(ax):
    """Make the plot look like the camera image: y goes down, same scale on x and y, no ticks."""
    # When several plots share their axes, flipping twice would undo it, so only flip once.
    y_already_goes_down = ax.yaxis_inverted()
    if not y_already_goes_down:
        ax.invert_yaxis()

    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def savefig(fig, name):
    """Save a figure to reports/figures/<name>.png for the report."""
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = config.FIGURES_DIR / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
