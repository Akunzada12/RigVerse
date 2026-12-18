"""Turn landmark sequences into fixed-length feature vectors for action recognition."""
from collections import deque

import numpy as np

KEY_JOINTS = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
ANGLES = [(11, 13, 15), (12, 14, 16), (23, 25, 27), (24, 26, 28),
          (23, 11, 13), (24, 12, 14), (11, 23, 25), (12, 24, 26)]
WINDOW_S, MIN_S, STEPS = 1.5, 1.0, 24
SIDES = ("left", "right")


def feature_names():
    """Column names for window_features, in the same order."""
    pose = [f"{side}_{joint}_{axis}" for joint in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle")
            for side in SIDES for axis in "xyz"]
    pose += [f"{side}_{joint}_angle" for joint in ("elbow", "knee", "shoulder", "hip") for side in SIDES]
    pose += ["hands_distance", "left_hand_height", "right_hand_height", "ankle_height_difference", "leg_drop"]
    names = [f"{name}_{stat}" for stat in ("mean", "std", "range", "speed") for name in pose]
    names += [f"{part}_image_{stat}" for part in ("hips", "ankles") for stat in ("std", "range", "rise", "drop")]
    names += ["hips_sideways_std", "hips_sideways_range"]
    return names + ["knees_correlation", "elbows_correlation", "wrists_x_correlation", "ankles_y_correlation"]


def frame_features(world, image, aspect):
    """Per-frame pose vector (position/scale/yaw independent) and image-motion vector."""
    p = world[:, :3] * [1.0, -1.0, -1.0]  # Y up, +Z towards the camera
    hip, sh = (p[23] + p[24]) / 2, (p[11] + p[12]) / 2
    torso = max(np.linalg.norm(sh - hip), 1e-3)
    side = (p[23] - p[24]) + (p[11] - p[12])
    yaw = np.arctan2(-side[2], side[0])
    c, s = np.cos(-yaw), np.sin(-yaw)
    q = (p - hip) @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]).T / torso

    angles = []
    for a, b, d in ANGLES:
        u, v = q[a] - q[b], q[d] - q[b]
        cos = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9)
        angles.append(np.arccos(np.clip(cos, -1, 1)) / np.pi)
    extra = [np.linalg.norm(q[15] - q[16]), q[15, 1] - q[11, 1], q[16, 1] - q[12, 1],
             q[27, 1] - q[28, 1], -(q[27, 1] + q[28, 1]) / 2]

    img = image[:, :2] * [aspect, 1.0]
    ih, ish = (img[23] + img[24]) / 2, (img[11] + img[12]) / 2
    motion = [ih[0], ih[1], (img[27, 1] + img[28, 1]) / 2, max(np.linalg.norm(ish - ih), 1e-3)]
    return np.concatenate([q[KEY_JOINTS].ravel(), angles, extra]), np.array(motion)


def window_features(times, poses, motions):
    """Resample a window to a fixed rate and summarise it, so camera FPS does not matter."""
    times, poses, motions = map(np.asarray, (times, poses, motions))
    grid = np.linspace(times[0], times[-1], STEPS)
    resample = lambda m: np.column_stack([np.interp(grid, times, col) for col in m.T])
    x, m = resample(poses), resample(motions)
    step = max((times[-1] - times[0]) / (STEPS - 1), 1e-3)
    stats = [x.mean(0), x.std(0), np.ptp(x, axis=0), np.abs(np.diff(x, axis=0)).mean(0) / step]

    torso = m[:, 3].mean()
    hip_x, hip_y, ankle_y = (m[:, i] / torso for i in range(3))
    motion = []
    for y in (hip_y, ankle_y):  # image y grows downwards
        motion += [y.std(), np.ptp(y), np.median(y) - y.min(), y.max() - np.median(y)]
    motion += [hip_x.std(), np.ptp(hip_x)]

    def corr(i, j):
        a, b = x[:, i] - x[:, i].mean(), x[:, j] - x[:, j].mean()
        denom = np.sqrt((a * a).sum() * (b * b).sum())
        return float((a * b).sum() / denom) if denom > 1e-6 else 0.0

    knee_l, knee_r = 38, 39  # left/right symmetry: walking alternates, squatting does not
    pairs = [corr(knee_l, knee_r), corr(36, 37), corr(4 * 3, 5 * 3), corr(10 * 3 + 1, 11 * 3 + 1)]
    return np.concatenate(stats + [motion, pairs])


class FeatureWindow:
    def __init__(self):
        self.items = deque()

    def clear(self):
        self.items.clear()

    def push(self, t, world, image, aspect):
        if self.items and t <= self.items[-1][0]:
            return
        self.items.append((t, *frame_features(world, image, aspect)))
        while t - self.items[0][0] > WINDOW_S:
            self.items.popleft()

    def vector(self):
        if len(self.items) < 8 or self.items[-1][0] - self.items[0][0] < MIN_S:
            return None
        return window_features(*zip(*self.items))
