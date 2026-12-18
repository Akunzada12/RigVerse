"""Videos -> 33 MediaPipe landmarks per frame -> movement features, one row per 1.5 s window.

It uses the same code the RigVerse studio runs on live webcam frames, so the features a model is
trained on are exactly the features it sees in the app:

  * MediaPipe Pose Landmarker **Lite** (models/pose_landmarker_lite.task), 33 landmarks per frame
    -> backend/services/pose_detection.py, called through ml/extract_landmarks.py
  * the live pipeline's cleaning: frames where the shoulders are not visible are dropped, tracking
    restarts after a loss, and landmarks are smoothed  -> ml/build_features.py
  * per-frame and per-window features            -> backend/services/feature_extraction.py

Feature groups (see describe_features()):
  normalized coordinates   body centred on the hips, scaled by torso length, turned to face the camera
  joint angles             elbows, knees, shoulders, hips
  movement speed           mean frame-to-frame change of every coordinate and angle
  movement patterns        mean / spread / range over the window, hip and ankle rise and drop,
                           left-right correlations (walking alternates, clapping and squatting do not)

Landmarks are cached per video in ml/public_data_cache/landmarks, so a video is never fetched or
processed twice, and an interrupted run continues where it stopped.
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd

from backend.services.feature_extraction import feature_names
from backend.services.pose_detection import ModelMissing
from ml import build_features
from ml.extract_landmarks import extract
from ml.public_data import config

META = ["label", "participant", "dataset", "clip", "window_start"]


def cache_path(clip_id):
    return config.LANDMARK_DIR / clip_id.split("_")[0] / f"{clip_id}.npz"


def cached_ids():
    return {p.stem for p in config.LANDMARK_DIR.rglob("*.npz")}


def extract_dataset(dataset, limit_per_label=None):
    """Fetch every mapped video of one dataset, find landmarks, cache them. Returns (new, failed)."""
    done, failed, start = 0, 0, time.time()
    for clip in dataset.iter_videos(skip=cached_ids(), limit_per_label=limit_per_label):
        try:
            t, world, image, aspect = extract(clip.path)
        except ModelMissing:
            raise
        except Exception as exc:  # a broken video must not stop the whole run
            print(f"  ! {clip.clip_id}: could not read video ({exc})")
            failed += 1
            continue
        out = cache_path(clip.clip_id)
        out.parent.mkdir(parents=True, exist_ok=True)
        temp = out.with_suffix(".tmp")
        with temp.open("wb") as file:  # saved even when nobody was found, so it is not fetched again
            np.savez_compressed(file, t=t, world=world.reshape(-1, 33, 4), image=image.reshape(-1, 33, 4),
                                aspect=aspect, label=clip.label, participant=clip.participant,
                                dataset=clip.dataset)
        temp.replace(out)
        done += 1
        rate = (time.time() - start) / done
        print(f"  {done:4d}. {clip.clip_id:<24} {clip.label:<10} {len(t):4d} frames with a person "
              f"({rate:.1f} s per video)")
    return done, failed


def load_cached():
    """Every cached landmark file as a build_features.Recording."""
    for path in sorted(config.LANDMARK_DIR.rglob("*.npz")):
        with np.load(path, allow_pickle=False) as d:
            yield build_features.Recording(d["t"], d["world"], d["image"], float(d["aspect"]), str(d["label"]),
                                           str(d["participant"]), str(d["dataset"]), path.stem)


def build_table(stride=0.5):
    """One row per window: META columns, then the movement features. Also returns unusable clips."""
    rows, empty = [], []
    for rec in load_cached():
        found = [[rec.label, rec.participant, rec.session, rec.clip, round(float(start), 3), *vector]
                 for start, vector in build_features.windows(rec, stride=stride)]
        rows += found
        if not found:
            empty.append(rec.clip)
    return pd.DataFrame(rows, columns=META + feature_names()), empty


def save_table(table, path=config.FEATURES_CSV):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    table.to_csv(temp, index=False, float_format="%.6g")
    try:
        temp.replace(path)
    except PermissionError:
        raise SystemExit(f"{path} is open in another program, such as Excel. Close it and try again.")


def describe_features():
    """Count the features in each group (the groups do not overlap), for the report."""
    names = feature_names()
    coordinate = lambda n: n.endswith("_mean") and n.rsplit("_", 2)[-2] in ("x", "y", "z")
    angle = lambda n: n.endswith("_angle_mean")
    speed = lambda n: n.endswith("_speed")
    groups = {
        "normalized coordinates (window mean)": [n for n in names if coordinate(n)],
        "joint angles (window mean)": [n for n in names if angle(n)],
        "movement speed": [n for n in names if speed(n)],
        "movement patterns over time (spread, range, rise/drop, correlations, other means)":
            [n for n in names if not (coordinate(n) or angle(n) or speed(n))],
    }
    return {group: len(cols) for group, cols in groups.items()} | {"total": len(names)}


def load_webcam_features():
    """Your own studio recordings (ml/dataset/features.csv from ml/build_features.py), if any.

    These are the only way to add 'jumping' and 'idle' without NTU access."""
    path = build_features.DATA / "features.csv"
    if not path.is_file():
        return None
    table = pd.read_csv(path)
    table.insert(2, "dataset", "webcam")
    table["participant"] = "webcam_" + table["participant"].astype(str)
    return table[META + feature_names()]
