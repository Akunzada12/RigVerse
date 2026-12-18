"""Recorded clips -> 33 MediaPipe landmarks per frame -> ml/dataset/features.csv.

    python ml/build_features.py

One CSV row is a 1.5 second window: who, which session, which clip, the action, then the movement
features. Landmarks are cached in ml/dataset/webcam, so only new videos are processed.
Takes recorded in the studio and videos imported by ml/extract_landmarks.py are included too.
To remove a clip from the dataset, delete its video.
"""
import argparse
import json
import re
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.services.action_recognition import ACTIONS  # noqa: E402
from backend.services.feature_extraction import (MIN_S, WINDOW_S, feature_names, frame_features,  # noqa: E402
                                                 window_features)
from backend.services.pipeline import LOST_S, Settings, landmark_cutoff  # noqa: E402
from backend.utils.helpers import OneEuroFilter  # noqa: E402
from ml import progress  # noqa: E402

DATA = ROOT / "ml" / "dataset"
META = ["label", "participant", "session", "clip", "window_start"]


class Recording(NamedTuple):
    t: np.ndarray
    world: np.ndarray
    image: np.ndarray
    aspect: float
    label: str
    participant: str
    session: str
    clip: str


def session_of(path):
    """Session of a landmark file that does not name one: the day it was recorded, or its source."""
    day = re.search(r"_(\d{8})-\d{6}", path.stem)
    return day[1] if day else path.parent.parent.name


def videos(data):
    return [p for p in sorted((Path(data) / "videos").glob("*/*/*.mp4"))
            if p.name.split("_")[0] in ACTIONS and p.with_suffix(".json").is_file()]


def landmark_file(data, video):
    return Path(data) / "webcam" / video.parent.parent.name / f"{video.parent.name}_{video.stem}.npz"


def other_landmarks(data):
    """Landmark files without a video here: studio takes and imported datasets."""
    data = Path(data)
    return [p for p in sorted(data.rglob("*.npz")) if p.relative_to(data).parts[0] != "webcam"]


def inventory(data=DATA):
    """(label, participant, session) of every clip, from file names only, so it is quick."""
    found = [(p.name.split("_")[0], p.parent.parent.name.lower(), p.parent.name) for p in videos(data)]
    return found + [(p.stem.split("_")[0], p.parent.name.lower(), session_of(p)) for p in other_landmarks(data)]


def extract_new(data, stage):
    from ml.extract_landmarks import extract

    pending = [v for v in videos(data) if not landmark_file(data, v).exists()]
    for n, video in enumerate(pending):
        stage.update(n, len(pending), f"Finding landmarks in {video.name}")
        info = json.loads(video.with_suffix(".json").read_text())
        t, world, image, aspect = extract(video, info["times"])
        out = landmark_file(data, video)
        out.parent.mkdir(parents=True, exist_ok=True)
        temp = out.with_suffix(".tmp")
        with temp.open("wb") as file:  # saved even when empty, so it is not processed again
            np.savez_compressed(file, t=t, world=world.reshape(-1, 33, 4), image=image.reshape(-1, 33, 4),
                                aspect=aspect, label=info["label"], participant=info["participant"],
                                session=info["session"])
        temp.replace(out)


def load_recordings(data=DATA):
    data = Path(data)
    paths = [landmark_file(data, v) for v in videos(data)] + other_landmarks(data)
    for path in paths:
        if not path.exists():
            continue
        with np.load(path, allow_pickle=False) as d:
            session = str(d["session"]) if "session" in d else session_of(path)
            yield Recording(d["t"], d["world"], d["image"], float(d["aspect"]), str(d["label"]),
                            str(d["participant"]).lower(), session, path.relative_to(data).as_posix())


def segments(recording):
    """Treat landmarks as the live pipeline does: drop unseen frames, restart after a loss, smooth."""
    seen = np.flatnonzero(recording.world[:, [11, 12], 3].min(axis=1) >= 0.5) if len(recording.t) else []
    if not len(seen):
        return
    for idx in np.split(seen, np.flatnonzero(np.diff(recording.t[seen]) > LOST_S) + 1):
        smooth = OneEuroFilter(min_cutoff=landmark_cutoff(Settings().smoothing))
        world = recording.world[idx].copy()
        for i, t in enumerate(recording.t[idx]):
            world[i, :, :3] = smooth(world[i, :, :3].copy(), t)
        yield recording.t[idx], world, recording.image[idx]


def windows(recording, stride=0.5):
    """Yield (start time, feature vector)."""
    for times, world, image in segments(recording):
        frames = [frame_features(w, i, recording.aspect) for w, i in zip(world, image)]
        start = times[0]
        while start + MIN_S <= times[-1]:
            idx = np.flatnonzero((times >= start) & (times <= start + WINDOW_S))
            if len(idx) >= 8 and times[idx[-1]] - times[idx[0]] >= MIN_S:
                yield start, window_features(times[idx], [frames[i][0] for i in idx], [frames[i][1] for i in idx])
            start += stride


def to_table(recordings):
    """One row per window. Also returns the clips that gave no usable window."""
    rows, empty = [], []
    for r in recordings:
        found = [[r.label, r.participant, r.session, r.clip, round(float(start), 3), *vector]
                 for start, vector in windows(r)]
        rows += found
        if not found:
            empty.append(r.clip)
    return pd.DataFrame(rows, columns=META + feature_names()), empty


def build(data=DATA):
    """Process new clips and rewrite features.csv. Returns the table."""
    data = Path(data)
    with progress.stage(data, "features") as stage:
        if not inventory(data):
            sys.exit("No recordings yet. Record some with: python ml/collect.py --participant p1")
        extract_new(data, stage)
        stage.update(0, 1, "Computing movement features")
        table, empty = to_table(load_recordings(data))
        for clip in empty:
            print("No usable movement (person not seen for long enough):", clip)
        if table.empty:
            sys.exit("Nobody could be tracked in any clip. Check the light and that the body is in view.")
        target, temp = data / "features.csv", data / "features.csv.tmp"
        table.to_csv(temp, index=False, float_format="%.6g")
        try:
            temp.replace(target)
        except PermissionError:
            sys.exit(f"{target} is open in another program, such as Excel. Close it and try again.")
        note = f" {len(empty)} clips had no usable movement." if empty else ""
        stage.finish(f"{len(table)} windows from {table['clip'].nunique()} clips, "
                     f"{len(feature_names())} features each.{note}")
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DATA)
    build(parser.parse_args().data)
