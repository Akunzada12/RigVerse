"""Extract MediaPipe landmarks from labelled videos into ml/dataset.

    python ml/extract_landmarks.py --videos D:/UTD-MHAD/RGB --format utd
    python ml/extract_landmarks.py --videos D:/nturgb_rgb   --format ntu
    python ml/extract_landmarks.py --videos myclips         --format folder   # myclips/<action>/<person>_x.mp4
"""
import argparse
import re
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.services.action_recognition import ACTIONS  # noqa: E402
from backend.services.pose_detection import PoseDetector  # noqa: E402

UTD = {3: "waving", 4: "clapping", 23: "walking", 27: "squatting"}  # no jump or idle classes
NTU = {10: "clapping", 23: "waving", 27: "jumping", 80: "squatting"}  # 80 is NTU RGB+D 120 only


def parse(path, fmt):
    """Return (label, participant) or None to skip the file."""
    if fmt == "utd":
        m = re.match(r"a(\d+)_s(\d+)_t\d+", path.stem)
        return (UTD[int(m[1])], f"utd{m[2]}") if m and int(m[1]) in UTD else None
    if fmt == "ntu":
        m = re.match(r"S\d{3}C\d{3}P(\d{3})R\d{3}A(\d{3})", path.stem)
        return (NTU[int(m[2])], f"ntu{m[1]}") if m and int(m[2]) in NTU else None
    label = path.parent.name.lower()
    return (label, path.stem.split("_")[0]) if label in ACTIONS else None


def extract(path, frame_times=None):
    """Landmarks of every frame with a person. frame_times: real capture times, if they are known."""
    capture = cv2.VideoCapture(str(path))
    fps = capture.get(cv2.CAP_PROP_FPS) or 30
    detector = PoseDetector()
    times, worlds, images, aspect, index = [], [], [], 4 / 3, 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if frame_times is not None and index >= len(frame_times):
            break
        t = index / fps if frame_times is None else frame_times[index]
        aspect = frame.shape[1] / frame.shape[0]
        found = detector.detect(frame, t)
        if found:
            times.append(t)
            worlds.append(found[0])
            images.append(found[1])
        index += 1
    capture.release()
    detector.close()
    return np.array(times), np.array(worlds), np.array(images), aspect


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", type=Path, required=True)
    parser.add_argument("--format", choices=["utd", "ntu", "folder"], default="folder")
    args = parser.parse_args()

    done = 0
    for path in sorted(args.videos.rglob("*")):
        if path.suffix.lower() not in {".avi", ".mp4", ".mov", ".webm", ".mkv"}:
            continue
        info = parse(path, args.format)
        if not info:
            continue
        label, participant = info
        t, world, image, aspect = extract(path)
        if len(t) < 8:
            print("skipped (no person):", path.name)
            continue
        out = ROOT / "ml" / "dataset" / args.format / participant
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / f"{label}_{path.stem}.npz", t=t, world=world, image=image,
                            aspect=aspect, label=label, participant=participant)
        done += 1
        print(f"{done}: {path.name} -> {label} ({len(t)} frames)")
    print("Extracted", done, "videos. Now run: python ml/train.py")


if __name__ == "__main__":
    main()
