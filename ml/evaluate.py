"""System evaluation: enhanced pipeline vs plain motion transfer on the same clips.

    python ml/evaluate.py --video clip.mp4          # real measurement (needs the pose model)
    python ml/evaluate.py                           # synthetic clips: timing and geometry only

Writes outputs/evaluation.md. Action accuracy is reported separately by ml/train.py.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.services.action_recognition import load_model  # noqa: E402
from backend.services.pipeline import Pipeline, Settings  # noqa: E402
from backend.services.rigging import forward_kinematics, load_characters, skeleton  # noqa: E402
from backend.utils.helpers import norm  # noqa: E402
from ml import synthetic  # noqa: E402


def video_clip(path):
    """Detect once so both variants receive identical landmarks."""
    import cv2

    from backend.services.pose_detection import PoseDetector

    capture, detector = cv2.VideoCapture(str(path)), PoseDetector()
    fps = capture.get(cv2.CAP_PROP_FPS) or 30
    frames, detect_ms, aspect, index = [], [], 4 / 3, 0
    while True:
        ok, image = capture.read()
        if not ok:
            break
        start = time.perf_counter()
        found = detector.detect(image, index / fps)
        detect_ms.append((time.perf_counter() - start) * 1000)
        aspect = image.shape[1] / image.shape[0]
        frames.append((index / fps, found))
        index += 1
    if not frames:
        sys.exit("Could not read any frames from the video.")
    return frames, aspect, detect_ms


def synthetic_clip():
    rng = np.random.default_rng(3)
    person = synthetic.random_person(rng)
    frames = []
    for n, action in enumerate(synthetic.ACTIONS):
        t, world, image = synthetic.generate(action, rng, 5, fps=30, person=person)
        frames += [(n * 5 + ti, (w, i)) for ti, w, i in zip(t, world, image)]
    return frames, 4 / 3, []


def run(frames, aspect, bundle, character, exaggeration):
    pipeline = Pipeline(bundle, Settings(character=character, exaggeration=exaggeration, mirror=False))
    skel = skeleton(character)
    process = psutil.Process()
    cpu_before = sum(process.cpu_times()[:2])
    times, errors, stretch, feet = [], [], [], []
    for t, landmarks in frames:
        start = time.perf_counter()
        result = pipeline.process(t, landmarks, aspect)
        times.append((time.perf_counter() - start) * 1000)
        fk = forward_kinematics(character, pipeline.pose, result["root"])
        for bone, (_, head, tail) in skel.items():
            length = np.linalg.norm(tail - head)
            stretch.append(abs(np.linalg.norm(fk[bone][2] - fk[bone][1]) - length) / length * 100)
        for bone, observed in result["observed"].items():
            direction = norm(fk[bone][2] - fk[bone][1])
            errors.append(np.degrees(np.arccos(np.clip(direction @ observed, -1, 1))))
        feet.append([fk["foot_L"][1], fk["foot_R"][1]])
    jerk = np.linalg.norm(np.diff(np.array(feet), n=3, axis=0), axis=-1).mean() if len(feet) > 3 else 0
    return {
        "processing p50 (ms)": float(np.percentile(times, 50)),
        "processing p95 (ms)": float(np.percentile(times, 95)),
        "processing FPS (without detection)": float(1000 / np.mean(times)),
        "joint alignment error (deg)": float(np.mean(errors)) if errors else float("nan"),
        "max bone length change (%)": float(np.max(stretch)),
        "foot jerk (mm/frame^3, lower = smoother)": float(jerk * 1000),
        "CPU needed at 30 FPS (% of one core, no detection)":
            float((sum(process.cpu_times()[:2]) - cpu_before) / len(frames) * 30 * 100),
        "RAM (MB)": float(process.memory_info().rss / 1e6),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=Path)
    parser.add_argument("--character", default="max", choices=list(load_characters()))
    args = parser.parse_args()

    frames, aspect, detect_ms = video_clip(args.video) if args.video else synthetic_clip()
    bundle = load_model()
    baseline = run(frames, aspect, bundle, args.character, 0.0)
    enhanced = run(frames, aspect, bundle, args.character, 1.0)

    source = str(args.video.name) if args.video else "SYNTHETIC clips (not a result for your report)"
    lines = ["# System evaluation", "", f"Input: {source}, {len(frames)} frames, character: {args.character}", "",
             "| Measure | Baseline | Enhanced |", "|---|---|---|"]
    lines += [f"| {k} | {baseline[k]:.2f} | {enhanced[k]:.2f} |" for k in baseline]
    if detect_ms:
        lines += ["", f"Pose detection: median {np.median(detect_ms):.1f} ms per frame"]
    manifest = ROOT / "frontend" / "assets" / "characters" / "manifest.json"
    if manifest.exists():
        rig = json.loads(manifest.read_text())[args.character]
        lines.append(f"Automatic rigging time: {rig['rigging_seconds']} s ({rig['vertices']} vertices)")
    lines += ["", "Alignment error compares each limb with the observed direction. A higher value for the "
              "enhanced column is the intended exaggeration (plus smoothing lag in both columns).",
              "User feedback and visual movement quality must be collected from people."]
    out = ROOT / "outputs" / "evaluation.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
