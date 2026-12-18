"""Record labelled webcam clips for training, in an OpenCV window.

    python ml/collect.py --participant ali

Keys: 1-6 record an action, Esc cancel, U delete the last clip, Q quit.
Each run is one session. Leave the camera and come back later (or on another day) for a new one:
training keeps whole sessions or people apart, so separate sessions make the test honest.

Writes ml/dataset/videos/<participant>/<session>/<action>_<time>.mp4 and a .json beside it with
the real capture time of every frame (webcams do not run at a steady rate).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.utils.storage import safe_name, stamp  # noqa: E402

KEYS = {"1": "walking", "2": "waving", "3": "clapping", "4": "jumping", "5": "squatting", "6": "idle"}
DATA = ROOT / "ml" / "dataset"
MIN_SECONDS = 2.0
WINDOW = "RigVerse data collection"
BONES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
         (23, 25), (25, 27), (24, 26), (26, 28), (27, 31), (28, 32)]
GREEN, AMBER, RED, WHITE = (90, 210, 110), (60, 180, 250), (70, 70, 250), (255, 255, 255)


class ClipWriter:
    """Writes one clip. The .mp4 only appears under its final name once it is complete."""

    def __init__(self, folder, label, info, size, fps):
        folder.mkdir(parents=True, exist_ok=True)
        self.path = folder / f"{label}_{stamp()}.mp4"
        self.temp = self.path.with_name(f"unfinished_{self.path.name}")
        self.info, self.size, self.times = dict(info, label=label), size, []
        self.writer = cv2.VideoWriter(str(self.temp), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        if not self.writer.isOpened():
            raise RuntimeError(f"OpenCV could not create a video in {folder}")

    def write(self, image, t):
        self.writer.write(image)
        self.times.append(t)

    def finish(self):
        """Save the clip and return its path, or None if it is too short to use."""
        self.writer.release()
        if len(self.times) < 8 or self.times[-1] - self.times[0] < MIN_SECONDS:
            self.temp.unlink(missing_ok=True)
            return None
        times = [round(t - self.times[0], 4) for t in self.times]
        self.path.with_suffix(".json").write_text(json.dumps(dict(self.info, times=times)))
        self.temp.replace(self.path)
        return self.path

    def discard(self):
        self.writer.release()
        self.temp.unlink(missing_ok=True)


class Collector:
    """The recorder without camera or window: feed it key presses and frames."""

    def __init__(self, data, participant, session, seconds=10.0, countdown=3.0):
        self.participant, self.session = participant, session
        self.folder = Path(data) / "videos" / participant / session
        self.seconds, self.countdown = seconds, countdown
        self.state, self.label, self.since = "ready", None, 0.0
        self.writer, self.saved = None, []
        self.message = "Press 1-6 to record an action"

    def press(self, key, t):
        if self.state != "ready":
            if key == "esc":
                self.cancel("Cancelled, nothing saved")
        elif key in KEYS:
            self.state, self.label, self.since = "countdown", KEYS[key], t
        elif key == "u" and self.saved:
            path = self.saved.pop()
            path.unlink(missing_ok=True)
            path.with_suffix(".json").unlink(missing_ok=True)
            self.message = f"Deleted {path.name}"

    def cancel(self, message="Cancelled"):
        if self.writer:
            self.writer.discard()
        self.writer, self.state, self.message = None, "ready", message

    def frame(self, image, t, fps=30.0):
        if self.state == "countdown" and t - self.since >= self.countdown:
            size = (image.shape[1], image.shape[0])
            info = {"participant": self.participant, "session": self.session}
            self.writer = ClipWriter(self.folder, self.label, info, size, fps)
            self.state, self.since = "recording", t
        if self.state == "recording":
            self.writer.write(image, t)
            if t - self.since >= self.seconds:
                path, frames = self.writer.finish(), len(self.writer.times)
                self.writer, self.state = None, "ready"
                if path:
                    self.saved.append(path)
                    self.message = f"Saved {self.label}: {frames} frames. U deletes it"
                    print("Saved", path)
                else:
                    self.message = "Too few frames, nothing saved"

    def counts(self):
        return {label: sum(p.name.startswith(label + "_") for p in self.saved) for label in KEYS.values()}


def text(image, words, x, y, colour=WHITE, size=0.6, weight=1):
    (w, h), below = cv2.getTextSize(words, cv2.FONT_HERSHEY_SIMPLEX, size, weight)
    cv2.rectangle(image, (x - 5, y - h - 4), (x + w + 5, y + below), (35, 35, 35), -1)
    cv2.putText(image, words, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, colour, weight, cv2.LINE_AA)


def draw(image, collector, found, t, fps, has_detector=True):
    """Mirrored preview with the skeleton, the keys and the current state."""
    view = image.copy()
    h, w = view.shape[:2]
    if found:
        points = [(int(x * w), int(y * h), v) for x, y, _, v in found[1]]
        for a, b in BONES:
            if min(points[a][2], points[b][2]) >= 0.5:
                cv2.line(view, points[a][:2], points[b][:2], GREEN, 2)
    view = cv2.flip(view, 1)
    text(view, f"{collector.participant}   {fps:.0f} FPS", 12, 26)
    counts = collector.counts()
    for i, (key, label) in enumerate(KEYS.items()):
        active = collector.state != "ready" and collector.label == label
        text(view, f"{key} {label.capitalize()}: {counts[label]}", 12, 58 + i * 24, AMBER if active else WHITE, 0.55)

    if collector.state == "countdown":
        left = max(1, int(collector.countdown - (t - collector.since) + 0.999))
        text(view, f"{collector.label.upper()} in {left}", w // 2 - 130, h // 2, AMBER, 1.2, 2)
        note, colour = "Start moving now and keep going until it stops", AMBER
    elif collector.state == "recording":
        left = max(0.0, collector.seconds - (t - collector.since))
        cv2.circle(view, (w - 30, 26), 10, RED, -1)
        note, colour = f"Recording {collector.label}: {left:.0f} s left (Esc cancels)", RED
    elif not has_detector:
        note, colour = "Pose preview off: run python scripts/download_model.py", AMBER
    elif not found:
        note, colour = "No person found. Face the camera in good light", AMBER
    elif min(found[1][27, 3], found[1][28, 3]) < 0.5:
        note, colour = "Step back until your feet are in view", AMBER
    else:
        note, colour = "Whole body in view", GREEN
    text(view, note, 12, h - 40, colour)
    text(view, collector.message + "   Q quits", 12, h - 14, size=0.5)
    return view


def run(camera, collector, detector):
    start = last = time.monotonic()
    fps, failures = 30.0, 0
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, 960, 720)
    cv2.setWindowProperty(WINDOW, cv2.WND_PROP_TOPMOST, 1)  # it opens behind the browser otherwise
    while True:
        ok, image = camera.read()
        t = time.monotonic() - start
        if not ok:
            failures += 1
            if failures > 30:
                sys.exit("The webcam stopped sending frames. The clip being recorded was not saved.")
            time.sleep(0.03)
            continue
        failures = 0
        now = time.monotonic()
        fps += 0.1 * (1 / max(now - last, 1e-3) - fps)
        last = now
        collector.frame(image, t, min(60.0, max(5.0, fps)))
        # While recording, every bit of time goes to capturing frames.
        found = detector.detect(image, t) if detector and collector.state != "recording" else None
        cv2.imshow(WINDOW, draw(image, collector, found, t, fps, detector is not None))
        code = cv2.waitKey(1) & 0xFF
        key = "esc" if code == 27 else chr(code).lower() if code < 128 else ""
        if key == "q" or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            return
        collector.press(key, t)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--participant", help="a short ID for the person, the same one every time")
    parser.add_argument("--seconds", type=float, default=10, help="length of each clip")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--data", type=Path, default=DATA)
    args = parser.parse_args()
    if not MIN_SECONDS < args.seconds <= 60:
        sys.exit("--seconds must be more than 2 and at most 60.")
    participant = safe_name(args.participant or input("Person ID (for example p1): "), "").lower()
    if participant in ("", "item"):
        sys.exit("A person ID is needed, using letters and numbers.")

    from backend.services.pose_detection import ModelMissing, PoseDetector
    try:
        detector = PoseDetector()
    except ModelMissing as exc:
        print(exc)
        detector = None  # recording still works, landmarks are extracted later
    camera = cv2.VideoCapture(args.camera)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not camera.isOpened():
        sys.exit("Could not open the webcam. Stop the camera in RigVerse Studio, close other apps "
                 "that use it, and check Windows camera permissions.")
    collector = Collector(args.data, participant, stamp()[:15], args.seconds)
    try:
        run(camera, collector, detector)
    finally:
        collector.cancel()
        camera.release()
        cv2.destroyAllWindows()
        if detector:
            detector.close()
    print(f"Session finished: {len(collector.saved)} clips saved for {participant}.")


if __name__ == "__main__":
    main()
