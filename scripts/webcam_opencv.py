"""Stand-alone OpenCV demo: live webcam with the 33 MediaPipe landmarks. Press Q to quit."""
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.services.pose_detection import PoseDetector  # noqa: E402

BONES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
         (23, 25), (25, 27), (24, 26), (26, 28), (27, 31), (28, 32)]


def main():
    detector = PoseDetector()
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        sys.exit("Could not open the webcam. Close other apps using it and check camera permissions.")
    last = time.time()
    while True:
        ok, frame = camera.read()
        if not ok:
            break
        found = detector.detect(frame, time.time())
        if found:
            h, w = frame.shape[:2]
            points = [(int(x * w), int(y * h)) for x, y, *_ in found[1]]
            for a, b in BONES:
                cv2.line(frame, points[a], points[b], (80, 220, 120), 2)
            for p in points:
                cv2.circle(frame, p, 3, (40, 120, 255), -1)
        now = time.time()
        cv2.putText(frame, f"{1 / max(now - last, 1e-3):.0f} FPS", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        last = now
        cv2.imshow("RigVerse pose check (Q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
