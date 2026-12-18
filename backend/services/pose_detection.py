"""MediaPipe Pose Landmarker Lite wrapper (33 landmarks)."""
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "models" / "pose_landmarker_lite.task"


class ModelMissing(RuntimeError):
    pass


class PoseDetector:
    def __init__(self, model_path=MODEL_PATH):
        if not Path(model_path).exists():
            raise ModelMissing("Pose model not found. Run:  python scripts/download_model.py")
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self._mp = mp
        options = vision.PoseLandmarkerOptions(
            # Load from memory: avoids MediaPipe path problems with spaces/Unicode on Windows.
            base_options=BaseOptions(model_asset_buffer=Path(model_path).read_bytes()),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
        )
        self._landmarker = vision.PoseLandmarker.create_from_options(options)
        self._last_ms = -1

    def detect(self, bgr, timestamp_s):
        """Return (world[33,4], image[33,4]) with visibility in column 3, or None."""
        self._last_ms = max(self._last_ms + 1, int(timestamp_s * 1000))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(image, self._last_ms)
        if not result.pose_landmarks:
            return None
        pack = lambda lms: np.array([[p.x, p.y, p.z, p.visibility or 0.0] for p in lms], float)
        return pack(result.pose_world_landmarks[0]), pack(result.pose_landmarks[0])

    def close(self):
        self._landmarker.close()
