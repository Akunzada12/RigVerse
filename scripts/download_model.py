"""Download Google's MediaPipe Pose Landmarker Lite model (about 6 MB) into models/."""
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
       "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task")
TARGET = Path(__file__).resolve().parents[1] / "models" / "pose_landmarker_lite.task"


def main():
    if TARGET.exists():
        print("Pose model already present:", TARGET)
        return
    print("Downloading", URL)
    try:
        with urllib.request.urlopen(URL, timeout=60) as response:
            data = response.read()
        if not zipfile.is_zipfile(io.BytesIO(data)):
            raise ValueError("the server did not return a model file")
    except Exception as exc:
        sys.exit(f"Download failed: {exc}\nOpen the URL above in a browser and save the file as:\n{TARGET}")
    TARGET.parent.mkdir(exist_ok=True)
    TARGET.write_bytes(data)
    print(f"Saved {len(data) / 1e6:.1f} MB to {TARGET}")


if __name__ == "__main__":
    main()
