"""Uploaded video -> animation clip."""
import tempfile
from pathlib import Path

import cv2
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile

from backend.services.action_recognition import current_model
from backend.services.pipeline import Pipeline, Settings
from backend.services.pose_detection import ModelMissing, PoseDetector

router = APIRouter()
MAX_BYTES = 300 * 1024 * 1024
MAX_SECONDS = 120


def animate(path, pipeline, detector):
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise HTTPException(400, "OpenCV could not read this video. Try an MP4 file.")
    fps = capture.get(cv2.CAP_PROP_FPS)
    fps = fps if 1 <= fps <= 240 else 30.0
    step = max(1, round(fps / 30))  # process at about 30 FPS
    frames, index, found_any = [], 0, False
    while index / fps <= MAX_SECONDS:
        ok, image = capture.read()
        if not ok:
            break
        if index % step == 0:
            t = index / fps
            landmarks = detector.detect(image, t)
            result = pipeline.process(t, landmarks, image.shape[1] / image.shape[0])
            found_any |= result["detected"]
            frames.append({k: result[k] for k in ("t", "detected", "action", "confidence", "root", "bones", "basic")})
        index += 1
    capture.release()
    if not found_any:
        raise HTTPException(422, "No person was detected in this video.")
    return frames


@router.post("/api/video")
def upload_video(request: Request, file: UploadFile = File(...), character: str = Form("max"),
                 mirror: bool = Form(False), exaggeration: float = Form(1.0), smoothing: float = Form(0.5)):
    settings = Settings().update(dict(character=character, mirror=mirror,
                                      exaggeration=exaggeration, smoothing=smoothing))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / ("upload" + Path(file.filename or "v.mp4").suffix.lower()[:6])
        size = 0
        with path.open("wb") as out:
            while chunk := file.file.read(1 << 20):
                size += len(chunk)
                if size > MAX_BYTES:
                    raise HTTPException(413, "Video is larger than 300 MB.")
                out.write(chunk)
        try:
            detector = PoseDetector()
        except ModelMissing as exc:
            raise HTTPException(503, str(exc)) from exc
        try:
            frames = animate(path, Pipeline(current_model(request.app.state), settings), detector)
        finally:
            detector.close()
    return {"character": settings.character, "frames": frames}
