"""Live WebSocket: webcam frames (or test motion) in, character pose out."""
import asyncio
import json
import time
from urllib.parse import urlparse

import cv2
import numpy as np
import psutil
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from backend.services.action_recognition import ACTIONS, current_model
from backend.services.pipeline import Pipeline
from backend.services.pose_detection import PoseDetector
from backend.utils import storage
from ml import synthetic

router = APIRouter()
LOCAL_HOSTS = {"localhost", "127.0.0.1", "testserver"}


class Usage:
    """Load of this server process, sampled once a second because shorter samples are mostly noise."""

    def __init__(self):
        self.process = psutil.Process()
        self.process.cpu_percent()  # the first call only starts the measurement
        self.sampled, self.value = time.monotonic(), {"cpu": None, "memory_mb": None}

    def read(self):
        if time.monotonic() - self.sampled >= 1.0:
            self.sampled = time.monotonic()
            self.value = {"cpu": round(self.process.cpu_percent() / psutil.cpu_count(), 1),  # % of all cores
                          "memory_mb": round(self.process.memory_info().rss / 1e6)}
        return self.value


class Session:
    def __init__(self, model_bundle):
        self.pipeline = Pipeline(model_bundle, live=True)
        self.detector = None
        self.usage = Usage()
        self.start = time.monotonic()
        self.capture = None  # (label, participant, samples)
        self.person = synthetic.random_person(np.random.default_rng(1))
        self.person.update(yaw=0.0, x=0.0, noise=0.0, tilt=0.0)
        self.style = dict(freq=1.0, amp=1.0, phase=0.0, hand="R", high=0.7, march=True)

    def now(self):
        return time.monotonic() - self.start

    def camera_frame(self, data):
        t0 = time.perf_counter()
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Could not decode the camera frame")
        if self.detector is None:
            self.detector = PoseDetector()
        t = self.now()
        landmarks = self.detector.detect(frame, t)
        t1 = time.perf_counter()
        aspect = frame.shape[1] / frame.shape[0]
        if self.capture is not None and landmarks is not None:
            self.capture[2].append((t, landmarks[0], landmarks[1], aspect))
        result = self.pipeline.process(t, landmarks, aspect)
        return self.package(result, landmarks, t0, t1)

    def test_frame(self, action):
        t0 = time.perf_counter()
        t = self.now()
        pose = synthetic.pose_at(action if action in ACTIONS else "idle", t, self.style)
        landmarks = synthetic.landmarks_from_pose(self.person, *pose)
        result = self.pipeline.process(t, landmarks)
        return self.package(result, landmarks, t0, t0)

    def package(self, result, landmarks, t0, t1):
        result.pop("observed")
        result["type"] = "pose"
        result["landmarks"] = [] if landmarks is None else \
            [[round(float(v), 3) for v in (p[0], p[1], p[3])] for p in landmarks[1]]
        legs = landmarks is not None and min(landmarks[1][27, 3], landmarks[1][28, 3]) >= 0.5
        result["legs_visible"] = bool(legs)
        result["detect_ms"] = round((t1 - t0) * 1000, 1)
        result["server_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        result.update(self.usage.read())
        result["captured"] = len(self.capture[2]) if self.capture else None
        return result

    def command(self, message):
        kind = message.get("type")
        if kind == "settings":
            previous = self.pipeline.settings.character
            if self.pipeline.settings.update(message).character != previous:
                self.pipeline.pose.clear()
                self.pipeline.basic_pose.clear()
        elif kind == "calibrate":
            if not self.pipeline.calibrate():
                return {"type": "notice", "message": "Calibration needs your shoulders and hips in view."}
            degrees = np.degrees(self.pipeline.settings.tilt)
            return {"type": "notice", "message": f"Calibrated: removed {degrees:.0f} degrees of lean."}
        elif kind == "reset":
            self.pipeline.reset()
            self.pipeline.settings.tilt = 0.0
        elif kind == "capture_start" and message.get("label") in ACTIONS:
            self.capture = (message["label"], message.get("participant", "p1"), [])
        elif kind == "capture_stop" and self.capture:
            label, participant, samples = self.capture
            self.capture = None
            if len(samples) < 8 or samples[-1][0] - samples[0][0] < 1.0:
                return {"type": "error", "message": "Take too short or nobody detected - nothing saved."}
            path = storage.save_capture(label, participant, samples)
            return {"type": "saved", "frames": len(samples), "file": path.name}
        return None


@router.websocket("/ws/live")
async def live(socket: WebSocket):
    origin = socket.headers.get("origin")
    if origin and urlparse(origin).hostname not in LOCAL_HOSTS:
        await socket.close(code=1008)  # other websites must not reach the local server
        return
    await socket.accept()
    session = Session(current_model(socket.app.state))
    try:
        while True:
            packet = await socket.receive()
            if packet["type"] == "websocket.disconnect":
                break
            try:
                if packet.get("bytes") is not None:
                    reply = await asyncio.to_thread(session.camera_frame, packet["bytes"])
                else:
                    message = json.loads(packet["text"])
                    if message.get("type") == "test_frame":
                        reply = session.test_frame(message.get("action"))
                    else:
                        reply = session.command(message)
            except Exception as exc:  # report to the dashboard instead of dropping the socket
                reply = {"type": "error", "message": str(exc)}
            if reply:
                await socket.send_json(reply)
    except WebSocketDisconnect:
        pass
    finally:
        session.pipeline.recognizer.close()
        if session.detector:
            session.detector.close()
