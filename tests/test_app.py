import io
import importlib.util
import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.routes import animation, video
from backend.services.action_recognition import ActionRecognizer
from backend.services.pipeline import Pipeline
from backend.utils import storage
from backend.utils.bvh import to_bvh
from ml import build_features, synthetic, train


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "RECORDINGS", tmp_path / "rec")
    monkeypatch.setattr(storage, "DATASET", tmp_path / "data")
    with TestClient(app) as c:
        yield c


def clip(character="max", action="waving", seconds=2):
    t, world, image = synthetic.generate(action, np.random.default_rng(0), seconds, fps=30)
    pipeline = Pipeline()
    pipeline.settings.character = character
    frames = [pipeline.process(ti, (w, i)) for ti, w, i in zip(t, world, image)]
    return {"name": "test", "character": character,
            "frames": [{k: f[k] for k in ("t", "root", "bones", "action", "basic")} for f in frames]}


def test_classifier_recognises_unseen_synthetic_people():
    rng = np.random.default_rng(100)
    X, y = [], []
    for p in range(6):
        person = synthetic.random_person(rng)
        for label in synthetic.ACTIONS * 3:
            clip = build_features.Recording(*synthetic.generate(label, rng, 3.5, person=person), 4 / 3, label, str(p), "s", "c")
            for _, vector in build_features.windows(clip):
                X.append(vector)
                y.append(label)
    model = train.models()["Random Forest"].fit(X, y)
    for action in synthetic.ACTIONS:
        recognizer = ActionRecognizer({"model": model})
        for t, w, i in zip(*synthetic.generate(action, rng, 4)):
            label, _ = recognizer.update(t, w, i, 4 / 3)
        assert label == action


def test_pages_and_status(client):
    assert "RigVerse" in client.get("/").text
    assert client.get("/assets/characters/pip.glb").content[:4] == b"glTF"
    assert set(client.get("/api/status").json()["characters"]) == {"max", "bolt", "pip"}


def test_save_load_and_export(client):
    data = clip()
    name = client.post("/api/recordings", json=data).json()["name"]
    assert client.get("/api/recordings").json() == [name]
    assert client.get(f"/api/recordings/{name}").json()["frames"] == data["frames"]
    older = [{k: v for k, v in f.items() if k != "basic"} for f in data["frames"]]  # saved before comparison existed
    old_name = client.post("/api/recordings", json=dict(data, frames=older)).json()["name"]
    assert client.get(f"/api/recordings/{old_name}").json()["frames"] == older
    assert client.get("/api/recordings/..%2F..%2Frequirements").status_code == 404
    bvh = client.post("/api/export/bvh", json=data).text
    assert bvh.startswith("HIERARCHY") and "MOTION" in bvh
    assert client.post("/api/export/bvh", json=dict(data, character="nobody")).status_code == 400


def test_model_report(client, tmp_path, monkeypatch):
    monkeypatch.setattr(animation, "REPORT_PATH", tmp_path / "report.json")
    assert client.get("/api/model-report").json() is None
    (tmp_path / "report.json").write_text('{"best": "SVM"}')
    assert client.get("/api/model-report").json() == {"best": "SVM"}


def test_server_load_is_reported(client):
    with client.websocket_connect("/ws/live") as ws:
        ws.send_json({"type": "test_frame", "action": "idle"})
        assert ws.receive_json()["cpu"] is None  # nothing measured yet
        time.sleep(1.1)
        ws.send_json({"type": "test_frame", "action": "idle"})
        reply = ws.receive_json()
        assert 0 <= reply["cpu"] <= 100 and reply["memory_mb"] > 10


def test_websocket_test_motion_and_origin_check(client):
    with client.websocket_connect("/ws/live") as ws:
        ws.send_json({"type": "settings", "character": "bolt"})
        ws.send_json({"type": "test_frame", "action": "waving"})
        reply = ws.receive_json()
        assert reply["type"] == "pose" and reply["detected"] and len(reply["bones"]) == 19
        ws.send_bytes(b"not a jpeg")
        assert ws.receive_json()["type"] == "error"
    with pytest.raises(Exception):
        with client.websocket_connect("/ws/live", headers={"origin": "http://evil.example"}) as ws:
            ws.receive_json()


class FakeDetector:
    """Stands in for MediaPipe so video and camera paths can be tested without the model file."""

    def __init__(self, *args):
        self.frames = zip(*synthetic.generate("waving", np.random.default_rng(1), 30, fps=30)[1:])

    def detect(self, image, t):
        return next(self.frames)

    def close(self):
        pass


def test_video_upload(client, tmp_path, monkeypatch):
    monkeypatch.setattr(video, "PoseDetector", FakeDetector)
    path = tmp_path / "v.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (320, 240))
    for _ in range(45):
        writer.write(np.zeros((240, 320, 3), np.uint8))
    writer.release()
    response = client.post("/api/video", files={"file": ("v.mp4", path.read_bytes())},
                           data={"character": "pip"})
    assert response.status_code == 200 and len(response.json()["frames"]) == 45
    bad = client.post("/api/video", files={"file": ("v.mp4", io.BytesIO(b"junk"))})
    assert bad.status_code == 400


def test_camera_capture_saves_training_data(client, monkeypatch):
    from backend.routes import pose
    monkeypatch.setattr(pose, "PoseDetector", FakeDetector)
    clock = iter(np.arange(0, 1000, 0.02))
    monkeypatch.setattr(pose.Session, "now", lambda self: float(next(clock)) * 2)
    jpeg = cv2.imencode(".jpg", np.zeros((240, 320, 3), np.uint8))[1].tobytes()
    with client.websocket_connect("/ws/live") as ws:
        ws.send_json({"type": "capture_start", "label": "waving", "participant": "../ali"})
        for _ in range(40):
            ws.send_bytes(jpeg)
            assert ws.receive_json()["type"] == "pose"
        ws.send_json({"type": "capture_stop"})
        assert ws.receive_json()["type"] == "saved"
    assert storage.dataset_summary() == {"ali": {"waving": 1}}
    clip, = build_features.load_recordings(storage.DATASET.parent)
    assert clip.label == "waving" and clip.participant == "ali" and len(clip.t) == 40
    assert len(clip.session) == 8  # the day it was recorded


@pytest.mark.skipif(importlib.util.find_spec("bpy") is None, reason="needs bpy")
def test_bvh_matches_our_skeleton_in_blender(tmp_path):
    import bpy

    from backend.services.rigging import forward_kinematics

    data = clip(action="squatting", seconds=2)
    path = tmp_path / "a.bvh"
    path.write_text(to_bvh("max", data["frames"]))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.render.fps = 30
    bpy.ops.import_anim.bvh(filepath=str(path), global_scale=0.01)
    rig = bpy.context.object
    index = 40  # output frame 40 = 40/30 s, exactly on an input frame
    bpy.context.scene.frame_set(index + 1)
    frame = data["frames"][index]
    world = {b: np.array(q) for b, q in frame["bones"].items()}
    from backend.services.rigging import skeleton
    from backend.utils.helpers import q_inv, q_mul
    skel = skeleton("max")
    locals_ = {b: (q_mul(q_inv(world[p]), world[b]) if p else world[b]) for b, (p, _, _) in skel.items()}
    expected = forward_kinematics("max", {b: q / np.linalg.norm(q) for b, q in locals_.items()}, frame["root"])
    for bone in ("hand_L", "hand_R", "foot_L", "foot_R", "head"):
        got = rig.matrix_world @ rig.pose.bones[bone].head
        x, y, z = expected[bone][1]
        assert np.allclose(got, (x, -z, y), atol=0.005), bone
