"""Generated motion is used here only to test the code, always in temporary folders."""
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.routes import training
from backend.services.action_recognition import ACTIONS
from backend.services.feature_extraction import feature_names
from backend.services.pipeline import Pipeline
from ml import build_features, collect, progress, synthetic, train


def record(collector, key, t0, seconds=3.0, fps=20):
    image = np.zeros((240, 320, 3), np.uint8)
    collector.press(key, t0)
    for i in range(int((collector.countdown + seconds) * fps) + 2):
        collector.frame(image, t0 + i / fps, fps)


def fake_clips(data, groups, seconds=4):
    """Landmark files as an import would leave them."""
    rng = np.random.default_rng(5)
    for participant, session in groups:
        person = synthetic.random_person(rng)
        for label in ACTIONS:
            t, world, image = synthetic.generate(label, rng, seconds, fps=20, person=person)
            folder = data / "imported" / participant
            folder.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(folder / f"{label}_{session}.npz", t=t, world=world, image=image, aspect=4 / 3,
                                label=label, participant=participant, session=session)


def test_recorder_saves_labelled_clips_with_real_times(tmp_path):
    c = collect.Collector(tmp_path, "ali", "s1", seconds=3.0)
    for n, key in enumerate(collect.KEYS):
        record(c, key, n * 10.0)
    assert sorted(c.counts()) == sorted(ACTIONS) and set(c.counts().values()) == {1}
    info = json.loads(c.saved[0].with_suffix(".json").read_text())
    assert (info["label"], info["participant"], info["session"]) == ("walking", "ali", "s1")
    assert info["times"][0] == 0 and info["times"][-1] == pytest.approx(3.0, abs=0.06)
    assert sorted(build_features.inventory(tmp_path)) == sorted((a, "ali", "s1") for a in ACTIONS)


def test_cancelled_and_deleted_clips_leave_nothing(tmp_path):
    c = collect.Collector(tmp_path, "ali", "s1", seconds=3.0)
    c.press("1", 0)
    for i in range(80):
        c.frame(np.zeros((240, 320, 3), np.uint8), i / 20)
    assert c.state == "recording"
    c.press("esc", 4)
    record(c, "2", 10)
    c.press("u", 20)
    assert not [p for p in tmp_path.rglob("*") if p.is_file()]


def test_video_to_csv_uses_recorded_times_and_caches(tmp_path, monkeypatch):
    from ml import extract_landmarks
    made = []

    class Detector:
        def __init__(self):
            made.append(self)
            _, w, i = synthetic.generate("waving", np.random.default_rng(1), 10, fps=20)
            self.frames = iter(zip(w, i))

        def detect(self, image, t):
            return next(self.frames)

        def close(self):
            pass

    monkeypatch.setattr(extract_landmarks, "PoseDetector", Detector)
    c = collect.Collector(tmp_path, "ali", "s1", seconds=3.0)
    record(c, "2", 0)
    table = build_features.build(tmp_path)
    build_features.build(tmp_path)
    assert len(made) == 1  # the second run used the saved landmarks
    assert list(table.columns) == build_features.META + feature_names()
    assert set(table["label"]) == {"waving"} and set(table["session"]) == {"s1"}
    assert np.isfinite(table[feature_names()].to_numpy()).all()
    clip, = build_features.load_recordings(tmp_path)
    assert clip.t[-1] == pytest.approx(3.0, abs=0.06)
    c.press("u", 100)  # deleting the video removes it from the dataset
    with pytest.raises(SystemExit):
        build_features.build(tmp_path)
    assert progress.read(tmp_path)["features"]["state"] == "failed"


def test_training_features_equal_live_features():
    t, world, image = synthetic.generate("clapping", np.random.default_rng(2), 1.55, fps=20)
    t, world, image = t[:31], world[:31], image[:31]  # exactly one 1.5 s window
    clip = build_features.Recording(t, world, image, 4 / 3, "clapping", "a", "s", "c")
    (_, vector), *_ = build_features.windows(clip)
    pipeline = Pipeline()
    for ti, w, i in zip(t, world, image):
        pipeline.process(ti, (w, i))
    assert np.allclose(vector, pipeline.recognizer.window.vector())


def test_windows_do_not_bridge_a_lost_person():
    t, world, image = synthetic.generate("idle", np.random.default_rng(2), 6, fps=20)
    keep = (t < 2) | (t > 4)
    clip = build_features.Recording(t[keep], world[keep], image[keep], 4 / 3, "idle", "a", "s", "c")
    for start, _ in build_features.windows(clip):
        assert start + 1.0 <= 2 or start >= 4


def test_split_plan():
    clips = [(a, p, "s") for a in ACTIONS for p in "abc"]
    assert train.plan_split(clips) == {"by": "participant", "coverage": dict.fromkeys(ACTIONS, 3), "problems": []}
    one = [(a, "a", s) for a in ACTIONS for s in "123"]
    assert train.plan_split(one)["by"] == "session" and not train.plan_split(one)["problems"]
    assert train.plan_split(one[:-1])["problems"] == ["Idle: 2 of 3 sessions recorded"]
    assert len(train.plan_split([])["problems"]) == 6


@pytest.mark.parametrize("groups,by", [
    ([("p1", "a"), ("p2", "a"), ("p3", "a"), ("p4", "a")], "participant"),
    ([("p1", "a"), ("p1", "b"), ("p1", "c")], "session"),
])
def test_training_keeps_groups_apart_and_saves_models(tmp_path, groups, by):
    fake_clips(tmp_path / "data", groups)
    table = build_features.build(tmp_path / "data")
    report = train.train(table, progress.Stage(tmp_path / "data", "train"), tmp_path / "models")
    assert report["split_by"] == by and report["subject_independent"] == (by == "participant")
    assert report["groups_test"] and not set(report["groups_train"]) & set(report["groups_test"])
    assert len(report["groups_train"]) + len(report["groups_test"]) == len(groups)
    assert sum(map(sum, report["confusion_matrix"])) == report["windows_test"]
    import joblib
    for name in ("random_forest", "svm", "knn", "action_model"):
        bundle = joblib.load(tmp_path / "models" / f"{name}.joblib")
        assert bundle["model"].predict_proba(table[feature_names()].to_numpy()[:1]).shape == (1, 6)


def test_too_little_data_is_refused(tmp_path):
    fake_clips(tmp_path / "data", [("p1", "a"), ("p1", "b")])
    table = build_features.build(tmp_path / "data")
    with pytest.raises(SystemExit, match="Not enough recordings"):
        train.train(table, progress.Stage(tmp_path / "data", "train"), tmp_path / "models")
    assert not (tmp_path / "models").exists()


def test_dashboard_api(tmp_path, monkeypatch):
    monkeypatch.setattr(build_features, "DATA", tmp_path)
    monkeypatch.setattr(training, "current", {"name": None, "process": None})
    started = []
    monkeypatch.setattr(training.subprocess, "Popen", lambda command, **_: started.append(command) or Running())

    class Running:
        def poll(self):
            return None

    record(collect.Collector(tmp_path, "ali", "s1"), "1", 0, 11)
    with TestClient(app) as client:
        assert "<title>RigVerse Training</title>" in client.get("/training.html").text
        data = client.get("/api/training/overview").json()
        assert data["clips"] == 1 and data["coverage"]["walking"] == 1 and not data["job"]["running"]
        post = lambda **body: client.post("/api/training/run", json=body)
        assert post(job="record", participant="../").status_code == 400
        assert client.post("/api/training/run", json={"job": "train"},
                           headers={"origin": "http://evil.example"}).status_code == 403
        assert not started
        assert post(job="record", participant="--Ali B").status_code == 200
        assert started[0][-2:] == ["--participant", "ali-b"]
        assert post(job="train").status_code == 409
        assert client.get("/api/training/overview").json()["job"]["running"]
