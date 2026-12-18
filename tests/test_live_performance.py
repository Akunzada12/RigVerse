"""Live-path speed-ups must not change results: fast maths, background classification."""
import time

import numpy as np

from backend.services.action_recognition import ActionRecognizer
from backend.utils.helpers import cross3, q_axis_angle, q_rotate
from ml import synthetic


def test_fast_rotation_matches_numpy():
    rng = np.random.default_rng(0)
    for _ in range(2000):
        q, v, u = q_axis_angle(rng.normal(size=3), rng.uniform(-3, 3)), rng.normal(size=3), rng.normal(size=3)
        t = 2 * np.cross(q[:3], v)
        assert np.allclose(q_rotate(q, v), v + q[3] * t + np.cross(q[:3], t), atol=1e-12)
        assert np.allclose(cross3(u, v), np.cross(u, v), atol=1e-12)


class SlowModel:
    """Stands in for a Random Forest: correct answer, but slow."""
    classes_ = np.array(["clapping", "waving"])

    def predict_proba(self, X):
        time.sleep(0.05)
        return np.array([[0.1, 0.9]])


def frames(seconds=3, fps=30):
    rng = np.random.default_rng(2)
    t, world, image = synthetic.generate("waving", rng, seconds, fps=fps)
    return list(zip(t, world, image))


def test_background_classifier_never_delays_a_frame_and_still_answers():
    recognizer = ActionRecognizer({"model": SlowModel()}, background=True)
    slowest, labels = 0.0, []
    for t, world, image in frames():
        start = time.perf_counter()
        labels.append(recognizer.update(t, world, image, 4 / 3)[0])
        slowest = max(slowest, time.perf_counter() - start)
        time.sleep(1 / 60)  # frames arrive over time, as from a camera
    recognizer.close()
    assert slowest < 0.04  # the 50 ms model call never ran inside a frame
    assert labels[-1] == "waving"


def test_foreground_classifier_gives_the_same_label():
    recognizer = ActionRecognizer({"model": SlowModel()})
    label = None
    for t, world, image in frames():
        label = recognizer.update(t, world, image, 4 / 3)[0]
    assert label == "waving"
