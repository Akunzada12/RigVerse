"""Live action classification with probability smoothing and an 'unknown' fallback."""
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import joblib
import numpy as np

from backend.services.feature_extraction import FeatureWindow

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "ml" / "models" / "action_model.joblib"
ACTIONS = ["walking", "jumping", "waving", "clapping", "squatting", "idle"]
CONFIDENCE_THRESHOLD = 0.55
log = logging.getLogger("rigverse")


def load_model(path=MODEL_PATH):
    if not Path(path).exists():
        log.warning("No action model at %s - run: python ml/train.py", path)
        return None
    try:
        return joblib.load(path)  # only load model files you trained yourself
    except Exception as exc:  # e.g. trained with a different scikit-learn version
        log.warning("Could not load action model (%s). Retrain with: python ml/train.py", exc)
        return None


def current_model(state):
    """The bundle on the app state, reloaded when training has written a new model file."""
    modified = MODEL_PATH.stat().st_mtime if MODEL_PATH.exists() else None
    if modified != state.model_modified:
        state.model_bundle, state.model_modified = load_model(), modified
    return state.model_bundle


class ActionRecognizer:
    """background=True (live camera): the classifier runs on its own thread, so a slow model (a Random
    Forest takes ~20 ms per call) never delays a frame; each frame uses the latest finished result, at most
    one frame old. background=False (videos, tests): every result is used at once, so output is repeatable."""

    def __init__(self, bundle, interval=0.12, background=False):
        self.bundle, self.interval = bundle, interval
        self.window = FeatureWindow()
        self.worker = ThreadPoolExecutor(max_workers=1) if background and bundle is not None else None
        self.pending = None  # (future, t) of the classification running in the background
        self.reset()

    def reset(self):
        self.window.clear()
        self.probs, self.last_t = None, -1e9
        self.label, self.confidence = "unknown", 0.0
        self.pending = None  # a result still running belongs to the old person: ignore it

    def close(self):
        if self.worker:
            self.worker.shutdown(wait=False, cancel_futures=True)

    def update(self, t, world, image, aspect):
        self.window.push(t, world, image, aspect)
        if self.worker:
            if self.pending and self.pending[0].done():
                future, started = self.pending
                self.pending = None
                if future.exception() is None:
                    self._blend(future.result(), started)
            if self.pending or t - self.last_t < self.interval:
                return self.label, self.confidence
            vector = self.window.vector()
            if vector is not None:
                self.pending = (self.worker.submit(self.bundle["model"].predict_proba, vector[None]), t)
            return self.label, self.confidence
        if self.bundle is None or t - self.last_t < self.interval:
            return self.label, self.confidence
        vector = self.window.vector()
        if vector is None:
            return self.label, self.confidence
        self._blend(self.bundle["model"].predict_proba(vector[None]), t)
        return self.label, self.confidence

    def _blend(self, proba, t):
        """Smooth class probabilities over time and turn them into a label."""
        probs = proba[0]
        alpha = min(1.0, (t - self.last_t) / 0.35)
        self.probs = probs if self.probs is None else self.probs + alpha * (probs - self.probs)
        self.last_t = t
        best = int(np.argmax(self.probs))
        self.confidence = float(self.probs[best])
        self.label = str(self.bundle["model"].classes_[best]) \
            if self.confidence >= CONFIDENCE_THRESHOLD else "unknown"
        return self.label, self.confidence
