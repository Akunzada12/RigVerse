"""One animation session: landmarks in, character pose out."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from backend.services import retargeting
from backend.services.action_recognition import ActionRecognizer
from backend.services.exaggeration import Enhancer
from backend.services.rigging import forward_kinematics, load_characters, skeleton
from backend.utils.helpers import IDENTITY, OneEuroFilter, q_slerp


LOST_S = 0.7  # after this long without a person, tracking starts afresh


def lowest_foot(fk):
    return min(min(fk[f][1][1], fk[f][2][1]) for f in ("foot_L", "foot_R"))


@lru_cache
def rest_foot_height(character):
    """Lowest foot point in the rest pose. It never changes, so it is computed once per character."""
    return float(lowest_foot(forward_kinematics(character, {})))


def landmark_cutoff(smoothing):
    """Filter strength for landmarks. Training uses it too, so live and training features match."""
    return 4.0 - 3.5 * smoothing


@dataclass
class Settings:
    character: str = "max"
    mirror: bool = True
    exaggeration: float = 1.0  # 0 = plain motion transfer (baseline)
    smoothing: float = 0.5  # 0..1
    tilt: float = 0.0  # radians, set by calibration

    def update(self, data):
        if data.get("character") in load_characters():
            self.character = data["character"]
        if "mirror" in data:
            self.mirror = bool(data["mirror"])
        for key, high in (("exaggeration", 2.0), ("smoothing", 1.0)):
            if key in data:
                setattr(self, key, float(np.clip(float(data[key]), 0.0, high)))
        return self


class Pipeline:
    def __init__(self, model_bundle=None, settings=None, live=False):
        """live=True for the camera socket: action classification then runs in the background."""
        self.settings = settings or Settings()
        self.recognizer = ActionRecognizer(model_bundle, background=live)
        self.enhancer, self.root = Enhancer(), retargeting.RootTracker()
        self.world_filter, self.image_filter = OneEuroFilter(), OneEuroFilter()
        self.reset()

    def reset(self):
        for part in (self.recognizer, self.enhancer, self.root, self.world_filter, self.image_filter):
            part.reset()
        self.pose, self.basic_pose = {}, {}  # with and without cartoon exaggeration
        self.last_t, self.lost_since = None, None
        self.last_world = None

    def calibrate(self):
        """Call while the person stands straight. Returns False if the torso is not visible."""
        tilt = None if self.last_world is None else retargeting.torso_tilt(self.last_world)
        if tilt is None:
            return False
        self.settings.tilt = float(np.clip(tilt, -0.7, 0.7))
        return True

    def process(self, t, landmarks, aspect=4 / 3):
        """landmarks: (world[33,4], image[33,4]) or None when nobody was detected."""
        s = self.settings
        dt = 1 / 30 if self.last_t is None else float(np.clip(t - self.last_t, 1e-3, 0.25))
        self.last_t = t
        # Need at least both shoulders to say a person is there.
        detected = bool(landmarks is not None and min(landmarks[0][11, 3], landmarks[0][12, 3]) >= 0.5)
        target, basic, observed, action, confidence = {}, {}, {}, "unknown", 0.0
        x = jump = basic_jump = 0.0

        if detected:
            self.lost_since = None
            world, image = landmarks[0].copy(), landmarks[1].copy()
            cutoff = landmark_cutoff(s.smoothing)
            self.world_filter.min_cutoff = self.image_filter.min_cutoff = cutoff
            world[:, :3] = self.world_filter(landmarks[0][:, :3], t)
            image[:, :3] = self.image_filter(landmarks[1][:, :3], t)
            self.last_world = world
            action, confidence = self.recognizer.update(t, world, landmarks[1], aspect)
            target, observed = retargeting.solve(s.character, world, s.mirror, s.tilt)
            basic = retargeting.apply_limits(target)
            target, jump_gain = self.enhancer.apply(target, action, s.exaggeration, dt)
            target = retargeting.apply_limits(target)
            x, basic_jump = self.root.update(s.character, image, aspect, s.mirror, dt)
            jump = basic_jump * jump_gain
        else:
            self.lost_since = t if self.lost_since is None else self.lost_since
            if t - self.lost_since > LOST_S:
                for part in (self.recognizer, self.root, self.world_filter, self.image_filter):
                    part.reset()

        # Ease towards the target (or back to rest for anything not tracked).
        tau = 0.02 + 0.1 * s.smoothing
        alpha = dt / (tau + dt)
        for pose, goals in ((self.pose, target), (self.basic_pose, basic)):
            for bone in skeleton(s.character):
                current = pose.get(bone, IDENTITY)
                goal = goals.get(bone, IDENTITY if detected or t - self.lost_since > LOST_S else current)
                pose[bone] = q_slerp(current, goal, alpha)

        def placed(pose, height):
            fk = forward_kinematics(s.character, pose)
            root = [x, float(rest_foot_height(s.character) - lowest_foot(fk) + height), 0.0]
            return {"root": [round(v, 4) for v in root],
                    # World-space rotation of each bone relative to its rest pose, [x, y, z, w].
                    "bones": {b: [round(float(v), 5) for v in fk[b][0]] for b in fk}}

        return {
            "t": t, "detected": detected, "action": action, "confidence": round(confidence, 3),
            **placed(self.pose, jump),
            "basic": placed(self.basic_pose, basic_jump),  # plain motion transfer, for comparison
            "observed": observed,
        }
