"""Action-aware cartoon enhancement. Rule based, and faded out when the action is unsure."""
from backend.utils.helpers import IDENTITY, q_inv, q_mul, q_pow, q_slerp

# gain > 1 widens motion. "mean": around the recent average pose. "rest": around the T-pose.
PROFILES = {
    "waving": {"mean": {"upperArm": 1.15, "forearm": 1.6, "hand": 1.4}},
    "jumping": {"mean": {"upperArm": 1.2, "forearm": 1.1}, "jump": 1.8},
    "walking": {"mean": {"thigh": 1.2, "shin": 1.1, "upperArm": 1.3}},
    "clapping": {"mean": {"upperArm": 1.05, "forearm": 1.15}},
    "squatting": {"rest": {"thigh": 1.15, "shin": 1.15}},
    "idle": {},
}


class Enhancer:
    def __init__(self):
        self.reset()

    def reset(self):
        self.mean = {}
        self.weight = {a: 0.0 for a in PROFILES}

    def apply(self, locals_, action, intensity, dt):
        """Return (enhanced rotations, jump-height multiplier)."""
        for name in self.weight:  # fade in/out so switching actions never pops
            target = 1.0 if name == action else 0.0
            self.weight[name] += (target - self.weight[name]) * min(1.0, dt / 0.25)

        def gain(kind, part):
            return 1.0 + intensity * sum(
                w * (PROFILES[a].get(kind, {}).get(part, 1.0) - 1.0) for a, w in self.weight.items())

        out = {}
        for bone, q in locals_.items():
            part = bone.split("_")[0]
            mean = q_slerp(self.mean.get(bone, q), q, dt / (0.8 + dt))
            self.mean[bone] = mean
            widened = q_mul(mean, q_pow(q_mul(q_inv(mean), q), gain("mean", part)))
            rest_gain = gain("rest", part)
            out[bone] = q_pow(widened, rest_gain) if abs(rest_gain - 1) > 1e-3 else widened
        jump = 1.0 + intensity * sum(
            w * (PROFILES[a].get("jump", 1.0) - 1.0) for a, w in self.weight.items())
        return out, jump
