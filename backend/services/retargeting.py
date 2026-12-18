"""Map MediaPipe world landmarks onto the character skeleton.

Only rotations are transferred, so each character keeps its own bone lengths and proportions.
"""
import numpy as np

from backend.services.rigging import rest_direction, skeleton
from backend.utils.helpers import IDENTITY, basis, norm, q_axis_angle, q_inv, q_mul, q_pow, q_rotate, q_slerp, q_between

VISIBLE = 0.5
MIRROR = np.arange(33)
for a, b in [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10)] + [(i, i + 1) for i in range(11, 33, 2)]:
    MIRROR[a], MIRROR[b] = b, a

# Maximum rotation away from the rest pose, degrees (joint constraints).
LIMITS = {"hips": 100, "spine": 40, "chest": 40, "neck": 35, "head": 45, "upperArm": 165,
          "forearm": 150, "hand": 70, "thigh": 125, "shin": 150, "foot": 60}

# bone -> (start landmark(s), end landmark(s), parent bone), character's left side / right side
LIMBS = {
    "upperArm_L": ([11], [13], "chest"), "forearm_L": ([13], [15], "upperArm_L"),
    "hand_L": ([15], [17, 19], "forearm_L"),
    "upperArm_R": ([12], [14], "chest"), "forearm_R": ([14], [16], "upperArm_R"),
    "hand_R": ([16], [18, 20], "forearm_R"),
    "thigh_L": ([23], [25], "hips"), "shin_L": ([25], [27], "thigh_L"), "foot_L": ([27], [31], "shin_L"),
    "thigh_R": ([24], [26], "hips"), "shin_R": ([26], [28], "thigh_R"), "foot_R": ([28], [32], "shin_R"),
}


def to_character_space(world, mirror):
    """MediaPipe (y down, z away) -> Y up, +Z towards viewer; optionally mirrored."""
    p = world[:, :3] * [1.0, -1.0, -1.0]
    vis = world[:, 3]
    if mirror:
        p, vis = p[MIRROR] * [-1.0, 1.0, 1.0], vis[MIRROR]
    return p, vis


def torso_tilt(world):
    """Forward lean of the torso in radians, or None if hips or shoulders are hidden."""
    p, vis = to_character_space(world, False)
    if min(vis[[11, 12, 23, 24]]) < VISIBLE:
        return None
    up = (p[11] + p[12] - p[23] - p[24]) / 2
    return float(np.arctan2(up[2], up[1]))


def solve(character_id, world, mirror=True, tilt=0.0):
    """Return (local rotations, observed limb directions). Untracked bones are omitted."""
    p, vis = to_character_space(world, mirror)
    # Remove camera tilt / depth bias measured during calibration.
    c, s = np.cos(tilt), np.sin(tilt)
    p = p @ np.array([[1, 0, 0], [0, c, s], [0, -s, c]]).T
    ok = lambda *idx: all(vis[i] >= VISIBLE for i in idx)
    mid = lambda ids: p[ids].mean(axis=0)
    locals_, worlds, observed = {}, {}, {}

    def put(name, world_q, parent=None):
        worlds[name] = world_q
        locals_[name] = q_mul(q_inv(worlds.get(parent, IDENTITY)), world_q) if parent else world_q

    if ok(11, 12):
        hips_ok = ok(23, 24)
        up = mid([11, 12]) - mid([23, 24]) if hips_ok else np.array([0.0, 1.0, 0.0])
        hips_q = basis(p[23] - p[24], up) if hips_ok else IDENTITY.copy()
        chest_q = basis(p[11] - p[12], up)
        put("hips", hips_q)
        put("spine", q_slerp(hips_q, chest_q, 0.5), "hips")
        put("chest", chest_q, "spine")
        if ok(0, 7, 8):
            side, forward = p[7] - p[8], norm(p[0] - mid([7, 8]))
            head_q = q_mul(basis(side, np.cross(forward, side)), q_axis_angle([1, 0, 0], -0.25))
            put("neck", q_mul(chest_q, q_pow(q_mul(q_inv(chest_q), head_q), 0.5)), "chest")
            put("head", head_q, "neck")

    for bone, (start, end, parent) in LIMBS.items():
        if not ok(*start, *end):
            continue
        direction = mid(end) - mid(start)
        parent_q = worlds.get(parent, IDENTITY)
        if parent.startswith(("upperArm", "forearm", "thigh", "shin")) and parent not in worlds:
            continue
        rest = rest_direction(character_id, bone)
        local = q_between(rest, q_rotate(q_inv(parent_q), direction))
        locals_[bone] = local
        worlds[bone] = q_mul(parent_q, local)
        observed[bone] = norm(direction)
    return locals_, observed


def apply_limits(locals_):
    out = {}
    for name, q in locals_.items():
        limit = np.radians(LIMITS.get(name.split("_")[0], 180))
        angle = 2 * np.arccos(np.clip(abs(q[3]), 0, 1))
        out[name] = q_pow(q, limit / angle) if angle > limit else q
    return out


class RootTracker:
    """Side-to-side movement and jumping, which hip-centred world landmarks cannot express."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.ground = None

    def update(self, character_id, image, aspect, mirror, dt):
        img = image[:, :2] * [aspect, 1.0]
        hip, shoulders = img[[23, 24]].mean(0), img[[11, 12]].mean(0)
        torso = max(np.linalg.norm(shoulders - hip), 0.05)
        skel = skeleton(character_id)
        torso_char = skel["neck"][1][1] - skel["hips"][1][1]

        x = 0.0
        if image[23, 3] >= VISIBLE and image[24, 3] >= VISIBLE:
            x = float(np.clip((hip[0] - aspect / 2) / torso * torso_char, -1.2, 1.2))
            x = -x if mirror else x

        jump = 0.0
        if image[27, 3] >= VISIBLE and image[28, 3] >= VISIBLE:
            foot_y = max(img[27, 1], img[28, 1])  # the lower foot (image y grows down)
            if self.ground is None:
                self.ground = foot_y
            tau = 0.15 if foot_y > self.ground else 2.5
            self.ground += (foot_y - self.ground) * min(1.0, dt / tau)
            jump = max(0.0, (self.ground - foot_y) / torso - 0.06) * torso_char
        else:
            self.ground = None
        return x, float(jump)
