"""Standard humanoid skeleton shared by the Blender rig generator, retargeting and export.

Coordinates follow glTF / Three.js: +Y up, +Z out of the screen (character faces +Z),
+X is the character's left. Rest pose is a T-pose.
"""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


@lru_cache
def load_characters():
    return json.loads((ROOT / "config" / "characters.json").read_text())


@lru_cache
def skeleton(character_id):
    """Return an ordered dict {bone: (parent, head, tail)}; parents come before children."""
    c = load_characters()[character_id]
    hip_y = c["ankle"] + c["legLower"] + c["legUpper"]
    spine_y = hip_y + c["spine"] * 0.35
    chest_y = hip_y + c["spine"]
    neck_y = chest_y + c["chest"]
    head_y = neck_y + c["neck"]
    arm_y = neck_y - 0.04
    p = lambda x, y, z=0.0: np.array([x, y, z], float)
    bones = {
        "hips": (None, p(0, hip_y), p(0, spine_y)),
        "spine": ("hips", p(0, spine_y), p(0, chest_y)),
        "chest": ("spine", p(0, chest_y), p(0, neck_y)),
        "neck": ("chest", p(0, neck_y), p(0, head_y)),
        "head": ("neck", p(0, head_y), p(0, head_y + c["head"])),
    }
    for side, s in (("L", 1.0), ("R", -1.0)):
        sx = s * c["shoulderWidth"] / 2
        ex = sx + s * c["armUpper"]
        wx = ex + s * c["armLower"]
        hx = s * c["hipWidth"] / 2
        knee_y = c["ankle"] + c["legLower"]
        bones.update({
            f"shoulder_{side}": ("chest", p(s * 0.04, arm_y), p(sx, arm_y)),
            f"upperArm_{side}": (f"shoulder_{side}", p(sx, arm_y), p(ex, arm_y)),
            f"forearm_{side}": (f"upperArm_{side}", p(ex, arm_y), p(wx, arm_y)),
            f"hand_{side}": (f"forearm_{side}", p(wx, arm_y), p(wx + s * c["hand"], arm_y)),
            f"thigh_{side}": ("hips", p(hx, hip_y), p(hx, knee_y)),
            f"shin_{side}": (f"thigh_{side}", p(hx, knee_y), p(hx, c["ankle"])),
            f"foot_{side}": (f"shin_{side}", p(hx, c["ankle"]), p(hx, 0.035, c["foot"])),
        })
    return bones


def rest_direction(character_id, bone):
    _, head, tail = skeleton(character_id)[bone]
    d = tail - head
    return d / np.linalg.norm(d)


def forward_kinematics(character_id, local_rotations, root_offset=(0, 0, 0)):
    """Local rotations -> (world delta rotation, world head, world tail) per bone."""
    from backend.utils.helpers import IDENTITY, q_mul, q_rotate

    skel = skeleton(character_id)
    out = {}
    for name, (parent, head, tail) in skel.items():
        local = local_rotations.get(name, IDENTITY)
        if parent is None:
            world, pos = local, head + np.asarray(root_offset, float)
        else:
            pw, ph, _ = out[parent]
            world = q_mul(pw, local)
            pos = ph + q_rotate(pw, head - skel[parent][1])
        out[name] = (world, pos, pos + q_rotate(world, tail - head))
    return out
