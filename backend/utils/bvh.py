"""Write a recorded animation as BVH (imports into Blender, Unity, MotionBuilder)."""
import numpy as np

from backend.services.rigging import skeleton
from backend.utils.helpers import IDENTITY, q_inv, q_mul, q_rotate, q_slerp

SCALE = 100.0  # centimetres


def euler_zxy(q):
    m = np.column_stack([q_rotate(q, axis) for axis in np.eye(3)])
    x = np.arcsin(np.clip(m[2, 1], -1, 1))
    z = np.arctan2(-m[0, 1], m[1, 1])
    y = np.arctan2(-m[2, 0], m[2, 2])
    return np.degrees([z, x, y])


def to_bvh(character_id, frames, fps=30):
    """frames: [{t, root:[x,y,z], bones:{name: world-delta quaternion}}]"""
    skel = skeleton(character_id)
    children = {name: [c for c, (p, _, _) in skel.items() if p == name] for name in skel}
    order, lines = [], ["HIERARCHY"]

    def fmt(v):
        return " ".join(f"{a:.5f}" for a in v)

    def write(name, depth):
        parent, head, tail = skel[name]
        pad = "  " * depth
        order.append(name)
        offset = head if parent is None else head - skel[parent][1]
        lines.extend([f"{pad}{'ROOT' if parent is None else 'JOINT'} {name}", pad + "{",
                      f"{pad}  OFFSET {fmt(offset * SCALE)}"])
        channels = "Zrotation Xrotation Yrotation"
        if parent is None:
            lines.append(f"{pad}  CHANNELS 6 Xposition Yposition Zposition {channels}")
        else:
            lines.append(f"{pad}  CHANNELS 3 {channels}")
        for child in children[name]:
            write(child, depth + 1)
        if not children[name]:
            lines.extend([f"{pad}  End Site", pad + "  {",
                          f"{pad}    OFFSET {fmt((tail - head) * SCALE)}", pad + "  }"])
        lines.append(pad + "}")

    write("hips", 0)

    times = np.array([f["t"] for f in frames], float)
    times -= times[0]
    count = int(times[-1] * fps) + 1
    lines.extend(["MOTION", f"Frames: {count}", f"Frame Time: {1 / fps:.6f}"])
    quat = lambda i, bone: np.array(frames[i]["bones"].get(bone, IDENTITY), float)
    for n in range(count):
        t = n / fps
        j = min(int(np.searchsorted(times, t, side="right")), len(times) - 1)
        i = max(j - 1, 0)
        u = 0.0 if times[j] == times[i] else float(np.clip((t - times[i]) / (times[j] - times[i]), 0, 1))
        world = {b: q_slerp(quat(i, b), quat(j, b), u) for b in skel}
        root = (1 - u) * np.array(frames[i]["root"]) + u * np.array(frames[j]["root"])
        row = list((skel["hips"][1] + root) * SCALE)
        for bone in order:
            parent = skel[bone][0]
            local = q_mul(q_inv(world[parent]), world[bone]) if parent else world[bone]
            row.extend(euler_zxy(local / np.linalg.norm(local)))
        lines.append(fmt(row))
    return "\n".join(lines) + "\n"
