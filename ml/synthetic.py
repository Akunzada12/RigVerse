"""Procedural human motion in MediaPipe landmark format.

Used ONLY to (a) bootstrap a demo classifier before real recordings exist and
(b) test the pipeline without a camera. Accuracy measured on this data says nothing
about accuracy on real people and must not be reported as a result.
"""
import numpy as np

ACTIONS = ["walking", "jumping", "waving", "clapping", "squatting", "idle"]
unit = lambda *v: np.array(v, float) / np.linalg.norm(v)


def random_person(rng):
    k = rng.uniform(0.85, 1.12)
    base = dict(torso=0.50, shoulders=0.36, hips=0.22, upper=0.29, fore=0.26, thigh=0.42, shin=0.41)
    person = {key: v * k * rng.uniform(0.93, 1.07) for key, v in base.items()}
    person.update(yaw=rng.uniform(-0.55, 0.55), scale=rng.uniform(0.36, 0.48),
                  noise=rng.uniform(0.008, 0.02), x=rng.uniform(-0.25, 0.25),
                  tilt=rng.uniform(-0.2, 0.45))  # webcam tilt / depth bias
    return person


def motion_style(rng):
    return dict(freq=rng.uniform(0.8, 1.25), amp=rng.uniform(0.75, 1.2), phase=rng.uniform(0, 6.28),
                hand=rng.choice(["L", "R", "both"], p=[0.4, 0.45, 0.15]), high=rng.uniform(0, 1),
                march=rng.random() < 0.6)


def pose_at(action, t, st):
    """Joint angles / limb directions at time t."""
    amp, w = st["amp"], 2 * np.pi * st["freq"]
    sway = 0.02 * np.sin(1.3 * t + st["phase"])
    arms = {s: [unit(k * 0.14, -1, sway), unit(k * 0.08, -1, 0.08 + sway)] for s, k in (("L", 1), ("R", -1))}
    legs = {"L": [0.0, 0.0], "R": [0.0, 0.0]}  # thigh forward flex, knee flex (radians)
    lean, air = 0.02 * np.sin(0.9 * t), 0.0

    if action == "waving":
        osc = 0.65 * amp * np.sin(w * 1.6 * t + st["phase"])
        for s, k in (("L", 1), ("R", -1)):
            if st["hand"] in (s, "both"):
                h = st["high"]
                arms[s] = [unit(k * 0.8, -0.7 + 1.0 * h, 0.3),
                           unit(k * np.sin(osc) + k * 0.15, np.cos(osc), 0.2)]
    elif action == "clapping":
        close = (0.5 + 0.5 * np.sin(w * 2.2 * t + st["phase"])) ** 1.3
        for s, k in (("L", 1), ("R", -1)):
            h = st["high"]
            arms[s] = [unit(k * 0.3, -0.85 + 0.35 * h, 0.45),
                       unit(-k * (0.15 + 0.8 * close * min(amp, 1.05)), 0.15 + 0.5 * h, 0.65)]
    elif action == "walking":
        ph = w * 0.95 * t + st["phase"]
        for s, k in (("L", 1), ("R", -1)):
            swing = k * np.sin(ph)
            flex = max(0.0, swing) * 0.85 * amp if st["march"] else swing * 0.5 * amp
            knee = max(0.0, k * np.sin(ph)) * 1.2 * amp if st["march"] else max(0.0, k * np.cos(ph)) * 1.0
            legs[s] = [flex, knee + 0.05]
            a = -swing * 0.55 * amp
            arms[s] = [unit(k * 0.12, -np.cos(a), np.sin(a)), unit(k * 0.08, -np.cos(a + 0.35), np.sin(a + 0.35))]
    elif action == "squatting":
        depth = (0.5 - 0.5 * np.cos(w * 0.45 * t + st["phase"])) * min(amp, 1.1)
        legs = {s: [1.65 * depth, 2.1 * depth] for s in "LR"}
        lean = 0.6 * depth
        if st["high"] > 0.4:  # arms stretched forward
            a = 1.5 * min(depth * 1.4, 1)
            arms = {s: [unit(k * 0.15, -np.cos(a), np.sin(a))] * 2 for s, k in (("L", 1), ("R", -1))}
    elif action == "jumping":
        p = (t * st["freq"] * 0.8 + st["phase"] / 6.28) % 1.0
        crouch = np.interp(p, [0, 0.2, 0.3, 0.68, 0.8, 1.0], [0, 0.55, 0, 0, 0.45, 0]) * amp
        legs = {s: [0.95 * crouch, 1.4 * crouch] for s in "LR"}
        lean = 0.3 * crouch
        if 0.3 < p < 0.68:
            air = 0.22 * amp * np.sin(np.pi * (p - 0.3) / 0.38)
        a = np.interp(p, [0, 0.2, 0.45, 0.75, 1.0], [0, -0.5, 2.4 * st["high"] + 0.3, 0.2, 0])
        arms = {s: [unit(k * 0.2, -np.cos(a), np.sin(a))] * 2 for s, k in (("L", 1), ("R", -1))}
    return arms, legs, lean, air


def landmarks_from_pose(person, arms, legs, lean, air, aspect=4 / 3):
    """Noise-free (world[33,4], image[33,4]) for one pose."""
    P = np.zeros((33, 3))
    leg_pts, drop = {}, []
    for s, k in (("L", 1), ("R", -1)):
        flex, knee_flex = legs[s]
        hip = np.array([k * person["hips"] / 2, 0, 0])
        knee = hip + person["thigh"] * np.array([0, -np.cos(flex), np.sin(flex)])
        ankle = knee + person["shin"] * np.array([0, -np.cos(flex - knee_flex), np.sin(flex - knee_flex)])
        leg_pts[s] = (hip, knee, ankle)
        drop.append(-ankle[1])
    hip_y = 0.08 + max(drop) + air  # keep the lower foot on the floor
    feet_z = np.mean([leg_pts[s][2][2] for s in "LR"])

    up = np.array([0, np.cos(lean), np.sin(lean)])
    fwd = np.array([0, -np.sin(lean), np.cos(lean)])
    torso_rot = np.column_stack([[1, 0, 0], up, fwd])
    chest = up * person["torso"]
    head = chest + up * 0.22
    P[0] = head + fwd * 0.10 - up * 0.02
    for i, dx in zip((1, 2, 3, 4, 5, 6), (0.02, 0.035, 0.05, -0.02, -0.035, -0.05)):
        P[i] = head + fwd * 0.09 + up * 0.02 + [dx, 0, 0]
    P[7], P[8] = head + [0.075, 0, 0], head - [0.075, 0, 0]
    P[9], P[10] = head + fwd * 0.09 - up * 0.05 + [0.025, 0, 0], head + fwd * 0.09 - up * 0.05 - [0.025, 0, 0]
    for s, k, off in (("L", 1, 0), ("R", -1, 1)):
        sh = chest + [k * person["shoulders"] / 2, 0, 0]
        u, f = (torso_rot @ d for d in arms[s])
        elbow = sh + u * person["upper"]
        wrist = elbow + f * person["fore"]
        P[11 + off], P[13 + off], P[15 + off] = sh, elbow, wrist
        P[17 + off], P[19 + off], P[21 + off] = (wrist + f * 0.08 + [k * 0.02, 0, 0],
                                                 wrist + f * 0.09 - [k * 0.02, 0, 0], wrist + f * 0.05)
        hip, knee, ankle = leg_pts[s]
        P[23 + off], P[25 + off], P[27 + off] = hip, knee, ankle
        P[29 + off], P[31 + off] = ankle + [0, -0.05, -0.05], ankle + [0, -0.06, 0.14]

    c, s_ = np.cos(person["yaw"]), np.sin(person["yaw"])
    rot = np.array([[c, 0, s_], [0, 1, 0], [-s_, 0, c]])
    centred = (P - [0, 0, 0]) @ rot.T
    mid = (centred[23] + centred[24]) / 2
    world = np.ones((33, 4))
    c, s_ = np.cos(person.get("tilt", 0.0)), np.sin(person.get("tilt", 0.0))
    seen = (centred - mid) @ np.array([[1, 0, 0], [0, c, -s_], [0, s_, c]]).T
    world[:, :3] = seen * [1, -1, -1]
    X = centred[:, 0] + person["x"]
    Y = centred[:, 1] + hip_y
    image = np.ones((33, 4))
    image[:, 0] = 0.5 + X * person["scale"] / aspect
    image[:, 1] = 0.95 - Y * person["scale"]
    image[:, 2] = -(centred[:, 2] - mid[2]) * person["scale"] / aspect
    return world, image


def generate(action, rng, seconds=4.0, fps=None, person=None, upper_body_only=False, aspect=4 / 3):
    person = person or random_person(rng)
    fps = fps or rng.uniform(14, 30)
    style = motion_style(rng)
    times = np.arange(int(seconds * fps)) / fps
    worlds, images = [], []
    for t in times:
        world, image = landmarks_from_pose(person, *pose_at(action, t, style), aspect=aspect)
        world[:, :3] += rng.normal(0, person["noise"], (33, 3))
        image[:, :3] += rng.normal(0, person["noise"] * 0.25, (33, 3))
        world[:, 3] = image[:, 3] = 0.97
        if upper_body_only:  # desk webcam: MediaPipe guesses the legs and reports low visibility
            world[25:, :3] += rng.normal(0, 0.06, (8, 3))
            world[23:, 3] = image[23:, 3] = 0.15
        worlds.append(world)
        images.append(image)
    return times, np.array(worlds), np.array(images)
