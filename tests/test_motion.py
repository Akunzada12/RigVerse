import numpy as np
import pytest

from backend.services import retargeting
from backend.services.feature_extraction import frame_features
from backend.services.pipeline import Pipeline, Settings
from backend.services.rigging import forward_kinematics, load_characters, skeleton
from backend.utils.helpers import IDENTITY, q_between, q_rotate
from ml import synthetic

PERSON = dict(torso=0.5, shoulders=0.36, hips=0.22, upper=0.29, fore=0.26, thigh=0.42, shin=0.41,
              yaw=0.0, scale=0.42, noise=0.0, x=0.0, tilt=0.0)
DOWN = np.array([0.0, -1.0, 0.0])


def pose(left_arm=(0, -1, 0), right_arm=(0, -1, 0), legs=None, person=PERSON, air=0.0):
    arms = {"L": [synthetic.unit(*left_arm)] * 2, "R": [synthetic.unit(*right_arm)] * 2}
    return synthetic.landmarks_from_pose(person, arms, legs or {"L": [0, 0], "R": [0, 0]}, 0.0, air)


def direction(character, locals_, bone):
    fk = forward_kinematics(character, locals_)
    v = fk[bone][2] - fk[bone][1]
    return v / np.linalg.norm(v)


def test_q_between_including_opposite_vectors():
    for a, b in [((1, 0, 0), (0, 1, 0)), ((1, 0, 0), (-1, 0, 0)), ((0, 1, 0), (0, -1, 0))]:
        assert np.allclose(q_rotate(q_between(a, b), np.array(a, float)), b, atol=1e-6)


@pytest.mark.parametrize("character", list(load_characters()))
def test_arm_direction_is_transferred_without_mirror(character):
    world, _ = pose(left_arm=(0, 1, 0), right_arm=(-1, 0, 0))
    locals_, _ = retargeting.solve(character, world, mirror=False)
    assert direction(character, locals_, "upperArm_L") @ [0, 1, 0] > 0.99
    assert direction(character, locals_, "upperArm_R") @ [-1, 0, 0] > 0.99


def test_mirror_moves_the_opposite_arm():
    world, _ = pose(right_arm=(0, 1, 0))
    locals_, _ = retargeting.solve("max", world, mirror=True)
    assert direction("max", locals_, "upperArm_L") @ [0, 1, 0] > 0.99
    assert direction("max", locals_, "upperArm_R") @ DOWN > 0.95


@pytest.mark.parametrize("character", list(load_characters()))
def test_bone_lengths_are_preserved(character):
    world, _ = pose(left_arm=(1, 1, 0.5), legs={"L": [1.2, 1.5], "R": [0, 0]})
    locals_, _ = retargeting.solve(character, world)
    fk = forward_kinematics(character, locals_)
    for bone, (_, head, tail) in skeleton(character).items():
        assert np.isclose(np.linalg.norm(fk[bone][2] - fk[bone][1]), np.linalg.norm(tail - head))


def test_hidden_legs_are_left_alone():
    world, _ = pose()
    world[23:, 3] = 0.1
    locals_, _ = retargeting.solve("max", world)
    assert not any(b.startswith(("thigh", "shin", "foot")) for b in locals_)


def test_calibration_removes_lean():
    world, _ = pose(person=dict(PERSON, tilt=0.4))
    tilt = retargeting.torso_tilt(world)
    assert tilt == pytest.approx(0.4, abs=0.03)
    locals_, _ = retargeting.solve("max", world, tilt=tilt)
    assert direction("max", locals_, "chest") @ [0, 1, 0] > 0.99


def test_features_ignore_position_scale_and_turning():
    a, ai = pose(left_arm=(1, 0, 0))
    b, bi = pose(left_arm=(1, 0, 0), person=dict(PERSON, yaw=0.5))
    b[:, :3] = b[:, :3] * 1.3 + 0.2
    assert np.allclose(frame_features(a, ai, 4 / 3)[0], frame_features(b, bi, 4 / 3)[0], atol=1e-6)


def play(settings, frames, pipeline=None):
    pipeline = pipeline or Pipeline(None, settings)
    return [pipeline.process(i / 30, f) for i, f in enumerate(frames)], pipeline


def test_squat_lowers_hips_and_jump_lifts_them():
    settings = Settings(smoothing=0.0, exaggeration=0.0)
    squat, _ = play(settings, [pose(legs={"L": [1.4, 1.9], "R": [1.4, 1.9]})] * 30)
    assert squat[-1]["root"][1] < -0.2
    _, pipeline = play(settings, [pose()] * 30)
    air = [pipeline.process(1 + i / 30, pose(air=0.3))["root"][1] for i in range(8)]
    assert max(air) > 0.1


def test_losing_the_person_returns_to_rest():
    settings = Settings(smoothing=0.0)
    _, pipeline = play(settings, [pose(left_arm=(0, 1, 0))] * 20)
    out = [pipeline.process(1 + i / 30, None) for i in range(90)]
    assert not out[-1]["detected"]
    assert np.allclose(np.abs(pipeline.pose["upperArm_R"]), IDENTITY, atol=0.02)


def test_basic_copy_ignores_exaggeration():
    frames = [pose(left_arm=(1, np.sin(i / 4), 0)) for i in range(60)]

    def run(exaggeration):
        pipeline = Pipeline(None, Settings(exaggeration=exaggeration))
        pipeline.recognizer.update = lambda *a: ("waving", 1.0)
        return play(None, frames, pipeline)[0][-1]

    plain, cartoon = run(0.0), run(2.0)
    flat = lambda p: np.concatenate([p["root"], *p["bones"].values()])
    assert np.allclose(flat(plain), flat(plain["basic"]), atol=1e-3)
    assert np.allclose(flat(cartoon["basic"]), flat(plain["basic"]), atol=1e-3)
    assert not np.allclose(flat(cartoon), flat(cartoon["basic"]), atol=0.02)


def test_exaggeration_widens_waving():
    def swing(exaggeration):
        pipeline = Pipeline(None, Settings(smoothing=0.0, exaggeration=exaggeration, mirror=False))
        pipeline.recognizer.update = lambda *a: ("waving", 1.0)
        angles = []
        for i in range(150):
            a = 0.4 * np.sin(i / 30 * 8)
            arms = {"L": [synthetic.unit(1, 0, 0), synthetic.unit(np.sin(a), np.cos(a), 0)],
                    "R": [synthetic.unit(0, -1, 0)] * 2}
            f = synthetic.landmarks_from_pose(PERSON, arms, {"L": [0, 0], "R": [0, 0]}, 0, 0)
            pipeline.process(i / 30, f)
            d = direction("max", pipeline.pose, "forearm_L")
            angles.append(np.arctan2(d[0], d[1]))
        return np.ptp(angles[60:])

    assert swing(1.0) > swing(0.0) * 1.2
