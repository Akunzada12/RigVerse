"""Small vector / quaternion helpers. Quaternions are [x, y, z, w] (Three.js order)."""
import numpy as np

IDENTITY = np.array([0.0, 0.0, 0.0, 1.0])


def norm(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else np.zeros_like(v)


def q_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ])


def q_inv(q):
    return np.array([-q[0], -q[1], -q[2], q[3]])


def cross3(a, b):
    """Cross product of two 3-vectors. np.cross is general-purpose and ~20x slower for one pair."""
    ax, ay, az = float(a[0]), float(a[1]), float(a[2])
    bx, by, bz = float(b[0]), float(b[1]), float(b[2])
    return np.array([ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx])


def q_rotate(q, v):
    """Rotate v by q. Plain arithmetic: this runs thousands of times per live frame."""
    x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    vx, vy, vz = float(v[0]), float(v[1]), float(v[2])
    tx, ty, tz = 2.0 * (y * vz - z * vy), 2.0 * (z * vx - x * vz), 2.0 * (x * vy - y * vx)
    return np.array([vx + w * tx + y * tz - z * ty,
                     vy + w * ty + z * tx - x * tz,
                     vz + w * tz + x * ty - y * tx])


def q_axis_angle(axis, angle):
    a = norm(np.asarray(axis, float))
    s = np.sin(angle / 2)
    return np.array([a[0] * s, a[1] * s, a[2] * s, np.cos(angle / 2)])


def q_between(a, b):
    """Shortest rotation taking direction a to direction b."""
    a, b = norm(np.asarray(a, float)), norm(np.asarray(b, float))
    if not a.any() or not b.any():
        return IDENTITY.copy()
    d = float(np.dot(a, b))
    if d < -0.99999:  # opposite: any perpendicular axis
        axis = cross3(a, [0, 1, 0])
        if np.linalg.norm(axis) < 1e-6:
            axis = cross3(a, [1, 0, 0])
        return q_axis_angle(axis, np.pi)
    q = np.array([*cross3(a, b), 1.0 + d])
    return q / np.linalg.norm(q)


def q_angle(q):
    return 2.0 * np.arccos(np.clip(abs(q[3]), 0.0, 1.0))


def q_pow(q, t):
    """Scale the rotation angle of q by t (t > 1 exaggerates)."""
    q = q if q[3] >= 0 else -q
    s = np.linalg.norm(q[:3])
    if s < 1e-7:
        return IDENTITY.copy()
    angle = 2.0 * np.arctan2(s, q[3])
    return q_axis_angle(q[:3] / s, min(angle * t, np.pi))


def q_slerp(a, b, t):
    if np.dot(a, b) < 0:
        b = -b
    return q_mul(a, q_pow(q_mul(q_inv(a), b), t))


def q_from_matrix(m):
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        q = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s]
    else:
        i = int(np.argmax(np.diag(m)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = np.sqrt(max(1.0 + m[i, i] - m[j, j] - m[k, k], 1e-12)) * 2
        q = [0.0, 0.0, 0.0, (m[k, j] - m[j, k]) / s]
        q[i] = 0.25 * s
        q[j] = (m[j, i] + m[i, j]) / s
        q[k] = (m[k, i] + m[i, k]) / s
    q = np.array(q, float)
    return q / np.linalg.norm(q)


def basis(side, up):
    """Rotation whose +X follows `side` and +Y follows `up` (up is the primary axis)."""
    y = norm(up)
    x = norm(side - np.dot(side, y) * y)
    if not x.any() or not y.any():
        return IDENTITY.copy()
    return q_from_matrix(np.column_stack([x, y, cross3(x, y)]))


class OneEuroFilter:
    """Low-latency jitter filter for landmark arrays (Casiez et al., 2012)."""

    def __init__(self, min_cutoff=1.5, beta=0.6, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.reset()

    def reset(self):
        self.x = self.dx = self.t = None

    def __call__(self, x, t):
        if self.x is None or t <= self.t:
            self.x, self.dx, self.t = x.copy(), np.zeros_like(x), t
            return x
        dt = t - self.t
        alpha = lambda cutoff: 1.0 / (1.0 + 1.0 / (2 * np.pi * cutoff * dt))
        self.dx += alpha(self.d_cutoff) * ((x - self.x) / dt - self.dx)
        self.x += alpha(self.min_cutoff + self.beta * np.abs(self.dx)) * (x - self.x)
        self.t = t
        return self.x.copy()
