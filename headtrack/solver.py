"""Head pose from face landmarks, measured against a 3D map of *this* face.

A generic face mesh is a few millimetres wrong for any real person, and that error swings the
estimated angle as the head turns. So calibration learns two things about the person: where each
landmark really sits in 3D (`fit_face`), and how much it wanders when they talk or blink. Tracking
then solves for the pose that best explains every landmark at once (`solve_pose`), trusting the
steady ones and ignoring those turned away from the camera.

Camera axes: x right, y down, z forward. Head axes: x right, y down, z into the head, in the
camera's sense, so a head facing the camera squarely has R = identity. Units: cm, radians, pixels.
"""
from dataclasses import dataclass

import numpy as np

N = 468                                   # face-mesh points; the 10 iris points follow the gaze, so unused


def skew(v):
    v = np.asarray(v, float)
    o = np.zeros(v.shape[:-1] + (3, 3))
    o[..., 0, 1], o[..., 0, 2], o[..., 1, 2] = -v[..., 2], v[..., 1], -v[..., 0]
    o[..., 1, 0], o[..., 2, 0], o[..., 2, 1] = v[..., 2], -v[..., 1], v[..., 0]
    return o


def exp(w):
    """Rotation vector to matrix."""
    w = np.asarray(w, float)
    a = np.sqrt((w * w).sum(-1))[..., None, None]
    k = skew(w)
    s = np.where(a > 1e-8, np.sin(a) / np.maximum(a, 1e-8), 1.0)
    c = np.where(a > 1e-4, (1 - np.cos(a)) / np.maximum(a * a, 1e-16), 0.5)
    return np.eye(3) + s * k + c * (k @ k)


def log(R):
    """Matrix to rotation vector (angles below pi)."""
    R = np.asarray(R, float)
    v = np.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1)
    s = np.sqrt((v * v).sum(-1)) / 2
    a = np.arctan2(s, (np.trace(R, axis1=-2, axis2=-1) - 1) / 2)
    return v * (np.where(s > 1e-8, a / np.maximum(2 * s, 1e-12), 0.5))[..., None]


def angles(R):
    """Yaw right, pitch up, roll right, in degrees, from the player's side of the camera."""
    return np.degrees([np.arctan2(R[0, 2], R[2, 2]), np.arcsin(np.clip(R[1, 2], -1, 1)), np.arctan2(-R[1, 0], R[1, 1])])


@dataclass
class Camera:
    f: float
    cx: float
    cy: float

    @classmethod
    def for_frame(cls, w, h, hfov_deg=70.0):
        return cls(w / 2 / np.tan(np.radians(hfov_deg) / 2), w / 2, h / 2)

    def project(self, P):
        return np.stack([self.f * P[..., 0] / P[..., 2] + self.cx, self.f * P[..., 1] / P[..., 2] + self.cy], -1)


@dataclass
class Face:
    X: np.ndarray                         # (N, 3) landmark positions
    normal: np.ndarray                    # (N, 3) outward surface normals
    sigma: np.ndarray                     # (N,) how far each wanders, as a fraction of the face's size

    def save(self, path):
        np.savez(path, X=self.X, normal=self.normal, sigma=self.sigma)

    @classmethod
    def load(cls, path):
        z = np.load(path)
        return cls(z["X"], z["normal"], z["sigma"])


def load_obj(path):
    """MediaPipe's canonical face (x right, y up, z out of the face) in this file's axes."""
    v, tri = [], []
    for line in open(path):
        p = line.split()
        if p and p[0] == "v":
            v.append([float(x) for x in p[1:4]])
        elif p and p[0] == "f":
            tri.append([int(x.split("/")[0]) - 1 for x in p[1:4]])
    X = np.array(v) * [1, -1, -1]
    tri = np.array(tri)
    return Face(X, normals(X, tri), np.full(len(X), 0.01)), tri


def normals(X, tri):
    a, b, c = X[tri[:, 0]], X[tri[:, 1]], X[tri[:, 2]]
    fn = np.cross(b - a, c - a)
    n = np.zeros_like(X)
    for k in range(3):
        np.add.at(n, tri[:, k], fn)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    out = X - (X.mean(0) + [0, 0, 6.0])   # from a point inside the head
    return n * np.sign((n * out).sum(1).mean())


@dataclass
class Pose:
    R: np.ndarray
    t: np.ndarray
    cov: np.ndarray = None                # 6x6, rotation then translation
    rms: float = np.inf                   # weighted pixel error, as a fraction of the face's size


def visibility(face, R, t):
    """1 for skin facing the camera, falling to 0 as it turns side-on."""
    n = face.normal @ R.T
    P = face.X @ R.T + t
    c = -(n * P).sum(-1) / np.linalg.norm(P, axis=-1)
    return np.clip((c - 0.05) / 0.35, 0, 1) ** 2 + 1e-4


def solve_pose(face, cam, uv, R, t, iters=6, huber=1.5):
    """Gauss-Newton on reprojection error from a nearby start. uv: (N, 2) pixels."""
    size = cam.f * 15.0 / t[2]            # the face's size in pixels sets the scale of the errors
    for _ in range(iters):
        Y = face.X @ R.T
        P = Y + t
        iz = 1 / P[:, 2]
        x, y = P[:, 0] * iz, P[:, 1] * iz
        r = np.stack([cam.f * x + cam.cx - uv[:, 0], cam.f * y + cam.cy - uv[:, 1]], 1)
        e = np.sqrt((r * r).sum(1)) / (size * face.sigma)
        w = visibility(face, R, t) / (size * face.sigma) ** 2
        w *= np.where(e > huber, huber / np.maximum(e, 1e-9), 1)
        g = cam.f * iz
        J = np.empty((len(uv), 2, 6))     # d(pixel) / d(rotation, translation)
        J[:, 0, 3], J[:, 0, 4], J[:, 0, 5] = g, 0, -g * x
        J[:, 1, 3], J[:, 1, 4], J[:, 1, 5] = 0, g, -g * y
        J[:, 0, 0], J[:, 0, 1], J[:, 0, 2] = -g * x * Y[:, 1], g * (Y[:, 2] + x * Y[:, 0]), -g * Y[:, 1]
        J[:, 1, 0], J[:, 1, 1], J[:, 1, 2] = -g * (Y[:, 2] + y * Y[:, 1]), g * y * Y[:, 0], g * Y[:, 0]
        Jw = (J * w[:, None, None]).reshape(-1, 6)
        H = Jw.T @ J.reshape(-1, 6)
        d = -np.linalg.solve(H + 1e-9 * np.eye(6) * np.trace(H), Jw.T @ r.ravel())
        R, t = exp(d[:3]) @ R, t + d[3:]
        t[2] = max(t[2], 5.0)
        if np.abs(d[:3]).max() < 1e-5 and np.abs(d[3:]).max() < 1e-4:
            break
    rms = float(np.sqrt((w * (r * r).sum(1)).sum() / w.sum())) / size
    return Pose(R, t, np.linalg.inv(H), rms)


def first_pose(face, cam, uv):
    """A rough start from nothing: facing the camera, placed by the eyes, turned by their slant."""
    d = uv[263] - uv[33]
    roll = np.arctan2(d[1], d[0])
    span = np.sqrt(((uv - uv.mean(0)) ** 2).sum(1).mean())
    z = cam.f * np.sqrt(((face.X[:, :2] - face.X[:, :2].mean(0)) ** 2).sum(1).mean()) / span
    c = uv.mean(0)
    R = exp([0, 0, roll])
    t = np.array([(c[0] - cam.cx) * z / cam.f, (c[1] - cam.cy) * z / cam.f, z]) - R @ face.X.mean(0)
    best = None
    for yaw in (0, -0.6, 0.6):            # three starts, so a half-turned face doesn't settle wrongly
        p = solve_pose(face, cam, uv, R @ exp([0, yaw, 0]), t.copy(), iters=25)
        if best is None or p.rms < best.rms:
            best = p
    return best


def fit_face(face, tri, cam, frames, rounds=12, prior_cm=0.3):
    """Learn this person's face from (K, N, 2) landmarks seen at varied angles.

    Alternates between the pose of each frame and the 3D position of each landmark, then pins the
    result to the starting face's position, direction and size so 'straight ahead' doesn't move.
    """
    base = face.X
    X, sigma = base.copy(), np.full(len(base), 0.01)
    poses = [first_pose(Face(X, face.normal, sigma), cam, uv) for uv in frames]
    for i in range(rounds):
        cur = Face(X, normals(X, tri), sigma)
        poses = [solve_pose(cur, cam, uv, p.R, p.t.copy()) for uv, p in zip(frames, poses)]
        R, t = np.stack([p.R for p in poses]), np.stack([p.t for p in poses])
        P = np.einsum("kij,nj->kni", R, X) + t[:, None]
        iz = 1 / P[..., 2]
        r = cam.project(P) - frames
        size = cam.f * 15.0 / t[:, 2]
        vis = np.stack([visibility(cur, p.R, p.t) for p in poses])
        A = np.empty(P.shape[:2] + (2, 3))
        A[..., 0, :] = (cam.f * iz)[..., None] * (R[:, None, 0] - (P[..., 0] * iz)[..., None] * R[:, None, 2])
        A[..., 1, :] = (cam.f * iz)[..., None] * (R[:, None, 1] - (P[..., 1] * iz)[..., None] * R[:, None, 2])
        rel = np.sqrt((r * r).sum(-1)) / size[:, None]
        w = vis / size[:, None] ** 2 / sigma ** 2
        w = w * np.minimum(1, 2 * sigma / np.maximum(rel, 1e-9))
        H = np.einsum("knai,kn,knaj->nij", A, w, A) + np.eye(3) / prior_cm ** 2
        b = -np.einsum("knai,kn,kna->ni", A, w, r) - (X - base) / prior_cm ** 2
        X = X + np.linalg.solve(H, b[..., None])[..., 0]
        s = np.sqrt((vis * rel ** 2).sum(0) / vis.sum(0) / 2)
        sigma = np.clip(s, 0.35 * np.median(s), None) if i else sigma
        a, c = X - X.mean(0), base - base.mean(0)
        U, S, Vt = np.linalg.svd(a.T @ c)
        D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
        Q = U @ D @ Vt
        X = a @ Q * ((S * np.diag(D)).sum() / (a * a).sum()) + base.mean(0)
    return Face(X, normals(X, tri), sigma), poses
