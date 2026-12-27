"""The neural networks: find a face, then place 468 landmarks on it.

Each frame is read several times over, as slightly shifted, scaled, tilted and mirrored crops. The
network's errors differ between crops, so the average is steadier than any one reading. The crops go
as separate requests, never as one batch: on Intel's NPU (OpenVINO 2026.5.1) only the first of a
batch comes back right and the rest are tens of pixels out, with no error raised.
"""
import os
import pathlib

import cv2
import numpy as np
os.environ["OPENVINO_TELEMETRY_OPTOUT"] = "1"      # or importing it tells Google Analytics that you did
import openvino as ov  # noqa: E402

from .solver import N, exp

CROP = 256
HEAD_CM = 10.0                             # half a head, as PoseNet sizes it: only used to follow changes in distance
# shift x, shift y, scale, tilt (radians), mirrored: small enough to stay where the network was trained
READS = [(0, 0, 1, 0, 0), (0, 0, 1, 0, 1), (.03, .02, 1.06, .06, 0), (-.03, .02, .95, -.06, 1),
         (.02, -.03, .95, -.06, 0), (-.02, -.03, 1.06, .06, 1), (.0, .04, 1.1, .03, 0), (.0, -.04, .92, -.03, 1)]


def core(cache=None):
    c = ov.Core()
    if cache:
        c.set_property({"CACHE_DIR": str(cache)})
    return c


def compiled(c, path, shape, device, n=1):
    m = c.read_model(str(path))
    m.reshape(shape)
    m = c.compile_model(m, device, {"PERFORMANCE_HINT": "LATENCY"})
    return [m.create_infer_request() for _ in range(n)]


class Finder:
    """Where is the face in the whole picture? YuNet. (opentrack's own finder missed one test person
    in every frame; this found her in 30 of 32.) Only used until tracking starts, or after a loss."""

    def __init__(self, models, w, h):
        self.k = 640 / w
        self.net = cv2.FaceDetectorYN.create(str(pathlib.Path(models) / "face_detection_yunet_2023mar.onnx"), "",
                                             (640, round(h * self.k)), 0.6)

    def __call__(self, bgr):
        """The biggest face as centre x, centre y, side, or None."""
        im = cv2.resize(bgr, self.net.getInputSize(), interpolation=cv2.INTER_AREA)
        r = self.net.detect(cv2.convertScaleAbs(im, alpha=min(5.0, max(1.0, 110 / max(im.mean(), 1)))))[1]      # dim rooms
        if r is None:
            return None
        x, y, w, h = r[r[:, 2].argmax(), :4] / self.k
        return x + w / 2, y + h / 2, max(w, h)


class PoseNet:
    """opentrack's newest head-pose network (Dec 2026): angles straight from a grey crop, no landmarks."""

    def __init__(self, c, models, device="CPU"):
        self.net = compiled(c, pathlib.Path(models) / "head-pose-0.5-big.onnx", [1, 1, 129, 129], device)[0]
        names = [o.any_name for o in self.net.model_outputs]
        self.at = {n: names.index(n) for n in ("quat", "pos_size", "box")}
        self.box = None                    # centre x, centre y, side

    def start(self, gray):
        x, y, s = self.box
        s = max(int(s * 1.05), 8)
        c = (float(np.clip(x, 0, gray.shape[1])), float(np.clip(y, 0, gray.shape[0])))
        p = cv2.resize(cv2.getRectSubPix(gray, (s, s), c), (129, 129), interpolation=cv2.INTER_AREA)
        b = int(np.argmax(np.cumsum(np.bincount(p.ravel(), minlength=256)) > p.size * 0.9))
        x = p.astype(np.float32) * (0.45 / max(5, b) if b < 127 else 1 / 255) - 0.5
        self.crop = c, s / 2
        self.net.start_async({0: x[None, None]})

    def finish(self, cam):
        self.net.wait()
        o = {n: self.net.get_output_tensor(i).data[0].astype(float) for n, i in self.at.items()}
        (cx, cy), k = self.crop
        b = o["box"] * k
        self.box = (cx + (b[0] + b[2]) / 2, cy + (b[1] + b[3]) / 2, max(b[2] - b[0], b[3] - b[1]))
        x, y, z, w = o["quat"] / np.linalg.norm(o["quat"])
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        d = np.array([(cx + k * o["pos_size"][0] - cam.cx) / cam.f, (cy + k * o["pos_size"][1] - cam.cy) / cam.f, 1])
        self.where = d * cam.f * HEAD_CM / (k * o["pos_size"][2])
        d /= np.linalg.norm(d)             # it saw the face as if straight ahead: turn by where it really was
        ax = np.array([-d[1], d[0], 0])
        s = np.linalg.norm(ax)
        return (exp(ax / s * np.arctan2(s, d[2])) if s > 1e-9 else np.eye(3)) @ R


class Landmarks:
    """MediaPipe's face-mesh network, run directly, on whichever chip is free."""

    def __init__(self, c, models, mirror, device="CPU", reads=4):
        self.reads, self.mirror = READS[:reads], mirror
        self.nets = compiled(c, pathlib.Path(models) / "face_landmarks_detector.tflite", [1, CROP, CROP, 3], device, reads)
        self.x = np.empty((reads, 1, CROP, CROP, 3), np.float32)
        out = self.nets[0].model_outputs
        self.pts = next(i for i, o in enumerate(out) if o.shape[-1] == 1434)
        self.flag = next(i for i, o in enumerate(out) if o.shape[-1] == 1)

    def start(self, bgr, roi):
        """roi: centre x, centre y, side (pixels), tilt (radians)."""
        cx, cy, side, tilt = roi
        inv = []
        for k, (dx, dy, s, dr, flip) in enumerate(self.reads):
            a, g = tilt + dr, CROP / (side * s)
            c, n = np.cos(a), np.sin(a)
            A = g * np.array([[c, n], [-n, c]])                    # picture -> crop
            if flip:
                A[0] *= -1
            o = np.array([cx + dx * side, cy + dy * side])
            b = CROP / 2 - A @ o
            crop = cv2.warpAffine(bgr, np.hstack([A, b[:, None]]), (CROP, CROP), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            self.x[k, 0] = crop[:, :, ::-1]                        # swap colours last: a flipped picture is copied whole per crop
            inv.append((np.linalg.inv(A), b, flip))
        top = float(np.percentile(self.x[0, 0, ::8, ::8], 95))
        self.x *= min(4.0, max(1.0, 200 / max(top, 1))) / 255          # lift a dim room to what the network expects
        np.minimum(self.x, 1, out=self.x)
        self.inv = inv
        for net, x in zip(self.nets, self.x):
            net.start_async({0: x}, share_inputs=True)

    def finish(self):
        """Returns (N, 2) pixels and how sure it is there is a face (above 0 is yes)."""
        for net in self.nets:
            net.wait()
        raw = np.stack([n.get_output_tensor(self.pts).data.reshape(-1, 3)[:N, :2] for n in self.nets])
        p = [(r[self.mirror] if f else r) @ Ai.T - Ai @ b for r, (Ai, b, f) in zip(raw.astype(float), self.inv)]
        return np.mean(p, 0), float(np.median([n.get_output_tensor(self.flag).data.item() for n in self.nets]))


def mirror_map(X):
    """Which landmark is each one's twin on the other side of the face."""
    d = ((X[:, None] - X[None] * [-1, 1, 1]) ** 2).sum(-1)
    return d.argmin(1)


def roi_around(uv):
    """MediaPipe's own framing: level the eyes, box every landmark, half as much again around it."""
    d = uv[263] - uv[33]
    a = np.arctan2(d[1], d[0])
    c, n = np.cos(a), np.sin(a)
    A = np.array([[c, n], [-n, c]])
    q = uv @ A.T
    lo, hi = q.min(0), q.max(0)
    return (*(A.T @ ((lo + hi) / 2)), 1.5 * (hi - lo).max(), a)
