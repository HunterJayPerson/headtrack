"""Make webcam clips of a scanned head turning as a player's would, with the exact angles known.

  python render_clips.py <scan folder> <output folder> <name> <seed> <frames> look|sweep [tone [light]]

tone: 1 to 10 on the Monk skin tone scale (left out: the scan's own). A re-coloured scan is a stand-in, not a person:
darker tones also lose contrast in brows and freckles, and gain shine, as skin does. light: how bright the camera
makes the picture (1 by default). A webcam sets that by the whole room, so a dark face against a pale wall gets too little.

Needs numpy, opencv-python, scipy, moderngl, trimesh, pillow, and a scan folder holding LeePerrySmith.glb
and Map-COL.jpg (three.js, examples/models/gltf/LeePerrySmith). The scan is by Lee Perry-Smith /
Infinite Realities, CC BY 3.0; it isn't kept here. Writes numbered JPEGs, gt.npy (time, yaw right,
pitch down, roll, x, y, z at each frame) and fine.npy (the same at 480 Hz, for tune_motion.py)."""
import pathlib
import sys

import cv2
import moderngl
import numpy as np
import trimesh
from PIL import Image
from scipy.spatial.transform import Rotation

W, H, F, FPS, SHUTTER, STEPS = 1280, 720, 914.0, 30, 1 / 128, 3
NECK = np.array([0, 3.0, 2.5])
VERTEX = """#version 330
in vec3 p; in vec3 n; in vec2 u; uniform mat3 R; uniform vec3 t; uniform vec2 k; uniform float f; out vec2 v; out vec3 m;
void main() { vec3 P = R * p + t; v = u; m = R * n; gl_Position = vec4(2. * f * P.x / k.x, -2. * f * P.y / k.y, P.z * 1.002 - 2., P.z); }"""
PIXEL = """#version 330
in vec2 v; in vec3 m; uniform sampler2D T; uniform vec3 L; uniform float shine; out vec4 o;
void main() { vec3 N = normalize(m), l = normalize(L); float d = max(dot(N, l), 0.);
              float s = pow(max(dot(N, normalize(l + vec3(0, 0, -1))), 0.), 24.);
              o = vec4(texture(T, v).rgb * (.45 + .75 * d) + shine * s, 1); }"""
MONK = "f6ede4 f3e7db f7ead0 eadaba d7bd96 a07e56 825c43 604134 3a312a 292420".split()


def recolour(im, tone):
    """The scan's skin at another tone: worked out in light, not in screen values."""
    light = (im / 255.0) ** 2.2
    grey = light.mean(-1)
    skin = np.median(light[(grey > np.percentile(grey, 40)) & (grey < np.percentile(grey, 90))], 0)
    to = (np.array([int(MONK[tone - 1][i:i + 2], 16) for i in (0, 2, 4)]) / 255) ** 2.2
    contrast = np.interp(to.mean(), [0.02, 0.6], [0.55, 1.0])
    out = np.maximum(to * np.clip(light / skin, 1e-3, 4) ** contrast, np.minimum(to, 0.012))      # hair is about as dark as skin gets
    return (np.clip(out, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)


class Scene:
    def __init__(self, scan, scale=4.9, tone=None):
        c = moderngl.create_context(standalone=True, backend="egl")
        g = next(iter(trimesh.load(scan / "LeePerrySmith.glb", process=False).geometry.values()))
        flip = np.array([1, -1, -1])
        im = np.asarray(Image.open(scan / "Map-COL.jpg").convert("RGB"))
        im = recolour(im, tone) if tone else im
        self.tex = c.texture(im.shape[1::-1], 3, im[::-1].tobytes())
        self.tex.build_mipmaps()
        self.tex.use(0)
        self.p = c.program(vertex_shader=VERTEX, fragment_shader=PIXEL)
        self.p["k"].value, self.p["f"].value, self.p["L"].value = (W, H), F, (0.4, -0.6, -0.8)
        self.p["shine"].value = 0.06 if tone else 0.0
        d = np.hstack([np.asarray(g.vertices) * scale * flip, np.asarray(g.vertex_normals) * flip, np.asarray(g.visual.uv)]).astype("f4")
        self.v = c.vertex_array(self.p, [(c.buffer(d.tobytes()), "3f 3f 2f", "p", "n", "u")], c.buffer(np.asarray(g.faces).astype("i4").tobytes()))
        self.fb = c.framebuffer([c.texture((W, H), 3)], c.depth_renderbuffer((W, H)))
        self.fb.use()
        c.enable(moderngl.DEPTH_TEST)
        y, x = np.mgrid[0:H, 0:W]
        self.wall = np.stack([60 + 40 * np.sin(x / 170) + 15 * np.sin(y / 60), 70 + 30 * np.cos(y / 110), 85 + 25 * np.sin((x + y) / 200)], -1)

    def shot(self, R, t):
        self.fb.clear(0, 0, 0, 0)
        self.p["R"].write(R.T.astype("f4").tobytes())
        self.p["t"].value = tuple(map(float, t))
        self.v.render()
        a = np.frombuffer(self.fb.read(components=3), np.uint8).reshape(H, W, 3)[::-1].astype("f4")
        return np.where(a.sum(-1, keepdims=True) > 0, a, self.wall)


def path(rng, seconds, kind):
    """Smooth moves between places a player might look, with pauses: a function from time to pose."""
    keys, t = [(0, np.zeros(6)), (0.6, np.zeros(6))], 0.6
    around = [(35, 0), (-35, 0), (0, 18), (0, -18), (30, 15), (-30, 15), (-30, -14), (30, -14), (0, 0), (50, 0), (-50, 0), (0, 0)]
    while t < seconds + 1:
        if kind == "sweep":
            (y, p), r, move, hold = around[(len(keys) // 2) % len(around)], rng.normal() * 4, 0.7, 0.15
        else:
            y, p = rng.normal() * 22, rng.normal() * 9
            if rng.random() < 0.3:
                y = np.sign(rng.normal()) * rng.uniform(35, 60)
            r = -0.12 * y + rng.normal() * 3
            move = 0.18 + 0.0055 * np.hypot(y - keys[-1][1][0], p - keys[-1][1][1]) * rng.uniform(0.7, 1.6)
            hold = rng.exponential(0.7)
        q = np.array([y, p, r, 0.05 * y + rng.normal(), 0.05 * p + rng.normal() * 0.5, rng.normal() * 1.5])
        keys += [(t + move, q), (t + move + hold, q + rng.normal(size=6) * 0.15)]
        t += move + hold
    at, v = np.array([k[0] for k in keys]), np.array([k[1] for k in keys])

    def f(x):
        i = np.clip(np.searchsorted(at, x) - 1, 0, len(at) - 2)
        u = np.clip((x - at[i]) / (at[i + 1] - at[i]), 0, 1)
        return v[i] + (v[i + 1] - v[i]) * (10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5)
    return f


if __name__ == "__main__":
    scan, out, name, seed, n, kind = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
    tone, light = int(sys.argv[7]) if len(sys.argv) > 7 else None, float(sys.argv[8]) if len(sys.argv) > 8 else 1.0
    rng, scene = np.random.default_rng(seed), Scene(scan, tone=tone)
    f = path(rng, n / FPS + 1, kind)
    (out / name).mkdir(parents=True, exist_ok=True)
    for i in range(n):
        im = 0
        for j in range(STEPS):             # movement blur
            q = f(i / FPS + (j / (STEPS - 1) - 0.5) * SHUTTER)
            R = Rotation.from_euler("YXZ", q[:3], degrees=True).as_matrix()
            im = im + scene.shot(R, np.array([q[3], 4 + q[4], 62 + q[5]]) + NECK - R @ NECK) / STEPS
        im = np.minimum(im * 0.8 * light, 255) + rng.normal(size=(H, W, 1)) * 3.5 + rng.normal(size=(H, W, 3)) * 2      # a webcam's grain
        cv2.imwrite(str(out / name / f"{i:04d}.jpg"), np.clip(im, 0, 255).astype(np.uint8)[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
    np.save(out / name / "gt.npy", np.array([np.r_[i / FPS, f(i / FPS)] for i in range(n)]))
    t = np.arange(0, n / FPS, 1 / 480)
    np.save(out / name / "fine.npy", np.c_[t, [f(x) for x in t]])
