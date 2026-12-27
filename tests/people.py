"""Real people with measured head angles: this tracker against opentrack's network alone.

  python people.py <models folder> <BIWI person folder>

BIWI Kinect Head Pose (ETH Zurich, research use, not kept here): numbered *_rgb.png and *_pose.txt, and
rgb.cal. Learns from the first half of the clip and is scored on the second. The error is what remains
after one fixed offset, since a player presses 'centre'. opentrack's network follows its own box from
frame to frame, as in opentrack, but starts from our face finder, which is kinder to it than its own."""
import pathlib
import sys

import cv2
import numpy as np

HERE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from headtrack.face import PoseNet, core
from headtrack.solver import log
from headtrack.tracker import Tracker, middle

models, clip = sys.argv[1], pathlib.Path(sys.argv[2])
cv2.setNumThreads(1)
files = sorted(clip.glob("*_rgb.png"))
lines = [[float(x) for x in s.split()] for s in open(clip / "rgb.cal") if s.strip()]
K, E = np.array(lines[:3]), np.array(lines[4:7])
truth = np.stack([E @ np.loadtxt(str(f).replace("_rgb.png", "_pose.txt"), max_rows=3) for f in files])
frames = [(b, cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)) for f in files for b in [cv2.imread(str(f))]]
half = len(frames) // 2
T = Tracker(models, HERE / "headtrack/canonical_face_model.obj", 640, 480, focal=K[0, 0])
T.cam.cx, T.cam.cy = K[0, 2], K[1, 2]


def score(name, Rs):
    Rs, G = np.stack(Rs), truth[half:]
    ok = np.isfinite(Rs[:, 0, 0])
    A = middle(np.swapaxes(Rs[ok], 1, 2) @ G[ok])
    e = np.degrees(log(np.swapaxes(Rs[ok] @ A, 1, 2) @ G[ok]))
    n = np.linalg.norm(e, axis=1)
    print(f"  {name:22} mean {n.mean():.2f}  worst 5% {np.percentile(n, 95):.2f}  pitch, yaw, roll {np.abs(e).mean(0).round(2)}  lost {(~ok).sum()} of {len(ok)}")


net, theirs, nothing = PoseNet(core(), models), [], np.full((3, 3), np.nan)
for b, g in frames[half:]:
    if net.box is None or net.box[2] < 20:
        net.box = T.finder(b)
    if net.box is None:
        theirs.append(nothing)
        continue
    net.start(g)
    theirs.append(net.finish(T.cam))
info = T.learn([(g, *r) for b, g in frames[:half:2] for r in [T.rough(b, g)] if r and r[0]])
T.lost()
ours = []
for b, g in frames[half:]:
    r = T(b, g)
    T.check(b, g)
    ours.append(r[0].R if r else nothing)
print(clip.name, info)
score("opentrack's network", theirs)
score("this tracker", ours)
