"""Run the real tracker over rendered clips with known angles, on the chip it will use live.
Run on Windows: python replay.py <clips folder> <device> <clip> [<clip> ...]   (learns from the clip called 'sweep')"""
import json, pathlib, sys, time
import cv2
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
from headtrack.solver import exp, log
from headtrack.tracker import Tracker, middle

D, device, clips = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
HOME = pathlib.Path(__file__).resolve().parents[2]
cv2.setNumThreads(2)
T = Tracker(HOME / "models", pathlib.Path(__file__).parents[1] / "headtrack/canonical_face_model.obj", 1280, 720, device, device, focal=914.0, cache=HOME / "ovcache")


def frames(c):
    ims = [cv2.imread(str(p)) for p in sorted((D / c).glob("*.jpg"))]
    return [(i, cv2.cvtColor(i, cv2.COLOR_BGR2GRAY)) for i in ims]


def true(c):
    g = np.radians(np.load(D / c / "gt.npy")[:, 1:4]); z = np.zeros(len(g))
    return exp(np.stack([z, g[:, 0], z], 1)) @ exp(np.stack([g[:, 1], z, z], 1)) @ exp(np.stack([z, z, g[:, 2]], 1))


shots = [(g, *r) for i, (b, g) in enumerate(frames("sweep")) for r in [T.rough(b, g)] if r and i % 2 == 0]
t = time.perf_counter(); info = T.learn(shots); print(device, "learned in", round(time.perf_counter() - t, 1), "s", info, flush=True)
for c in clips:
    T.lost(); fs, out, ms, share, after = frames(c), [], [], [], []
    for b, g in fs:
        t = time.perf_counter(); r = T(b, g); ms.append((time.perf_counter() - t) * 1e3); t = time.perf_counter(); T.check(b, g); after.append((time.perf_counter() - t) * 1e3)
        out.append(r[0].R if r else np.full((3, 3), np.nan)); share.append(r[1] if r else 0)
        time.sleep(0.005)
    R, G = np.stack(out), true(c); ok = np.isfinite(R[:, 0, 0]); A = middle(np.swapaxes(R[ok], 1, 2) @ G[ok])
    e = np.degrees(np.linalg.norm(log(np.swapaxes(R[ok] @ A, 1, 2) @ G[ok]), axis=1))
    print(f"{c}: error mean {e.mean():.2f} median {np.median(e):.2f} worst 5% {np.percentile(e, 95):.2f} deg | lost {(~ok).sum()} of {len(ok)} | "
          f"skin match {np.median(share):.0%} | per frame {np.median(ms):.1f} ms, worst 5% {np.percentile(ms, 95):.1f} | check afterwards {np.percentile(after, 90):.1f}", flush=True)
