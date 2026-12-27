"""How calm, how quick and how smooth is the motion filter?

  python tune_motion.py [shake in degrees, default 0.4]     random head movements with a camera tracker's shake added
  python tune_motion.py <movement.npy>                      a real run, as saved beside the program

Under a minute; needs scipy. Everything is scored on the view the player sees, after the curve, with every delay in:
43 ms from camera to pose, 8 ms to the screen. In a real run 'the truth' is the readings themselves, smoothed with hindsight.
  still      unwanted movement when the head is still (degrees a second)
  snaps      times a minute of turning that the view goes back more than a degree while the head keeps on
  rough      how unevenly it moves in a turn (degrees a second, after allowing for the delay)
  lag        ms behind the head in a turn"""
import pathlib
import sys

import numpy as np
from scipy.signal import savgol_filter

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from headtrack.motion import Clock, Motion
from headtrack.solver import exp, log

HZ, LATE, SCREEN = 125, 0.0435, 0.008
text = (HERE / "render_clips.py").read_text()                      # its movements, without needing its 3D libraries
space = {"np": np}
exec(text[text.index("def path("):text.index("if __name__")], space)


class Euro:
    """The One Euro filter: a weighted average whose weight grows with speed. For comparison."""
    def __init__(self, cut=0.118, beta=0.108, dcut=1.011):
        self.cut, self.beta, self.dcut, self.R = cut, beta, dcut, None

    def update(self, when, R, t):
        if self.R is None:
            self.R = self.last = R
            self.v, self.when = np.zeros(3), when
            return
        dt = when - self.when
        k = lambda c: 1 / (1 + 1 / (2 * np.pi * c * dt))
        self.v = self.v + k(self.dcut) * (log(R @ self.last.T) / dt - self.v)
        self.R = exp(k(self.cut + self.beta * np.degrees(np.linalg.norm(self.v))) * log(R @ self.R.T)) @ self.R
        self.last, self.when = R, when

    def at(self, when):
        return self.R, 0


class Nothing(Euro):
    def update(self, when, R, t):
        self.R = R


def angles(R):
    return np.degrees(np.stack([np.arctan2(R[..., 0, 2], R[..., 2, 2]), np.arcsin(np.clip(R[..., 1, 2], -1, 1))], -1))


def view(a, full=((35, 150), (20, 80)), bend=1.7, dead=0.6):
    """output.curve with the standard settings, for many at once."""
    q = [np.maximum(0, abs(a[..., k]) - dead) / (i - dead) for k, (i, _) in enumerate(full)]
    return np.stack([np.sign(a[..., k]) * o * np.where(q[k] < 1, 0.35 * q[k] + 0.65 * q[k] ** bend, np.sqrt(np.maximum(q[k], 1e-9)))
                     for k, (_, o) in enumerate(full)], -1)


def made_up(seed, shake, n=330):
    """(stamps, times, seen R, seen t, times of the truth, true angles)"""
    f, rng = space["path"](np.random.default_rng(seed), n / 30 + 1, "look"), np.random.default_rng(seed + 1)
    fine = np.arange(0, n / 30, 1 / 480)
    q = np.radians([f(x)[:3] for x in fine])
    z = np.zeros(len(q))
    G = exp(np.stack([z, q[:, 0], z], 1)) @ exp(np.stack([q[:, 1], z, z], 1)) @ exp(np.stack([z, z, q[:, 2]], 1))
    g = G[::16]
    speed, a, b, e = np.r_[0, np.degrees(np.linalg.norm(log(np.swapaxes(g[:-1], 1, 2) @ g[1:]), axis=1)) * 30], np.zeros(3), np.zeros(3), []
    for i in range(n):                     # as measured in dim light: mostly new each frame, partly drifting, bigger in a turn
        a, b = 0.35 * a + 0.94 * rng.normal(size=3), 0.95 * b + 0.31 * rng.normal(size=3)
        e.append((0.85 * a + 0.5 * b) * np.hypot(shake, 0.0055 * speed[i]))
    T = np.arange(n) / 30
    return np.floor(T / 0.016) * 0.016, T, g @ exp(np.radians(e)), np.zeros((n, 3)), fine, angles(G)


def recorded(path):
    D, out = np.load(path), []
    D = D[np.isfinite(D[:, 1])]
    for d in np.split(D, np.where(np.diff(D[:, 0]) > 0.06)[0] + 1):
        if len(d) > 300:
            n = np.arange(len(d))
            even = np.polyval(np.polyfit(n, d[:, 0], 1), n) - d[0, 0]
            R = d[0, 1:10].reshape(3, 3).T @ d[:, 1:10].reshape(-1, 3, 3)
            out.append((d[:, 0] - d[0, 0], even, R, d[:, 10:13], even, savgol_filter(angles(R), 7, 3, axis=0)))
    return out


def score(m, clip):
    stamp, T, R, t, fine, true = clip
    clock, now, shown, i = Clock(), np.arange(0.3, T[-1] - 0.05, 1 / HZ), [], 0
    for x in now:
        while i < len(T) and T[i] + LATE <= x:
            m.update(clock(stamp[i]), R[i], t[i])
            i += 1
        shown.append(m.at(x + SCREEN)[0])
    seen = now + SCREEN
    head = lambda late: np.stack([np.interp(seen - late, fine, true[:, k]) for k in (0, 1)], -1)
    rate = lambda a: np.gradient(a, 1 / HZ, axis=0)
    V, size = view(angles(np.stack(shown))), lambda a: np.linalg.norm(a, axis=1)
    speed, late = size(rate(head(0))), now > 1
    still = (np.convolve(speed < 4, np.ones(38))[:len(now)] > 37) & late
    turn, back = (speed > 20) & late, 0
    for k in (0, 1):
        going = np.stack([rate(view(head(d)))[:, k] for d in np.arange(0, 0.31, 0.05)])      # one way, for as long as any delay could matter
        way = np.where((going > 15).all(0), 1, np.where((going < -15).all(0), -1, 0))
        run = 0.0
        for x in np.maximum(0, -rate(V)[:, k] * way) / HZ * late:
            back += run > 1 and x == 0
            run = run + x if x else 0.0
    lags = np.arange(-0.03, 0.4, 0.005)
    lag = lags[np.argmin([size(V - view(head(L)))[turn].mean() for L in lags])]
    return np.array([size(rate(V) - rate(view(head(0))))[still].mean(), back / (turn.sum() / HZ / 60),
                     size(rate(V) - rate(view(head(lag))))[turn].mean(), lag * 1e3])


if __name__ == "__main__":
    a = sys.argv[1] if len(sys.argv) > 1 else "0.4"
    clips = recorded(a) if a.endswith(".npy") else [made_up(600 + i, float(a)) for i in range(8)]
    print(f"{a[-30:]:20}" + "".join(f"{x:>10}" for x in ("still", "snaps", "rough", "lag")))
    for name, make in {"no filter": Nothing, "One Euro": Euro, **{f"this, steady {k}": (lambda k=k: Motion(k)) for k in (0, 2, 4, 7, 10, 15, 20)}}.items():
        s = np.stack([score(make(), c) for c in clips])
        w = np.array([c[1][-1] for c in clips])
        print(f"{name:20}" + "".join(f"{v:10.1f}" for v in w @ s / w.sum()), flush=True)
