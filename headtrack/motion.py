"""Where the head is *now*, from pictures that are already old, without the shakes.

A frame reaches us about 40 ms after it was taken, and the next is 33 ms behind it. Left alone, the view
would tremble with the camera's noise and move in 30 steps a second.

So the view glides towards the head: slowly when it is about as close as the shake could explain, quickly
when it is further off than that. How big the shake is gets learned as it runs, because it depends on the
light. The point it glides to is a little ahead of the last picture, to win back some of the delay, but only
as far as the last two steps agree on: the smaller of the two, and nothing if they point opposite ways.

That caution is the important part. A glide can't pass the point it is heading for, so the view can only
overshoot if the look-ahead does. The filter before this one kept a running speed, which was too high just
after a turn began and stayed on just after it slowed, and each time the view ran past the head and snapped back.
"""
import numpy as np

from .solver import exp, log

UNIT = np.array([[np.pi / 180], [0.15]])   # a degree, and what a degree at the neck shifts the face (cm)
NEAR = 4.0                                 # times the shake: closer than this, the view moves slowly
BRAKE = 0.5                                # how much further it is expected to slow, once it is slowing
CALMEST = 20                               # the highest steadiness
LEAD = 0.9                                 # how much of the agreed speed to look ahead by


class Clock:
    """Even times for the pictures. Windows can stamp them on a clock that ticks every 16 ms, so pictures taken
    33 ms apart are stamped 32, 32, ... 48 ms apart. In a turn, that makes every twelfth step look too slow."""

    def __init__(self, gap=1 / 30):
        self.at, self.gap, self.steps, self.last = None, gap, [], None

    def __call__(self, stamp):
        if self.last is not None:
            self.steps = [*self.steps, stamp - self.last][-30:]
        self.last = stamp
        if self.at is None:
            self.at = stamp
            return stamp
        usual = [d for d in self.steps if 0 < d < np.median(self.steps) + 0.017]
        real = np.mean(usual) if len(usual) > 11 else self.gap
        if abs(real - self.gap) > 0.05 * self.gap:                 # the camera isn't running at the speed it claims
            self.gap = float(real)
        if self.gap < 0.0185:              # 60 a second is too close to the tick to tell a late stamp from a missed picture
            self.at = max(stamp, self.at + 0.001)
            return self.at
        n = max(1, round((stamp - self.at) / self.gap))            # more than one if a picture was missed
        off = stamp - self.at - n * self.gap
        if abs(off) < 0.02 and n < 10:
            self.at += n * self.gap + 0.05 * off
            self.gap += 0.003 * off / n
        else:                              # it paused: start again from here
            self.at = max(stamp, self.at + 0.001)
        return self.at


class Motion:
    def __init__(self, steady=4.0):
        """steady is the player's own setting: 0 is quickest, CALMEST is calmest."""
        self.steady = steady
        self.var = np.full((2, 3), 0.15 ** 2)                      # shake, squared, of turning and shifting, each way
        self.reset()

    def reset(self):
        self.past, self.shown, self.v = [], None, np.zeros((2, 3))

    @property
    def shake(self):
        return float(np.sqrt(self.var[0].mean()))

    def update(self, when, R, t):
        if self.past and not 0 < when - self.past[-1][0] < 0.3:
            self.past = []                 # the face was lost for a while: glide to it from where the view is
        self.past = p = [*self.past, (when, R, np.array(t, float))][-4:]
        step = [np.stack([log(b[1] @ a[1].T), b[2] - a[2]]) / UNIT for a, b in zip(p, p[1:])]
        self.v = np.zeros((2, 3))
        if len(step) > 1:
            a, b = step[-2] / (p[-2][0] - p[-3][0]), step[-1] / (p[-1][0] - p[-2][0])
            slowing = np.maximum(abs(a) - abs(b), 0)               # then expect it to go on slowing
            self.v = np.where(a * b > 0, np.sign(a) * np.maximum(np.minimum(abs(a), abs(b)) - BRAKE * slowing, 0), 0)
        if len(step) > 2:                  # what is left of three steps once even turning and speeding up are taken out
            odd = (step[2] - 2 * step[1] + step[0]) ** 2 / 20
            # Follow its 35th percentile, not its mean, so that bursts of real movement don't count as shake
            self.var = np.clip(self.var * np.exp(np.where(odd > 0.206 * self.var, 0.042, -0.078)), 0.05 ** 2, 1.5 ** 2)

    def at(self, when):
        """What to show at this moment. A second, even glide follows the first and rounds off its corners."""
        taken, R, t = self.past[-1]
        if self.shown is None:
            self.first = self.shown = R, t
            self.last = when
        glide, k = 0.01 + 0.005 * self.steady, min(self.steady, 10)
        hold, extra = 0.4 + 0.1 * k, 0.004 + 0.002 * k             # seconds: slower when near, and how much further to look ahead.
                                   # Past 10 only the glide grows: more hold is slow to settle after a turn, more look-ahead lets shake in
        dt, self.last = max(when - self.last, 0), when
        v = self.v * UNIT * LEAD * min(max(when - taken, 0) + extra, 0.15)
        off = self.apart(self.first, (exp(v[0]) @ R, t + v[1]))
        far = np.linalg.norm(off / UNIT / np.sqrt(self.var), axis=1, keepdims=True) / NEAR
        self.first = self.moved(self.first, off * (1 - np.exp(-dt / (glide + hold / (1 + far ** 2)))))
        self.shown = self.moved(self.shown, self.apart(self.shown, self.first) * (1 - np.exp(-dt / glide)))
        return self.shown

    @staticmethod
    def apart(a, b):
        return np.stack([log(b[0] @ a[0].T), b[1] - a[1]])

    @staticmethod
    def moved(a, by):
        return exp(by[0]) @ a[0], a[1] + by[1]
