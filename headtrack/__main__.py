"""Head tracking for games. See README.md. Run: python -m headtrack [--fresh] [--cameras] [--seconds N]"""
import argparse
import collections
import ctypes
import json
import pathlib
import threading
import time
import traceback

import cv2
import numpy as np

from .camera import Camera
from .motion import CALMEST, Motion
from .output import Games, Mouse, Opentrack, curve
from .screen import cockpit, picture
from .solver import angles
from .tracker import Tracker

HERE = pathlib.Path(__file__).resolve().parent
HOME = HERE.parents[1]                     # where it was installed: models, game libraries, profile, settings
PROFILE, CONFIG, LOG, TRACE = HOME / "profile.npz", HOME / "config.json", HOME / "headtrack.log", HOME / "movement.npy"
DEFAULTS = {
    "output": "trackir",                   # trackir (and FreeTrack), mouse, or opentrack
    "yaw": [35, 150], "pitch": [20, 80], "roll": [30, 30],     # a head turn of [this] gives a view turn of [this], degrees
    "move": [12, 25],                      # a head shift of [this] gives a view shift of [this], cm
    "steady": 4.0,                         # 0 is quickest, 20 is calmest
    "mouse_per_degree": 12.0,
    "camera": None,                        # part of a camera's name, or null for the first one. V in the window changes it
    "wide": 70,                            # how many degrees the camera sees from side to side
    "device": "NPU",                       # NPU, GPU (Intel's) or CPU. Without an NPU it uses the processor
    "extra_ms": 8,                         # how long the screen takes to show a frame
}
PIVOT = np.array([0, 3.0, 9.0])            # about where the neck turns, so turning doesn't read as shifting
KEYS = {1: "centre", 2: "pause"}           # Ctrl+Alt+C, Ctrl+Alt+P
WAIT = 60                                  # pictures (2 s) to hope for a good skin match in, before the first 'ahead' is set without
DIM = 60                                   # a face darker than this (0 to 255) tracks noticeably less steadily


def log(*a):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + " ".join(map(str, a))
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


class App:
    DIM = DIM
    YAWS, PITCHES = range(-40, 41, 10), range(-20, 21, 10)

    def __init__(self, a):
        self.a, self.quit, self.lock = a, threading.Event(), threading.Lock()
        self.motion, self.centre = Motion(), None
        self.settings()
        self.trace = collections.deque(maxlen=30 * 60 * 10)        # ten minutes of numbers, never pictures
        self.paused = self.c["output"] == "mouse"                  # or it would grab the desktop's pointer at once
        self.centre_in = WAIT              # wherever you look when it starts is 'ahead'. None: nothing to do
        self.stage, self.note, self.shots, self.seen, self.still = "find", "", [], {}, []
        self.view, self.raw, self.stats, self.show = np.zeros(6), np.zeros(6), [], None
        self.broken = self.relearn = self.partly = False
        self.last_face, self.count = 0.0, [0, 0]                      # frames, and frames with a face
        self.change, self.cam, self.t = threading.Event(), None, None
        self.face_light, self.asked = None, None                   # how bright the face is, and when more light was asked for

    def settings(self):
        if not CONFIG.exists():
            CONFIG.write_text(json.dumps(DEFAULTS, indent=2))
        self.stamp = CONFIG.stat().st_mtime
        self.c = {**DEFAULTS, **json.loads(CONFIG.read_text())}
        self.motion.steady = float(np.clip(self.c["steady"], 0, CALMEST))

    def steadier(self, by):
        self.c["steady"] = float(np.clip(self.c["steady"] + by, 0, CALMEST))
        self.motion.steady = self.c["steady"]
        self.keep()

    def keep(self):
        CONFIG.write_text(json.dumps(self.c, indent=2))
        self.stamp = CONFIG.stat().st_mtime

    def next_camera(self):
        names = self.cam.names if self.cam else []
        if len(names) > 1 or self.broken and names:
            self.c["camera"] = names[(names.index(self.cam.label) + 1) % len(names)] if self.cam.label in names else names[0]
            self.keep()
            self.change.set()

    def make_output(self):
        k = self.c["output"]
        return Mouse(self.c["mouse_per_degree"]) if k == "mouse" else Opentrack() if k == "opentrack" else Games(HOME / "game")

    # ---- one thread: camera to pose

    def track(self):
        while not self.quit.is_set():
            self.change.clear()
            self.cam = Camera(self.c["camera"])
            try:
                with self.cam:
                    self.broken = False
                    self.follow(self.cam)
            except Exception as e:         # say so, and wait for V to try another camera
                self.note, self.broken = str(e) if isinstance(e, RuntimeError) else "Something went wrong: see headtrack.log", True
                log(traceback.format_exc())
                while not self.quit.is_set() and not self.change.wait(0.2):
                    pass

    def follow(self, cam):
        log("camera", cam.label, cam.kind, "| holds its speed in dim light:", cam.steady, "| cameras:", ", ".join(cam.names))
        make = lambda d: Tracker(HOME / "models", HERE / "canonical_face_model.obj", cam.w, cam.h, d, d, self.c["wide"], cache=HOME / "ovcache")
        self.asked = self.face_light = None
        try:
            self.t = make(self.c["device"])
        except Exception as e:             # most computers have no NPU
            log(self.c["device"], "not usable, using the processor:", str(e).splitlines()[0][:160])
            self.t = make("CPU")
        if PROFILE.exists() and not self.a.fresh:
            try:
                self.t.load(PROFILE, cam.label)
            except Exception as e:         # from an older version, or another camera
                log("can't use the saved profile, learning your face again:", repr(e)[:200])
                self.t.forget()
        with self.lock:
            self.motion.reset()
        self.still, self.centre_in, self.stage = [], WAIT, "run" if self.t.map else "ahead"
        while not self.quit.is_set() and not self.change.is_set():
            f = cam.wait()
            if f:
                self.frame(*f)
        self.stage = "find"

    def frame(self, taken, bgr, gray):
        t0 = time.perf_counter()
        if self.relearn:                   # R: done here, because this thread may have been half way through a picture
            self.relearn = False
            self.t.forget()
            self.still, self.stage = [], "ahead"
        if self.stage == "run":
            r = self.t(bgr, gray)
            if r:
                p, share = r
                with self.lock:
                    self.motion.update(taken, p.R, p.t)
                    if self.centre_in is not None:
                        ready = share > 0.35 or self.centre_in == 0
                        self.centre_in = None if ready else self.centre_in - 1
                        if ready:
                            self.centre = p.R, p.t
                self.last_face = time.perf_counter()
            p = r[0] if r else None
            self.trace.append([taken, *(np.r_[p.R.ravel(), p.t] if p else np.full(12, np.nan)), r[1] if r else 0, self.t.checked,
                               gray[::16, ::16].mean(), self.motion.steady, *self.view[:3]])      # and what the game is shown
            self.stats.append((taken, t0, time.perf_counter(), r[1] if r else np.nan))
            del self.stats[:-300]
            self.t.check(bgr, gray)
        else:
            r = self.t.rough(bgr, gray)
            self.calibrate(r, gray)
        self.count = [self.count[0] + 1, self.count[1] + bool(r)]
        self.show = bgr, self.t.roi
        self.light(gray)

    def light(self, gray):
        """A webcam sets its exposure by the whole room, so a dark face, or anyone with a window behind them, gets too
        little. Ask the camera to favour the face, once, and stop asking if that made no difference."""
        if self.t.roi is None or self.count[0] % 10:
            return
        x, y, side = (int(v) for v in self.t.roi[:3])
        face = gray[max(y - side // 6, 0):y + side // 6, max(x - side // 6, 0):x + side // 6]
        if not face.size:
            return
        now, last = float(np.median(face)), self.face_light
        self.face_light = now if last is None else 0.8 * last + 0.2 * now
        t = time.perf_counter()
        if self.asked is None and self.count[1] > 30:
            self.asked = t, self.face_light
            if self.face_light < DIM:
                self.cam.brighter()
        elif self.asked and self.cam.lifted and t - self.asked[0] > 4:
            better = self.face_light > 1.08 * self.asked[1]
            log(f"dark face: asked the camera to favour it, brightness {self.asked[1]:.0f} -> {self.face_light:.0f}", "" if better else "(no help, put back)")
            if not better:
                self.cam.brighter(False)
            self.cam.lifted, self.asked = False, ()

    def calibrate(self, r, gray):
        if r is None or r[0] is None:
            self.still = []
            return
        p, turned, uv = r
        R = self.t.blend(p, turned)
        if self.stage == "ahead":          # half a second of holding still, looking ahead
            self.still.append(R)
            del self.still[:-20]
            if len(self.still) == 20 and max(np.abs(angles(self.still[0].T @ x)).max() for x in self.still) < 2.5:
                self.zero, self.stage, self.note = R, "look", ""
                self.shots, self.seen, self.began = [(gray, *r)], {(0, 0): 1}, time.perf_counter()
            return
        y, q, _ = angles(self.zero.T @ R)
        k = (int(np.clip(round(y / 10), -5, 5)), int(np.clip(round(q / 10), -3, 3)))
        if self.seen.get(k, 0) < 7 and len(self.shots) < 260:
            self.shots.append((gray, *r))
            self.seen[k] = self.seen.get(k, 0) + 1
        left = self.targets() - {k for k, n in self.seen.items() if n >= 2}
        slow = time.perf_counter() - self.began > 40 and len(left) < 0.4 * len(self.targets())      # near enough
        if self.stage == "enough" or slow or not left:
            self.learn()

    def targets(self):
        return {(y // 10, p // 10) for y in self.YAWS for p in self.PITCHES if (y / 45) ** 2 + (p / 22) ** 2 <= 1}

    def learn(self):
        self.stage, t0 = "learn", time.perf_counter()
        try:
            info = self.t.learn(self.shots, lambda s: setattr(self, "note", s))
        except (ValueError, np.linalg.LinAlgError) as e:
            log("couldn't learn your face:", e)
            self.t.forget()
            self.note, self.shots, self.still, self.stage = "That didn't work. Try more light on your face.", [], [], "ahead"
            return
        self.shots = []
        self.partly = info["used"] < 0.5 * info["of"]              # don't lose a good one to a bad light
        if keep := not self.partly or not PROFILE.exists():
            self.t.save(PROFILE, self.cam.label)
        log("learned your face:", info, f"in {time.perf_counter() - t0:.0f} s", "" if keep else "| only partly, so the saved one was kept")
        self.t.lost()
        with self.lock:
            self.motion.reset()
        self.note, self.centre_in, self.stage = "", WAIT, "run"

    # ---- another: pose to game, 250 times a second

    def send(self):
        out, k, beat, ease = None, None, 0, 0.0
        try:
            out, k = self.make_output(), self.c["output"]
            self.out = out
            while not self.quit.is_set():
                time.sleep(0.004)
                now, beat = time.perf_counter(), beat + 1
                if beat % 250 == 0 and CONFIG.stat().st_mtime != self.stamp:
                    try:
                        self.settings()
                    except ValueError as e:
                        self.stamp = CONFIG.stat().st_mtime
                        log("config.json has a mistake in it, keeping the old settings:", e)
                    if self.c["output"] != k:
                        out.close()
                        out, k = self.make_output(), self.c["output"]
                        self.out, self.paused = out, k == "mouse"
                with self.lock:
                    ok = self.motion.past and self.centre is not None and self.stage == "run"
                    if ok:
                        (R0, t0), (R, t) = self.centre, self.motion.at(now + self.c["extra_ms"] / 1000)
                # A lost face holds for a moment, then drifts back to straight ahead
                ease += np.clip((1.0 if ok and now - self.last_face < 0.4 else 0.0) - ease, -0.006, 0.03)
                if not ok:
                    continue
                y, p, r = angles(R0.T @ R)
                m = R0.T @ (R @ PIVOT + t - R0 @ PIVOT - t0) * [-1, -1, 1]
                self.raw = np.r_[y, p, r, m]
                c = self.c
                v = np.array([curve(y, *c["yaw"]), curve(p, *c["pitch"]), curve(r, *c["roll"], 1.0),
                              *(np.clip(m / c["move"][0], -1, 1) * c["move"][1])]) * ease
                self.view = v
                if self.paused:
                    if isinstance(out, Mouse):
                        out.pause()
                    continue
                out.send(*map(float, v))
        except Exception:
            log(traceback.format_exc())
            self.quit.set()
        finally:
            if out:
                out.close()

    def keys(self):
        """Ctrl+Alt+C and Ctrl+Alt+P, which work inside a game."""
        u = ctypes.windll.user32
        for i, ch in ((1, "C"), (2, "P")):
            if not u.RegisterHotKey(None, i, 0x4003, ord(ch)):
                log(f"another program already has Ctrl+Alt+{ch}")
        msg = (ctypes.c_byte * 48)()
        while not self.quit.is_set():
            if u.PeekMessageW(ctypes.byref(msg), None, 0x312, 0x312, 1):
                self.do(KEYS.get(int.from_bytes(bytes(msg[16:24]), "little")))
            time.sleep(0.02)

    def do(self, what):
        if what == "centre":
            with self.lock:                # the next picture, however poor: later, you may be looking somewhere else
                self.centre_in = 0
        elif what == "pause":
            self.paused = not self.paused

    # ---- the window

    def window(self):
        name, t0 = "Head tracking", time.perf_counter()
        cv2.namedWindow(name, cv2.WINDOW_AUTOSIZE)
        while not self.quit.is_set():
            cv2.imshow(name, np.hstack([picture(self), cockpit(self.view)]))
            k = ord(chr(cv2.waitKey(25) & 0xFF).lower())           # or Caps Lock would turn the keys off
            if k in (27, ord("q")) or cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) < 1:
                break
            if k == ord("c"):
                self.do("centre")
            elif k == ord("p"):
                self.do("pause")
            elif k in (ord("+"), ord("="), ord("-")):
                self.steadier(-1 if k == ord("-") else 1)
            elif k == ord("v"):
                self.next_camera()
            elif k == ord("r") and self.stage == "run":
                self.relearn = True
            elif k == 13 and self.stage == "look" and len(self.shots) >= 60:
                self.stage = "enough"
            if self.a.seconds and time.perf_counter() - t0 > self.a.seconds:
                break
        self.quit.set()

    def numbers(self):
        """Live timings: frames a second, camera delay, computing time, share of skin points agreeing."""
        s = np.array(self.stats[-90:])
        if len(s) < 10:
            return None
        return dict(fps=1 / np.diff(s[:, 0]).mean(), camera_ms=np.median(s[:, 1] - s[:, 0]) * 1e3,
                    compute_ms=np.median(s[:, 2] - s[:, 1]) * 1e3, compute_p95=np.percentile(s[:, 2] - s[:, 1], 95) * 1e3,
                    skin=np.nanmedian(s[:, 3]) if np.isfinite(s[:, 3]).any() else 0, lost=np.isnan(s[:, 3]).mean(),
                    brightness=self.trace[-1][15], shake=self.motion.shake)


def stay_awake():
    """Windows slows programs that are behind a full-screen game. Ask it not to."""
    k, w = ctypes.windll.kernel32, ctypes.windll.winmm
    w.timeBeginPeriod(1)
    k.GetCurrentProcess.restype = ctypes.c_void_p
    me = ctypes.c_void_p(k.GetCurrentProcess())
    k.SetPriorityClass(me, 0x8000)                                 # above normal
    k.SetProcessInformation(me, 4, (ctypes.c_ulong * 3)(1, 5, 0), 12)   # no power throttling, keep the fine timer


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fresh", action="store_true", help="learn your face again")
    p.add_argument("--cameras", action="store_true", help="list the cameras and their settings, without starting any")
    p.add_argument("--seconds", type=float, help="stop after this long (for testing)")
    a = p.parse_args()
    if a.cameras:
        from . import uvc
        return uvc.show()
    cv2.setNumThreads(2)
    stay_awake()
    app = App(a)
    ts = [threading.Thread(target=f, daemon=True) for f in (app.track, app.send, app.keys)]
    [t.start() for t in ts]
    app.window()
    if len(app.trace) > 100:
        np.save(TRACE, np.array(app.trace))
    log("timings:", {k: round(float(v), 2) for k, v in (app.numbers() or {}).items()}, "| stage:", app.stage,
        "| face seen in", app.count[1], "of", app.count[0], "frames")
    ts[0].join(6)                          # let the camera be put back as it was
    ts[1].join(1)


if __name__ == "__main__":
    main()
