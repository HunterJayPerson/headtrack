"""The whole app, from first start to what a game receives, with a rendered clip in place of the camera.
Run on Windows: python app_windows.py <clips folder> [NPU|GPU|CPU]   Uses a throwaway profile and leaves the registry alone."""
import os, pathlib, socket, struct, sys, tempfile, threading, time, types
import cv2
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
import headtrack.__main__ as M

clips, here = pathlib.Path(sys.argv[1]), pathlib.Path(tempfile.mkdtemp())
M.PROFILE, M.CONFIG, M.LOG, M.TRACE = here / "profile.npz", here / "config.json", here / "log.txt", here / "movement.npy"
device = sys.argv[2] if len(sys.argv) > 2 else "NPU"
port = 4200 + os.getpid() % 5000                   # so several can run at once
M.Opentrack.__init__.__defaults__ = (port,)
M.CONFIG.write_text('{"output": "opentrack", "yaw": [30, 30], "pitch": [30, 30], "device": "%s"}' % device)
load = lambda c: [cv2.imread(str(p)) for p in sorted((clips / c).glob("*.jpg"))]
SWEEP, LOOK, TRUE = load("sweep"), load("look2"), np.load(clips / "look2" / "gt.npy")


class Clip:                                        # stands in for the camera
    label, w, h, steady, playing, i, kind, names, lifted, asks = "clip", 1280, 720, True, "ahead", 0, "rendered", ["clip"], False, []

    def __init__(self, *_): Clip.me = self
    def __enter__(self): self.next = time.perf_counter(); return self
    def __exit__(self, *_): pass
    def brighter(self, on=True): self.asks.append(on); self.lifted = on

    def wait(self):
        self.next = max(self.next + 1 / 30, time.perf_counter() - 0.05)
        time.sleep(max(0, self.next - time.perf_counter()))
        st = app.stage
        if st == "ahead": b = SWEEP[0]
        elif st == "look": b = SWEEP[self.i % len(SWEEP)]; self.i += 1
        else:
            if self.playing != "run": self.playing, self.i = "run", 0
            b = LOOK[0 if self.i < 30 else min(self.i - 30, len(LOOK) - 1)]; self.i += 1
        return self.next, b, cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)


M.Camera = Clip
app = M.App(types.SimpleNamespace(fresh=False, seconds=None))
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.bind(("127.0.0.1", port)); s.settimeout(0.5)
for f in (app.track, app.send): threading.Thread(target=f, daemon=True).start()
t0, last, got, shown = time.perf_counter(), None, [], set()
while time.perf_counter() - t0 < 75 and not app.quit.is_set() and not app.broken:
    if app.stage != last: print(f"{time.perf_counter() - t0:5.1f} s  {app.stage}", flush=True); last = app.stage
    if app.stage != "find" and (app.stage, app.paused) not in shown and (app.stage != "look" or len(app.shots) > 60) and (app.stage != "run" or len(got) > 900):
        cv2.imwrite(str(here / f"{app.stage}.png"), np.hstack([M.picture(app), M.cockpit(app.view)])); shown.add((app.stage, app.paused))
    if app.stage == "look" and app.shots and len(app.shots) > 100: app.stage = "enough"
    try: d = struct.unpack("<6d", s.recv(64))
    except TimeoutError: continue
    c = Clip.me
    if c.playing == "run" and 40 < c.i < len(LOOK) + 25: got.append((c.i - 31, d[3], d[4]))
    if c.playing == "run" and c.i > len(LOOK) + 28: break
app.relearn, t1 = True, time.perf_counter()         # R, while it is busy with a picture
while app.stage == "run" and time.perf_counter() - t1 < 3: time.sleep(0.01)
assert app.stage in ("ahead", "look") and not app.broken, "R didn't start the look around again"
app.quit.set()
assert last == "run", f"stuck at '{last}' with {len(app.shots)} pictures"
g = np.array(got)                                  # in the clips, positive yaw is the player's right, positive pitch is down


def follows(col, truth):
    """Correlation with the head, allowing for up to two frames of delay."""
    return max(np.corrcoef(truth[np.maximum(g[:, 0].astype(int) - s, 0)], g[:, col])[0, 1] for s in range(3))


yaw, pitch = follows(1, TRUE[:, 1]), follows(2, -TRUE[:, 2])
print(device, "| face brightness", round(app.face_light), "| asked the camera for light:", Clip.asks)
print("messages to the game:", len(g), "| the view follows the head: yaw correlation", yaw.round(3), "| pitch", pitch.round(3))
assert len(g) > 1500 and yaw > 0.98 and pitch > 0.94
print("dots left:", len(app.targets() - {k for k, n in app.seen.items() if n >= 2}), "of", len(app.targets()), "| numbers", {k: round(float(v), 2) for k, v in app.numbers().items()})
print(M.LOG.read_text(), "\npictures of the window in", here)
