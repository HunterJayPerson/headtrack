import pathlib, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
from headtrack.solver import *

FACE, TRI = load_obj(pathlib.Path(__file__).parents[1] / "headtrack" / "canonical_face_model.obj")
CAM = Camera.for_frame(1280, 720)
rng = np.random.default_rng(0)


def test_exp_log():
    w = rng.normal(size=(50, 3))
    assert np.allclose(log(exp(w)), w)


def test_normals_face_the_camera():
    assert (FACE.normal[:, 2] < 0).mean() > 0.95     # head axes: z goes into the head


def test_exact_pose_from_far_start():
    for yaw, pitch, roll in [(0, 0, 0), (40, 10, 5), (-55, -20, 0), (10, 25, -20)]:
        R = exp(np.radians([pitch, yaw, roll])); t = np.array([3.0, -2, 60])
        p = first_pose(FACE, CAM, CAM.project(FACE.X @ R.T + t))
        assert np.degrees(np.linalg.norm(log(p.R @ R.T))) < 0.01 and np.abs(p.t - t).max() < 0.01


def test_learned_face_beats_generic():
    """A person whose face differs from the generic mesh by millimetres: the map must recover it."""
    c = FACE.X - FACE.X.mean(0)
    true = Face(FACE.X + 0.35 * np.sin(c @ rng.normal(size=(3, 3)) * 0.35 + rng.normal(size=3)), FACE.normal, FACE.sigma)
    def shoot(n, amp):
        out = []
        for _ in range(n):
            R = exp(np.radians(rng.uniform(-1, 1, 3) * amp)); t = np.array([*rng.uniform(-5, 5, 2), rng.uniform(50, 70)])
            out.append((R, t, CAM.project(true.X @ R.T + t) + rng.normal(size=(N, 2)) * 0.7))
        return out
    learned, _ = fit_face(FACE, TRI, CAM, np.stack([s[2] for s in shoot(80, np.array([20, 40, 12]))]))
    def spread(face, shots):                          # error left after one fixed offset is removed
        d = np.stack([log(R.T @ first_pose(face, CAM, uv).R) for R, _, uv in shots])
        return np.degrees(np.sqrt(((d - d.mean(0)) ** 2).sum(1).mean()))
    shots = shoot(40, np.array([20, 40, 12]))
    g, l = spread(FACE, shots), spread(learned, shots)
    print(f"generic {g:.2f} deg, learned {l:.2f} deg")
    assert l < 0.35 and l < g / 2


def test_signs_are_the_players_own():
    """The camera faces the player, so their right is the picture's left."""
    nose = lambda R: R @ [0, 0, -1]                    # out of the face; camera x is picture-right, y is down
    for yaw, pitch, roll in [(20, 0, 0), (0, 15, 0), (0, 0, 10), (-30, -10, 5)]:
        # build the pose from what the player does, by tilting, then nodding, then turning
        R = exp([0, np.radians(yaw), 0]) @ exp([-np.radians(pitch), 0, 0]) @ exp([0, 0, -np.radians(roll)])
        y, p, r = angles(R)
        n, top = nose(R), R @ [0, -1, 0]
        assert np.sign(round(y, 6)) == -np.sign(round(n[0], 6)) or abs(y) < 1e-6      # turned right: nose to picture-left
        assert (p > 1e-6) == (n[1] < -1e-6) or abs(p) < 1e-6                          # looked up: nose up
        if yaw == pitch == 0:
            assert np.sign(r) == -np.sign(top[0])                                     # tilted right: head's top to picture-left
        assert np.allclose([y, p, r], [yaw, pitch, roll], atol=1e-6)


def play(m, yaw, shake=0.0, seconds=3.0, late=0.043):
    """A head turning as yaw(time) in degrees, through a 30 a second camera; what is shown, 250 times a second."""
    r, now, out, i = np.random.default_rng(1), np.arange(late, seconds, 0.004), [], 0
    for x in now:
        while i / 30 + late <= x:
            m.update(i / 30, exp([0, np.radians(yaw(i / 30)), 0]) @ exp(np.radians(r.normal(size=3) * shake)), np.zeros(3))
            i += 1
        out.append(np.degrees(log(m.at(x)[0])[1]))
    return now, np.array(out)


def ease(x):
    """A natural turn from 0 to 1: speeds up, slows down."""
    x = np.clip(x, 0, 1)
    return x ** 3 * (10 - 15 * x + 6 * x * x)


def test_the_view_never_snaps_back_in_a_turn():
    """Turns that start, change speed and stop: the view must not go back on itself. (The filter before went back 5 to 9 degrees.)"""
    from headtrack.motion import Motion
    for limit, yaw in ((0.6, lambda x: 60 * ease((x - 1) / 0.6)),                              # one quick turn
                       (0.3, lambda x: 30 * ease((x - 1) / 0.35) + 25 * ease((x - 1.3) / 1.2)),    # fast, then slower
                       (2.5, lambda x: 40 * np.clip((x - 1) / 0.4, 0, 1))):                    # stops dead, which nothing can foresee
        for steady in (4, 10, 20):
            _, y = play(Motion(steady), yaw, shake=0.08)
            back = (np.maximum.accumulate(y) - y).max()
            assert back < limit, (steady, back)


def test_motion_keeps_up():
    from headtrack.motion import Motion
    for steady, slack in ((0, 0.045), (4, 0.085), (10, 0.15), (20, 0.24)):
        now, y = play(Motion(steady), lambda x: 60 * max(0, x - 1), shake=0.08)          # 60 degrees a second
        late = now[-1] - 1 - y[-1] / 60
        assert 0 < late < slack, (steady, late)


def test_motion_calms_shake():
    """Held still, a shaky picture must come out much calmer, and calmer still when asked."""
    from headtrack.motion import Motion
    wobble = [np.std(play(Motion(k), lambda x: 0, shake=0.4, seconds=8)[1][500:]) for k in (0, 4, 10, 20)]
    assert wobble[0] < 0.4 / 2 and wobble[1] < 0.4 / 3 and wobble == sorted(wobble, reverse=True), wobble


def test_clock_evens_out_the_stamps():
    """Stamped to the nearest 16 ms, with pictures missed, by cameras that don't all run at the speed they claim."""
    from headtrack.motion import Clock
    for fps, claimed in ((30, 30), (29.97, 30), (25, 30), (24, 30), (15, 30), (10, 30), (30, 60), (60, 60)):
        c, true = Clock(1 / claimed), np.arange(1000) / fps
        true = true[np.random.default_rng(1).random(1000) > 0.02]
        stamps = np.floor(true / 0.016) * 0.016
        got = np.array([c(x) for x in stamps])
        assert np.diff(got).min() > 0
        assert np.std((got - true)[200:]) < (0.0015 if fps <= 30 else 0.005), (fps, claimed)
        assert abs(c(true[-1] + 60) - true[-1] - 60) < 1e-6                              # a long gap: start again


def test_the_best_picture_format_is_chosen():
    from headtrack.camera import choose
    laptop = [("NV12", 1280, 720, 30), ("MJPG", 1280, 720, 30), ("NV12", 640, 480, 30)]
    usb = [("YUY2", 640, 480, 30), ("YUY2", 1280, 720, 10), ("MJPG", 1280, 720, 30), ("MJPG", 1920, 1080, 30)]
    assert choose(laptop) == laptop[0] and choose(usb) == usb[2]                         # not the plain one at 10 a second
    assert choose([("YUY2", 640, 480, 30), ("YUY2", 160, 120, 30)])[1] == 640
    assert choose([("MJPG", 1280, 720, 60), ("MJPG", 1280, 720, 30)])[3] == 30
    assert choose([("YUY2", 1280, 720, 10), ("YUY2", 640, 480, 15)])[3] == 15
    assert choose([("NV12", 3840, 2160, 30), ("NV12", 1920, 1080, 30)])[1] == 1920


def test_padded_pictures_are_unpacked():
    """Some cameras pad each row: read as if they didn't, the picture shears."""
    from headtrack.camera import unpack
    w, h, stride = 64, 48, 80
    y, uv = rng.integers(0, 255, (h, w), np.uint8), rng.integers(0, 255, (h // 2, w // 2, 2), np.uint8)
    raw = np.zeros(stride * h * 3 // 2, np.uint8)
    raw[:stride * h].reshape(h, stride)[:, :w] = y
    raw[stride * h:].reshape(h // 2, stride)[:, :w] = uv.reshape(h // 2, w)
    a, b = unpack(raw, stride, w, h)
    assert (a == y).all() and (b == uv).all()


def test_c_centres_at_once_in_poor_light(tmp_path, monkeypatch):
    """C used to wait for a good skin match: in poor light it did nothing, then took whichever way you looked when one came."""
    import types
    import headtrack.__main__ as M
    for n in ("PROFILE", "CONFIG", "LOG"):
        monkeypatch.setattr(M, n, tmp_path / n)

    class T:
        roi, checked, map, yaw, share = None, True, 1, 0, 0.25
        def __call__(self, *_): return Pose(exp(np.radians([0.0, self.yaw, 0])), np.array([0, 0, 60.0])), self.share
        def check(self, *_): pass

    app, gray, now = M.App(types.SimpleNamespace(fresh=False)), np.zeros((720, 1280), np.uint8), iter(range(9999))
    app.t, app.stage = T(), "run"

    def look(yaw, share, pictures):
        app.t.yaw, app.t.share = yaw, share
        for _ in range(pictures):
            app.frame(next(now) / 30, None, gray)
        return app.centre and round(np.degrees(np.arctan2(app.centre[0][0, 2], app.centre[0][2, 2])))

    assert look(5, 0.25, M.WAIT) is None                           # starting up, it hopes for a good match
    assert look(5, 0.25, 1) == 5                                   # but not for ever, or the game would get nothing
    app.do("centre")
    assert look(12, 0.25, 1) == 12
    assert look(30, 0.6, 5) == 12                                  # and a better match later doesn't move it
    app.stage, app.centre, app.centre_in = "run", None, M.WAIT
    assert look(8, 0.25, 3) is None and look(9, 0.6, 1) == 9       # a good match is used as soon as there is one
