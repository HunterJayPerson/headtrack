"""The window: the camera and what to do on the left, a pretend cockpit on the right."""
import textwrap

import cv2
import numpy as np

from .motion import CALMEST

W, H = 640, 480
INK, SOFT, GOOD, WARN = (235, 235, 235), (160, 160, 160), (120, 210, 120), (80, 170, 250)


def say(im, s, y, colour=INK, size=0.55, x=16):
    cv2.putText(im, s, (x + 1, y + 1), cv2.FONT_HERSHEY_SIMPLEX, size, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(im, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, colour, 1, cv2.LINE_AA)


def dark(app):
    return "Your face is dark: a light in front of you would help" if (app.face_light or 99) < app.DIM else ""


def picture(app):
    im = np.full((H, W, 3), 30, np.uint8)
    if app.show:
        bgr, roi = app.show
        k = W / bgr.shape[1]
        small = cv2.resize(bgr, (W, max(360, round(bgr.shape[0] * k))))
        top = (len(small) - 360) // 2      # a squarer camera loses its top and bottom here, only for show
        small = small[top:top + 360, ::-1].copy()                  # as in a mirror
        small = cv2.convertScaleAbs(small, alpha=min(3.0, max(1.0, 110 / max(small.mean(), 1))))
        if roi:
            cv2.circle(small, (int(W - roi[0] * k), int(roi[1] * k) - top), int(roi[2] * k / 2.6), GOOD, 1, cv2.LINE_AA)
        im[60:420] = small
    st = app.stage
    if app.broken:
        for i, line in enumerate(textwrap.wrap(app.note, 72)[:6]):
            say(im, line, 36 + 24 * i, WARN, 0.5)
    elif st == "find":
        say(im, "Starting the camera...", 36)
    elif st == "ahead":
        say(im, "Look at the middle of your screen and hold still", 36, INK if app.show and app.show[1] else WARN)
        say(im, app.note or dark(app), 446, WARN)
    elif st in ("look", "enough"):
        say(im, "Turn your head slowly until every dot is green", 36)
        todo = app.targets()
        for y, p in todo:
            c = GOOD if app.seen.get((y, p), 0) >= 2 else (90, 90, 90)
            cv2.circle(im, (W // 2 + y * 42, 240 - p * 42), 9, c, -1, cv2.LINE_AA)
        say(im, "Enter: that's as far as I turn", 460, SOFT, 0.45)
    elif st == "learn":
        say(im, app.note + "...", 36)
    else:
        n = app.numbers()
        if app.paused:
            say(im, "Paused: Ctrl+Alt+P starts it" + (" moving the mouse" if app.c["output"] == "mouse" else ""), 36, WARN)
        elif n and n["lost"] > 0.5:
            say(im, "Can't see your face", 36, WARN)
        elif n and n["skin"] < 0.35 and dark(app):
            say(im, dark(app), 36, WARN)
        elif app.partly:
            say(im, "Only learned part of your face: light it from the front, then R", 36, WARN)
        elif n and n["skin"] < 0.25:
            say(im, "Tracking roughly: more light, or R to learn your face again", 36, WARN)
        else:
            g = getattr(getattr(app, "out", None), "name", None)
            say(im, f"Tracking{': ' + g if g else ''}", 36, GOOD)
        if n:
            say(im, f"{n['fps']:.0f} fps   camera {n['camera_ms']:.0f} ms   computing {n['compute_ms']:.0f} ms   "
                    f"skin match {n['skin']:.0%}   steadiness {app.c['steady']:g} of {CALMEST} (+ calmer, - quicker)", 440, SOFT, 0.45)
        say(im, "C centre  P pause  R learn face again  V next camera  Q quit   (in a game: Ctrl+Alt+C, Ctrl+Alt+P)", 464, SOFT, 0.4)
    return im


def _world():
    s = []
    for k in range(-20, 21):               # the ground
        s += [((k * 40, 12, -800), (k * 40, 12, 800), (70, 95, 70)), ((-800, 12, k * 40), (800, 12, k * 40), (70, 95, 70))]
    for x in (-14, 14):                    # a runway
        s.append(((x, 12, 20), (x, 12, 800), (200, 200, 200)))
    for a in range(0, 360, 30):            # towers all round, so there's something to look for
        x, z = 260 * np.sin(np.radians(a)), 260 * np.cos(np.radians(a))
        c = (90, 160, 250) if a % 90 == 0 else (170, 140, 110)
        for dx, dz in ((-9, 0), (9, 0)):
            s.append(((x + dx, 12, z + dz), (x + dx, -40 - a % 90, z + dz), c))
        s.append(((x - 9, -40 - a % 90, z), (x + 9, -40 - a % 90, z), c))
    return s


def _cabin():
    c, s = (190, 190, 190), []
    dash = [(-0.7, 0.28, 0.55), (-0.4, 0.2, 0.75), (0.4, 0.2, 0.75), (0.7, 0.28, 0.55)]
    s += [(a, b, c) for a, b in zip(dash, dash[1:])]
    for x in (-1, 1):
        s += [((x * .4, .2, .75), (x * .32, -.5, .45), c), ((x * .7, .28, .55), (x * .75, .28, -.6), c),
              ((x * .32, -.5, .45), (x * .36, -.55, -.4), c), ((x * .75, .28, -.1), (x * .36, -.55, -.1), c)]
    for x in (-.22, 0, .22):
        p = [(x + .08 * np.cos(a), .3 + .08 * np.sin(a), .72) for a in np.linspace(0, 2 * np.pi, 13)]
        s += [(a, b, (120, 200, 230)) for a, b in zip(p, p[1:])]
    return s


WORLD, CABIN = _world(), _cabin()


def cockpit(v, f=330):
    """What a game would show for view (yaw right, pitch up, roll right, x, y, z in cm)."""
    y, p, r = np.radians(v[:3])
    Y = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    P = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    Q = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    R = (Y @ P @ Q).T
    im = np.full((H, W, 3), (48, 38, 30), np.uint8)
    eye = np.array([v[3], -v[4], -v[5]]) / 100
    for lines, at, near, w in ((WORLD, np.zeros(3), 1.0, 1), (CABIN, eye, 0.05, 2)):
        a = (np.array([s[0] for s in lines], float) - at) @ R.T
        b = (np.array([s[1] for s in lines], float) - at) @ R.T
        for q0, q1, s in zip(a, b, lines):
            if q0[2] < near and q1[2] < near:
                continue
            if q0[2] < near or q1[2] < near:                       # cut the line where it passes behind you
                k = (near - q0[2]) / (q1[2] - q0[2])
                m = q0 + (q1 - q0) * k
                q0, q1 = (m, q1) if q0[2] < near else (q0, m)
            e = [np.clip((f * q[0] / q[2] + W / 2, f * q[1] / q[2] + H / 2), -9999, 9999) for q in (q0, q1)]
            cv2.line(im, tuple(map(int, e[0])), tuple(map(int, e[1])), s[2], w, cv2.LINE_AA)
    say(im, f"view  {v[0]:+.0f} across  {v[1]:+.0f} up  {v[2]:+.0f} tilt", 464, SOFT, 0.45)
    return im
