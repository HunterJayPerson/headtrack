"""One frame in, one head pose out. Networks for a rough answer, skin matching for the exact one."""
import numpy as np

from .face import Finder, Landmarks, PoseNet, core, mirror_map, roi_around
from .skin import SkinMap, View
from .solver import Camera, Face, Pose, exp, first_pose, fit_face, load_obj, log, solve_pose


def middle(Rs):
    """The typical rotation of many: a mean that ignores stragglers."""
    A = np.eye(3)
    for _ in range(20):
        A = A @ exp(np.median(log(A.T @ Rs), 0))
    return A


def bend(R, span=None):
    """What a network's error depends on: where the head points, as a smooth curve. `span` is the range
    of directions that was learned from; outside it, the edge's value is used, never a guess beyond."""
    y, p = np.arctan2(R[..., 0, 2], R[..., 2, 2]), np.arcsin(np.clip(-R[..., 1, 2], -1, 1))
    if span is not None:
        y, p = np.clip(y, span[0], span[1]), np.clip(p, span[2], span[3])
    return np.stack([np.ones_like(y), y, p, y * y, y * p, p * p], -1)


FIX = np.r_[np.full(3, np.radians(6)), np.full(3, 3.0)]            # the most a correction may do: 6 degrees, 3 cm

SURE = 0.18, 0.30                          # share of skin points that must agree: below the first the networks are the
                                           # better guess, above the second the skin is (measured in dim, grainy light)


class Tracker:
    LEAD = np.eye(3)                       # turns PoseNet's idea of 'straight ahead' into the landmarks'

    def __init__(self, models, mesh, w, h, landmark_device="CPU", pose_device="CPU", hfov=70.0, reads=4, cache=None, focal=None):
        c = core(cache)
        self.cam = Camera.for_frame(w, h, hfov)
        if focal:
            self.cam.f = focal
        self.generic, self.tri = load_obj(mesh)
        self.finder = Finder(models, w, h)
        self.marks = Landmarks(c, models, mirror_map(self.generic.X), landmark_device, reads)
        self.net = PoseNet(c, models, pose_device)
        self.forget()

    def forget(self):
        self.face, self.lead, self.map, self.fix = self.generic, self.LEAD, None, None
        self.lost()

    def lost(self):
        self.roi = self.pose = self.now = self.before = None
        self.box = (0.0, 0.0, 1 / 1.5)     # PoseNet's crop, relative to the landmarks' crop
        self.step, self.odd, self.count = np.zeros(2), 0, 0
        self.gap = np.eye(3), np.zeros(3)  # how the skin's answer has lately differed from the networks'
        self.apart = None                  # how PoseNet alone differs from the full answer, last time both were known

    def rough(self, bgr, gray):
        """The two networks' answers: landmark Pose, PoseNet rotation, landmarks. None if there's no face.
        Past about 60 degrees the landmarks give up well before PoseNet does: then only the rotation is given."""
        if self.now is not None:           # frame it from the pose already known
            self.roi = roi_around(self.cam.project(self.face.X @ self.now.R.T + self.now.t))
            self.step[:] = 0
        elif self.roi is None:
            b = self.finder(bgr)
            if b is None:
                return None
            self.marks.start(bgr, (b[0], b[1], 1.5 * b[2], 0.0))
            self.roi = roi_around(self.marks.finish()[0])
        x, y, side, tilt = self.roi
        x, y = x + self.step[0], y + self.step[1]
        if np.hypot(*self.box[:2]) > 1 / 3 or not 0.3 < self.box[2] < 1.2:
            self.box = (0.0, 0.0, 1 / 1.5)
        self.net.box = (x + self.box[0] * side, y + self.box[1] * side, self.box[2] * side)
        self.marks.start(bgr, (x, y, side, tilt))
        self.net.start(gray)
        uv, sure = self.marks.finish()
        turned = self.net.finish(self.cam)
        if sure < 0:
            b = self.finder(bgr)
            if b is None or self.apart is None or np.hypot(b[0] - self.net.box[0], b[1] - self.net.box[1]) > b[2] / 2:
                self.lost()
                return None
            self.pose = None
            return None, turned, None
        roi = roi_around(uv)
        bx, by, bs = self.net.box
        self.box = ((bx - roi[0]) / roi[2], (by - roi[1]) / roi[2], bs / roi[2])
        self.step = 0.7 * np.array([roi[0] - self.roi[0], roi[1] - self.roi[1]])       # keep the crop ahead of a fast turn
        self.roi = roi
        p = self.pose
        p = first_pose(self.face, self.cam, uv) if p is None or p.rms > 0.08 else solve_pose(self.face, self.cam, uv, p.R, p.t.copy())
        self.pose = p
        return p, turned, uv

    def blend(self, p, turned):
        """The two networks' errors often pull opposite ways, so between them beats either. PoseNet gets
        the larger say: on real people it is the better of the two."""
        R = turned @ self.lead
        return R @ exp(log(R.T @ p.R) * 0.35)

    def networks(self, bgr, gray):
        """Their joint answer, corrected for this face. None if there's no face."""
        r = self.rough(bgr, gray)
        if r is None:
            return None
        p, turned, _ = r
        if p is None:                      # PoseNet alone, less its last known offset, so the view doesn't jump
            return Pose(turned @ self.apart[0], self.net.where + self.apart[1])
        R, t = self.blend(p, turned), p.t
        d = np.clip(bend(R, self.span) @ self.fix, -FIX, FIX)
        R, t = R @ exp(d[:3]), t + d[3:]
        self.apart = turned.T @ R, t - self.net.where
        return Pose(R, t)

    def trust(self, t):
        """How far to believe the skin match, from how many pixels wide the face is. It needs detail:
        shrinking a face from 220 to 100 pixels doubles its error and leaves the networks' unchanged.
        All of it up to about 80 cm from a 720p laptop camera, none beyond about 135 cm."""
        return float(np.clip((self.cam.f * 15 / t[2] - 100) / 70, 0, 1))

    def compare(self, nets, skin):
        """Keep track of the difference, so that when one has to stand in for the other the view doesn't jump."""
        D, d = self.gap
        self.gap = D @ exp(0.2 * log(D.T @ nets.R.T @ skin.R)), d + 0.2 * (skin.t - nets.t - d)

    def __call__(self, bgr, gray):
        """Returns (Pose, share of skin points that agreed) or None. Needs a learned face.

        Normally this is the skin match alone, started from where the head was going, and takes a few
        milliseconds. The networks step in when that is unsure or the face is small. Call `check` once
        the pose is sent."""
        self.checked, fine, share = False, None, 0.0
        if self.now is not None:
            R, t = self.now.R, self.now.t
            if self.before is not None:
                R, t = exp(log(R @ self.before.R.T)) @ R, 2 * t - self.before.t
            fine, share = self.map.refine(gray, R, t)
            if share > SURE[1] and self.trust(fine.t) == 1:
                self.before, self.now = self.now, fine
                return fine, share
        self.checked = True
        nets = self.networks(bgr, gray)
        if nets is None:
            return None
        if share < SURE[1]:
            again, more = self.map.refine(gray, nets.R, nets.t)
            if more > share:
                fine, share = again, more
        k = 0.0
        if fine is not None:               # hand over smoothly between the two
            k = np.clip((share - SURE[0]) / (SURE[1] - SURE[0]), 0, 1) * self.trust(fine.t)
        if k > 0.5:
            self.compare(nets, fine)
        p = Pose(nets.R @ self.gap[0], nets.t + self.gap[1])
        if k:
            p = Pose(p.R @ exp(log(p.R.T @ fine.R) * k), p.t + (fine.t - p.t) * k)
        self.before, self.now = self.now, p
        return p, share

    def check(self, bgr, gray):
        """Every third frame, ask the networks whether the skin match is still on the face. If they
        disagree three times running, start again from their answer."""
        self.count += 1
        if self.checked or self.now is None or self.count % 3:
            return
        now, before, odd = self.now, self.before, self.odd
        r = self.networks(bgr, gray)
        far = r is None or np.degrees(np.linalg.norm(log(r.R.T @ now.R))) > 9 or np.linalg.norm(r.t - now.t) > 6
        self.now, self.before, self.odd = now, before, odd + 1 if far else 0
        if not far:
            self.compare(r, now)
        elif self.odd >= 3:
            if r is None:
                self.lost()
            else:
                self.now, self.before, self.odd, self.gap = r, None, 0, (np.eye(3), np.zeros(3))

    def learn(self, shots, tell=lambda s: None):
        """Learn this face from [(gray, landmark Pose, PoseNet rotation, landmarks)] taken while looking around."""
        tell("Measuring your face")
        uv = np.stack([s[3] for s in shots])
        self.face, _ = fit_face(self.generic, self.tri, self.cam, uv[::max(1, len(uv) // 80)])
        ps, p = [], None
        for u in uv:
            p = first_pose(self.face, self.cam, u) if p is None or p.rms > 0.08 else solve_pose(self.face, self.cam, u, p.R, p.t.copy())
            ps.append(p)
        self.lead = middle(np.stack([s[2].T @ p.R for s, p in zip(shots, ps)]))
        R = np.stack([self.blend(p, s[2]) for s, p in zip(shots, ps)])
        m = SkinMap(self.face, self.tri, self.cam)
        i0 = int(np.linalg.norm(log(R), axis=1).argmin())
        m.add(shots[i0][0], Pose(R[i0], ps[i0].t), R[i0])
        out = sorted(range(len(shots)), key=lambda i: np.linalg.norm(log(R[i0].T @ R[i])))        # outwards from the middle

        def start(i):
            """The networks' angle, less what they got wrong at the nearest view."""
            v = m.views[int(m.gap(R[i]).argmin())]
            return R[i] @ v.guess.T @ v.R

        side = np.degrees(np.arctan2(R[:, 0, 2], R[:, 2, 2]) - np.arctan2(R[i0, 0, 2], R[i0, 2, 2]))
        for k in range(3):
            tell(f"Learning your face ({k + 1} of 3)")
            for _ in range(3 if k < 2 else 0):                     # each new view can bring others within reach
                before = len(m.views)
                for i in out:
                    if m.gap(R[i]).min() < 0.6 * m.apart:
                        continue
                    q, share = m.refine(shots[i][0], start(i), ps[i].t)
                    if share > SURE[1] and m.gap(q.R).min() > m.apart and np.linalg.norm(log(q.R.T @ R[i])) < np.radians(12):
                        m.add(shots[i][0], q, R[i])
                if len(m.views) == before:
                    break
            at, qs, seen = [], [], []
            for i in range(0, len(shots), -(-len(shots) // 90)):
                got = []
                q, share = m.refine(shots[i][0], start(i), ps[i].t, seen=got)
                if share > SURE[1]:
                    at.append(i); qs.append(q); seen += got[-1:]
            if len(m.views) < 3 or len(at) < 10:
                raise ValueError(f"too little skin detail: {len(m.views)} views, {len(at)} pictures matched")
            qs = m.polish(qs, R[at], seen)
        # The networks, corrected for this face by what the skin showed: a better start, and the fallback
        Rq, tq = np.stack([q.R for q in qs]), np.stack([q.t for q in qs])
        Rn, tn = R[at], np.stack([ps[i].t for i in at])
        y = np.arctan2(Rn[:, 0, 2], Rn[:, 2, 2])
        p = np.arcsin(np.clip(-Rn[:, 1, 2], -1, 1))
        self.span = np.array([*np.percentile(y, (3, 97)), *np.percentile(p, (3, 97))])
        B = bend(Rn, self.span)
        d = np.hstack([log(np.swapaxes(Rn, 1, 2) @ Rq), tq - tn])
        self.fix = np.linalg.solve(B.T @ B + 0.3 * np.eye(B.shape[1]), B.T @ d)
        self.map = m
        left = np.clip(B @ self.fix, -FIX, FIX)[:, :3]
        tried = np.arange(0, len(shots), -(-len(shots) // 90))
        by_side = " ".join(f"{(np.abs(side[at] - s) < 10).sum()}/{(np.abs(side[tried] - s) < 10).sum()}" for s in (-40, -20, 0, 20, 40))
        return dict(views=len(m.views), used=len(at), of=len(tried), left_to_right=by_side,
                    face_px=round(float(np.median(self.cam.f * 15 / tq[:, 2]))),
                    networks_differ_deg=round(float(np.degrees(np.median(np.linalg.norm(d[:, :3] - left, axis=1)))), 2))

    def save(self, path, camera=""):
        v = self.map.views
        np.savez(path, camera=camera, face_X=self.face.X, face_n=self.face.normal, face_s=self.face.sigma, lead=self.lead, fix=self.fix, span=self.span, side=self.map.side,
                 f=self.cam.f, wh=[self.cam.cx * 2, self.cam.cy * 2], count=[len(x.X) for x in v], R=[x.R for x in v],
                 t=[x.t for x in v], img=[x.img for x in v], pts=np.concatenate([x.pts for x in v]),
                 X=np.concatenate([x.X for x in v]), n=np.concatenate([x.n for x in v]))

    def load(self, path, camera=""):
        z = np.load(path)
        if "camera" in z and str(z["camera"]) != camera:
            raise ValueError("that profile was made with another camera")
        if list(z["wh"]) != [self.cam.cx * 2, self.cam.cy * 2]:
            raise ValueError("that profile was made at another camera size")
        if not np.isclose(z["f"], self.cam.f):
            raise ValueError("that profile was made with another setting for how wide the camera sees")
        self.face, self.lead, self.fix = Face(z["face_X"], z["face_n"], z["face_s"]), z["lead"], z["fix"]
        self.span = z["span"]
        self.map = SkinMap(self.face, self.tri, self.cam)
        self.map.side = int(z["side"])
        e = np.cumsum(z["count"])
        for i, b in enumerate(e):
            k = slice(b - z["count"][i], b)
            self.map.views.append(View(z["R"][i], z["t"][i], z["img"][i], z["pts"][k], z["X"][k], z["n"][k]))
