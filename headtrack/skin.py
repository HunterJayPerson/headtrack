"""Fine tracking: match the skin itself against earlier views of the same face.

The networks know what faces look like in general, so they are a few degrees out for any one person
and angle. Here a handful of views of this face, taken at known angles, act as the reference:
freckles, brows and nostrils are followed from the nearest views into the new frame to a fraction
of a pixel, and the pose is solved from where they landed. Same head angle, same answer.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from .solver import Face, Pose, exp, log, skew, solve_pose

SIDE = 160, 320                            # views are stored level, near the camera's own resolution, within these
HALF_CM = 10.0                             # half the width of the square cut around the face
CENTRE = np.array([0.0, -1.0, -4.0])       # the middle of the face, in head axes
LK = dict(winSize=(21, 21), maxLevel=2, criteria=(3, 12, 0.01), flags=cv2.OPTFLOW_USE_INITIAL_FLOW, minEigThreshold=1e-3)


@dataclass
class View:
    R: np.ndarray
    t: np.ndarray
    img: np.ndarray
    pts: np.ndarray                        # (M, 2) where the points are in this view's square
    X: np.ndarray                          # (M, 3) where they are on the head
    n: np.ndarray
    guess: np.ndarray = None               # the networks' rotation for the same picture


def cut(cam, R, t, side):
    """The square around a face at this pose: 2x3 map from picture pixels to the stored size."""
    c = cam.project(R @ CENTRE + t)
    g = side / 2 / (cam.f * HALF_CM / (R @ CENTRE + t)[2])
    a = np.arctan2(R[1, 0], R[0, 0])
    A = g * np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    return np.hstack([A, (side / 2 - A @ c)[:, None]])


def flatten(gray, M, side):
    """Cut the square out and even out the light, so a flickering screen doesn't look like movement."""
    p = cv2.warpAffine(gray, M, (side, side), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    p = cv2.GaussianBlur(p, (5, 5), 1.0)                           # a dim room is a grainy one
    k = (side // 8 | 1, side // 8 | 1)
    m = cv2.boxFilter(p, -1, k)
    s = cv2.sqrt(cv2.max(cv2.boxFilter(p * p, -1, k) - m * m, 0)) + 2 + 0.02 * float(m.mean())
    return np.clip((p - m) / s * 40 + 128, 0, 255).astype(np.uint8)


class SkinMap:
    def __init__(self, face, tri, cam, apart_deg=8.0, near=3):
        self.face, self.tri, self.cam, self.apart, self.near = face, tri, cam, np.radians(apart_deg), near
        self.views, self.side = [], None
        X = face.X                         # leave out what moves by itself: eyes, lips, jaw
        c = X[tri].mean(1)
        eyes = np.minimum(np.hypot(c[:, 0] - X[[33, 133], 0].mean(), 1.6 * (c[:, 1] - X[[33, 133], 1].mean())),
                          np.hypot(c[:, 0] - X[[263, 362], 0].mean(), 1.6 * (c[:, 1] - X[[263, 362], 1].mean()))) < 1.9
        self.still = ~eyes & (c[:, 1] < X[2, 1] + 0.2)

    def gap(self, R):
        """Angle to each stored view, ignoring tilt (the square is levelled anyway)."""
        if not self.views:
            return np.array([])
        z = np.stack([v.R[2] for v in self.views])                # the camera's direction, in head axes
        return np.arccos(np.clip(z @ R[2], -1, 1))

    def add(self, gray, pose, guess):
        R, t = pose.R, pose.t
        if self.side is None:
            self.side = int(np.clip(2 * HALF_CM * self.cam.f / t[2], *SIDE)) // 8 * 8
        M = cut(self.cam, R, t, self.side)
        img = flatten(gray, M, self.side)
        P = self.face.X @ R.T + t
        q = self.cam.project(P) @ M[:, :2].T + M[:, 2]
        a, b, c = q[self.tri[:, 0]], q[self.tri[:, 1]], q[self.tri[:, 2]]
        n = self.face.normal[self.tri].mean(1)
        facing = -((n @ R.T) * P[self.tri].mean(1)).sum(1) / np.linalg.norm(P[self.tri].mean(1), axis=1) > 0.35
        use = facing & self.still
        mask = np.zeros((self.side, self.side), np.uint8)
        for k in np.flatnonzero(use):
            cv2.fillConvexPoly(mask, np.int32([a[k], b[k], c[k]]), 255)
        pts = cv2.goodFeaturesToTrack(img, 160, 0.01, self.side / 45, mask=mask, blockSize=9)
        if pts is None or len(pts) < 25:
            return False
        pts = cv2.cornerSubPix(img, pts, (3, 3), (-1, -1), (3, 10, 0.03))[:, 0].astype(float)
        a, b, c = a[use], b[use], c[use]   # which triangle is each point on, and where
        d = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
        u = ((b[:, 1] - c[:, 1]) * (pts[:, None, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (pts[:, None, 1] - c[:, 1])) / d
        v = ((c[:, 1] - a[:, 1]) * (pts[:, None, 0] - c[:, 0]) + (a[:, 0] - c[:, 0]) * (pts[:, None, 1] - c[:, 1])) / d
        w = np.stack([u, v, 1 - u - v], -1)
        k = w.min(-1).argmax(1)
        w = np.clip(w[np.arange(len(pts)), k], 0, 1)
        w /= w.sum(1, keepdims=True)
        T = self.tri[use][k]
        X = np.einsum("mi,mij->mj", w, self.face.X[T])
        N = np.einsum("mi,mij->mj", w, self.face.normal[T])
        self.views.append(View(R, t, img, pts.astype(np.float32), X, N, guess))
        return True

    def refine(self, gray, R, t, rounds=3, seen=None):
        """Sharpen a rough pose. Returns (Pose, share of points that agreed), or (None, 0).
        Looks again, up to `rounds` times, only if the start was more than 1.5 degrees out.
        seen: a list that collects (point numbers, pixels) for `polish`."""
        g = self.gap(R)
        if not len(g) or g.min() > 2.5 * self.apart:
            return None, 0.0
        for _ in range(rounds):
            M = cut(self.cam, R, t, self.side)
            img = flatten(gray, M, self.side)
            Ai = np.linalg.inv(M[:, :2])
            uv, X, n, ids, tried = [], [], [], [], 0
            first = np.cumsum([0] + [len(v.X) for v in self.views])
            for i in np.argsort(g)[:self.near]:
                v = self.views[i]
                q0 = (self.cam.project(v.X @ R.T + t) @ M[:, :2].T + M[:, 2]).astype(np.float32)
                q, ok, err = cv2.calcOpticalFlowPyrLK(v.img, img, v.pts, q0.copy(), None, **LK)
                ok = (ok[:, 0] > 0) & (err[:, 0] < 30) & (np.abs(q - q0).max(1) < self.side * 0.09)
                tried += len(ok)
                uv.append((q[ok] - M[:, 2]) @ Ai.T); X.append(v.X[ok]); n.append(v.n[ok]); ids.append(first[i] + np.flatnonzero(ok))
            uv, X, n = np.concatenate(uv).astype(float), np.concatenate(X), np.concatenate(n)
            if len(uv) < 30:
                return None, 0.0
            pts = Face(X, n, np.full(len(X), 0.006))
            p = solve_pose(pts, self.cam, uv, R, t.copy(), iters=8, huber=1.0)
            moved = np.trace(R.T @ p.R)
            R, t = p.R, p.t
            if moved > 1 + 2 * np.cos(np.radians(1.5)):
                break
        size = self.cam.f * 15 / t[2]
        e = np.linalg.norm(self.cam.project(X @ R.T + t) - uv, axis=1) / size
        near = 0.010 + 0.6 / size                                  # 1.5 mm on the face, plus what the pixels can't tell
        if seen is not None:
            seen.append((np.concatenate(ids)[e < 2 * near], uv[e < 2 * near]))
        return p, float((e < near).sum() / tried)

    def polish(self, poses, guesses, seen, rounds=10, prior_cm=0.5, prior_deg=3.0):
        """Bundle adjustment: move every pose and every skin point together until all the sightings
        agree, so errors don't pile up from view to view. The first view stays where it is.

        From a distance a shallow face turning far looks much like a deep one turning less, so the
        pictures alone can bend the map. The networks' angles (`guesses`) and the measured face hold
        it straight: weakly, so they decide only what the skin leaves open."""
        own, k = [], 0
        for v in self.views:                                      # each view also sees its own points
            M = cut(self.cam, v.R, v.t, self.side)
            own.append((np.arange(k, k + len(v.X)), (v.pts - M[:, 2]) @ np.linalg.inv(M[:, :2]).T))
            k += len(v.X)
        seen = own + list(seen)
        R = np.stack([v.R for v in self.views] + [p.R for p in poses])
        t = np.stack([v.t for v in self.views] + [p.t for p in poses])
        X = np.concatenate([v.X for v in self.views])
        X0, K, m = X.copy(), len(R), len(X)
        G = np.stack([v.guess for v in self.views] + list(guesses))
        hold = 1 / np.radians(prior_deg) ** 2
        fi = np.concatenate([np.full(len(i), j) for j, (i, _) in enumerate(seen)])
        pi = np.concatenate([i for i, _ in seen])
        uv = np.concatenate([u for _, u in seen])
        f, lam = self.cam.f, 1e-3

        def errors(R, t, X):
            Y = np.einsum("nij,nj->ni", R[fi], X[pi])
            P = Y + t[fi]
            r = self.cam.project(P) - uv
            e = np.linalg.norm(r, axis=1)
            w = 1 / np.maximum(1, e / 0.7)                        # Huber, at 0.7 of a pixel
            return Y, P, r, w, (w * e * e).sum() + ((X - X0) ** 2).sum() / prior_cm ** 2 + hold * (log(R @ np.swapaxes(G, 1, 2)) ** 2).sum()

        Y, P, r, w, cost = errors(R, t, X)
        for _ in range(rounds):
            iz = 1 / P[:, 2]
            D = np.zeros((len(P), 2, 3))
            D[:, 0, 0] = D[:, 1, 1] = f * iz
            D[:, 0, 2], D[:, 1, 2] = -f * P[:, 0] * iz ** 2, -f * P[:, 1] * iz ** 2
            Jp = D @ R[fi]
            Jc = np.concatenate([-D @ skew(Y), D], 2)
            Hc, Hp, W = np.zeros((K, 6, 6)), np.zeros((m, 3, 3)), np.zeros((K, m, 6, 3))
            bc, bp = np.zeros((K, 6)), np.zeros((m, 3))
            wJc = Jc * w[:, None, None]
            np.add.at(Hc, fi, np.swapaxes(wJc, 1, 2) @ Jc)
            np.add.at(Hp, pi, np.swapaxes(Jp * w[:, None, None], 1, 2) @ Jp)
            np.add.at(W, (fi, pi), np.swapaxes(wJc, 1, 2) @ Jp)
            np.add.at(bc, fi, np.einsum("nki,nk->ni", wJc, r))
            np.add.at(bp, pi, np.einsum("nki,nk,n->ni", Jp, r, w))
            Hc[:, :3, :3] += hold * np.eye(3)
            bc[:, :3] += hold * log(R @ np.swapaxes(G, 1, 2))
            Hp += np.eye(3) / prior_cm ** 2
            bp += (X - X0) / prior_cm ** 2
            while lam < 1e6:
                Hi = np.linalg.inv(Hp * (1 + lam * np.eye(3)))
                WH = np.einsum("kmij,mjl->kmil", W, Hi)
                S = -WH.transpose(0, 2, 1, 3).reshape(6 * K, -1) @ W.transpose(0, 2, 1, 3).reshape(6 * K, -1).T
                for j in range(K):
                    S[6 * j:6 * j + 6, 6 * j:6 * j + 6] += Hc[j] * (1 + lam * np.eye(6))
                q = -(bc - np.einsum("kmij,mj->ki", WH, bp)).ravel()
                d = np.zeros(6 * K)
                d[6:] = np.linalg.solve(S[6:, 6:], q[6:])         # the first view is the fixed point
                d = d.reshape(K, 6)
                dX = -np.einsum("mij,mj->mi", Hi, bp + np.einsum("kmij,ki->mj", W, d))
                new = exp(d[:, :3]) @ R, t + d[:, 3:], X + dX
                got = errors(*new)
                if got[-1] < cost:
                    done = cost - got[-1] < 1e-4 * cost
                    (R, t, X), (Y, P, r, w, cost), lam = new, got, lam / 5
                    break
                lam *= 5
            else:
                break
            if done:
                break
        k = 0
        for j, v in enumerate(self.views):
            v.R, v.t, v.X = R[j], t[j], X[k:k + len(v.X)]
            k += len(v.X)
        n = len(self.views)
        return [Pose(a, b) for a, b in zip(R[n:], t[n:])]