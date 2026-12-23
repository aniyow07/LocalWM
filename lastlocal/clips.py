"""Reading the recorded dataset for training.

Pictures   random single pictures, for the autoencoder
Latents    whole clips as latents, packed by `python -m lastlocal.autoencoder encode`, and windows drawn from them
choose     which earlier frames are recalled for a view: the same rule in training and in play (after noclip's memory.py)
"""
import json
import math
import os
import queue
import threading

import numpy as np

from . import model as M
from . import record as REC

POS_S, YAW_S, PITCH_S = 1.5, 0.6, 0.5       # metres and radians that count as one unit of distance between two views
FAR, GAP = 2.5, 5                           # views further apart than FAR are of no use; recalled frames are GAP frames apart
LOOK_TURN, LOOK_NEAR = 0.15, 1.2            # a frame looks back if it turned this far beyond the window, to a view this near an old one
REFS = 8                                    # the first views of a clip are the fixed reference views


def folders(root, split):
    p = os.path.join(root, split)
    return sorted(os.path.join(p, d) for d in os.listdir(p) if os.path.exists(os.path.join(p, d, "clip.npz")))


def score(poses, p):
    """Distance of the views at poses [n, 5] (x, z, yaw, pitch, eye) from the view p."""
    dy = np.abs((poses[:, 2] - p[2] + math.pi) % (2 * math.pi) - math.pi)
    return np.hypot(poses[:, 0] - p[0], poses[:, 1] - p[1]) / POS_S + dy / YAW_S + np.abs(poses[:, 3] - p[3]) / PITCH_S


def choose(poses, refs, p, n=M.RECALL, gap=GAP):
    """Up to n views to recall for the view p: the nearest of the frames at `poses` (oldest first), then reference views.
    -> frame numbers, reference numbers"""
    out, sc = [], score(poses, p)
    for j in np.argsort(sc, kind="stable"):
        if sc[j] > FAR or len(out) == n:
            break
        if all(abs(int(j) - c) >= gap for c in out):
            out.append(int(j))
    return out, [int(j) for j in np.argsort(score(refs, p), kind="stable")[:n - len(out)]]


class Pictures:
    """Batches of single pictures from many clips, with what each pixel shows (255: not known), read by a few threads."""

    def __init__(self, dirs, batch, threads=4, keep=4000, seed=0):
        self.dirs, self.batch, self.keep = dirs, batch, keep
        self.q, self.rng, self.pool = queue.Queue(8), np.random.default_rng(seed), []
        for i in range(threads):
            threading.Thread(target=self._read, args=(np.random.default_rng([seed, i]),), daemon=True).start()

    def _read(self, rng):
        while True:
            for i in rng.permutation(len(self.dirs)):
                try:
                    self.q.put(stills(self.dirs[i]))
                except Exception as e:                          # the training loop must hear of it, or it would wait for ever
                    self.q.put(e); raise

    def get(self):
        for i in range(1 << 30):
            if len(self.pool) >= self.keep and (i >= 4 or self.q.empty()):
                break
            x = self.q.get()
            if isinstance(x, Exception):
                raise x
            pics, kinds = x                                     # copies: a picture must not keep its whole clip in memory
            if len(self.pool) < self.keep:
                self.pool += [(p.copy(), k.copy()) for p, k in zip(pics, kinds)]
            else:                                               # new pictures take the places of random old ones
                for j, pk in zip(self.rng.integers(self.keep, size=len(pics)), zip(pics, kinds)):
                    self.pool[j] = pk[0].copy(), pk[1].copy()
        got = [self.pool[j] for j in self.rng.integers(len(self.pool), size=self.batch)]
        return np.stack([g[0] for g in got]), np.stack([g[1] for g in got])


def stills(d):
    """The pictures of one clip that have a `kinds` map (every fifth), then its single views."""
    with np.load(os.path.join(d, "clip.npz")) as z:
        kinds = z["kinds"]
    pics, views = REC.read_video(os.path.join(d, "frames.mkv"))[::5], REC.read_video(os.path.join(d, "views.mkv"))
    return np.concatenate((pics, views)), np.concatenate((kinds, np.full((len(views),) + kinds.shape[1:], 255, np.uint8)))


class Latents:
    """All clips of one split as latents. Windows of `frames` frames with up to RECALL recalled ones."""

    def __init__(self, path, skip="", frames=M.PAST + 1, only=None, first=0, length=0):
        """skip: kinds of coach to leave out, "full,facing". only, first, length: a single clip, and which part of it."""
        with np.load(path) as z:
            a = {k: z[k] for k in z.files}
        keep = [i for i, n in enumerate(a["name"]) if (n == only if only else a["mix"][i] not in skip.split(","))]
        if not keep:
            raise SystemExit(f"no clips left in {path}")
        self.name = a["name"][keep]
        for k in ("lat", "sig", "threat", "pose"):
            setattr(self, k, a[k][keep][:, first:first + length if length else None])
        self.vlat, self.vpose = a["view_lat"][keep], a["view_pose"][keep]
        self.F, self.n, self.T = frames, len(keep), self.lat.shape[1]
        if self.T < frames:
            raise SystemExit(f"clips of {self.T} frames are shorter than a window")

    def looks_back(self, c, s, rng):
        """A frame of the window at s that has turned to a view the window's earlier frames do not show and an older one does."""
        if s < GAP:
            return None
        yaw = self.pose[c, s:s + self.F, 2]
        gap = np.abs((yaw[:, None] - yaw[None] + math.pi) % (2 * math.pi) - math.pi)
        gap[np.triu_indices(self.F)] = 9
        cand = np.flatnonzero((gap.min(1) >= LOOK_TURN) & (gap.min(1) < 9))
        for i in rng.permutation(cand)[:4]:
            if score(self.pose[c, :s], self.pose[c, s + i]).min() < LOOK_NEAR:
                return s + int(i)
        return None

    def window(self, rng, start=.25, look=.35, no_memory=.1):
        """start: share of windows at the start of a clip, as after a reset. look: share searched for one that looks back."""
        F, R, c, last = self.F, M.RECALL, int(rng.integers(self.n)), self.T - self.F
        s, ref = 0 if rng.random() < start else int(rng.integers(last + 1)), None
        if s and rng.random() < look:
            for _ in range(5):
                ref = self.looks_back(c, s, rng)
                if ref is not None:
                    break
                s = int(rng.integers(last + 1))
        mem, ok = np.zeros((R,) + self.lat.shape[2:], np.float32), np.zeros(R, bool)
        seen_from = np.zeros((R, 5), np.float32)
        if rng.random() >= no_memory:
            p = self.pose[c, s + int(rng.integers(F)) if ref is None else ref]
            fr, vi = choose(self.pose[c, :s], self.vpose[c, :REFS], p)
            got = [self.lat[c, j] for j in fr] + [self.vlat[c, j] for j in vi]
            views = [self.pose[c, j] for j in fr] + [self.vpose[c, j] for j in vi]
            if rng.random() < .3:                               # sometimes only a few, so that any number works
                got = got[:int(rng.integers(1, R + 1))]
            mem[:len(got)], ok[:len(got)], seen_from[:len(got)] = got, True, views[:len(got)]
        i = slice(s, s + F)
        return self.lat[c, i].astype("f4"), self.sig[c, i], self.threat[c, i].astype("f4"), mem, ok, np.bool_(s == 0), self.pose[c, i], seen_from

    def batch(self, n, rng, **kw):
        return tuple(np.stack(x) for x in zip(*[self.window(rng, **kw) for _ in range(n)]))


class Feeder:
    """Batches of windows read ahead by a few threads."""

    def __init__(self, lat, n, seed, threads=3):
        self.q = queue.Queue(8)
        for i in range(threads):
            threading.Thread(target=self._run, args=(lat, n, np.random.default_rng([seed, i])), daemon=True).start()

    def _run(self, lat, n, rng):
        while True:
            try:
                self.q.put(lat.batch(n, rng))
            except Exception as e:
                self.q.put(e); raise

    def get(self):
        x = self.q.get()
        if isinstance(x, Exception):
            raise x
        return x
