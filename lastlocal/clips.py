"""Reading the recorded dataset for training.

  python -m lastlocal.clips --data data_v2 --ae runs/ae_c           # packs who is where in every clip, for train.py --people

Pictures   random single pictures, for the autoencoder
Latents    whole clips as latents, packed by `python -m lastlocal.autoencoder encode`, and windows drawn from them
choose     which earlier frames are recalled for a view: the same rule in training and in play (after noclip's memory.py)
"""
import argparse
import json
import math
import os
import queue
import threading
from dataclasses import asdict

import numpy as np

from . import model as M
from . import record as REC
from . import render as R
from . import world as W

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


def things(scene, n=0):
    """A Scene, or its dict from scene.json, as the rows model.crowd_map reads; n: pad to this many."""
    s = scene if isinstance(scene, dict) else asdict(scene)
    out, kinds = [], ("man", "m0", "m1", "m2", "m3", "m4", "f0", "f1", "f2", "f3", 0, 1, 2, 3)
    looks = lambda a, b, c, colour, d, e, which: [a, b, c, *(math.sqrt(v) for v in colour), d, e, *(float(k == which) for k in kinds)]
    for p in s["people"]:
        up = p["seat"] < 0
        out.append([1, 0, p["x"], p["z"], p["yaw"], .05, 1.72 if up else 1.36, .24] +
                   looks(p["kind"] == "man", up, p["slumped"], W.SHIRTS[p["shirt"]], p["trousers"] / 2, p["skin"] / 3, R.body_of(W.Person(**p))))
    for b in s["bags"]:
        out.append([1, 1, b["x"], b["z"], 0, b["y"], b["y"] + .35, .18] +
                   looks(b["his"], 0, 0, W.BAG_COLOURS[b["colour"]] if b["shape"] < 3 else (.7, .7, .7), 0, 0, b["shape"]))
    out += [[1, 2, x, level] + [0] * (M.THING - 4) for x, level in zip(W.BAY_X, s["lamps"])]
    if n and len(out) > n:
        raise ValueError(f"{len(out)} people, bags and lamps, more than {n}")
    return np.array(out + [[0] * M.THING] * (max(n, 1) - len(out)), "f4").reshape(-1, M.THING)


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
        p, self.things = path[:-4] + "-things.npz", None
        if os.path.exists(p):
            with np.load(p) as z:
                at = {str(n): i for i, n in enumerate(z["name"])}
                self.things = z["things"][[at[str(n)] for n in self.name]]
        self.F, self.n, self.T = frames, len(keep), self.lat.shape[1]
        self.near, self.drift = np.zeros((0, 2), int), 0.0
        if self.T < frames:
            raise SystemExit(f"clips of {self.T} frames are shorter than a window")

    def seek_him(self, cells=4):
        """From now on some windows are chosen because he is in them, close enough to cover this many cells on average."""
        n = np.cumsum(np.pad(self.threat[:, :, 0].astype("f4").sum((2, 3)), ((0, 0), (1, 0))), 1)
        self.near = np.argwhere(n[:, self.F:] - n[:, :-self.F] > cells * self.F)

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

    def lost(self, s, rng):
        """Frame numbers for the past of a window at s as a model that is losing its way would have drawn it: from some frame
        on it runs ahead of the truth or behind it, by up to 12 frames. What it is told, and what it must draw, stay true."""
        i, by, at = np.arange(self.F), rng.choice((-1, 1)) * rng.uniform(1, 12), int(rng.integers(self.F // 2))
        off = np.rint(by * np.clip((i - at + 1) / rng.integers(1, self.F // 2), 0, 1)).astype(int)
        return np.clip(s + i + off, 0, self.T - 1)

    def window(self, rng, start=.25, look=.35, no_memory=.1):
        """start: share of windows at the start of a clip, as after a reset. look: share searched for one that looks back."""
        F, K, c, last = self.F, M.RECALL, int(rng.integers(self.n)), self.T - self.F
        s, ref = 0 if rng.random() < start else int(rng.integers(last + 1)), None
        if len(self.near) and rng.random() < .3:
            c, s = map(int, self.near[rng.integers(len(self.near))])
        elif s and rng.random() < look:
            for _ in range(5):
                ref = self.looks_back(c, s, rng)
                if ref is not None:
                    break
                s = int(rng.integers(last + 1))
        mem, ok = np.zeros((K,) + self.lat.shape[2:], np.float32), np.zeros(K, bool)
        seen_from = np.zeros((K, 5), np.float32)
        if rng.random() >= no_memory:
            p = self.pose[c, s + int(rng.integers(F)) if ref is None else ref]
            old = 0 if self.drift and rng.random() < .5 else s                  # often only the reference views, as when playing
            fr, vi = choose(self.pose[c, :old], self.vpose[c, :REFS], p)
            got = [self.lat[c, j] for j in fr] + [self.vlat[c, j] for j in vi]
            views = [self.pose[c, j] for j in fr] + [self.vpose[c, j] for j in vi]
            if rng.random() < .3:                               # sometimes only a few, so that any number works
                got = got[:int(rng.integers(1, K + 1))]
            mem[:len(got)], ok[:len(got)], seen_from[:len(got)] = got, True, views[:len(got)]
        i = slice(s, s + F)
        return self.lat[c, i].astype("f4"), self.sig[c, i], self.threat[c, i].astype("f4"), mem, ok, np.bool_(s == 0), self.pose[c, i], seen_from, \
            np.zeros((1, M.THING), "f4") if self.things is None else self.things[c], \
            self.lat[c, self.lost(s, rng) if self.drift and rng.random() < self.drift else i].astype("f4")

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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="the recorded dataset")
    p.add_argument("--ae", required=True, help="the folder with the packed latents")
    p.add_argument("--splits", default="train,val,test")
    a = p.parse_args()
    for split in a.splits.split(","):
        ds = folders(a.data, split)
        rows = []
        for d in ds:
            with open(os.path.join(d, "scene.json")) as f:
                rows.append(things(json.load(f)))
        n = max(map(len, rows), default=1)
        out = os.path.join(a.ae, f"{split}-things.npz")
        np.savez(out + ".tmp.npz", name=[os.path.basename(d) for d in ds], things=np.stack([np.r_[r, np.zeros((n - len(r), M.THING), "f4")] for r in rows]))
        os.replace(out + ".tmp.npz", out)
        print(f"{split}: {len(ds)} clips, at most {n} people, bags and lamps")


if __name__ == "__main__":
    main()
