"""Reading the recorded dataset for training.

  python -m lastlocal.clips --data data_v2 --ae runs/ae_c

This packs who is where in every clip, for `train.py --people`.

Pictures   random single pictures, for the autoencoder
Latents    whole clips as latents, packed by `python -m lastlocal.autoencoder encode`, and windows
           drawn from them
choose     which earlier pictures are recalled for a view: the same rule in training and in play
           (after noclip's memory.py)
"""

import argparse
import json
import math
import os
import queue
import threading
from typing import NamedTuple

import numpy as np

from . import files, maps, record, render, world
from .model import PAST, RECALL

# How many metres, and radians of turn and of tilt, make two views differ by 1
METRES, YAW, PITCH = 1.5, 0.6, 0.5
FAR = 2.5  # views further apart than this are of no use
GAP = 5  # recalled pictures are at least so many pictures apart

# A picture "looks back" if it has turned so many radians away from the earlier ones in its window,
# to a view this near to an older one.
LOOK_TURN, LOOK_NEAR = 0.15, 1.2


# ---- which views to recall


def difference(yaw1, yaw2):
    """The angle between two directions, 0 to pi."""
    return np.abs((yaw1 - yaw2 + math.pi) % (2 * math.pi) - math.pi)


def distance(poses, pose):
    """How different the views at poses [n, 5] are from the view at `pose`, which is x, z, yaw,
    pitch and eye height."""
    moved = np.hypot(poses[:, 0] - pose[0], poses[:, 1] - pose[1]) / METRES
    turned = difference(poses[:, 2], pose[2]) / YAW
    tilted = np.abs(poses[:, 3] - pose[3]) / PITCH
    return moved + turned + tilted


def choose(poses, references, pose, count=RECALL, gap=GAP):
    """Up to `count` views to recall for the view at `pose`: the nearest of the pictures at `poses`,
    oldest first, then reference views. -> numbers of pictures, numbers of reference views"""
    pictures, far = [], distance(poses, pose)
    for i in np.argsort(far, kind="stable"):
        if far[i] > FAR or len(pictures) == count:
            break
        if all(abs(int(i) - other) >= gap for other in pictures):
            pictures.append(int(i))
    nearest = np.argsort(distance(references, pose), kind="stable")
    return pictures, [int(i) for i in nearest[: count - len(pictures)]]


# ---- who is where

# as render.body_of names them
BODIES = ("man", "m0", "m1", "m2", "m3", "m4", "f0", "f1", "f2", "f3")
BAG_SHAPES = (0, 1, 2, 3)


def _looks(flags, colour, trousers, skin, which):
    """The last columns of a row of `things`, see maps.LOOKS. Colours are square roots of
    brightness, as in the networks."""
    one_hot = [float(kind == which) for kind in (*BODIES, *BAG_SHAPES)]
    return [*flags, *(math.sqrt(level) for level in colour), trousers, skin, *one_hot]


def _person_row(person):
    standing = person.seat < 0
    top = 1.72 if standing else 1.36
    place = [1, maps.PERSON, person.x, person.z, person.yaw, 0.05, top, 0.24]
    flags = person.kind == "man", standing, person.slumped
    colour = world.SHIRTS[person.shirt]
    trousers, skin = person.trousers / 2, person.skin / 3
    return place + _looks(flags, colour, trousers, skin, render.body_of(person))


def _bag_row(bag):
    place = [1, maps.BAG, bag.x, bag.z, 0, bag.y, bag.y + 0.35, 0.18]
    plastic = bag.shape == world.PLASTIC_BAG
    colour = (0.7, 0.7, 0.7) if plastic else world.BAG_COLOURS[bag.colour]
    return place + _looks((bag.his, 0, 0), colour, 0, 0, bag.shape)


def things(scene, count=0):
    """The people, bags and lamps of a scene as the rows that maps.py reads.
    count: add empty rows up to this many -> [n, maps.THING]"""
    rows = [_person_row(person) for person in scene.people]
    rows += [_bag_row(bag) for bag in scene.bags]
    for x, level in zip(world.BAY_X, scene.lamps):
        rows.append([1, maps.LAMP, x, level] + [0] * (maps.THING - 4))
    if count and len(rows) > count:
        raise ValueError(f"{len(rows)} people, bags and lamps, more than {count}")
    empty = max(count, 1) - len(rows)
    rows += [[0] * maps.THING] * empty
    return np.array(rows, "f4").reshape(-1, maps.THING)


def read_scene(folder):
    """The scene of a recorded clip."""
    with open(os.path.join(folder, "scene.json")) as file:
        return world.Scene.from_dict(json.load(file))


# ---- single pictures


def stills(folder):
    """The pictures of one clip that have a `kinds` map, which is every fifth, then its single
    views, whose kinds are not known (255). -> pictures, kinds"""
    with np.load(os.path.join(folder, "clip.npz")) as file:
        kinds = file["kinds"]
    pictures = files.read_video(os.path.join(folder, "frames.mkv"))[:: record.KINDS_EVERY]
    views = files.read_video(os.path.join(folder, "views.mkv"))
    unknown = np.full((len(views), *kinds.shape[1:]), 255, np.uint8)
    return np.concatenate((pictures, views)), np.concatenate((kinds, unknown))


class ReadAhead:
    """Runs `work(rng)` again and again in a few threads and keeps the next few results ready."""

    def __init__(self, work, seed, threads):
        self.queue = queue.Queue(8)
        for i in range(threads):
            rng = np.random.default_rng([seed, i])
            threading.Thread(target=self._run, args=(work, rng), daemon=True).start()

    def _run(self, work, rng):
        try:
            for result in work(rng):
                self.queue.put(result)
        except Exception as error:
            self.queue.put(error)  # the training loop must hear of it, or it would wait for ever
            raise

    def get(self):
        result = self.queue.get()
        if isinstance(result, Exception):
            raise result
        return result


class Pictures:
    """Batches of single pictures from many clips, with what each pixel shows."""

    def __init__(self, folders, batch, threads=4, keep=4000, seed=0):
        """keep: how many pictures to hold in memory and draw from."""
        self.folders, self.batch, self.keep = folders, batch, keep
        self.rng, self.pool = np.random.default_rng(seed), []
        self.ahead = ReadAhead(self._read, seed, threads)

    def _read(self, rng):
        while True:
            for i in rng.permutation(len(self.folders)):
                yield stills(self.folders[i])

    def get(self):
        """-> pictures [batch, 144, 256, 3], kinds [batch, 144, 256]"""
        # As many clips as it takes to fill the pool, and later up to four that are ready.
        taken = 0
        while len(self.pool) < self.keep or (taken < 4 and not self.ahead.queue.empty()):
            self._take_in(*self.ahead.get())
            taken += 1
        chosen = [self.pool[i] for i in self.rng.integers(len(self.pool), size=self.batch)]
        pictures, kinds = zip(*chosen)
        return np.stack(pictures), np.stack(kinds)

    def _take_in(self, pictures, kinds):
        # copies: a picture must not keep its whole clip in memory
        new = [(picture.copy(), kind.copy()) for picture, kind in zip(pictures, kinds)]
        if len(self.pool) < self.keep:
            self.pool += new
        else:  # they take the places of random old ones
            for i, pair in zip(self.rng.integers(self.keep, size=len(new)), new):
                self.pool[i] = pair


# ---- windows of latents


class Window(NamedTuple):
    """What the next-frame network learns from: some pictures in a row, or a batch of such windows
    with one more dimension in front. T is the number of pictures."""

    latent: np.ndarray  # [T, c, 9, 16]: what it must draw
    signals: np.ndarray  # [T, 8]
    threat: np.ndarray  # [T, 3, 9, 16]
    recalled: np.ndarray  # [8, c, 9, 16]: older pictures and reference views
    filled: np.ndarray  # [8]: which of them there are
    at_start: np.ndarray  # whether the window starts a clip, as after a change of the coach
    pose: np.ndarray  # [T, 5]
    recalled_pose: np.ndarray  # [8, 5]
    things: np.ndarray  # [n, THING]
    past: np.ndarray  # [T, c, 9, 16]: what it is shown as the past, which may have lost its way


class Latents:
    """All clips of one split as latents, and windows of them."""

    def __init__(self, path, skip="", window=PAST + 1, only=None, first=0, length=0):
        """skip: kinds of coach to leave out, "full,facing". window: pictures in a window.
        only, first, length: a single clip, and which part of it."""
        with np.load(path) as file:
            data = {key: file[key] for key in file.files}
        if only:
            keep = np.flatnonzero(data["name"] == only)
        else:
            keep = np.flatnonzero(~np.isin(data["mix"], skip.split(",")))
        if not len(keep):
            raise SystemExit(f"no clips left in {path}")
        part = slice(first, first + length if length else None)
        self.names = data["name"][keep]
        self.latent = data["lat"][keep][:, part]
        self.signals = data["sig"][keep][:, part]
        self.threat = data["threat"][keep][:, part]
        self.pose = data["pose"][keep][:, part]
        self.view_latent, self.view_pose = data["view_lat"][keep], data["view_pose"][keep]
        self.things = self._read_things(path.removesuffix(".npz") + "-things.npz")

        self.window, self.clips, self.length = window, len(keep), self.latent.shape[1]
        self.near = np.zeros((0, 2), int)  # windows with him close: clip, start
        self.drift = 0.0  # share of windows whose past has lost its way
        if self.length < window:
            raise SystemExit(f"clips of {self.length} frames are shorter than a window")

    def _read_things(self, path):
        """Who is where in each clip, or None if that was not packed."""
        if not os.path.exists(path):
            return None
        with np.load(path) as file:
            row = {str(name): i for i, name in enumerate(file["name"])}
            return file["things"][[row[str(name)] for name in self.names]]

    def seek_him(self, cells=4):
        """From now on some windows are chosen because he is in them, close enough to cover this
        many cells on average."""
        covered = self.threat[:, :, 0].astype("f4").sum((2, 3))
        total = np.cumsum(np.pad(covered, ((0, 0), (1, 0))), 1)
        in_window = total[:, self.window :] - total[:, : -self.window]
        self.near = np.argwhere(in_window > cells * self.window)

    def _looks_back(self, clip, start, rng):
        """The number of a picture in this window that has turned to a view which the window's
        earlier pictures do not show and an older one does, or None."""
        if start < GAP:
            return None
        yaw = self.pose[clip, start : start + self.window, 2]
        turned = difference(yaw[:, None], yaw[None])
        turned[np.triu_indices(self.window)] = 9  # only against earlier pictures
        turned = turned.min(1)
        candidates = np.flatnonzero((turned >= LOOK_TURN) & (turned < 9))
        for i in rng.permutation(candidates)[:4]:
            older = self.pose[clip, :start]
            if distance(older, self.pose[clip, start + i]).min() < LOOK_NEAR:
                return start + int(i)
        return None

    def _lost(self, start, rng):
        """The numbers of the pictures that a network which is losing its way would have drawn as
        the past of a window: from some picture on it runs ahead of the truth or behind it, by up to
        12. What it is told, and what it must draw, stay true."""
        i, half = np.arange(self.window), self.window // 2
        most = rng.choice((-1, 1)) * rng.uniform(1, 12)
        begins = int(rng.integers(half))
        share = np.clip((i - begins + 1) / rng.integers(1, half), 0, 1)
        off = np.rint(most * share).astype(int)
        return np.clip(start + i + off, 0, self.length - 1)

    def _choose_window(self, rng, start_share, look_share):
        """-> clip, start, and the picture that looks back or None"""
        clip, last = int(rng.integers(self.clips)), self.length - self.window
        start = 0 if rng.random() < start_share else int(rng.integers(last + 1))
        if len(self.near) and rng.random() < 0.3:
            clip, start = map(int, self.near[rng.integers(len(self.near))])
        elif start and rng.random() < look_share:
            for _ in range(5):
                looking = self._looks_back(clip, start, rng)
                if looking is not None:
                    return clip, start, looking
                start = int(rng.integers(last + 1))
        return clip, start, None

    def _choose_recalled(self, clip, start, looking, rng):
        """-> latents and poses of up to RECALL views"""
        view_for = start + int(rng.integers(self.window)) if looking is None else looking
        # often only the reference views, as when playing
        older = 0 if self.drift and rng.random() < 0.5 else start
        poses, view_poses = self.pose[clip], self.view_pose[clip]
        references = view_poses[: len(record.REFERENCE_VIEWS)]
        pictures, views = choose(poses[:older], references, poses[view_for])
        latents = [self.latent[clip, i] for i in pictures] + [
            self.view_latent[clip, i] for i in views
        ]
        poses = [poses[i] for i in pictures] + [view_poses[i] for i in views]
        if rng.random() < 0.3:  # sometimes only a few, so that any number works
            count = int(rng.integers(1, RECALL + 1))
            latents, poses = latents[:count], poses[:count]
        return latents, poses

    def pick_window(self, rng, start_share=0.25, look_share=0.35, no_memory=0.1):
        """start_share: windows at the start of a clip, as after a change. look_share: windows
        searched for one that looks back. no_memory: windows without anything recalled."""
        clip, start, looking = self._choose_window(rng, start_share, look_share)
        recalled = np.zeros((RECALL, *self.latent.shape[2:]), np.float32)
        recalled_pose = np.zeros((RECALL, 5), np.float32)
        filled = np.zeros(RECALL, bool)
        if rng.random() >= no_memory:
            latents, poses = self._choose_recalled(clip, start, looking, rng)
            count = len(latents)
            recalled[:count], recalled_pose[:count], filled[:count] = latents, poses, True

        now = past = slice(start, start + self.window)
        if self.drift and rng.random() < self.drift:
            past = self._lost(start, rng)
        nothing = np.zeros((1, maps.THING), "f4")
        return Window(
            latent=self.latent[clip, now].astype("f4"),
            signals=self.signals[clip, now],
            threat=self.threat[clip, now].astype("f4"),
            recalled=recalled,
            filled=filled,
            at_start=np.bool_(start == 0),
            pose=self.pose[clip, now],
            recalled_pose=recalled_pose,
            things=nothing if self.things is None else self.things[clip],
            past=self.latent[clip, past].astype("f4"),
        )

    def batch(self, count, rng, **shares):
        """So many windows at once."""
        windows = [self.pick_window(rng, **shares) for _ in range(count)]
        return Window(*(np.stack(values) for values in zip(*windows)))


class Feeder(ReadAhead):
    """Batches of windows, read ahead."""

    def __init__(self, latents, count, seed, threads=3):
        def batches(rng):
            while True:
                yield latents.batch(count, rng)

        super().__init__(batches, seed, threads)


# ---- packing


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="the recorded dataset")
    parser.add_argument("--ae", required=True, help="the folder with the packed latents")
    parser.add_argument("--splits", default="train,val,test")
    args = parser.parse_args()
    for split in args.splits.split(","):
        folders = record.folders(args.data, split)
        scenes = [read_scene(folder) for folder in folders]
        most = max((len(things(scene)) for scene in scenes), default=1)
        files.save_npz(
            os.path.join(args.ae, f"{split}-things.npz"),
            name=[os.path.basename(folder) for folder in folders],
            things=np.stack([things(scene, most) for scene in scenes]),
        )
        print(f"{split}: {len(folders)} clips, at most {most} people, bags and lamps")


if __name__ == "__main__":
    main()
