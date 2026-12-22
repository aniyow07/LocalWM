"""Records the dataset.   python -m lastlocal.record --out data --rides 334 [--fps 15] [--split train] [--jobs 4]

A ride is three clips in a row. Within a clip the lights stay on and nothing lasting changes; between two clips there
is a cut, and `world.after_dark` decides what is different. Run it again and it continues where it stopped. The same
seed always gives the same ride, and the 30-tick log lets the same ride be drawn at 15 or 10 frames a second.

data/<split>/<ride>-<clip>/
  frames.mkv   the pictures, 256x144, compressed without loss (open with VLC)
  views.mkv    single pictures of the same coach: 8 fixed reference views, then random places and directions
  clip.npz     see DATASET.md
  scene.json   everyone and everything in the coach
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import asdict

import numpy as np

from . import driver as D
from . import render as R
from . import world as W

CLIPS, SECONDS, VIEWS = 3, 20, 20
SPLITS = {"train": 0, "val": 1, "test": 2}
REF = [(x, 0.0, y) for x in (-6.0, -2.0, 2.0, 6.0) for y in (0.0, math.pi)]


def finish(tmp, path):
    """Renames a finished file. On Windows a virus scanner or indexer may hold a new file for a moment: try again for 10 s."""
    for i in range(101):
        try:
            os.replace(tmp, path)
            break
        except PermissionError:
            if i == 100:
                raise
            time.sleep(.1)
    if i:
        print(f"{path}: was locked, renamed after {i} more tries", flush=True)


class Video:
    """Lossless H.264 in RGB, through ffmpeg."""

    def __init__(self, path, fps):
        self.path, self.tmp = path, path[:-4] + ".tmp.mkv"
        h, w = R.RES
        self.p = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
             "-c:v", "libx264rgb", "-qp", "0", "-preset", "veryfast", "-g", "30", "-threads", "2", self.tmp], stdin=subprocess.PIPE)

    def add(self, pic):
        self.p.stdin.write(pic.tobytes())

    def close(self):
        self.p.stdin.close()
        if self.p.wait():
            raise RuntimeError(f"ffmpeg failed on {self.path}")
        finish(self.tmp, self.path)


def read_video(path):
    """-> uint8 [T, 144, 256, 3]"""
    h, w = R.RES
    b = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(b, np.uint8).reshape(-1, h, w, 3)


def simulate(seed, seconds=SECONDS):
    """One ride without drawing: a list of clips, each {scene, log}. The log has one row a tick."""
    rng = np.random.default_rng([2612, seed])
    body = D.start(rng)
    scene, out = W.new_scene(rng, body.x), []
    if rng.random() < .04:                                               # the ending: sitting low, a bag by the feet
        s = W.SEATS[int(rng.integers(len(W.SEATS)))]
        scene.people = [p for p in scene.people if p.seat != s.id]
        scene.bags = [b for b in scene.bags if math.hypot(b.x - s.x, b.z - s.z) > .3]
        scene.seated_view = s.id
        scene.bags.append(W.Bag(s.x + math.cos(s.yaw) * .55, 0.0, s.z - math.copysign(.12, s.z), 3))
        body.x, body.z, body.yaw = s.x, s.z, s.yaw
    fan, t = float(rng.uniform(0, 6)), float(rng.uniform(0, 500))
    for c in range(CLIPS):
        if c:
            for _ in range(int(rng.uniform(.8, 1.8) * D.TICKS)):         # the cut: the head may turn, the feet may not
                body.step(scene, 0, 0, float(rng.normal()) * .03, 0, frozen=True)
            scene = W.after_dark(rng, scene, body.x)
            if scene.seated_view < 0 and W.blocked(scene, body.x, body.z):   # he now stands there: step aside
                near = [(abs(dx) + abs(z - body.z), body.x + dx, z) for dx in np.arange(-2, 2.01, .1) for z in (body.z, 0.0, -.27, .27)]
                body.x, body.z = next((float(x), float(z)) for _, x, z in sorted(near) if not W.blocked(scene, x, z))
        drv, log = D.Driver(rng, body), {k: [] for k in ("state", "keys", "move", "doing")}
        for i in range(int(seconds * D.TICKS) + 1):
            if i:                                                        # row i is the state after tick i
                f, r, tu, lo = drv.act(scene)
                mv = body.step(scene, f, r, tu, lo)
                fan += scene.fan_speed / D.TICKS; t += 1 / D.TICKS
            else:
                f = r = 0; tu = lo = 0.0; mv = (0.0,) * 4
            log["state"].append((body.x, body.z, body.yaw, body.pitch, fan, t))
            log["keys"].append((f, r, tu, lo)); log["move"].append(mv); log["doing"].append(drv.name)
        body.vx = body.vz = 0.0
        out.append({"scene": scene, "log": {k: np.array(v) for k, v in log.items()}})
    return out


def draw_clip(rend, scene, log, path, seed, fps, views=VIEWS):
    """Draws one clip and writes its folder."""
    os.makedirs(path, exist_ok=True)
    every = D.TICKS // fps
    st = log["state"]
    idx = np.arange(0, len(st) - 1, every)
    eye = R.SEATED_EYE if scene.seated_view >= 0 else R.EYE
    rend.scene(scene, seed)
    vid, maps, px, kinds = Video(os.path.join(path, "frames.mkv"), fps), [], [], []
    for n, i in enumerate(idx):
        x, z, yaw, pitch, fan, t = st[i]
        pic, k = rend.draw(x, z, yaw, pitch, fan, t, eye)
        vid.add(pic); maps.append(R.threat_map(scene, x, z, yaw, pitch, eye)); px.append(np.bincount(k.ravel(), minlength=len(R.KINDS)))
        if n % 5 == 0:
            kinds.append(k)
    vid.close()
    rng = np.random.default_rng([77, seed])
    pose = [(x, z, y, 0.0, R.EYE) for x, z, y in REF]
    while len(pose) < len(REF) + views:
        x, z = float(rng.uniform(-W.END_X, W.END_X)), float(rng.uniform(-W.VEST_Z, W.VEST_Z))
        if not W.walkable(x, z) or any(p.standing and math.hypot(p.x - x, p.z - z) < .42 for p in scene.people):
            continue
        pose.append((x, z, float(rng.uniform(-math.pi, math.pi)), float(rng.normal() * .15), R.EYE))
    vid, fans, ts = Video(os.path.join(path, "views.mkv"), 2), rng.uniform(0, 6.283, len(pose)), rng.uniform(0, 500, len(pose))
    for (x, z, y, p, e), fan, t in zip(pose, fans, ts):
        vid.add(rend.draw(x, z, y, p, fan, t, e)[0])
    vid.close()
    # what really moved between one picture and the next: the sum of the ticks in between, zero for the first
    cum = np.cumsum(log["move"], 0)
    move = np.diff(cum[idx], axis=0, prepend=cum[:1])
    with open(os.path.join(path, "scene.json"), "w") as f:
        json.dump(asdict(scene), f)
    tmp = os.path.join(path, "clip.tmp.npz")
    np.savez_compressed(
        tmp, state=st.astype("f4"), keys=log["keys"].astype("f4"), doing=log["doing"], tick=idx.astype("i4"), fps=fps,
        move=move.astype("f4"), pose=np.c_[st[idx, :4], np.full(len(idx), eye)].astype("f4"),
        fan=np.stack((np.sin(st[idx, 4] * 3), np.cos(st[idx, 4] * 3)), -1).astype("f4"),  # x3: the three blades look alike
        doors=np.array(scene.doors, "f4"), threat=np.array(maps, "f2"), pixels=np.array(px, "i4"), kinds=np.array(kinds),
        view_pose=np.array(pose, "f4"), view_fan=np.stack((np.sin(fans * 3), np.cos(fans * 3)), -1).astype("f4"), seed=seed)
    finish(tmp, os.path.join(path, "clip.npz"))                          # written last: a folder with it is finished
    return len(idx)


def work(a, rides):
    rend, t0, n = R.Renderer(), time.time(), 0
    for r in rides:
        dirs = [os.path.join(a.out, a.split, f"{r:05d}-{c}") for c in range(CLIPS)]
        if all(os.path.exists(os.path.join(d, "clip.npz")) for d in dirs):
            continue
        seed = SPLITS[a.split] * 1_000_000 + r
        for c, clip in enumerate(simulate(seed)):
            n += draw_clip(rend, clip["scene"], clip["log"], dirs[c], seed * 10 + c, a.fps)
        print(f"ride {r}: {n} frames, {n / (time.time() - t0):.0f} a second", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data")
    p.add_argument("--split", default="train", choices=list(SPLITS))
    p.add_argument("--rides", type=int, default=334)
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--fps", type=int, default=15, choices=[10, 15, 30])
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--part", type=int, default=-1, help=argparse.SUPPRESS)
    a = p.parse_args()
    rides = range(a.first, a.first + a.rides)
    if a.part >= 0 or a.jobs == 1:
        return work(a, rides[max(a.part, 0)::a.jobs])
    ps = [subprocess.Popen([sys.executable, "-m", "lastlocal.record", *sys.argv[1:], "--part", str(i)]) for i in range(a.jobs)]
    sys.exit(max(abs(q.wait()) for q in ps))


if __name__ == "__main__":
    main()
