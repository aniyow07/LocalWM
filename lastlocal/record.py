"""Records the dataset.

  python -m lastlocal.record --out data_v2 --rides 334 [--fps 15] [--split train] [--jobs 4]

A ride is three clips in a row. Within a clip the lights stay on and nothing lasting changes;
between two clips there is a cut, and `world.after_dark` decides what is different. Run it again and
it continues where it stopped. The same seed always gives the same ride, and the 30-tick log lets
the same ride be drawn at 15 or 10 frames a second.

OUT/<split>/<ride>-<clip>/
  frames.mkv   the pictures, 256x144, compressed without loss (open with VLC)
  views.mkv    single pictures of the same coach: 8 fixed views, then random places and directions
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

from . import driver, files, render, world

CLIPS = 3  # in a ride
SECONDS = 20  # in a clip
RANDOM_VIEWS = 20  # single pictures of a clip, besides the reference views
KINDS_EVERY = 5  # one picture in so many keeps its map of what each pixel shows
SPLITS = {"train": 0, "val": 1, "test": 2}
REFERENCE_VIEWS = [(x, 0.0, yaw) for x in (-6.0, -2.0, 2.0, 6.0) for yaw in (0.0, math.pi)]


def finished(folder):
    """Whether this clip is complete: clip.npz is written last."""
    return os.path.exists(os.path.join(folder, "clip.npz"))


def folders(root, split):
    """The finished clips of one split."""
    split = os.path.join(root, split)
    clips = (os.path.join(split, name) for name in os.listdir(split))
    return sorted(clip for clip in clips if finished(clip))


# ---- the ride


def simulate(seed, seconds=SECONDS):
    """One ride without drawing: a list of clips, each {scene, log}. The log has one row a tick."""
    rng = np.random.default_rng([2612, seed])
    body = driver.start(rng)
    scene = world.new_scene(rng, body.x)
    if rng.random() < 0.04:
        _sit_down(rng, scene, body)
    fan, clock = float(rng.uniform(0, 6)), float(rng.uniform(0, 500))
    clips = []
    for number in range(CLIPS):
        if number:
            scene = _lights_out(rng, scene, body)
        log, fan, clock = _drive(rng, scene, body, fan, clock, seconds)
        clips.append({"scene": scene, "log": log})
    return clips


def _sit_down(rng, scene, body):
    """The ending of the game: sitting low, a bag by the feet."""
    seat = world.SEATS[int(rng.integers(len(world.SEATS)))]
    scene.people = [person for person in scene.people if person.seat != seat.id]
    scene.bags = [bag for bag in scene.bags if math.hypot(bag.x - seat.x, bag.z - seat.z) > 0.3]
    scene.seated_view = seat.id
    x, z = seat.x + math.cos(seat.yaw) * 0.55, seat.z - math.copysign(0.12, seat.z)
    scene.bags.append(world.Bag(x, 0.0, z, world.PLASTIC_BAG))
    body.x, body.z, body.yaw = seat.x, seat.z, seat.yaw


def _lights_out(rng, scene, body):
    """The cut between two clips: the head may turn, the feet may not. -> the coach afterwards"""
    for _ in range(int(rng.uniform(0.8, 1.8) * driver.TICKS)):
        body.step(scene, 0, 0, float(rng.normal()) * 0.03, 0, frozen=True)
    scene = world.after_dark(rng, scene, body.x)
    if scene.seated_view < 0:
        world.step_aside(scene, body, 2)
    return scene


def _drive(rng, scene, body, fan, clock, seconds):
    """Lets the scripted player loose for one clip.
    -> its log, the angle of the fans and the clock at the end. Row i of the log is the state
    after tick i."""
    player = driver.Driver(rng, body)
    states = [(body.x, body.z, body.yaw, body.pitch, fan, clock)]
    keys, moves, doing = [(0, 0, 0.0, 0.0)], [(0.0,) * 4], [player.name]
    for _ in range(int(seconds * driver.TICKS)):
        pressed = player.act(scene)
        moves.append(body.step(scene, *pressed))
        fan += scene.fan_speed / driver.TICKS
        clock += 1 / driver.TICKS
        states.append((body.x, body.z, body.yaw, body.pitch, fan, clock))
        keys.append(pressed)
        doing.append(player.name)
    body.vx = body.vz = 0.0
    log = {"state": states, "keys": keys, "move": moves, "doing": doing}
    return {name: np.array(rows) for name, rows in log.items()}, fan, clock


# ---- drawing it


def _fan_signal(angles):
    """How the network is told the angle of the fans. Times 3: the three blades look alike."""
    return np.stack((np.sin(angles * 3), np.cos(angles * 3)), -1).astype("f4")


def _draw_frames(renderer, scene, states, eye, path, fps):
    """-> what goes with the pictures: threat maps, how many pixels show each kind, and for some
    pictures which pixels"""
    video = files.Video(path, render.RESOLUTION, fps, files.LOSSLESS)
    threat, pixels, kinds = [], [], []
    for number, (x, z, yaw, pitch, fan, clock) in enumerate(states):
        picture, kind = renderer.draw(x, z, yaw, pitch, fan, clock, eye)
        video.add(picture)
        threat.append(render.threat_map(scene, x, z, yaw, pitch, eye))
        pixels.append(np.bincount(kind.ravel(), minlength=len(render.KINDS)))
        if number % KINDS_EVERY == 0:
            kinds.append(kind)
    video.close()
    return np.array(threat, "f2"), np.array(pixels, "i4"), np.array(kinds)


def _random_view(rng, scene):
    """A place where the camera is not inside anybody, and a direction."""
    while True:
        x = float(rng.uniform(-world.END_X, world.END_X))
        z = float(rng.uniform(-world.DOORWAY_Z, world.DOORWAY_Z))
        in_the_way = any(
            person.standing and math.hypot(person.x - x, person.z - z) < 0.42
            for person in scene.people
        )
        if world.walkable(x, z) and not in_the_way:
            yaw, pitch = float(rng.uniform(-math.pi, math.pi)), float(rng.normal() * 0.15)
            return x, z, yaw, pitch, render.EYE


def _draw_views(renderer, scene, seed, path, random_views):
    """Single pictures: the reference views, then random ones.
    -> where they are seen from, and the angles of the fans"""
    rng = np.random.default_rng([77, seed])
    poses = [(x, z, yaw, 0.0, render.EYE) for x, z, yaw in REFERENCE_VIEWS]
    poses += [_random_view(rng, scene) for _ in range(random_views)]
    video = files.Video(path, render.RESOLUTION, 2, files.LOSSLESS)
    fans, clocks = rng.uniform(0, 6.283, len(poses)), rng.uniform(0, 500, len(poses))
    for (x, z, yaw, pitch, eye), fan, clock in zip(poses, fans, clocks):
        picture, _ = renderer.draw(x, z, yaw, pitch, fan, clock, eye)
        video.add(picture)
    video.close()
    return np.array(poses, "f4"), fans


def draw_clip(renderer, scene, log, folder, seed, fps, random_views=RANDOM_VIEWS):
    """Draws one clip and writes its folder. -> the number of frames"""
    os.makedirs(folder, exist_ok=True)
    ticks = np.arange(0, len(log["state"]) - 1, driver.TICKS // fps)
    states = log["state"][ticks]
    eye = render.EYE if scene.seated_view < 0 else render.SEATED_EYE
    renderer.set_scene(scene, seed)
    frames, views = os.path.join(folder, "frames.mkv"), os.path.join(folder, "views.mkv")
    threat, pixels, kinds = _draw_frames(renderer, scene, states, eye, frames, fps)
    view_poses, view_fans = _draw_views(renderer, scene, seed, views, random_views)

    # what really moved since the picture before: the sum of the ticks in between
    moved = np.cumsum(log["move"], 0)
    move = np.diff(moved[ticks], axis=0, prepend=moved[:1])

    with open(os.path.join(folder, "scene.json"), "w") as file:
        json.dump(asdict(scene), file)
    unfinished = os.path.join(folder, "clip.tmp.npz")
    np.savez_compressed(
        unfinished,
        state=log["state"].astype("f4"),
        keys=log["keys"].astype("f4"),
        doing=log["doing"],
        tick=ticks.astype("i4"),
        fps=fps,
        move=move.astype("f4"),
        pose=np.c_[states[:, :4], np.full(len(ticks), eye)].astype("f4"),
        fan=_fan_signal(states[:, 4]),
        doors=np.array(scene.doors, "f4"),
        threat=threat,
        pixels=pixels,
        kinds=kinds,
        view_pose=view_poses,
        view_fan=_fan_signal(view_fans),
        seed=seed,
    )
    files.finish(unfinished, os.path.join(folder, "clip.npz"))
    return len(ticks)


def record(args, rides):
    renderer, start, frames = render.Renderer(), time.time(), 0
    for ride in rides:
        clips = [os.path.join(args.out, args.split, f"{ride:05d}-{i}") for i in range(CLIPS)]
        if all(map(finished, clips)):
            continue
        seed = SPLITS[args.split] * 1_000_000 + ride
        for i, clip in enumerate(simulate(seed)):
            scene, log = clip["scene"], clip["log"]
            frames += draw_clip(renderer, scene, log, clips[i], seed * 10 + i, args.fps)
        speed = frames / (time.time() - start)
        print(f"ride {ride}: {frames} frames, {speed:.0f} a second", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data")
    parser.add_argument("--split", default="train", choices=list(SPLITS))
    parser.add_argument("--rides", type=int, default=334)
    parser.add_argument("--first", type=int, default=0, help="the number of the first ride")
    parser.add_argument("--fps", type=int, default=15, choices=[10, 15, 30])
    parser.add_argument("--jobs", type=int, default=1, help="rides recorded at the same time")
    parser.add_argument("--part", type=int, default=-1, help=argparse.SUPPRESS)
    args = parser.parse_args()
    rides = range(args.first, args.first + args.rides)
    if args.jobs == 1 or args.part >= 0:
        record(args, rides[max(args.part, 0) :: args.jobs])
        return

    # each job is this program again, with its share of the rides
    command = [sys.executable, "-m", "lastlocal.record", *sys.argv[1:]]
    jobs = [subprocess.Popen([*command, "--part", str(part)]) for part in range(args.jobs)]
    sys.exit(max(abs(job.wait()) for job in jobs))


if __name__ == "__main__":
    main()
