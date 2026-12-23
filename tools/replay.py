"""Finds out where playing goes wrong, by feeding recorded clips through the play window's own code.

  python tools/replay.py --model runs/wm --ae runs/ae_c --data data_v2 --split val

Each way of playing differs from the one before in one thing:

drives   as train.py --dream does it: 8 recorded pictures first, recorded inputs, no recorded CUDA
         graph
graph    the same with the CUDA graph that the window uses
one      and with only 1 picture first and at most 1 new recalled view a picture, as in the window
window   everything as in the window: its Network, first pictures from the simulator, inputs worked
         out again

Prints dB against the recording for each second, and how far the window's inputs are from the
recorded ones.
"""

import argparse
import json
import os
import sys
from typing import NamedTuple

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from lastlocal import clips, driver, files, record, render, world  # noqa: E402
from lastlocal.artists import Network  # noqa: E402
from lastlocal.coach import FPS, Coach  # noqa: E402
from lastlocal.dream import Dream  # noqa: E402
from lastlocal.scores import db  # noqa: E402

GIVEN = 8  # recorded pictures before the first drawn one
REFERENCES = len(record.REFERENCE_VIEWS)
OTHER_COACHES = "full", "facing", "uniform"  # kinds that the game does not have


class RecordedCoach(Coach):
    """The window's game state, set from a recording instead of from keys."""

    def __init__(self, scene, states, seed):
        self.scene, self.states = scene, states
        self.cuts = seed  # the window seeds the rain and the noise with it
        self.body, self.eye = driver.Body(0.0), render.EYE

    def go_to(self, number, changed):
        """changed: whether the network must start afresh"""
        x, z, yaw, pitch, fan, time = map(float, self.states[number])
        self.body.x, self.body.z, self.body.yaw, self.body.pitch = x, z, yaw, pitch
        self.fan, self.time, self.changed = fan, time, changed


class Recording(NamedTuple):
    scene: world.Scene
    pictures: np.ndarray
    signals: np.ndarray
    threat: np.ndarray
    pose: np.ndarray
    move: np.ndarray
    states: np.ndarray  # x, z, yaw, pitch, fan, clock for each picture
    views: np.ndarray  # the reference views
    view_pose: np.ndarray
    seed: int


def read(folder, scene):
    with np.load(os.path.join(folder, "clip.npz")) as file:
        clip = {name: file[name] for name in file.files}
    pictures = files.read_video(os.path.join(folder, "frames.mkv"))
    views = files.read_video(os.path.join(folder, "views.mkv"))
    doors = np.broadcast_to(np.array(scene.doors, "f4"), (len(pictures), 2))
    return Recording(
        scene=scene,
        pictures=pictures,
        signals=np.concatenate((clip["move"], clip["fan"], doors), 1).astype("f4"),
        threat=clip["threat"].astype("f4"),
        pose=clip["pose"],
        move=clip["move"],
        states=clip["state"][clip["tick"]],
        views=views[:REFERENCES],
        view_pose=clip["view_pose"][:REFERENCES],
        seed=int(clip["seed"]),
    )


def choose(root, split, count):
    """Clips of the kinds of coach that the game has, spread over the split. -> [(folder, scene)]"""
    found = []
    for folder in record.folders(root, split):
        scene = clips.read_scene(folder)
        if scene.mix not in OTHER_COACHES and scene.seated_view < 0:
            found.append((folder, scene))
    chosen = np.linspace(0, len(found) - 1, min(count, len(found)))
    return [found[int(i)] for i in chosen]


def drive(dream, autoencoder, clip, first, count, given, fresh, seed):
    """Draws `count` pictures from the recorded inputs, after `given` recorded pictures."""
    before = autoencoder.encode(clip.pictures[first - GIVEN : first])
    views = autoencoder.encode(clip.views)
    dream.reset(views, clip.view_pose, seed=seed, things=clips.things(clip.scene))
    drawn = []
    for i in range(first - given, first + count):
        told = clip.signals[i], clip.threat[i], clip.pose[i]
        if i < first:
            dream.show(before[i - first + GIVEN], *told)
        else:
            drawn.append(dream.draw(*told, fresh=fresh).cpu())
    return autoencoder.decode(torch.stack(drawn)).numpy()


def play(network, clip, first, count, differences):
    """Draws the same pictures as the window does.
    differences: the largest ones so far, which this updates
    -> the pictures"""
    coach, pictures = RecordedCoach(clip.scene, clip.states, clip.seed), []
    for i in range(first - 1, first + count):
        coach.go_to(i, changed=i == first - 1)
        signals, threat = coach.told(clip.move[i])
        for name, value, recorded in (
            ("signals", signals, clip.signals[i]),
            ("threat", threat, clip.threat[i]),
            ("pose", coach.pose(), clip.pose[i]),
        ):
            largest = float(np.abs(value - recorded).max())
            differences[name] = max(differences.get(name, 0.0), largest)
        pictures.append(network.frame(coach, clip.move[i]).copy())
    name = "first picture, dB"
    closeness = db(pictures[0], clip.pictures[first - 1])
    differences[name] = min(differences.get(name, 99.0), closeness)
    return np.stack(pictures[1:])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--ae", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--clips", type=int, default=6)
    parser.add_argument("--seconds", type=int, default=6)
    parser.add_argument("--out", default="", help="a folder for a video")
    args = parser.parse_args()

    network = Network(args.model, args.ae)
    plain, recorded = Dream(network.dream.network), network.dream  # without and with a CUDA graph
    count, scores, differences, videos = args.seconds * FPS, {}, {}, []
    for number, (folder, scene) in enumerate(choose(args.data, args.split, args.clips)):
        clip = read(folder, scene)
        rng = np.random.default_rng([4, number])
        first = int(rng.integers(GIVEN, len(clip.pictures) - count))  # the first one to draw
        real = clip.pictures[first : first + count]

        drawn = {}
        for name, dream, given, fresh in (
            ("drives", plain, GIVEN, 8),
            ("graph", recorded, GIVEN, 8),
            ("one", recorded, 1, 1),
        ):
            drawn[name] = drive(
                dream, network.autoencoder, clip, first, count, given, fresh, number
            )
        drawn["window"] = play(network, clip, first, count, differences)
        drawn["a still picture"] = np.repeat(clip.pictures[first - 1 : first], count, 0)
        for name, pictures in drawn.items():
            seconds = [slice(i, i + FPS) for i in range(0, count, FPS)]
            each_second = [db(pictures[second], real[second]) for second in seconds]
            scores.setdefault(name, []).append(each_second)
        videos.append((drawn["drives"], drawn["window"], real))

    differences = json.dumps({name: round(value, 4) for name, value in differences.items()})
    print("largest differences between the window's inputs and the recording:", differences)
    for name, values in scores.items():
        each_second = " ".join(f"{value:5.1f}" for value in np.mean(values, 0))
        print(f"{name:16} {each_second}   mean {np.mean(values):.2f}")
    if args.out:
        os.makedirs(args.out, exist_ok=True)
        columns = [np.concatenate(column) for column in zip(*videos)]
        files.save_video(os.path.join(args.out, "replay.mp4"), columns, FPS)


if __name__ == "__main__":
    main()
