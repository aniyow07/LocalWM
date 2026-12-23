"""Plays the game without a window or a person, and compares the network with the 3D coach.

  python tools/playtest.py --model runs/wm --ae runs/ae_c --out runs/playtest

There are four players:

script   moves like the footage
person   walks and flicks the mouse, as the play window passes it on
raw      is the same person without the smoothing of the mouse
still    stands and slowly looks about

Each plays the same coaches through the play window's own code. OUT/PLAYER.mp4 shows the network on
the left and the 3D coach on the right.
"""

import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from lastlocal import driver, files  # noqa: E402
from lastlocal.artists import Network, Simulator  # noqa: E402
from lastlocal.coach import FPS, Coach, Head  # noqa: E402
from lastlocal.scores import db  # noqa: E402

# Each player's `act` returns the keys forward and right, and the radians to turn and to tilt.


class Script:
    """The scripted player of the footage. It thinks in ticks, of which a picture has two."""

    def __init__(self, rng, body):
        self.driver, self.cuts = driver.Driver(rng, body), 0

    def act(self, coach):
        if coach.cuts != self.cuts:  # the coach has changed: it makes a new plan
            self.driver.todo, self.cuts = [], coach.cuts
        ticks = driver.TICKS // FPS
        for _ in range(ticks):
            forward, right, turn, look = self.driver.act(coach.scene)
        return forward, right, turn * ticks, look * ticks


class Person:
    """Walks with the keys and turns in quick flicks with pauses, as people do with a mouse."""

    KEYS = (1, 0), (1, 0), (0, 0), (-1, 0), (0, 1), (0, -1)

    def __init__(self, rng):
        self.rng = rng
        self.keys, self.hold = (1, 0), 15  # and for how many pictures it still holds them
        self.flick = 0  # how many pictures the flick still takes
        self.turn = self.tilt = 0.0  # of the flick, in each picture

    def act(self, coach):
        rng = self.rng
        self.hold -= 1
        if self.hold <= 0:
            self.keys = self.KEYS[int(rng.integers(len(self.KEYS)))]
            self.hold = int(rng.integers(8, 40))
        if self.flick <= 0 and rng.random() < 0.06:
            self.flick = int(rng.integers(3, 8))
            self.turn = float(rng.choice([-1, 1]) * rng.uniform(0.4, 2.6)) / self.flick
            self.tilt = float(rng.uniform(-0.35, 0.35) - 0.5 * coach.body.pitch) / self.flick
        self.flick -= 1
        turn, tilt = (self.turn, self.tilt) if self.flick >= 0 else (0.0, 0.0)
        # a hand is never quite still
        turn += float(rng.normal()) * 0.004
        tilt += float(rng.normal()) * 0.003
        return *self.keys, turn, tilt


class Still:
    def __init__(self):
        self.pictures = 0

    def act(self, coach):
        self.pictures += 1
        return 0, 0, 0.025 * math.sin(self.pictures / 25), 0.0


def make_player(name, rng, body):
    if name == "script":
        return Script(rng, body)
    return Still() if name == "still" else Person(rng)


def test(name, args, network, simulator):
    """One player in every coach. Prints its scores and saves its video."""
    scores, pairs, moves = [], [], []
    for seed in range(1, args.coaches + 1):
        coach, head = Coach(seed), Head()
        player = make_player(name, np.random.default_rng([9, seed]), coach.body)
        for _ in range(args.seconds * FPS):
            forward, right, turn, look = player.act(coach)
            if name == "person":
                turn, look = head.follow(turn, look, coach.body.pitch)
            moved = coach.step(forward, right, turn, look)
            drawn, real = network.frame(coach, moved), simulator.frame(coach, moved)
            if coach.changed:
                age, first = 0, real  # pictures since the coach changed, and the first of them
            moves.append(np.abs(moved))
            pairs.append((drawn, real))
            if coach.light() == 1:
                second = age // FPS
                still = db(first, real)
                scores.append((second, db(drawn, real), still, drawn.mean(), real.mean()))
            age += 1

    columns = [np.stack(column) for column in zip(*pairs)]
    files.save_video(os.path.join(args.out, f"{name}.mp4"), columns, FPS)
    scores = np.array(scores)
    by_second = {}
    for second in np.unique(scores[:, 0]):
        means = scores[scores[:, 0] == second][:, 1:].mean(0)
        by_second[int(second)] = [round(float(mean), 1) for mean in means]
    columns = "[network, a still picture, brightness, true brightness]"
    entry = {
        "player": name,
        "all": round(float(scores[:, 1].mean()), 2),
        f"seconds since the lights came: {columns}": by_second,
        "largest movement a picture (forward, right, turn, tilt)": (
            np.max(moves, 0).astype("f4").round(3).tolist()
        ),
    }
    print(json.dumps(entry), flush=True)


def main():
    parser = argparse.ArgumentParser()
    add = parser.add_argument
    add("--model", required=True)
    add("--ae", required=True)
    add("--out", required=True)
    add("--seconds", type=int, default=20, help="for each player and coach")
    add("--coaches", type=int, default=2)
    add("--players", default="script,person,raw,still")
    add("--fresh", type=int, default=1, help="new recalled views a picture; the window uses 1")
    add("--tau", type=float, default=0.2, help="noise mixed into the network's own past")
    add("--refs", action="store_true", help="recall only the reference views")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    network = Network(args.model, args.ae, own=not args.refs, tau=args.tau, fresh=args.fresh)
    simulator = Simulator()
    for name in args.players.split(","):
        test(name, args, network, simulator)


if __name__ == "__main__":
    main()
