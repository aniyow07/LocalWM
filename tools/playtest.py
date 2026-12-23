"""Plays the game without a window or a person, and compares what the network draws with what is really there.

  python tools/playtest.py --model runs/wm --ae runs/ae_c --out runs/playtest

Four players: "script" moves like the footage, "person" walks and flicks the mouse, as the play window passes it on, "raw" is
the same person without the smoothing of the mouse, "still" stands and slowly looks about.
Each plays the same coaches through the play window's own code. OUT/PLAYER.mp4: left the network, right the 3D coach.
"""
import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from lastlocal import autoencoder as AE     # noqa: E402
from lastlocal import driver as D           # noqa: E402
from lastlocal import play as P             # noqa: E402
from lastlocal.train import video           # noqa: E402


class Person:
    """Walks with the keys and turns in quick flicks with pauses, as people do with a mouse."""

    def __init__(self, rng, flick=True):
        self.rng, self.flick, self.left, self.turn, self.tilt, self.keys, self.hold, self.t = rng, flick, 0, 0.0, 0.0, (1, 0), 15, 0

    def act(self, coach):
        self.t += 1
        if not self.flick:
            return 0, 0, .025 * math.sin(self.t / 25), 0.0
        r = self.rng
        self.hold -= 1
        if self.hold <= 0:
            self.keys = [(1, 0), (1, 0), (0, 0), (-1, 0), (0, 1), (0, -1)][int(r.integers(6))]
            self.hold = int(r.integers(8, 40))
        if self.left <= 0 and r.random() < .06:
            self.left = int(r.integers(3, 8))
            self.turn = float(r.choice([-1, 1]) * r.uniform(.4, 2.6)) / self.left
            self.tilt = float(r.uniform(-.35, .35) - .5 * coach.body.pitch) / self.left
        self.left -= 1
        return *self.keys, (self.turn if self.left >= 0 else 0.0) + float(r.normal()) * .004, (self.tilt if self.left >= 0 else 0.0) + float(r.normal()) * .003


class Script:
    def __init__(self, rng, body):
        self.d, self.cuts = D.Driver(rng, body), 0

    def act(self, coach):
        if coach.cuts != self.cuts:
            self.d.todo, self.cuts = [], coach.cuts
        k = D.TICKS // P.FPS
        for _ in range(k):
            f, r, turn, look = self.d.act(coach.scene)
        return f, r, turn * k, look * k


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--ae", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seconds", type=int, default=20, help="for each player and coach")
    p.add_argument("--coaches", type=int, default=2)
    p.add_argument("--players", default="script,person,raw,still")
    p.add_argument("--fresh", type=int, default=1, help="new recalled views a picture; the window uses 1")
    p.add_argument("--tau", type=float, default=0.2)
    p.add_argument("--refs", action="store_true", help="recall only the reference views")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    net, sim = P.Network(a.model, a.ae, own=not a.refs, tau=a.tau), P.Simulator()
    draw = net.dream.draw
    net.dream.draw = lambda *x, fresh=1, **k: draw(*x, fresh=a.fresh, **k)
    for who in a.players.split(","):
        rows, vids, sigs = [], [], []
        for seed in range(1, a.coaches + 1):
            c, rng, age = P.Coach(seed), np.random.default_rng([9, seed]), 0
            hand = Script(rng, c.body) if who == "script" else Person(rng, who != "still")
            head = P.Head()
            for _ in range(a.seconds * P.FPS):
                f, r, turn, look = hand.act(c)
                if who == "person":
                    turn, look = head.follow(turn, look, c.body.pitch)
                moved = c.step(f, r, turn, look)
                if c.changed:
                    age, first = 0, None
                got, real = net.frame(c, moved), sim.frame(c, moved)
                first = real if first is None else first
                told = c.told(moved)[0]
                sigs.append(told[:4])
                if c.light() == 1:
                    rows.append((age // P.FPS, AE.db(got, real), AE.db(first, real), got.mean(), real.mean()))
                vids.append(np.stack((got, real)))
                age += 1
        rows, v, s = np.array(rows), np.stack(vids, 1), np.abs(np.array(sigs))
        video(os.path.join(a.out, f"{who}.mp4"), list(v), P.FPS)
        by = {int(k): [round(float(rows[rows[:, 0] == k][:, j].mean()), 1) for j in (1, 2, 3, 4)] for k in np.unique(rows[:, 0])}
        print(json.dumps({"player": who, "all": round(float(rows[:, 1].mean()), 2), "seconds since the lights came: [network, a still picture, brightness, true brightness]": by,
                          "largest movement a picture (forward, right, turn, tilt)": s.max(0).round(3).tolist()}), flush=True)


if __name__ == "__main__":
    main()
