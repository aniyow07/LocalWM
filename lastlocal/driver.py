"""The scripted player: walks, looks about, looks away and back, watches the man, backs off, bumps into things.

It only presses keys and moves the mouse; `Body` decides what those do. It runs at 30 ticks a second, so that footage
can be drawn at 15 or 10 frames a second from the same run.
"""
import math

import numpy as np

from . import world as W

TICKS = 30
WALK, BACK, SIDE = 1.10, 0.60, 0.70             # metres a second: walking is slow on purpose
TURN = 6.0                                      # the fastest turn, radians a second
PITCH_LIM = 0.6


class Body:
    """The player. `step` applies keys and mouse and returns the movement that really happened."""

    def __init__(self, x, z=0.0, yaw=0.0):
        self.x, self.z, self.yaw, self.pitch, self.vx, self.vz = x, z, yaw, 0.0, 0.0, 0.0

    def step(self, scene, fwd, right, turn, look, frozen=False):
        """fwd, right in -1, 0, 1; turn, look: radians this tick. -> metres forward and right, radians turned and tilted"""
        dt, y0, p0 = 1 / TICKS, self.yaw, self.pitch
        self.yaw += max(-TURN * dt, min(TURN * dt, turn))
        self.pitch = max(-PITCH_LIM, min(PITCH_LIM, self.pitch + max(-TURN * dt, min(TURN * dt, look))))
        f, r = fwd * (WALK if fwd > 0 else BACK), right * SIDE
        n = math.hypot(f, r)
        if n > WALK:
            f, r = f * WALK / n, r * WALK / n
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        tx, tz = (0.0, 0.0) if frozen else (c * f - s * r, s * f + c * r)
        k = 0.30
        self.vx += (tx - self.vx) * k; self.vz += (tz - self.vz) * k
        x0, z0 = self.x, self.z
        if scene.seated_view < 0:
            nx, nz = self.x + self.vx * dt, self.z + self.vz * dt
            if not W.blocked(scene, nx, nz):
                self.x, self.z = nx, nz
            elif not W.blocked(scene, nx, self.z):                       # slide along whatever is in the way
                self.x, self.vz = nx, 0.0
            elif not W.blocked(scene, self.x, nz):
                self.z, self.vx = nz, 0.0
            else:
                self.vx = self.vz = 0.0
        dx, dz = self.x - x0, self.z - z0
        return c * dx + s * dz, -s * dx + c * dz, self.yaw - y0, self.pitch - p0


class Driver:
    def __init__(self, rng, body):
        self.rng, self.b = rng, body
        self.todo, self.name = [], "idle"
        self.speed = rng.uniform(3.0, 9.0)                               # how sharply this player turns
        self.shake = rng.uniform(0.0, 0.010)
        self.nx = self.ny = 0.0

    def u(self, a, b):
        return float(self.rng.uniform(a, b))

    def _yaw_to(self, x, z):
        return math.atan2(z - self.b.z, x - self.b.x)

    def _plan(self, sc):
        """Adds the next few things to do: (name, seconds, yaw, pitch, walk). yaw: a number or a function; walk: None,
        a world direction (dx, dz), or a function."""
        b, rng, m = self.b, self.rng, sc.man()
        d = math.hypot(m.x - b.x, m.z - b.z) if m else 99.0
        at = lambda p: (lambda: self._yaw_to(p.x, p.z))
        tilt = lambda p: math.atan2((1.1 if not p.standing else 1.4) - 1.55, max(.6, math.hypot(p.x - b.x, p.z - b.z)))
        kinds = ["walk", "away", "look", "window", "idle", "spin", "push", "side"]
        w = np.array([.30, .25, .15, .08, .05, .04, .05, .08])
        if m:
            kinds += ["stare", "back", "pass"]
            w = np.append(w, [.30, .22, .22] if d < 4 else [.12, .04, .05])
        if sc.seated_view >= 0:
            kinds, w = ["away", "look", "window", "idle"], np.array([.35, .35, .15, .15])
        k = str(rng.choice(kinds, p=w / w.sum()))
        people = [p for p in sc.people if 1.0 < math.hypot(p.x - b.x, p.z - b.z) < 7]
        if k in ("away", "look") and not people:
            k = "walk" if sc.seated_view < 0 else "window"
        add = lambda *a: self.todo.append((k, *a))
        if k == "walk":
            gx = self.u(-W.END_X, W.END_X)
            go = lambda: (gx - b.x, -b.z * 1.5) if abs(gx - b.x) > .15 else None
            face = 0.0 if gx > b.x else math.pi
            off = self.u(-.25, .25)
            add(min(8.0, abs(gx - b.x) / WALK + .3), face + off, self.u(-.12, .05), go)
        elif k == "look":
            p = people[int(rng.integers(len(people)))]
            add(self.u(1, 3), at(p), tilt(p), None)
        elif k == "away":                                                # look, turn away for 0.5 to 6 s, look back
            p = people[int(rng.integers(len(people)))]
            y, t = self._yaw_to(p.x, p.z), tilt(p)
            away = y + float(rng.choice([-1, 1])) * self.u(1.9, math.pi)
            add(self.u(.8, 1.8), y, t, None)
            stroll = (lambda s: (lambda: (s, 0)))(float(rng.choice([-1, 1]))) if rng.random() < .25 and sc.seated_view < 0 else None
            add(self.u(.5, 6.0), away, self.u(-.15, .1), stroll)
            add(self.u(1.2, 2.5), at(p), t, None)
        elif k == "window":
            s = float(rng.choice([-1, 1]))
            add(self.u(1, 3.5), s * math.pi / 2 + self.u(-.4, .4), self.u(-.15, .05), None)
        elif k == "idle":
            add(self.u(.5, 2.5), b.yaw, b.pitch, None)
        elif k == "spin":
            s, y0 = float(rng.choice([-1, 1])), b.yaw
            for i in range(1, 5):
                add(self.u(.25, .5), y0 + s * i * math.pi / 2, 0.0, None)
        elif k == "push":                                                # walk into a bench or a wall
            s = float(rng.choice([-1, 1]))
            add(self.u(.8, 2.0), s * math.pi / 2 + self.u(-.7, .7), self.u(-.3, 0), lambda: (0, s))
        elif k == "side":
            s = float(rng.choice([-1, 1]))
            add(self.u(1, 3), (0.0 if math.cos(b.yaw) > 0 else math.pi) + self.u(-1.3, 1.3), 0.0, lambda: (s, -b.z))
        elif k == "stare":
            near = (lambda: (m.x - b.x, -b.z) if abs(m.x - b.x) > 1.3 else None) if rng.random() < .5 else None
            add(self.u(1.5, 5), at(m), tilt(m), near)
        elif k == "back":
            add(self.u(1.5, 4), at(m), tilt(m), lambda: (b.x - m.x, -b.z))
        elif k == "pass":                                                # past him at arm's length
            s = 1.0 if m.x > b.x else -1.0
            gx = max(-W.END_X, min(W.END_X, m.x + s * 1.8))
            z = -math.copysign(.26, m.z)
            add(min(9.0, abs(gx - b.x) / WALK + .8), 0.0 if s > 0 else math.pi, -.05,
                lambda: (gx - b.x, (z - b.z) * 3) if abs(gx - b.x) > .1 else None)
            if rng.random() < .5:
                add(self.u(1, 2.5), at(m), tilt(m), None)

    def act(self, sc):
        """-> fwd, right, turn, look for this tick"""
        if not self.todo:
            self._plan(sc)
        name, left, yaw, pitch, walk = self.todo[0]
        self.name = name
        self.todo[0] = (name, left - 1 / TICKS, yaw, pitch, walk)
        if left - 1 / TICKS <= 0:
            self.todo.pop(0)
        b = self.b
        want = yaw() if callable(yaw) else yaw
        rate = lambda e: math.copysign(min(abs(e) * self.speed, 5.5), e) / TICKS
        self.nx += (float(self.rng.normal()) * self.shake - self.nx) * .3
        self.ny += (float(self.rng.normal()) * self.shake * .6 - self.ny) * .3
        turn, look = rate(W.wrap(want - b.yaw)) + self.nx, rate(pitch - b.pitch) + self.ny
        f = r = 0
        g = walk() if walk else None
        if g:
            n = math.hypot(*g) + 1e-6
            c, s = math.cos(b.yaw), math.sin(b.yaw)
            a, q = (c * g[0] + s * g[1]) / n, (-s * g[0] + c * g[1]) / n
            f, r = int(abs(a) > .38) * (1 if a > 0 else -1), int(abs(q) > .38) * (1 if q > 0 else -1)
        return f, r, turn, look


def start(rng, scene_rng=None):
    """A body somewhere it can stand."""
    return Body(float(rng.uniform(-8, 8)), 0.0, float(rng.choice([0.0, math.pi])) + float(rng.uniform(-.6, .6)))
