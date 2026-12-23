"""The scripted player of the recorded rides.

It walks, looks about, looks away and back, watches the man, backs off and bumps into things. It
only presses keys and moves the mouse; `Body` decides what those do. It runs at 30 ticks a
second, so that footage can be drawn at 15 or 10 frames a second from the same run.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from . import world

TICKS = 30  # a second
TICK = 1 / TICKS  # seconds
WALK, BACK, SIDE = 1.10, 0.60, 0.70  # metres a second: walking is slow on purpose
MAX_TURN = 6.0  # radians a second
MAX_PITCH = 0.6
EASE = 0.30  # how much of the way to the wanted speed the body gets in one tick


def clamp(value, limit):
    return max(-limit, min(limit, value))


class Body:
    """The player. `step` applies keys and mouse and returns the movement that really happened."""

    def __init__(self, x, z=0.0, yaw=0.0):
        self.x, self.z = x, z
        self.yaw, self.pitch = yaw, 0.0
        self.vx = self.vz = 0.0

    def step(self, scene, forward, right, turn, look, frozen=False):
        """One tick. forward, right: -1, 0 or 1. turn, look: radians. frozen: the feet stay put.
        -> metres moved forward and to the right, radians turned and tilted"""
        old_yaw, old_pitch, old_x, old_z = self.yaw, self.pitch, self.x, self.z
        most = MAX_TURN * TICK
        self.yaw += clamp(turn, most)
        self.pitch = clamp(self.pitch + clamp(look, most), MAX_PITCH)
        cos, sin = math.cos(self.yaw), math.sin(self.yaw)

        ahead, aside = self._wanted_speed(forward, right)
        want_x, want_z = cos * ahead - sin * aside, sin * ahead + cos * aside
        if frozen:
            want_x = want_z = 0.0
        self.vx += (want_x - self.vx) * EASE
        self.vz += (want_z - self.vz) * EASE
        if scene.seated_view < 0:
            self._move(scene)

        dx, dz = self.x - old_x, self.z - old_z
        moved = cos * dx + sin * dz, -sin * dx + cos * dz
        return *moved, self.yaw - old_yaw, self.pitch - old_pitch

    @staticmethod
    def _wanted_speed(forward, right):
        """Metres a second ahead and to the side. Diagonally is no faster than straight."""
        ahead, aside = forward * (WALK if forward > 0 else BACK), right * SIDE
        speed = math.hypot(ahead, aside)
        if speed > WALK:
            ahead, aside = ahead * WALK / speed, aside * WALK / speed
        return ahead, aside

    def _move(self, scene):
        """Goes on for one tick at the present speed, sliding along whatever is in the way."""
        x, z = self.x + self.vx * TICK, self.z + self.vz * TICK
        if not world.blocked(scene, x, z):
            self.x, self.z = x, z
        elif not world.blocked(scene, x, self.z):
            self.x, self.vz = x, 0.0
        elif not world.blocked(scene, self.x, z):
            self.z, self.vx = z, 0.0
        else:
            self.vx = self.vz = 0.0


@dataclass
class Action:
    """Something the scripted player does for a while."""

    name: str
    seconds: float  # how long it still takes
    yaw: float | Callable  # where to look: an angle, or a function that gives it
    pitch: float
    walk: Callable | None = None  # gives the direction to walk in, (dx, dz), or None to stand still


# How often each kind of action is chosen, before the shares are scaled to add up to 1
USUAL = {
    "walk": 0.30,
    "away": 0.25,
    "look": 0.15,
    "window": 0.08,
    "idle": 0.05,
    "spin": 0.04,
    "push": 0.05,
    "side": 0.08,
}
MAN_CLOSE = {"stare": 0.30, "back": 0.22, "pass": 0.22}
MAN_FAR = {"stare": 0.12, "back": 0.04, "pass": 0.05}
SEATED = {"away": 0.35, "look": 0.35, "window": 0.15, "idle": 0.15}


class Driver:
    def __init__(self, rng, body):
        self.rng, self.body = rng, body
        self.todo = []  # the Actions to come
        self.name = "idle"  # what it is doing now
        self.quickness = rng.uniform(3.0, 9.0)  # how sharply this player turns
        self.shake = rng.uniform(0.0, 0.010)
        self.shake_x = self.shake_y = 0.0

    # ---- choosing what to do next

    def _uniform(self, low, high):
        return float(self.rng.uniform(low, high))

    def _side(self):
        return float(self.rng.choice([-1, 1]))

    def _pick(self, people):
        return people[int(self.rng.integers(len(people)))]

    def _distance(self, person):
        return math.hypot(person.x - self.body.x, person.z - self.body.z)

    def _yaw_to(self, person):
        return math.atan2(person.z - self.body.z, person.x - self.body.x)

    def _pitch_to(self, person):
        head = 1.4 if person.standing else 1.1
        return math.atan2(head - 1.55, max(0.6, self._distance(person)))

    def _add(self, seconds, yaw, pitch, walk=None):
        self.todo.append(Action(self.name, seconds, yaw, pitch, walk))

    def _plan(self, scene):
        """Chooses something to do and adds its Actions."""
        man = scene.man()
        if scene.seated_view >= 0:
            shares = SEATED
        elif man:
            shares = USUAL | (MAN_CLOSE if self._distance(man) < 4 else MAN_FAR)
        else:
            shares = USUAL
        weights = np.array(list(shares.values()))
        self.name = str(self.rng.choice(list(shares), p=weights / weights.sum()))

        people = [person for person in scene.people if 1.0 < self._distance(person) < 7]
        if self.name in ("away", "look") and not people:
            self.name = "walk" if scene.seated_view < 0 else "window"
        match self.name:
            case "walk":
                self._walk()
            case "look":
                self._look(self._pick(people))
            case "away":
                self._look_away_and_back(self._pick(people), may_walk=scene.seated_view < 0)
            case "window":
                self._look_out()
            case "idle":
                self._idle()
            case "spin":
                self._spin()
            case "push":
                self._push()
            case "side":
                self._sidestep()
            case "stare":
                self._stare(man)
            case "back":
                self._back_off(man)
            case "pass":
                self._walk_past(man)

    def _walk(self):
        """Along the aisle to a random place."""
        body = self.body
        goal = self._uniform(-world.END_X, world.END_X)

        def walk():
            return (goal - body.x, -body.z * 1.5) if abs(goal - body.x) > 0.15 else None

        seconds = min(8.0, abs(goal - body.x) / WALK + 0.3)
        yaw = (0.0 if goal > body.x else math.pi) + self._uniform(-0.25, 0.25)
        self._add(seconds, yaw, self._uniform(-0.12, 0.05), walk)

    def _look(self, person):
        self._add(self._uniform(1, 3), lambda: self._yaw_to(person), self._pitch_to(person))

    def _look_away_and_back(self, person, may_walk):
        """Looks at someone, turns away for 0.5 to 6 seconds, at times walking, and looks back."""
        yaw, pitch = self._yaw_to(person), self._pitch_to(person)
        away = yaw + self._side() * self._uniform(1.9, math.pi)
        self._add(self._uniform(0.8, 1.8), yaw, pitch)
        strolls = self.rng.random() < 0.25 and may_walk
        side = self._side() if strolls else 0
        walk = (lambda: (side, 0)) if strolls else None
        self._add(self._uniform(0.5, 6.0), away, self._uniform(-0.15, 0.1), walk)
        self._add(self._uniform(1.2, 2.5), lambda: self._yaw_to(person), pitch)

    def _look_out(self):
        side = self._side()
        seconds = self._uniform(1, 3.5)
        yaw = side * math.pi / 2 + self._uniform(-0.4, 0.4)
        self._add(seconds, yaw, self._uniform(-0.15, 0.05))

    def _idle(self):
        self._add(self._uniform(0.5, 2.5), self.body.yaw, self.body.pitch)

    def _spin(self):
        """Once around, a quarter turn at a time."""
        side, yaw = self._side(), self.body.yaw
        for quarter in range(1, 5):
            self._add(self._uniform(0.25, 0.5), yaw + side * quarter * math.pi / 2, 0.0)

    def _push(self):
        """Walks into a bench or a wall."""
        side = self._side()
        seconds = self._uniform(0.8, 2.0)
        yaw = side * math.pi / 2 + self._uniform(-0.7, 0.7)
        self._add(seconds, yaw, self._uniform(-0.3, 0), lambda: (0, side))

    def _sidestep(self):
        """Along the aisle, looking anywhere but straight ahead."""
        body, side = self.body, self._side()
        seconds = self._uniform(1, 3)
        yaw = (0.0 if math.cos(body.yaw) > 0 else math.pi) + self._uniform(-1.3, 1.3)
        self._add(seconds, yaw, 0.0, lambda: (side, -body.z))

    def _stare(self, man):
        """Watches him, and half the time walks up to him."""
        body = self.body

        def walk():
            return (man.x - body.x, -body.z) if abs(man.x - body.x) > 1.3 else None

        walks = self.rng.random() < 0.5
        seconds = self._uniform(1.5, 5)
        yaw, pitch = lambda: self._yaw_to(man), self._pitch_to(man)
        self._add(seconds, yaw, pitch, walk if walks else None)

    def _back_off(self, man):
        body = self.body

        def walk():
            return body.x - man.x, -body.z

        self._add(self._uniform(1.5, 4), lambda: self._yaw_to(man), self._pitch_to(man), walk)

    def _walk_past(self, man):
        """Past him at arm's length, and half the time a look back."""
        body = self.body
        ahead = 1.0 if man.x > body.x else -1.0
        goal = clamp(man.x + ahead * 1.8, world.END_X)
        z = -math.copysign(0.26, man.z)

        def walk():
            return (goal - body.x, (z - body.z) * 3) if abs(goal - body.x) > 0.1 else None

        seconds = min(9.0, abs(goal - body.x) / WALK + 0.8)
        self._add(seconds, 0.0 if ahead > 0 else math.pi, -0.05, walk)
        if self.rng.random() < 0.5:
            self._add(self._uniform(1, 2.5), lambda: self._yaw_to(man), self._pitch_to(man))

    # ---- doing it

    def act(self, scene):
        """-> forward, right, turn and look for this tick, as Body.step takes them"""
        if not self.todo:
            self._plan(scene)
        action = self.todo[0]
        self.name = action.name
        action.seconds -= TICK
        if action.seconds <= 0:
            self.todo.pop(0)

        yaw = action.yaw() if callable(action.yaw) else action.yaw
        self.shake_x += (float(self.rng.normal()) * self.shake - self.shake_x) * 0.3
        self.shake_y += (float(self.rng.normal()) * self.shake * 0.6 - self.shake_y) * 0.3
        turn = self._towards(world.wrap(yaw - self.body.yaw)) + self.shake_x
        look = self._towards(action.pitch - self.body.pitch) + self.shake_y
        direction = action.walk() if action.walk else None
        forward, right = self._keys(*direction) if direction else (0, 0)
        return forward, right, turn, look

    def _towards(self, angle):
        """How far to turn in one tick when `angle` is still to go."""
        return math.copysign(min(abs(angle) * self.quickness, 5.5), angle) / TICKS

    def _keys(self, dx, dz):
        """The keys that come nearest to walking in this direction."""

        def key(share):
            if abs(share) <= 0.38:
                return 0
            return 1 if share > 0 else -1

        length = math.hypot(dx, dz) + 1e-6
        cos, sin = math.cos(self.body.yaw), math.sin(self.body.yaw)
        return key((cos * dx + sin * dz) / length), key((-sin * dx + cos * dz) / length)


def start(rng):
    """A body somewhere it can stand."""
    x = float(rng.uniform(-8, 8))
    yaw = float(rng.choice([0.0, math.pi])) + float(rng.uniform(-0.6, 0.6))
    return Body(x, 0.0, yaw)
