"""The state of the game while you play: one coach, the player in it, and the lights.

Nothing here draws. `Coach` has no rules: the lights fail now and then, and things change in the
dark. `game.Round` adds the rules.
"""

import math
from dataclasses import dataclass

import numpy as np

from . import driver, render, world

FPS = 15
FADE, DARK = 0.35, 1.3  # seconds for the lights to go or to come back, and of darkness in between
LIT = (8.0, 12.0)  # seconds between two failures

# How the head moves. The footage hardly ever looks further up or down than this.
MAX_TURN, MAX_TILT = 3.0, 0.75  # radians a second
EASE = 0.33  # how much of the way it goes in each picture
UP, DOWN = 0.09, -0.32  # radians


def clamp(value, low, high):
    return max(low, min(high, value))


class Head:
    """The mouse says where to look and the head follows, as smoothly as in the footage the network
    learned from. It has never seen the jerks of raw mouse movement."""

    def __init__(self):
        self.yaw = self.pitch = 0.0  # how far there is still to go

    def follow(self, turn, look, pitch):
        """turn, look: radians the mouse asks for in this picture. pitch: the tilt of the head now.
        -> radians to turn and to tilt"""
        most_turn, most_tilt = MAX_TURN / FPS, MAX_TILT / FPS
        far = most_turn / EASE * 1.5  # a wild swipe must not keep turning for seconds
        self.yaw = clamp(self.yaw + turn, -far, far)
        self.pitch = clamp(self.pitch + look, DOWN - pitch, UP - pitch)
        turned = clamp(self.yaw * EASE, -most_turn, most_turn)
        tilted = clamp(self.pitch * EASE, -most_tilt, most_tilt)
        self.yaw -= turned
        self.pitch -= tilted
        return turned, tilted


@dataclass
class Mood:
    """What the sounds need to know, besides the light and where everybody is."""

    cut: str = "hard"  # how the lights fail: hard, soft (a blink) or none
    speed: float = 1.0  # of the train
    quiet: float = 0.0  # 1: everything but him falls silent
    drip: tuple | None = None  # where water drips
    pause: tuple = (0.7, 1.9)  # seconds between two drops
    breath: tuple | None = None  # where a breath comes from that is not his
    walks: bool = False  # he walks just now


class Coach:
    def __init__(self, seed, mix="ordinary"):
        self.rng = np.random.default_rng(seed)
        self.body = driver.Body(float(self.rng.uniform(-world.END_X + 0.5, world.END_X - 0.5)))
        self.eye = render.EYE
        self.scene = world.new_scene(self.rng, self.body.x, mix, man=True)
        self.fan = 0.0  # the angle of the fans
        self.time = float(self.rng.uniform(0, 500))  # seconds, for all that moves by itself
        world.step_aside(self.scene, self.body, 3)

        # The lights fail when `phase` reaches `fails_at`. Once they are back it is 0 again.
        self.phase, self.fails_at = 0.0, self.rng.uniform(*LIT)
        self.fade, self.dark = FADE, DARK
        self.cuts = 0  # how often the coach has changed

        self.changed = True  # whether this picture is the first of a changed coach
        self.unseen = True  # whether the next one is

    # ---- the lights

    def fail(self):
        """The lights fail now."""
        self.phase = max(self.phase, self.fails_at)

    def light(self):
        """1 lit, 0 dark"""
        failing = self.phase - self.fails_at
        if failing < 0:
            return 1.0
        if failing < self.fade + self.dark / 2:
            level = 1 - failing / self.fade
        else:
            level = (failing - self.fade - self.dark) / self.fade
        return max(0.0, min(1.0, level))

    def glow(self):
        """How bright the lit picture is shown, on top of `light`."""
        return 1.0

    def fan_power(self):
        """How fast the fans turn, 1 as usual."""
        return 1.0

    def lit_again(self):
        """The lights are fully back: when do they fail next?"""
        self.phase, self.fails_at = 0.0, self.rng.uniform(*LIT)

    # ---- time

    def change(self):
        """The middle of the dark. -> the coach as it will be when the lights return"""
        return world.after_dark(self.rng, self.scene, self.body.x)

    def step(self, forward, right, turn, look):
        """One picture's worth of time. turn, look: radians.
        -> what really moved, as the network is told"""
        self.changed, self.unseen = self.unseen, False
        ticks = driver.TICKS // FPS
        before, moved = self.phase, np.zeros(4)
        for _ in range(ticks):
            frozen = self.light() == 0
            moved += self._tick(forward, right, turn / ticks, look / ticks, frozen)
            self.phase += 1 / driver.TICKS

        middle_of_the_dark = self.fails_at + self.fade + self.dark / 2
        if before < middle_of_the_dark <= self.phase:
            self.scene = self.change()
            world.step_aside(self.scene, self.body, 3)
            self.body.vx = self.body.vz = 0.0
            self.changed = True
            self.cuts += 1
        if self.phase >= self.fails_at + 2 * self.fade + self.dark:
            self.lit_again()
        return moved

    def _tick(self, forward, right, turn, look, frozen):
        moved = self.body.step(self.scene, forward, right, turn, look, frozen)
        self.fan += self.scene.fan_speed * self.fan_power() / driver.TICKS
        self.time += 1 / driver.TICKS
        return moved

    # ---- what others ask

    def mood(self):
        man = self.scene.man()
        return Mood(drip=(man.x, man.z) if man else None)

    def ready(self):
        """After the end: may a key start again, and does it start by itself?"""
        return False, False

    def display(self):
        """What the station display says, or None."""

    def whisper(self):
        """-> words close to your ear and what they mean, or None"""

    def pose(self):
        """Where the picture is seen from."""
        body = self.body
        return np.array((body.x, body.z, body.yaw, body.pitch, self.eye), "f4")

    def told(self, moved):
        """The network's inputs for this picture: the signals (movement, fans, doors), and where he
        is."""
        fan = self.fan * 3  # the three blades look alike
        signals = np.array((*moved, math.sin(fan), math.cos(fan), *self.scene.doors), "f4")
        return signals, render.threat_map(self.scene, *self.pose())
