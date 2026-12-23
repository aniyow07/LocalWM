"""Decides from the state of the game what is heard, and how loud in each ear.

The network has no part in it. The rain, the train, the fans and the lamps are always there. Water
drips from the man, which comes from where he is. The strings rise as he comes nearer. Metal groans
somewhere in the train. Often, not always, a swell runs into the moment the lights fail. In the dark
the train goes far away, so that there is room for a knock and for his breath. If he is close when
the lamps catch, the strings hit. The sounds themselves are made in synth.py.

To listen to 45 seconds of everything without the game:

  python -m lastlocal.sound OUT.wav
"""

import math
import sys
import wave

import numpy as np

from . import synth
from .coach import FPS, Coach

STEP = 0.62  # metres for each footstep
LOUDNESS = {
    "rain": 0.12,
    "train": 0.14,
    "fans": 0.05,
    "lamps": 0.03,
    "drone": 0.24,
    "strings": 0.50,
}
CLOSE, FAR = 1.2, 7.0  # metres from him: most afraid, not afraid


def heard(coach, x, z):
    """How loud something at x, z is in the left and in the right ear."""
    body = coach.body
    dx, dz = x - body.x, z - body.z
    distance = math.hypot(dx, dz)
    right = (-math.sin(body.yaw) * dx + math.cos(body.yaw) * dz) / max(distance, 0.3)
    near = 1 / (1 + (distance / 1.6) ** 2)
    return (
        near * math.sqrt((1 - 0.8 * right) / 2) * 1.4,
        near * math.sqrt((1 + 0.8 * right) / 2) * 1.4,
    )


class Director:
    """Call `picture` once for each picture. It says how loud each loop is and what starts now."""

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.starts = []  # what starts in this picture: (sound, left, right)

        self.lamps = "rising"  # on, failing, black, rising
        self.dark_for = 0.0  # seconds since they began to fail
        self.will_swell = True  # whether the next failure is announced
        self.will_knock = False  # whether something knocks in this darkness

        # These follow the game slowly.
        self.pace = 1.0  # of the train
        self.quiet = 0.0  # 1: everything but him has fallen silent
        self.fans = 1.0  # how fast they turn
        self.fear = 0.0  # 1: he is close
        self.hush = 0.0  # 1: the lights are out

        self.walked = 0.0  # metres since the last footstep
        # seconds until the next one of each
        self.next_drip = 1.0
        self.next_heartbeat = 0.0
        self.next_breath = 1.0
        self.next_groan = float(self.rng.uniform(4, 9))
        self.next_step_of_his = 0.0

    def picture(self, coach, moved, seconds):
        """moved: what coach.step returned. seconds: since the last picture
        -> {loop: loudness}, [(single sound, left, right)]"""
        self.starts = []
        light, mood, man = coach.light(), coach.mood(), coach.scene.man()
        if man:
            distance = math.hypot(man.x - coach.body.x, man.z - coach.body.z)
            his_ears = heard(coach, man.x, man.z)
        else:
            distance, his_ears = 99.0, (0.0, 0.0)
        near = max(0.0, min(1.0, (FAR - distance) / (FAR - CLOSE)))

        self._announce(coach.fails_at - coach.phase, mood)
        self._follow_the_lamps(light, near, mood, seconds)
        self._follow_the_game(light, near, mood, coach.fan_power(), seconds)
        self._footsteps(moved)
        self._drip(coach, mood, seconds)
        self._breathe(coach, mood, distance, his_ears, seconds)
        self._his_footsteps(mood, his_ears, seconds)
        self._heartbeat(seconds)
        self._groan(seconds)
        return self._loops(light, coach.fan_power()), self.starts

    def _start(self, sound, left, right=None):
        self.starts.append((sound, left, left if right is None else right))

    def _announce(self, left, mood):
        """left: seconds until the lights fail"""
        may_swell = self.will_swell and self.lamps == "on" and mood.cut == "hard"
        if may_swell and 0 < left <= synth.RISE:
            self.will_swell = False
            if left > synth.RISE - 0.3:  # or else it is too late, and would not end with the light
                self._start("swell", 0.4)

    def _follow_the_lamps(self, light, near, mood, seconds):
        if self.lamps == "on" and light < 1:
            self.lamps, self.dark_for = "failing", 0.0
            self.will_knock = mood.cut == "hard" and self.rng.random() < 0.5
            if mood.cut == "hard":
                self._start("fail", 0.3)
                self._start("boom", 0.5)
            elif mood.cut == "soft":
                self._start("fail", 0.15)
        elif self.lamps in ("failing", "black"):
            self.dark_for += seconds
            if light == 0:
                self.lamps = "black"
            if self.lamps == "black" and light > 0:
                self._catch(near, mood)
            elif self.will_knock and self.dark_for > 0.75:
                self.will_knock = False
                left = float(self.rng.uniform(0.25, 0.6))
                self._start("knock", left, 0.85 - left)
        elif light == 1:
            self.lamps = "on"

    def _catch(self, near, mood):
        """The lamps come back."""
        self.lamps = "rising"
        self.will_swell = self.rng.random() < 0.65
        if mood.cut != "none":
            self._start("back", 0.35 if mood.cut == "hard" else 0.15)
        if near > 0.6 and mood.cut == "hard":
            self._start("sting", 0.75)
            self.fear = 1.0

    def _follow_the_game(self, light, near, mood, fan_power, seconds):
        self.pace += (mood.speed - self.pace) * min(1, seconds * 1.2)
        self.quiet += (mood.quiet - self.quiet) * min(1, seconds * 1.5)
        # the fans run down in the dark, and up again
        self.fans += (light * fan_power - self.fans) * min(1, seconds * 3)
        # fear comes quickly and goes slowly
        self.fear += (near - self.fear) * min(1, seconds * (1.2 if near > self.fear else 0.35))
        dark = light < 0.5
        self.hush += (dark - self.hush) * min(1, seconds * (9 if dark else 1.5))

    def _footsteps(self, moved):
        self.walked += math.hypot(moved[0], moved[1])
        if self.walked >= STEP:
            self.walked -= STEP
            self._start("step", float(self.rng.uniform(0.14, 0.22)))

    def _drip(self, coach, mood, seconds):
        self.next_drip -= seconds
        if mood.drip and self.next_drip <= 0:
            self.next_drip = float(self.rng.uniform(*mood.pause))
            left, right = heard(coach, *mood.drip)
            self._start("drip", min(1.0, 0.5 * left), min(1.0, 0.5 * right))

    def _breathe(self, coach, mood, distance, his_ears, seconds):
        self.next_breath -= seconds
        if mood.breath:
            left, right = heard(coach, *mood.breath)
        elif distance < 3.5:
            left, right = his_ears
        else:
            return
        if self.next_breath <= 0:
            self.next_breath = float(self.rng.uniform(3.2, 5.0))
            self._start("breath", min(1.0, 0.6 * left), min(1.0, 0.6 * right))

    def _his_footsteps(self, mood, his_ears, seconds):
        """In the dark, from where he was to where he will be."""
        self.next_step_of_his -= seconds
        if mood.walks and self.next_step_of_his <= 0:
            self.next_step_of_his = 0.3
            left, right = his_ears
            self._start("step", min(1.0, 0.25 + 0.8 * left), min(1.0, 0.25 + 0.8 * right))

    def _heartbeat(self, seconds):
        self.next_heartbeat -= seconds
        if self.next_heartbeat <= 0 and self.fear > 0.4:
            self.next_heartbeat = 1.15 - 0.5 * self.fear
            self._start("heart", 0.38 * self.fear * (1 - 0.6 * self.hush))

    def _groan(self, seconds):
        self.next_groan -= seconds
        if self.next_groan <= 0:
            self.next_groan = float(self.rng.uniform(9, 22))
            left = float(self.rng.uniform(0.05, 0.35))
            self._start("groan", left, 0.4 - left)

    def _loops(self, light, fan_power):
        """How loud each loop is now."""
        audible = 1 - self.quiet
        outside = (1 - 0.75 * self.hush) * audible
        drone = LOUDNESS["drone"] * (0.16 + 0.84 * self.fear) * (1 - 0.5 * self.hush)
        return {
            "rain": LOUDNESS["rain"] * outside,
            "train": LOUDNESS["train"] * outside * self.pace,
            "fans": LOUDNESS["fans"] * self.fans * audible,
            "lamps": LOUDNESS["lamps"] * light * (0.2 + 0.8 * fan_power) * audible,
            "drone": drone * audible,
            "strings": LOUDNESS["strings"] * self.fear**2 * (1 - self.hush) * audible,
        }


def listen(path, seconds=45, seed=3):
    """Mixes a walk through the coach into a WAV file."""
    coach, director, rng = Coach(seed), Director(1), np.random.default_rng(1)
    coach.fails_at = 9.0
    loops, single = synth.load()
    # with room for the sounds that end later
    track = np.zeros(((seconds + 6) * synth.RATE, 2))
    samples = synth.RATE // FPS  # for each picture
    for i in range(seconds * FPS):
        forward = 1 if i % 150 < 100 else 0
        moved = coach.step(forward, 0, 0.02 * math.sin(i / 20), 0)
        volumes, starts = director.picture(coach, moved, 1 / FPS)
        start = i * samples
        now = np.arange(start, start + samples)
        for name, volume in volumes.items():
            track[now] += loops[name][now % len(loops[name])] * volume
        for name, left, right in starts:
            sound = single[name][int(rng.integers(len(single[name])))]
            track[start : start + len(sound)] += sound * np.array([left, right])
    track = np.clip(track[: seconds * synth.RATE], -32767, 32767).astype(np.int16)
    with wave.open(path, "wb") as file:
        file.setnchannels(2)
        file.setsampwidth(2)
        file.setframerate(synth.RATE)
        file.writeframes(track.tobytes())


if __name__ == "__main__":
    listen(sys.argv[1])
