"""The sounds of the coach, made from noise and sine waves by this file, so there is nothing to download or license.

Loops: rain on the roof, the train on its rails, the fans, the hum of the lamps. Single sounds: footsteps, the lights failing
and coming back, and water dripping from the man, which comes from where he is. The game state decides what is heard; the
network has no part in it.

  python -m lastlocal.sound OUT.wav         # half a minute of everything, to listen to without the game
"""
import math

import numpy as np

RATE = 44100
STEP = 0.62                         # metres for each footstep
LOUD = {"rain": .45, "train": .52, "fans": .20, "lamps": .08}


def _noise(rng, seconds, gain):
    """Stereo noise that repeats without a seam. gain: frequencies in Hz -> loudness."""
    n = int(seconds * RATE)
    f = np.fft.rfftfreq(n, 1 / RATE)
    s = (rng.normal(size=(2, len(f))) + 1j * rng.normal(size=(2, len(f)))) * gain(np.maximum(f, 1))
    s[:, 0] = 0
    x = np.fft.irfft(s, n).T
    return x / np.abs(x).max()


def _band(lo, hi, fall=1.0):
    """Loudness that is highest at lo and falls towards hi."""
    return lambda f: (f / lo) ** 2 / (1 + (f / lo) ** (2 + fall)) / (1 + (f / hi) ** 4)


def _add(x, at, y):
    """Mixes y into the loop x from second `at`, going round its end."""
    i = (int(at * RATE) + np.arange(len(y))) % len(x)
    x[i] += y if y.ndim == 2 else y[:, None]


def _t(seconds):
    return np.arange(int(seconds * RATE)) / RATE


def _hit(rng, seconds, tone, decay, noise, lo, hi):
    """A knock: a falling low tone and a burst of noise."""
    t = _t(seconds)
    x = np.sin(2 * np.pi * tone * (t + .012 * (1 - np.exp(-t / .02)))) * np.exp(-t / decay)
    return (x + noise * _noise(rng, seconds, _band(lo, hi))[:, 0] * np.exp(-t / (decay * .5))) * np.minimum(1, t / .002)


def rain(rng, seconds=8.0):
    x = .55 * _noise(rng, seconds, _band(900, 7000, 1.2)) + .45 * _noise(rng, seconds, _band(220, 900, 1.5))
    gust = _noise(rng, seconds, lambda f: f < 1.2)                      # heavier and lighter, slowly
    x *= 1 + .25 * gust
    for _ in range(int(seconds * 45)):                                  # single drops on the metal roof
        t = _t(.03)
        d = np.sin(2 * np.pi * rng.uniform(700, 2600) * t) * np.exp(-t / rng.uniform(.002, .007)) * rng.uniform(.03, .22)
        side = rng.uniform(.2, 1)
        _add(x, rng.uniform(0, seconds), d[:, None] * np.array([side, 1.2 - side]))
    return x


def train(rng, beat=1.3, beats=6):
    seconds = beat * beats
    x = .50 * _noise(rng, seconds, _band(45, 160, 2)) + .06 * _noise(rng, seconds, _band(350, 1500, 1.5))
    for b in range(beats):                                              # a rail joint under two pairs of wheels
        for at, loud in ((0, 1.0), (.13, .85), (.52, .5), (.65, .42)):
            _add(x, b * beat + at + rng.uniform(-.006, .006), loud * .55 * _hit(rng, .30, 62 + rng.uniform(-4, 4), .055, .6, 300, 1500))
    return x


def fans(rng, seconds=6.0):
    t = _t(seconds)
    air = _noise(rng, seconds, _band(180, 700, 1.5)) * (1 + .5 * np.sin(2 * np.pi * 2 * t))[:, None]
    hum = sum(a * np.sin(2 * np.pi * f * t) for f, a in ((50, .5), (100, .3), (150, .12)))
    tick = sum(np.exp(-((t - k * .5) % seconds) / .004) * .15 for k in range(int(seconds * 2)))      # a dry bearing
    return .6 * air + .35 * hum[:, None] + (tick * np.sin(2 * np.pi * 1900 * t))[:, None]


def lamps(rng, seconds=2.0):
    t = _t(seconds)                                                     # mains in Mumbai: 50 Hz, so the hum is at 100
    return np.repeat(sum(a * np.sin(2 * np.pi * f * t + f) for f, a in ((100, .6), (200, .35), (300, .3), (500, .15), (700, .08)))[:, None], 2, 1)


def fail(rng):
    """A buzz that breaks up, then the relay drops out."""
    t = _t(.9)
    on = (np.sin(2 * np.pi * 11 * t + 3 * np.sin(2 * np.pi * 3 * t)) > -.2) * (t < .32)
    x = .35 * np.sign(np.sin(2 * np.pi * 100 * t)) * np.convolve(on, np.ones(60) / 60, "same")
    k = _hit(rng, .5, 85, .07, .9, 500, 3000)
    x[int(.33 * RATE):int(.33 * RATE) + len(k)] += k
    return x


def back(rng):
    """The starters click, then the lamps catch."""
    x = np.zeros(int(.8 * RATE))
    for at, loud in ((.0, .35), (.09, .25), (.21, .5)):
        k = _hit(rng, .12, 420, .010, 1.0, 1500, 6000) * loud
        i = int(at * RATE); x[i:i + len(k)] += k
    t = _t(.8)
    return x + .16 * np.sin(2 * np.pi * 100 * t) * np.exp(-((t - .28) / .12) ** 2)


def step(rng):
    t = _t(.22)
    return .8 * _hit(rng, .22, 78 + rng.uniform(-8, 8), .03, .5, 250, 1400) + .10 * _noise(rng, .22, _band(1800, 5000))[:, 0] * np.exp(-((t - .05) / .03) ** 2)


def drip(rng):
    t, f = _t(.16), rng.uniform(850, 1150)
    return np.sin(2 * np.pi * (f * t + f * 2.2 * t ** 2)) * np.exp(-t / .028) * np.minimum(1, t / .002)


def wave(x, loud=.8):
    """-> int16 stereo, its highest point at `loud`"""
    x = x if x.ndim == 2 else np.repeat(x[:, None], 2, 1)
    return (x / np.abs(x).max() * loud * 32767).astype(np.int16)


def make(seed=7):
    rng = np.random.default_rng(seed)
    loops = {"rain": rain, "train": train, "fans": fans, "lamps": lamps}
    return {k: wave(f(rng)) for k, f in loops.items()}, {
        "fail": [wave(fail(rng))], "back": [wave(back(rng))], "step": [wave(step(rng)) for _ in range(5)], "drip": [wave(drip(rng)) for _ in range(5)]}


def heard(coach, x, z):
    """How loud something at x, z is in the left and in the right ear."""
    b = coach.body
    dx, dz = x - b.x, z - b.z
    far = math.hypot(dx, dz)
    right = (-math.sin(b.yaw) * dx + math.cos(b.yaw) * dz) / max(far, .3)
    near = 1 / (1 + (far / 1.6) ** 2)
    return near * math.sqrt((1 - .8 * right) / 2) * 1.4, near * math.sqrt((1 + .8 * right) / 2) * 1.4


class Director:
    """Decides from the game state what is heard. `picture` once a picture -> loudness of each loop, [(sound, left, right)]"""

    def __init__(self, seed=0):
        self.rng, self.walked, self.wait, self.lit, self.power = np.random.default_rng(seed), 0.0, 1.0, True, 1.0

    def picture(self, coach, moved, seconds):
        light, play = coach.light(), []
        late = coach.phase - coach.lit > .8                             # past the middle of the dark
        if self.lit and light < 1 and not late:
            play.append(("fail", .9, .9)); self.lit = False
        elif not self.lit and light > 0 and late:
            play.append(("back", .55, .55)); self.lit = True
        self.power += (light - self.power) * min(1, seconds * 3)        # the fans run down, and up again
        self.walked += math.hypot(moved[0], moved[1])
        if self.walked >= STEP:
            self.walked -= STEP
            v = float(self.rng.uniform(.22, .32))
            play.append(("step", v, v))
        man = coach.scene.man()
        self.wait -= seconds
        if man and self.wait <= 0:
            self.wait = float(self.rng.uniform(.7, 1.9))
            play.append(("drip", *(min(1.0, .8 * v) for v in heard(coach, man.x, man.z))))
        dark = 1 - light
        return {"rain": LOUD["rain"] * (1 + .25 * dark), "train": LOUD["train"], "fans": LOUD["fans"] * self.power, "lamps": LOUD["lamps"] * light}, play


class Speaker:
    """Plays them through pygame."""

    def __init__(self, pg, seed=0):
        self.director, self.rng, self.on = Director(seed), np.random.default_rng(seed), True
        pg.mixer.init(RATE, -16, 2, 512)
        pg.mixer.set_num_channels(16); pg.mixer.set_reserved(4)
        loops, self.single = make()
        self.single = {k: [pg.sndarray.make_sound(np.ascontiguousarray(x)) for x in v] for k, v in self.single.items()}
        self.loops = {}
        for i, (k, x) in enumerate(loops.items()):
            self.loops[k] = pg.mixer.Channel(i)
            self.loops[k].play(pg.sndarray.make_sound(x), loops=-1, fade_ms=1500)
            self.loops[k].set_volume(0)
        self.pg = pg

    def picture(self, coach, moved, seconds):
        loops, play = self.director.picture(coach, moved, seconds)
        for k, v in loops.items():
            self.loops[k].set_volume(v * self.on)
        for k, left, right in play if self.on else ():
            c = self.pg.mixer.find_channel()
            if c:
                c.play(self.single[k][int(self.rng.integers(len(self.single[k])))])
                c.set_volume(left, right)


def listen(path, seconds=30, fps=15):
    """Mixes a walk through the coach into a WAV file."""
    import wave as W
    from . import play as P
    coach, d, rng = P.Coach(3), Director(1), np.random.default_rng(1)
    loops, single = make()
    out, n = np.zeros((seconds * RATE + RATE, 2)), RATE // fps
    coach.lit = 9.0
    for i in range(seconds * fps):
        moved = coach.step(1 if i % 150 < 100 else 0, 0, .02 * math.sin(i / 20), 0)
        vol, play = d.picture(coach, moved, 1 / fps)
        at = np.arange(i * n, i * n + n)
        for k, v in vol.items():
            out[at] += loops[k][at % len(loops[k])] * v
        for k, l, r in play:
            x = single[k][int(rng.integers(len(single[k])))]
            out[i * n:i * n + len(x)] += x * np.array([l, r])
    out = np.clip(out[:seconds * RATE], -32767, 32767).astype(np.int16)
    with W.open(path, "wb") as f:
        f.setnchannels(2); f.setsampwidth(2); f.setframerate(RATE); f.writeframes(out.tobytes())
    return out


if __name__ == "__main__":
    import sys
    listen(sys.argv[1])
