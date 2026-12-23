"""The sounds of the coach, made from noise and sine waves by this file, so there is nothing to download or license.

Loops: rain on the roof, the train on its rails, the fans, the hum of the lamps. Single sounds: footsteps, the lights failing
and coming back, and water dripping from the man, which comes from where he is. The game state decides what is heard; the
network has no part in it.

The score, on top of that: a low drone that never settles, and bowed strings a quarter tone apart that rise as he comes nearer.
Metal groans somewhere in the train. Often, not always, a swell runs into the moment the lights fail. In the dark the train goes
far away, so that there is room for a knock and for his breath. If he is close when the lamps catch, the strings hit.

  python -m lastlocal.sound OUT.wav         # 45 seconds of everything, to listen to without the game
"""
import hashlib
import math
import os
import zipfile

import numpy as np

RATE = 44100
STEP = 0.62                         # metres for each footstep
LOUD = {"rain": .12, "train": .14, "fans": .05, "lamps": .03, "drone": .24, "strings": .50}
RISE = 2.6                          # seconds the swell takes to reach the failure of the lights
CLOSE, FAR = 1.2, 7.0               # metres from him: most afraid, not afraid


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
    x = .10 * _noise(rng, seconds, _band(700, 2600, 2)) + .45 * _noise(rng, seconds, _band(130, 420, 2))      # little hiss: a bright one is only static
    gust = _noise(rng, seconds, lambda f: f < 1.2)                      # heavier and lighter, slowly
    x *= 1 + .6 * gust
    for _ in range(int(seconds * 60)):                                  # single drops on the metal roof
        t = _t(.03)
        d = np.sin(2 * np.pi * rng.uniform(380, 1700) * t) * np.exp(-t / rng.uniform(.002, .007)) * .5 * rng.random() ** 3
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


def _hall(rng, x, seconds=2.2, wet=.5, dark=2500):
    """Puts a sound into a long metal room."""
    n = len(x) + int(seconds * RATE)
    t = _t(seconds)
    room = _noise(rng, seconds, lambda f: 1 / (1 + (f / dark) ** 2)) * np.exp(-t * 5.5 / seconds)[:, None]
    room /= np.sqrt((room ** 2).sum(0))
    x = x if x.ndim == 2 else np.repeat(x[:, None], 2, 1)
    m = 1 << (n - 1).bit_length()
    far = np.fft.irfft(np.fft.rfft(x, m, 0) * np.fft.rfft(room, m, 0), m, 0)[:n]
    out = np.zeros((n, 2)); out[:len(x)] = x * (1 - wet)
    out += far * wet
    out[-2000:] *= np.linspace(1, 0, 2000)[:, None]
    return out


def drone(rng, seconds=24.0):
    """Every pitch and every swell goes round a whole number of times, so the loop has no seam."""
    t, whole = _t(seconds), lambda f: round(f * seconds) / seconds
    x = np.zeros((len(t), 2))
    for f, loud, slow in ((36.7, .35, 1), (55.0, .25, 2), (73.4, .5, 3), (77.8, .4, 2), (110.0, .42, 5), (116.5, .40, 3), (155.6, .30, 4), (164.8, .26, 7), (233.1, .16, 5), (311.1, .07, 3)):
        for side in (0, 1):                                             # each ear a little out of tune with the other
            a = whole(f * (1 + (.004 if side else -.004) * rng.uniform(.5, 1)))
            swell = .55 + .45 * np.sin(2 * np.pi * slow * t / seconds + rng.uniform(0, 6.28))
            x[:, side] += loud * swell * np.sin(2 * np.pi * a * t + rng.uniform(0, 6.28) + .6 * np.sin(2 * np.pi * whole(.21) * t))
    x = np.tanh(1.1 * x)                                                # overtones, so that small speakers carry it too
    air = _noise(rng, seconds, lambda f: np.exp(-(np.log(f / 420) / .16) ** 2) + .5 * np.exp(-(np.log(f / 890) / .1) ** 2))
    return x + .35 * air * (.5 - .5 * np.cos(2 * np.pi * 2 * t / seconds))[:, None]


def _bowed(rng, t, f, sharp=.75, shake=None):
    """One string player: a buzzing tone whose pitch and pressure are never quite steady."""
    seconds = len(t) / RATE
    wander = _noise(rng, seconds, lambda q: q < 6)[:, 0]
    ph = 2 * np.pi * np.cumsum(f * (1 + .006 * wander)) / RATE if shake is None else 2 * np.pi * f * t + shake
    return sum(np.sin(k * ph) * sharp ** k / k ** .5 for k in range(1, 9))


def strings(rng, seconds=12.0):
    t, whole = _t(seconds), lambda f: round(f * seconds) / seconds
    x = np.zeros((len(t), 2))
    for i, f in enumerate((293.7, 302.3, 311.1, 440.0, 453.0, 622.3, 640.5, 880.6)):
        shake = .5 * np.sin(2 * np.pi * whole(5 + .6 * i) * t + i)
        tremble = .6 + .4 * np.sin(2 * np.pi * whole(8.5 + .5 * i) * t + 2 * i) * np.sin(2 * np.pi * (1 + i % 3) * t / seconds)
        side = .15 + .7 * (i * 3 % 8) / 7
        x += (_bowed(rng, t, whole(f), .68, shake) * tremble / (1 + i * .22))[:, None] * np.array([1 - side, side])
    return x + .5 * _noise(rng, seconds, _band(1500, 5000))


def swell(rng):
    """Runs up to the failure of the lights and stops dead."""
    t = _t(RISE); u = t / RISE
    x = sum(_bowed(rng, t, f * (1 + .5 * u ** 3), .7) for f in (146.8, 155.6, 220.0, 233.1, 329.6)) * .3
    x = x[:, None] + 2.2 * _noise(rng, RISE, _band(500, 5000))
    return x * (u ** 2.6 * np.minimum(1, (RISE - t) / .02))[:, None]


def boom(rng):
    """Under the relay: a fall into the dark."""
    t = _t(1.8)
    ph = 2 * np.pi * np.cumsum(34 + 75 * np.exp(-t / .22)) / RATE
    x = np.tanh(2.2 * np.sin(ph) * np.exp(-t / .55)) * np.minimum(1, t / .004)
    return _hall(rng, x + .35 * _hit(rng, 1.8, 60, .1, 1.0, 200, 1200), 2.4, .45, 900)


def sting(rng):
    """He is right there."""
    t = _t(1.6)
    x = sum(_bowed(rng, t, f * (1 + .035 * np.exp(-t / .05)), .86) for f in (466.2, 493.9, 523.3, 698.5, 740.0, 1108.7, 1174.7))
    x = x / np.abs(x).max() + .5 * _noise(rng, 1.6, _band(1200, 7000))[:, 0] * np.exp(-t / .08) + .9 * _hit(rng, 1.6, 55, .25, .5, 100, 700)
    return _hall(rng, x * np.exp(-t / .5) * np.minimum(1, t / .003), 2.6, .4, 3500)


def groan(rng):
    """The frame of the train, bending."""
    seconds = rng.uniform(1.8, 3.2)
    t = _t(seconds); u = t / seconds
    bend = np.cumsum(1 + rng.uniform(-.22, .22) * u + .05 * _noise(rng, seconds, lambda q: q < 5)[:, 0]) / RATE
    f0 = rng.uniform(95, 190)
    x = sum(np.sin(2 * np.pi * f0 * r * bend + rng.uniform(0, 6)) / (1 + i * .6) for i, r in enumerate((1, 1.47, 2.09, 2.56, 3.39, 4.08, 5.33)))
    grip = np.clip(_noise(rng, seconds, lambda q: (q > 8) * (q < 38))[:, 0] * 2.5 + .45, 0, 1)      # sticks and slips
    return _hall(rng, x * grip * np.sin(np.pi * u) ** 1.3, 2.8, .7, 1600)


def knock(rng):
    """Something hits the wall, slowly, two or three times."""
    x, gap = np.zeros(int(1.6 * RATE)), rng.uniform(.34, .46)
    for i in range(int(rng.integers(2, 4))):
        k = _hit(rng, .3, rng.uniform(105, 125), .05, .7, 250, 1800) * (1 - .15 * i)
        j = int(i * gap * RATE); x[j:j + len(k)] += k
    return _hall(rng, x, 1.8, .4, 2000)


def breath(rng):
    """In, a catch, and out. Air only, no words."""
    x = np.zeros((int(2.5 * RATE), 2))
    for at, seconds, low, loud in ((0, .95, 1150, .7), (1.1, 1.35, 620, 1.0)):
        t = _t(seconds); u = t / seconds
        air = _noise(rng, seconds, lambda f: np.exp(-(np.log(f / low) / .28) ** 2) + .4 * np.exp(-(np.log(f / (low * 2.6)) / .2) ** 2))
        wet = 1 + .7 * np.clip(_noise(rng, seconds, lambda q: (q > 15) * (q < 45))[:, 0] * 2, -1, 1)
        i = int(at * RATE); x[i:i + len(t)] += air * (loud * wet * np.sin(np.pi * u ** .7) ** 1.5)[:, None]
    return _hall(rng, x, .8, .2, 3000)


def heart(rng):
    x = np.zeros(int(.6 * RATE))
    for at, f, loud in ((0, 58, 1.0), (.2, 48, .7)):
        t = _t(.3); i = int(at * RATE)
        x[i:i + len(t)] += loud * np.tanh(2.5 * np.sin(2 * np.pi * (f * t + .5 * (1 - np.exp(-t / .025)))) * np.exp(-t / .07)) * np.minimum(1, t / .004)
    return x


def wave(x, loud=.8):
    """-> int16 stereo, its highest point at `loud`"""
    x = x if x.ndim == 2 else np.repeat(x[:, None], 2, 1)
    return (x / np.abs(x).max() * loud * 32767).astype(np.int16)


def made(folder=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runs", "sounds")):
    """make(), kept in a file until this one changes, because making them takes a few seconds."""
    with open(os.path.abspath(__file__), "rb") as f:
        path = os.path.join(folder, f"made-{hashlib.sha256(f.read()).hexdigest()[:12]}.npz")
    try:
        with np.load(path) as z:
            kept = {k: z[k] for k in z.files}
    except (OSError, ValueError, EOFError, zipfile.BadZipFile):
        loops, single = make()
        kept = {**{f"loop {k}": x for k, x in loops.items()}, **{f"{k} {i}": x for k, v in single.items() for i, x in enumerate(v)}}
        try:
            os.makedirs(folder, exist_ok=True)
            np.savez(path, **kept)
        except OSError:
            pass                                                        # then it makes them again next time
        return loops, single
    single = {}
    for k, x in kept.items():
        if not k.startswith("loop "):
            single.setdefault(k.split()[0], []).append(x)
    return {k[5:]: x for k, x in kept.items() if k.startswith("loop ")}, single


def make(seed=7):
    rng = np.random.default_rng(seed)
    loops = {"rain": rain, "train": train, "fans": fans, "lamps": lamps, "drone": drone, "strings": strings}
    return {k: wave(f(rng)) for k, f in loops.items()}, {
        "fail": [wave(fail(rng))], "back": [wave(back(rng))], "step": [wave(step(rng)) for _ in range(5)], "drip": [wave(drip(rng)) for _ in range(5)],
        "swell": [wave(swell(rng))], "boom": [wave(boom(rng))], "sting": [wave(sting(rng)) for _ in range(2)], "groan": [wave(groan(rng)) for _ in range(5)],
        "knock": [wave(knock(rng)) for _ in range(3)], "breath": [wave(breath(rng)) for _ in range(3)], "heart": [wave(heart(rng))]}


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
        self.rng, self.walked, self.wait, self.lamps, self.power = np.random.default_rng(seed), 0.0, 1.0, "rising", 1.0
        self.fear, self.hush, self.beat, self.air, self.metal = 0.0, 0.0, 0.0, 1.0, float(self.rng.uniform(4, 9))
        self.swells, self.knocks = True, False                          # whether the next failure is announced; whether something knocks
        self.black, self.pace, self.quiet, self.foot = 0.0, 1.0, 0.0, 0.0

    def picture(self, coach, moved, seconds):
        light, play, rng, mood = coach.light(), [], self.rng, coach.mood()
        man, cut = coach.scene.man(), mood["cut"]
        far = math.hypot(man.x - coach.body.x, man.z - coach.body.z) if man else 99.0
        ears = heard(coach, man.x, man.z) if man else (0.0, 0.0)
        near = max(0.0, min(1.0, (FAR - far) / (FAR - CLOSE)))
        left = coach.lit - coach.phase
        if self.swells and self.lamps == "on" and cut == "hard" and 0 < left <= RISE:
            self.swells = False
            if left > RISE - .3:                                        # too late, and it would not end with the light
                play.append(("swell", .4, .4))
        # the lamps: on, failing, black, rising, on
        if self.lamps == "on" and light < 1:
            self.lamps, self.black, self.knocks = "failing", 0.0, cut == "hard" and rng.random() < .5
            if cut == "hard":
                play += [("fail", .3, .3), ("boom", .5, .5)]
            elif cut == "soft":
                play.append(("fail", .15, .15))
        elif self.lamps in ("failing", "black"):
            self.lamps, self.black = "black" if light == 0 else self.lamps, self.black + seconds
            if self.lamps == "black" and light > 0:
                self.lamps, self.swells = "rising", rng.random() < .65
                if cut != "none":
                    play.append(("back", .35, .35) if cut == "hard" else ("back", .15, .15))
                if near > .6 and cut == "hard":
                    play.append(("sting", .75, .75))
                    self.fear = 1.0
            elif self.knocks and self.black > .75:
                v = float(rng.uniform(.25, .6))
                play.append(("knock", v, .85 - v)); self.knocks = False
        elif light == 1:
            self.lamps = "on"
        self.pace += (mood["speed"] - self.pace) * min(1, seconds * 1.2)
        self.quiet += (mood["quiet"] - self.quiet) * min(1, seconds * 1.5)
        self.power += (light * coach.blow() - self.power) * min(1, seconds * 3)        # the fans run down, and up again
        self.fear += (near - self.fear) * min(1, seconds * (1.2 if near > self.fear else .35))       # comes quickly, goes slowly
        self.hush += ((light < .5) - self.hush) * min(1, seconds * (9 if light < .5 else 1.5))
        self.walked += math.hypot(moved[0], moved[1])
        if self.walked >= STEP:
            self.walked -= STEP
            v = float(rng.uniform(.14, .22))
            play.append(("step", v, v))
        self.wait -= seconds; self.beat -= seconds; self.air -= seconds; self.metal -= seconds
        if mood["drip"] and self.wait <= 0:
            self.wait = float(rng.uniform(*mood["pause"]))
            play.append(("drip", *(min(1.0, .5 * v) for v in heard(coach, *mood["drip"]))))
        who = heard(coach, *mood["breath"]) if mood["breath"] else ears if far < 3.5 else None
        if who and self.air <= 0:
            self.air = float(rng.uniform(3.2, 5.0))
            play.append(("breath", *(min(1.0, .6 * v) for v in who)))
        self.foot -= seconds
        if mood["walks"] and self.foot <= 0:                            # in the dark, from where he was to where he will be
            self.foot = .3
            play.append(("step", *(min(1.0, .25 + .8 * v) for v in ears)))
        if self.beat <= 0 and self.fear > .4:
            self.beat = 1.15 - .5 * self.fear
            play.append(("heart", *[.38 * self.fear * (1 - .6 * self.hush)] * 2))
        if self.metal <= 0:
            self.metal = float(rng.uniform(9, 22))
            v = float(rng.uniform(.05, .35))
            play.append(("groan", v, .4 - v))
        still = 1 - self.quiet
        away = (1 - .75 * self.hush) * still
        return {"rain": LOUD["rain"] * away, "train": LOUD["train"] * away * self.pace, "fans": LOUD["fans"] * self.power * still,
                "lamps": LOUD["lamps"] * light * (.2 + .8 * coach.blow()) * still, "drone": LOUD["drone"] * (.16 + .84 * self.fear) * (1 - .5 * self.hush) * still,
                "strings": LOUD["strings"] * self.fear ** 2 * (1 - self.hush) * still}, play


class Speaker:
    """Plays them through pygame."""

    def __init__(self, pg, seed=0):
        self.director, self.rng, self.on = Director(seed), np.random.default_rng(seed), True
        pg.mixer.init(RATE, -16, 2, 512)
        pg.mixer.set_num_channels(24); pg.mixer.set_reserved(6)
        loops, self.single = made()
        self.single = {k: [pg.sndarray.make_sound(np.ascontiguousarray(x)) for x in v] for k, v in self.single.items()}
        self.loops = {}
        for i, (k, x) in enumerate(loops.items()):
            self.loops[k] = pg.mixer.Channel(i)
            self.loops[k].play(pg.sndarray.make_sound(x), loops=-1, fade_ms=1500)
            self.loops[k].set_volume(0)
        self.pg, self.rising = pg, None

    def again(self):
        """A new round."""
        self.director = Director(int(self.rng.integers(1 << 30)))

    def picture(self, coach, moved, seconds):
        loops, play = self.director.picture(coach, moved, seconds)
        for k, v in loops.items():
            self.loops[k].set_volume(v * self.on)
        for k, left, right in play if self.on else ():
            if k == "fail" and self.rising:
                self.rising.fadeout(40)                                 # F cuts the swell short
                self.rising = None
            c = self.pg.mixer.find_channel()
            if c:
                self.rising = c if k == "swell" else None if c is self.rising else self.rising
                c.play(self.single[k][int(self.rng.integers(len(self.single[k])))])
                c.set_volume(left, right)


def listen(path, seconds=45, fps=15, seed=3, stage=None):
    """Mixes a walk through the coach into a WAV file. stage(coach, second): moves things about before each picture"""
    import wave as W
    from . import play as P
    coach, d, rng = P.Coach(seed), Director(1), np.random.default_rng(1)
    loops, single = made()
    out, n = np.zeros(((seconds + 6) * RATE, 2)), RATE // fps
    coach.lit = 9.0
    for i in range(seconds * fps):
        if stage:
            stage(coach, i / fps)
        moved = coach.step(1 if i % 150 < 100 else 0, 0, .02 * math.sin(i / 20), 0)
        vol, play = d.picture(coach, moved, 1 / fps)
        at = np.arange(i * n, i * n + n)
        for k, v in vol.items():
            out[at] += loops[k][at % len(loops[k])] * v
        for k, l, r in play:
            x = single[k][int(rng.integers(len(single[k])))]
            out[i * n:i * n + len(x)] += x * np.array([l, r])
    loudest = np.abs(out).max()
    out = np.clip(out[:seconds * RATE], -32767, 32767).astype(np.int16)
    with W.open(path, "wb") as f:
        f.setnchannels(2); f.setsampwidth(2); f.setframerate(RATE); f.writeframes(out.tobytes())
    return out, loudest


if __name__ == "__main__":
    import sys
    listen(sys.argv[1])
