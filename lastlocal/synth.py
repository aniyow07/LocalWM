"""Makes every sound of the game from noise and sine waves: nothing to download or license.

Loops: rain on the roof, the train on its rails, the fans, the hum of the lamps, and the score,
which is a low drone that never settles and bowed strings a quarter tone apart. Single sounds:
footsteps, the lights failing and coming back, dripping water, and all that belongs to him. When
each is heard is decided in sound.py.
"""

import hashlib
import os
import zipfile

import numpy as np

RATE = 44100  # samples a second
RISE = 2.6  # seconds the swell takes to reach the failure of the lights
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runs", "sounds")

# In this file a sound is an array of floats, [samples] or [samples, 2 ears]. How loud it is does
# not matter until `to_int16`.


# ---- building blocks


def _times(seconds):
    """The time of each sample."""
    return np.arange(int(seconds * RATE)) / RATE


def _stereo(sound):
    return sound if sound.ndim == 2 else np.repeat(sound[:, None], 2, 1)


def _noise(rng, seconds, gain):
    """Stereo noise that repeats without a seam. gain: frequencies in Hz -> loudness."""
    count = int(seconds * RATE)
    hertz = np.fft.rfftfreq(count, 1 / RATE)
    real = rng.normal(size=(2, len(hertz)))
    imaginary = 1j * rng.normal(size=(2, len(hertz)))
    spectrum = (real + imaginary) * gain(np.maximum(hertz, 1))
    spectrum[:, 0] = 0
    sound = np.fft.irfft(spectrum, count).T
    return sound / np.abs(sound).max()


def _band(low, high, fall=1.0):
    """A gain for `_noise` that is highest at `low` and falls towards `high`."""

    def gain(hertz):
        return (hertz / low) ** 2 / (1 + (hertz / low) ** (2 + fall)) / (1 + (hertz / high) ** 4)

    return gain


def _peak(centre, width):
    """A gain for `_noise` around one frequency. width: in natural logarithms"""

    def gain(hertz):
        return np.exp(-((np.log(hertz / centre) / width) ** 2))

    return gain


def _mix_into_loop(loop, at, sound):
    """Adds a sound to the loop from second `at`, going round its end."""
    samples = (int(at * RATE) + np.arange(len(sound))) % len(loop)
    loop[samples] += sound if sound.ndim == 2 else sound[:, None]


def _mix_into(track, at, sound):
    """Adds a sound that fits to the track from second `at`."""
    start = int(at * RATE)
    track[start : start + len(sound)] += sound


def _hit(rng, seconds, tone, decay, noise, low, high):
    """A knock: a falling low tone and a burst of noise between `low` and `high`."""
    t = _times(seconds)
    falling = np.sin(2 * np.pi * tone * (t + 0.012 * (1 - np.exp(-t / 0.02))))
    body = falling * np.exp(-t / decay)
    burst = noise * _noise(rng, seconds, _band(low, high))[:, 0] * np.exp(-t / (decay * 0.5))
    return (body + burst) * np.minimum(1, t / 0.002)


def _bowed(rng, t, hertz, sharp=0.75, shake=None):
    """One string player: a buzzing tone whose pitch and pressure are never quite steady.
    shake: a given vibrato instead, so that the tone can be part of a loop."""
    # Drawn even when `shake` is given: the random numbers of all later sounds follow these.
    wander = _noise(rng, len(t) / RATE, lambda f: f < 6)[:, 0]
    if shake is None:
        phase = 2 * np.pi * np.cumsum(hertz * (1 + 0.006 * wander)) / RATE
    else:
        phase = 2 * np.pi * hertz * t + shake
    return sum(np.sin(k * phase) * sharp**k / k**0.5 for k in range(1, 9))


def _hall(rng, sound, seconds=2.2, wet=0.5, dark=2500):
    """Puts a sound into a long metal room. wet: how far away it seems.
    dark: the frequency above which the walls swallow it"""
    length = len(sound) + int(seconds * RATE)
    fading = np.exp(-_times(seconds) * 5.5 / seconds)[:, None]
    room = _noise(rng, seconds, lambda f: 1 / (1 + (f / dark) ** 2)) * fading
    room /= np.sqrt((room**2).sum(0))

    sound = _stereo(sound)
    size = 1 << (length - 1).bit_length()
    spectrum = np.fft.rfft(sound, size, 0) * np.fft.rfft(room, size, 0)
    echo = np.fft.irfft(spectrum, size, 0)[:length]
    out = np.zeros((length, 2))
    out[: len(sound)] = sound * (1 - wet)
    out += echo * wet
    out[-2000:] *= np.linspace(1, 0, 2000)[:, None]
    return out


# ---- loops: the coach


def rain(rng, seconds=8.0):
    # with little hiss: a bright one sounds like static
    hiss = _noise(rng, seconds, _band(700, 2600, 2))
    roar = _noise(rng, seconds, _band(130, 420, 2))
    loop = 0.10 * hiss + 0.45 * roar
    gusts = _noise(rng, seconds, lambda f: f < 1.2)
    loop *= 1 + 0.6 * gusts
    t = _times(0.03)
    for _ in range(int(seconds * 60)):  # single drops on the metal roof
        tone = np.sin(2 * np.pi * rng.uniform(380, 1700) * t)
        drop = tone * np.exp(-t / rng.uniform(0.002, 0.007)) * 0.5 * rng.random() ** 3
        side = rng.uniform(0.2, 1)
        at = rng.uniform(0, seconds)
        _mix_into_loop(loop, at, drop[:, None] * np.array([side, 1.2 - side]))
    return loop


def train(rng, beat=1.3, beats=6):
    """beat: seconds from one rail joint to the next"""
    seconds = beat * beats
    rumble = _noise(rng, seconds, _band(45, 160, 2))
    hiss = _noise(rng, seconds, _band(350, 1500, 1.5))
    loop = 0.50 * rumble + 0.06 * hiss
    # two pairs of wheels: how long after the first each wheel is over the joint, and how loud
    wheels = (0, 1.0), (0.13, 0.85), (0.52, 0.5), (0.65, 0.42)
    for i in range(beats):
        for after, loud in wheels:
            at = i * beat + after + rng.uniform(-0.006, 0.006)
            tone = 62 + rng.uniform(-4, 4)
            clack = _hit(rng, 0.30, tone, 0.055, 0.6, 300, 1500)
            _mix_into_loop(loop, at, loud * 0.55 * clack)
    return loop


def fans(rng, seconds=6.0):
    t = _times(seconds)
    beating = (1 + 0.5 * np.sin(2 * np.pi * 2 * t))[:, None]
    air = _noise(rng, seconds, _band(180, 700, 1.5)) * beating
    hum = sum(loud * np.sin(2 * np.pi * f * t) for f, loud in ((50, 0.5), (100, 0.3), (150, 0.12)))
    # a dry bearing ticks twice a second
    ticks = sum(np.exp(-((t - k * 0.5) % seconds) / 0.004) * 0.15 for k in range(int(seconds * 2)))
    bearing = ticks * np.sin(2 * np.pi * 1900 * t)
    return 0.6 * air + 0.35 * hum[:, None] + bearing[:, None]


def lamps(rng, seconds=2.0):
    t = _times(seconds)
    # the mains in Mumbai have 50 Hz, so lamps hum at 100
    tones = (100, 0.6), (200, 0.35), (300, 0.3), (500, 0.15), (700, 0.08)
    return _stereo(sum(loud * np.sin(2 * np.pi * f * t + f) for f, loud in tones))


# ---- loops: the score
#
# Every pitch and every swell goes round a whole number of times, so that a loop has no seam.


def _whole(hertz, seconds):
    """The nearest frequency that goes round a whole number of times."""
    return round(hertz * seconds) / seconds


def drone(rng, seconds=24.0):
    t = _times(seconds)
    voices = (  # frequency, loudness, how often it swells in one loop
        (36.7, 0.35, 1),
        (55.0, 0.25, 2),
        (73.4, 0.5, 3),
        (77.8, 0.4, 2),
        (110.0, 0.42, 5),
        (116.5, 0.40, 3),
        (155.6, 0.30, 4),
        (164.8, 0.26, 7),
        (233.1, 0.16, 5),
        (311.1, 0.07, 3),
    )
    loop = np.zeros((len(t), 2))
    for hertz, loud, swells in voices:
        for ear, off in enumerate((-0.004, 0.004)):  # each ear a little out of tune with the other
            tuned = _whole(hertz * (1 + off * rng.uniform(0.5, 1)), seconds)
            swell_start = rng.uniform(0, 6.28)
            swelling = 0.55 + 0.45 * np.sin(2 * np.pi * swells * t / seconds + swell_start)
            start = rng.uniform(0, 6.28)
            wobble = 0.6 * np.sin(2 * np.pi * _whole(0.21, seconds) * t)
            loop[:, ear] += loud * swelling * np.sin(2 * np.pi * tuned * t + start + wobble)
    loop = np.tanh(1.1 * loop)  # adds overtones, so that small speakers carry it too
    low, high = _peak(420, 0.16), _peak(890, 0.1)
    air = _noise(rng, seconds, lambda f: low(f) + 0.5 * high(f))
    return loop + 0.35 * air * (0.5 - 0.5 * np.cos(2 * np.pi * 2 * t / seconds))[:, None]


def strings(rng, seconds=12.0):
    t = _times(seconds)
    loop = np.zeros((len(t), 2))
    pitches = 293.7, 302.3, 311.1, 440.0, 453.0, 622.3, 640.5, 880.6
    for i, hertz in enumerate(pitches):
        shake = 0.5 * np.sin(2 * np.pi * _whole(5 + 0.6 * i, seconds) * t + i)
        fast = np.sin(2 * np.pi * _whole(8.5 + 0.5 * i, seconds) * t + 2 * i)
        slow = np.sin(2 * np.pi * (1 + i % 3) * t / seconds)
        tremble = 0.6 + 0.4 * fast * slow
        side = 0.15 + 0.7 * (i * 3 % 8) / 7
        player = _bowed(rng, t, _whole(hertz, seconds), 0.68, shake)
        loop += (player * tremble / (1 + i * 0.22))[:, None] * np.array([1 - side, side])
    return loop + 0.5 * _noise(rng, seconds, _band(1500, 5000))


# ---- single sounds: the lights


def fail(rng):
    """A buzz that breaks up, then the relay drops out."""
    t = _times(0.9)
    contact = np.sin(2 * np.pi * 11 * t + 3 * np.sin(2 * np.pi * 3 * t)) > -0.2
    on = np.convolve(contact * (t < 0.32), np.ones(60) / 60, "same")
    sound = 0.35 * np.sign(np.sin(2 * np.pi * 100 * t)) * on
    _mix_into(sound, 0.33, _hit(rng, 0.5, 85, 0.07, 0.9, 500, 3000))
    return sound


def back(rng):
    """The starters click, then the lamps catch."""
    sound = np.zeros(int(0.8 * RATE))
    for at, loud in ((0.0, 0.35), (0.09, 0.25), (0.21, 0.5)):
        _mix_into(sound, at, _hit(rng, 0.12, 420, 0.010, 1.0, 1500, 6000) * loud)
    t = _times(0.8)
    return sound + 0.16 * np.sin(2 * np.pi * 100 * t) * np.exp(-(((t - 0.28) / 0.12) ** 2))


def swell(rng):
    """Runs up to the failure of the lights and stops dead."""
    t = _times(RISE)
    part = t / RISE
    pitches = 146.8, 155.6, 220.0, 233.1, 329.6
    players = sum(_bowed(rng, t, hertz * (1 + 0.5 * part**3), 0.7) for hertz in pitches) * 0.3
    sound = players[:, None] + 2.2 * _noise(rng, RISE, _band(500, 5000))
    return sound * (part**2.6 * np.minimum(1, (RISE - t) / 0.02))[:, None]


def boom(rng):
    """Under the relay: a fall into the dark."""
    t = _times(1.8)
    phase = 2 * np.pi * np.cumsum(34 + 75 * np.exp(-t / 0.22)) / RATE
    sound = np.tanh(2.2 * np.sin(phase) * np.exp(-t / 0.55)) * np.minimum(1, t / 0.004)
    sound = sound + 0.35 * _hit(rng, 1.8, 60, 0.1, 1.0, 200, 1200)
    return _hall(rng, sound, 2.4, 0.45, 900)


# ---- single sounds: him, and the train


def step(rng):
    t = _times(0.22)
    heel = _hit(rng, 0.22, 78 + rng.uniform(-8, 8), 0.03, 0.5, 250, 1400)
    sole = 0.10 * _noise(rng, 0.22, _band(1800, 5000))[:, 0] * np.exp(-(((t - 0.05) / 0.03) ** 2))
    return 0.8 * heel + sole


def drip(rng):
    t, hertz = _times(0.16), rng.uniform(850, 1150)
    rising = np.sin(2 * np.pi * (hertz * t + hertz * 2.2 * t**2))
    return rising * np.exp(-t / 0.028) * np.minimum(1, t / 0.002)


def sting(rng):
    """He is right there."""
    t = _times(1.6)
    pitches = 466.2, 493.9, 523.3, 698.5, 740.0, 1108.7, 1174.7
    sound = sum(_bowed(rng, t, f * (1 + 0.035 * np.exp(-t / 0.05)), 0.86) for f in pitches)
    sound = sound / np.abs(sound).max()
    sound = sound + 0.5 * _noise(rng, 1.6, _band(1200, 7000))[:, 0] * np.exp(-t / 0.08)
    sound = sound + 0.9 * _hit(rng, 1.6, 55, 0.25, 0.5, 100, 700)
    return _hall(rng, sound * np.exp(-t / 0.5) * np.minimum(1, t / 0.003), 2.6, 0.4, 3500)


def groan(rng):
    """The frame of the train, bending."""
    seconds = rng.uniform(1.8, 3.2)
    t = _times(seconds)
    part = t / seconds
    slide = rng.uniform(-0.22, 0.22) * part
    wander = 0.05 * _noise(rng, seconds, lambda f: f < 5)[:, 0]
    bend = np.cumsum(1 + slide + wander) / RATE
    hertz = rng.uniform(95, 190)
    sound = 0
    for i, ratio in enumerate((1, 1.47, 2.09, 2.56, 3.39, 4.08, 5.33)):
        tone = np.sin(2 * np.pi * hertz * ratio * bend + rng.uniform(0, 6))
        sound = sound + tone / (1 + i * 0.6)
    rubbing = _noise(rng, seconds, lambda f: (f > 8) * (f < 38))[:, 0]
    grip = np.clip(rubbing * 2.5 + 0.45, 0, 1)  # metal on metal sticks and slips
    return _hall(rng, sound * grip * np.sin(np.pi * part) ** 1.3, 2.8, 0.7, 1600)


def knock(rng):
    """Something hits the wall, slowly, two or three times."""
    sound, gap = np.zeros(int(1.6 * RATE)), rng.uniform(0.34, 0.46)
    for i in range(int(rng.integers(2, 4))):
        hit = _hit(rng, 0.3, rng.uniform(105, 125), 0.05, 0.7, 250, 1800)
        _mix_into(sound, i * gap, hit * (1 - 0.15 * i))
    return _hall(rng, sound, 1.8, 0.4, 2000)


def breath(rng):
    """In, a catch, and out. Air only, no words."""
    sound = np.zeros((int(2.5 * RATE), 2))
    for at, seconds, hertz, loud in ((0, 0.95, 1150, 0.7), (1.1, 1.35, 620, 1.0)):
        part = _times(seconds) / seconds
        low, high = _peak(hertz, 0.28), _peak(hertz * 2.6, 0.2)
        air = _noise(rng, seconds, lambda f, low=low, high=high: low(f) + 0.4 * high(f))
        bubbling = _noise(rng, seconds, lambda f: (f > 15) * (f < 45))[:, 0]
        wet = 1 + 0.7 * np.clip(bubbling * 2, -1, 1)
        _mix_into(sound, at, air * (loud * wet * np.sin(np.pi * part**0.7) ** 1.5)[:, None])
    return _hall(rng, sound, 0.8, 0.2, 3000)


def heart(rng):
    sound, t = np.zeros(int(0.6 * RATE)), _times(0.3)
    for at, hertz, loud in ((0, 58, 1.0), (0.2, 48, 0.7)):
        tone = np.sin(2 * np.pi * (hertz * t + 0.5 * (1 - np.exp(-t / 0.025))))
        beat = loud * np.tanh(2.5 * tone * np.exp(-t / 0.07)) * np.minimum(1, t / 0.004)
        _mix_into(sound, at, beat)
    return sound


# ---- all of them


def to_int16(sound, loud=0.8):
    """-> int16 [samples, 2], its highest point at `loud`"""
    sound = _stereo(sound)
    return (sound / np.abs(sound).max() * loud * 32767).astype(np.int16)


LOOPS = {
    "rain": rain,
    "train": train,
    "fans": fans,
    "lamps": lamps,
    "drone": drone,
    "strings": strings,
}
SINGLE = {  # and how many different ones there are of each
    "fail": (fail, 1),
    "back": (back, 1),
    "step": (step, 5),
    "drip": (drip, 5),
    "swell": (swell, 1),
    "boom": (boom, 1),
    "sting": (sting, 2),
    "groan": (groan, 5),
    "knock": (knock, 3),
    "breath": (breath, 3),
    "heart": (heart, 1),
}


def make(seed=7):
    """-> the loops {name: sound}, the single sounds {name: [sounds]}, all int16"""
    rng = np.random.default_rng(seed)
    loops = {name: to_int16(function(rng)) for name, function in LOOPS.items()}
    single = {}
    for name, (function, count) in SINGLE.items():
        single[name] = [to_int16(function(rng)) for _ in range(count)]
    return loops, single


def load(folder=CACHE):
    """What `make` returns. Making it takes a few seconds, so it is kept in a file until the code
    in synth.py changes."""
    with open(os.path.abspath(__file__), "rb") as file:
        version = hashlib.sha256(file.read()).hexdigest()[:12]
    path = os.path.join(folder, f"made-{version}.npz")
    try:
        with np.load(path) as file:
            kept = {name: file[name] for name in file.files}
    except (OSError, ValueError, EOFError, zipfile.BadZipFile):
        loops, single = make()
        _keep(path, loops, single)
        return loops, single

    loops, single = {}, {}
    for key, sound in kept.items():  # "loop rain", "step 0", "step 1"
        first, second = key.split()
        if first == "loop":
            loops[second] = sound
        else:
            single.setdefault(first, []).append(sound)
    return loops, single


def _keep(path, loops, single):
    kept = {f"loop {name}": sound for name, sound in loops.items()}
    for name, sounds in single.items():
        kept |= {f"{name} {i}": sound for i, sound in enumerate(sounds)}
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez(path, **kept)
    except OSError:
        pass  # then they are made again next time
