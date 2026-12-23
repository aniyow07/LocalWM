"""Records a whole round with its sound, played by a script instead of a person.

  python tools/film.py win --model runs/wm3 --ae runs/ae_c --out runs/film
  python tools/film.py lose --model runs/wm3 --ae runs/ae_c --out runs/film
  python tools/film.py demo --model runs/wm3 --ae runs/ae_c --out runs/film

This makes runs/film/win.mp4 and so on. `demo` is one minute from both rides, without text.

Everything runs through the game's own code: the rules, the smoothing of the mouse, the network that
draws, the words and the sounds. Only two things differ from playing: a script holds the keys and
the mouse, and every picture lasts exactly 1/15 of a second. Without --model the 3D coach draws, to
try things out.
"""

import argparse
import json
import math
import os
import subprocess
import sys
import wave

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import pygame  # noqa: E402

from lastlocal import game, sound, synth, world  # noqa: E402
from lastlocal.artists import Network, Simulator  # noqa: E402
from lastlocal.coach import FPS, Head  # noqa: E402
from lastlocal.play import Words, brightness, show  # noqa: E402

SIZE = 1280, 720
SAMPLES = synth.RATE // FPS  # of sound, for each picture

# The cuts, counted from 1, before which this player looks elsewhere
BLIND = {"win": (1, 4, 6), "lose": (2, 5, 6, 7, 8, 9)}

# The demo: which ride, from which second to which. Seconds 66 to 70 of the loss are left out,
# because the network draws him badly there.
DEMO = (
    ("lose", 1.4, 8.4),  # a quiet coach
    ("lose", 62.0, 66.2),  # he is suddenly beside you
    ("lose", 70.1, 74.0),
    ("win", 97.4, 103.5),  # the others vanish
    ("lose", 106.6, 109.4),  # he stands alone in the aisle
    ("win", 149.0, 162.0),  # past him and out
    ("lose", 116.6, 138.4),  # the loss, which ends on his face
)
DIP = 0.2  # seconds of fade at each end of a piece, like the lights failing


# ---- the player


def keys_towards(body, x, z):
    """-> forward, right: which keys walk towards a place, whichever way the head points"""
    dx, dz = max(-1, min(1, x - body.x)), max(-1, min(1, z - body.z))
    ahead = math.cos(body.yaw) * dx + math.sin(body.yaw) * dz
    aside = -math.sin(body.yaw) * dx + math.cos(body.yaw) * dz
    length = math.hypot(ahead, aside) + 1e-6

    def key(part):
        return int(math.copysign(abs(part) / length > 0.38, part))

    return key(ahead), key(aside)


class Hand:
    """A person who knows the rules, or half of them: finds the man, looks round the coach, and
    turns back when the fans slow."""

    def __init__(self, rng, ends):
        self.rng, self.wins, self.blind_cuts = rng, ends == "win", BLIND[ends]
        self.time = 0.0  # seconds
        self.cut = 1  # which of his cuts comes next
        self.warning = 0.0  # how near it was in the last picture
        self.away = None  # the direction it looks in instead of at him
        self.until = 6.0  # when it looks away, or back at him

    def act(self, coach):
        """-> forward, right, and how far the mouse asks to turn and to tilt, in radians"""
        self.time += 1 / FPS
        if coach.over:
            return 0, 0, 0.0, 0.0
        if self.warning > 0 and coach.warning() == 0:
            self.cut += 1
        self.warning = coach.warning()

        body, man = coach.body, coach.scene.man()
        him = math.atan2(man.z - body.z, man.x - body.x)
        if coach.stage == 3:
            goal, look = self._walk_out(coach, him)
        else:
            goal, look = self._goal(coach), self._look_about(coach, him)
        forward, right = keys_towards(body, *goal) if goal else (0, 0)

        off = world.wrap(look - body.yaw)
        turn = math.copysign(min(abs(off) * 2.2, 1.7), off) / FPS
        turn = turn + 0.004 * math.sin(self.time * 1.7) + 0.003 * math.sin(self.time * 4.1)
        pitch = -0.02 if coach.bays_apart() <= 1 and look == him else -0.05
        tilt = (pitch - body.pitch) * 0.12 + 0.0015 * math.sin(self.time * 2.3)
        return forward, right, turn, tilt

    def _goal(self, coach):
        """Before the last stop: where to walk, or None to stand."""
        body, man, door = coach.body, coach.scene.man(), game.door_x(coach.door)
        if coach.stage == 1 and coach.clock > game.DOORWAY + 1.5 and abs(body.x - door) >= 0.5:
            return door, body.z
        if coach.stage == 2 and coach.beside > 1.0 and self.wins and abs(body.x) < 8:
            away = -math.copysign(1, man.x - body.x)
            return body.x + away, body.z  # backs away from him, watching
        return None

    def _walk_out(self, coach, him):
        """The last stop. -> where to walk, where to look"""
        body, man, door = coach.body, coach.scene.man(), game.door_x(coach.door)
        at_the_door = abs(body.x - door) <= 0.2
        goal = (body.x, 2.0) if at_the_door else (door, body.z)
        if abs(body.x - man.x) > 2.2 and abs(body.x - door) > 2:
            look = him
        elif at_the_door and body.z <= 0.5:
            look = math.pi / 2
        else:
            look = math.atan2(goal[1] - body.z, goal[0] - body.x)
        return goal, look

    def _look_about(self, coach, him):
        """At him before each cut, unless this player is blind to it, and elsewhere now and then.
        -> direction"""
        left = coach.fails_at - coach.phase
        his_cut = coach.kind in game.HIS_CUTS
        blind = his_cut and self.cut in self.blind_cuts and left < 2.8
        if his_cut and left <= 3.8 and not blind:
            self.away, self.until = None, max(self.until, self.time + 1.5)
            return him

        rng = self.rng
        if self.time > self.until:
            # along the windows, or behind
            angle = rng.uniform(0.7, 1.1) if rng.random() < 0.7 else rng.uniform(2.7, 3.1)
            if self.away is None:
                self.away = float(him + rng.choice([-1, 1]) * angle)
                self.until = self.time + float(rng.uniform(1.4, 2.4))
            else:
                self.away = None
                self.until = self.time + float(rng.uniform(3.0, 5.0))
        if blind and (self.away is None or self.until < self.time + 3):
            self.away = float(him + rng.choice([-1, 1]) * rng.uniform(0.8, 1.2))
            self.until = self.time + 4
        return him if self.away is None else self.away


def ride(seed, ends, each=None):
    """Plays a round to its end. ends: "win" or "lose".
    each(coach, moved) is called after every picture.
    -> the finished round"""
    coach, head = game.Round(seed), Head()
    hand = Hand(np.random.default_rng([5, seed]), ends)
    stay = {"lost": 7.0, "won": 18.0}  # seconds it stays on screen after its end
    while not (coach.over and coach.since_end > stay[coach.over]) and coach.clock < 240:
        forward, right, turn, look = hand.act(coach)
        moved = coach.step(forward, right, *head.follow(turn, look, coach.body.pitch))
        if each:
            each(coach, moved)
    return coach


# ---- the recording


class Mixer:
    """What play.Speaker plays, mixed into an array instead of the loudspeakers."""

    def __init__(self, seed, seconds=300):
        self.director, self.rng = sound.Director(seed), np.random.default_rng(seed)
        self.loops, self.single = synth.load()
        self.track = np.zeros((seconds * synth.RATE, 2), np.float32)
        self.pictures = 0
        self.volumes = {name: 0.0 for name in self.loops}  # of the last picture

    def picture(self, coach, moved):
        volumes, starts = self.director.picture(coach, moved, 1 / FPS)
        start = self.pictures * SAMPLES
        now = np.arange(start, start + SAMPLES)
        rising = np.linspace(0, 1, SAMPLES, dtype=np.float32)[:, None]
        for name, volume in volumes.items():
            loop, before = self.loops[name], self.volumes[name]
            self.track[now] += loop[now % len(loop)] * (before + (volume - before) * rising)
            self.volumes[name] = volume
        for name, left, right in starts:
            waves = self.single[name]
            wave_ = waves[int(self.rng.integers(len(waves)))][: len(self.track) - start]
            self.track[start : start + len(wave_)] += wave_ * np.array([left, right], np.float32)
        self.pictures += 1

    def ride(self):
        """The sound of the whole ride."""
        return self.track[: self.pictures * SAMPLES]


def save_sound(path, track):
    """-> its loudest point, 1 for the loudest that a file can hold"""
    track = track / 32768
    size = np.abs(track)
    loudest = float(size.max())
    # the few highest peaks are bent, not cut
    bent = np.sign(track) * (0.8 + 0.19 * np.tanh((size - 0.8) / 0.19))
    track = np.where(size > 0.8, bent, track)
    with wave.open(path, "wb") as file:
        file.setnchannels(2)
        file.setsampwidth(2)
        file.setframerate(synth.RATE)
        file.writeframes((track * 32767).astype("<i2").tobytes())
    return loudest


class Film:
    """Takes finished pictures and a sound, and makes an mp4 of them."""

    def __init__(self, path):
        """path: without its ending"""
        self.path, self.pictures = path, 0
        width, height = SIZE
        command = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24"]
        command += ["-s", f"{width}x{height}", "-r", str(FPS), "-i", "-"]
        command += ["-c:v", "libx264", "-crf", "17", "-preset", "medium"]
        command += ["-pix_fmt", "yuv420p", path + ".silent.mp4"]
        self.encoder = subprocess.Popen(command, stdin=subprocess.PIPE)

    def add(self, window):
        self.encoder.stdin.write(pygame.image.tobytes(window, "RGB"))
        self.pictures += 1

    def close(self, track):
        """track: the sound. -> its loudest point"""
        self.encoder.stdin.close()
        if self.encoder.wait():
            raise SystemExit("ffmpeg failed")
        silent, audio = self.path + ".silent.mp4", self.path + ".wav"
        loudest = save_sound(audio, track)
        command = ["ffmpeg", "-y", "-loglevel", "error", "-i", silent, "-i", audio]
        command += ["-c:v", "copy", "-c:a", "aac", "-b:a", "192k"]
        command += ["-movflags", "+faststart", self.path + ".mp4"]
        subprocess.run(command, check=True)
        os.remove(silent)
        os.remove(audio)
        return loudest


def whole_ride(artist, args):
    outcome = {"win": "won", "lose": "lost"}[args.ends]
    seed = args.seed or first_seed(args.ends, outcome)
    window, words, mixer = pygame.Surface(SIZE), Words(), Mixer(seed)
    film = Film(os.path.join(args.out, args.ends + "-plain" * args.plain))
    log = []  # an entry whenever something changes

    def each(coach, moved):
        show(window, artist.frame(coach, moved), brightness(coach))
        if not args.plain:
            words.draw(window, coach)
        film.add(window)
        mixer.picture(coach, moved)
        fate = coach.fate if coach.phase >= coach.fails_at else None
        now = {"lights": coach.kind, "stage": coach.stage, "he": fate, "over": coach.over}
        if not log or any(log[-1][key] != value for key, value in now.items()):
            second = round(mixer.pictures / FPS, 1)
            log.append({"second": second, **now, "bays": coach.bays_apart()})

    coach = ride(seed, args.ends, each)
    loudest, seconds = film.close(mixer.ride()), mixer.pictures / FPS
    summary = {
        "seed": seed,
        "drawn by": artist.name,
        "over": coach.over,
        "seconds": seconds,
        "loudest": loudest,
        "log": log,
    }
    with open(film.path + ".json", "w") as file:
        json.dump(summary, file, indent=1)
    print(
        f"{film.path}.mp4: {coach.over}, {seconds:.0f} s, seed {seed}, "
        f"drawn by {artist.name}, loudest {loudest:.2f}"
    )


def first_seed(ends, outcome):
    """The first ride that ends this way, and not too early."""
    for seed in range(1, 200):
        coach = ride(seed, ends)
        if coach.over == outcome and coach.clock > 118:
            return seed
    raise SystemExit("no ride ends this way")


# ---- the demo


def pictures_of(seconds):
    return round(seconds * FPS)


def film_pieces(artist, seed, ends, pieces):
    """Plays one ride and keeps what the pieces show: [(start, end)] in seconds.
    -> for each piece [(picture, brightness)], and for each its sound"""
    # What lies between two changes of the coach is drawn only if a piece shows some of it. That
    # saves most of the time.
    changes = []
    ride(seed, ends, lambda coach, moved: changes.append(coach.changed))
    starts = [i for i, changed in enumerate(changes) if changed]
    needed = set()
    for first, last in zip(starts, [*starts[1:], len(changes)]):
        if any(first < end * FPS and last > start * FPS for start, end in pieces):
            needed.update(range(first, last))
    stop = max(end for _, end in pieces) * FPS

    mixer, shots = Mixer(seed), [[] for _ in pieces]

    def each(coach, moved):
        now = mixer.pictures
        mixer.picture(coach, moved)
        if now not in needed or now >= stop:
            return
        picture = artist.frame(coach, moved)
        for shot, (start, end) in zip(shots, pieces):
            if pictures_of(start) <= now < pictures_of(end):
                shot.append((picture.copy(), brightness(coach)))

    ride(seed, ends, each)
    sounds = [
        mixer.track[pictures_of(start) * SAMPLES : pictures_of(end) * SAMPLES].copy()
        for start, end in pieces
    ]
    return shots, sounds


def fade_ends(track, fade_in, fade_out):
    """fade_in, fade_out: seconds"""
    count = int(fade_in * synth.RATE)
    track[:count] *= np.linspace(0, 1, count)[:, None]
    count = int(fade_out * synth.RATE)
    track[-count:] *= np.linspace(1, 0, count)[:, None]


def demo(artist, args):
    """One minute from both rides."""
    seed = args.seed or 2
    shots, sounds = [None] * len(DEMO), [None] * len(DEMO)
    for ends in BLIND:
        numbers = [i for i, piece in enumerate(DEMO) if piece[0] == ends]
        found = film_pieces(artist, seed, ends, [DEMO[i][1:] for i in numbers])
        for i, shot, track in zip(numbers, *found):
            shots[i], sounds[i] = shot, track
    for i, track in enumerate(sounds):
        fade_ends(track, 1.0 if i == 0 else DIP, 0.8 if i == len(DEMO) - 1 else DIP)

    film, window = Film(os.path.join(args.out, "demo")), pygame.Surface(SIZE)
    dip = pictures_of(DIP) + 1
    for shot in shots:
        for i, (picture, light) in enumerate(shot):
            fade = min(1.0, (i + 1) / dip, (len(shot) - i) / dip)
            show(window, picture, light * fade)
            film.add(window)
    loudest = film.close(np.concatenate(sounds))
    print(
        f"{film.path}.mp4: {film.pictures / FPS:.1f} s, seed {seed}, "
        f"drawn by {artist.name}, no text, loudest {loudest:.2f}"
    )


def main():
    parser = argparse.ArgumentParser()
    add = parser.add_argument
    add("ends", choices=[*BLIND, "demo"])
    add("--model", default="")
    add("--ae", default="")
    add("--out", default="runs/film")
    add("--seed", type=int, default=2, help="2 is good for both; 0: the first that ends this way")
    add("--plain", action="store_true", help="no text in the picture")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    artist = Network(args.model, args.ae) if args.model else Simulator()
    pygame.display.init()
    pygame.font.init()
    if args.ends == "demo":
        demo(artist, args)
    else:
        whole_ride(artist, args)


if __name__ == "__main__":
    main()
