"""Records a whole round with its sound, played by a script instead of a person.

  python tools/film.py win --model runs/wm3 --ae runs/ae_c --out runs/film          # -> runs/film/win.mp4
  python tools/film.py lose --model runs/wm3 --ae runs/ae_c --out runs/film
  python tools/film.py demo --model runs/wm3 --ae runs/ae_c --out runs/film         # one minute from both rides, without any text

Everything runs through the game's own code: the rules, the smoothing of the mouse, the network that draws, the words and the sounds. Only two
things differ from playing: a script holds the keys and the mouse, and every picture lasts exactly 1/15 of a second. Without --model the 3D
coach draws, to try things out.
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
from lastlocal import game as G             # noqa: E402
from lastlocal import play as P             # noqa: E402
from lastlocal import sound as S            # noqa: E402
from lastlocal import world as W            # noqa: E402

SIZE = 1280, 720
BLIND = {"win": (1, 4, 6), "lose": (2, 5, 6, 7, 8, 9)}          # the cuts, counted from 1, before which this player looks elsewhere

# the demo: which ride, from which second to which. A quiet coach, he is suddenly beside you, the others vanish, he stands alone in the aisle,
# past him and out, and the loss, which ends on his face. Seconds 66 to 70 of the loss are left out: the network draws him badly there.
DEMO = (("lose", 1.4, 8.4), ("lose", 62.0, 66.2), ("lose", 70.1, 74.0), ("win", 97.4, 103.5), ("lose", 106.6, 109.4), ("win", 149.0, 162.0),
        ("lose", 116.6, 138.4))
DIP = .2                                                        # seconds of fade at each end of a piece, like the lights failing


class Hand:
    """A person who knows the rules, or half of them: finds the man, looks round the coach, turns back when the fans slow."""

    def __init__(self, rng, ends):
        self.rng, self.blind, self.cuts, self.was = rng, BLIND[ends], 1, 0.0
        self.away, self.until, self.t = None, 6.0, 0.0

    def act(self, c):
        """-> fwd, right, radians the mouse asks for"""
        self.t += 1 / P.FPS
        b, m, r = c.body, c.scene.man(), self.rng
        if c.over:
            return 0, 0, 0.0, 0.0
        door = W.BAY_X[W.DOOR_BAYS[c.door]]
        real = c.kind in ("cut", "alone")
        if self.was > 0 and c.tell() == 0:
            self.cuts += 1                                              # that one is over
        self.was = c.tell()
        left = c.lit - c.phase
        him = math.atan2(m.z - b.z, m.x - b.x)
        look, fwd, right = him, 0, 0
        blind = real and self.cuts in self.blind and left < 2.8
        walk = None
        if c.stage == 3:
            walk = (door, b.z) if abs(b.x - door) > .2 else (b.x, 2.0)
            look = math.atan2(walk[1] - b.z, walk[0] - b.x) if abs(b.x - door) > .2 or b.z > .5 else math.pi / 2
            if abs(b.x - m.x) > 2.2 and abs(b.x - door) > 2:
                look = him
        elif c.stage == 1 and c.clock > G.DOORWAY + 1.5 and not abs(b.x - door) < .5:
            walk = door, b.z
        elif c.stage == 2 and c.close > 1.0 and self.blind == BLIND["win"] and abs(b.x) < 8:
            walk = b.x - math.copysign(1, m.x - b.x), b.z               # backs away from him, watching
        if c.stage < 3 and (not real or left > 3.8 or blind):           # there is time to look elsewhere
            if self.t > self.until:
                back = self.away is None
                turned = r.uniform(.7, 1.1) if r.random() < .7 else r.uniform(2.7, 3.1)      # along the windows, or behind
                self.away = float(him + r.choice([-1, 1]) * turned) if back else None
                self.until = self.t + float(r.uniform(1.4, 2.4) if back else r.uniform(3.0, 5.0))
            if blind and (self.away is None or self.until < self.t + 3):
                self.away, self.until = float(him + r.choice([-1, 1]) * r.uniform(.8, 1.2)), self.t + 4
            if self.away is not None:
                look = self.away
        else:
            self.away, self.until = None, max(self.until, self.t + 1.5)
        if walk:
            dx, dz = max(-1, min(1, walk[0] - b.x)), max(-1, min(1, walk[1] - b.z))
            f, s = math.cos(b.yaw) * dx + math.sin(b.yaw) * dz, -math.sin(b.yaw) * dx + math.cos(b.yaw) * dz
            n = math.hypot(f, s) + 1e-6
            fwd, right = int(math.copysign(abs(f) / n > .38, f)), int(math.copysign(abs(s) / n > .38, s))
        e = W.wrap(look - b.yaw)
        turn = math.copysign(min(abs(e) * 2.2, 1.7), e) / P.FPS + .004 * math.sin(self.t * 1.7) + .003 * math.sin(self.t * 4.1)
        near = m and c.apart() <= 1 and look == him
        return fwd, right, turn, ((-.02 if near else -.05) - b.pitch) * .12 + .0015 * math.sin(self.t * 2.3)


def ride(seed, ends, each=None):
    """-> the finished round, and how long it stays on screen after its end"""
    c, hand, head = G.Round(seed), Hand(np.random.default_rng([5, seed]), ends), P.Head()
    tail = {"lost": 7.0, "won": 18.0}
    while not (c.over and c.end > tail[c.over]) and c.clock < 240:
        f, r, turn, look = hand.act(c)
        moved = c.step(f, r, *head.follow(turn, look, c.body.pitch))
        if each:
            each(c, moved)
    return c


class Mixer:
    """What the Speaker plays, mixed into an array instead of the loudspeakers."""

    def __init__(self, seed, seconds=300):
        self.d, self.rng, (self.loops, self.single) = S.Director(seed), np.random.default_rng(seed), S.made()
        self.out, self.i, self.n = np.zeros((seconds * S.RATE, 2), np.float32), 0, S.RATE // P.FPS
        self.vol = {k: 0.0 for k in self.loops}

    def picture(self, coach, moved):
        vol, play = self.d.picture(coach, moved, 1 / P.FPS)
        a = self.i * self.n
        at, up = np.arange(a, a + self.n), np.linspace(0, 1, self.n, dtype=np.float32)[:, None]
        for k, v in vol.items():
            self.out[at] += self.loops[k][at % len(self.loops[k])] * (self.vol[k] + (v - self.vol[k]) * up)
            self.vol[k] = v
        for k, *ears in play:
            x = self.single[k][int(self.rng.integers(len(self.single[k])))][:len(self.out) - a]
            self.out[a:a + len(x)] += x * np.array(ears, np.float32)
        self.i += 1

    def save(self, path, pieces=None):
        """pieces: sounds to join, instead of the whole ride"""
        x = self.out[:self.i * self.n] / 32768 if pieces is None else np.concatenate([p / 32768 for p in pieces])
        top = float(np.abs(x).max())
        x = np.where(np.abs(x) > .8, np.sign(x) * (.8 + .19 * np.tanh((np.abs(x) - .8) / .19)), x)       # the few highest peaks are bent, not cut
        with wave.open(path, "wb") as f:
            f.setnchannels(2); f.setsampwidth(2); f.setframerate(S.RATE); f.writeframes((x * 32767).astype("<i2").tobytes())
        return top


class NoWords:
    def draw(self, win, coach):
        pass


class Lamp:
    """Stands in for the coach when a kept picture is shown."""

    def __init__(self, level):
        self.level = level

    def light(self):
        return 1.0

    def glow(self):
        return self.level


class Film:
    """Takes finished pictures and a sound, and makes an mp4 of them."""

    def __init__(self, path):
        self.path, self.n = path, 0
        self.v = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % SIZE, "-r", str(P.FPS), "-i", "-",
                                   "-c:v", "libx264", "-crf", "17", "-preset", "medium", "-pix_fmt", "yuv420p", path + ".silent.mp4"], stdin=subprocess.PIPE)

    def add(self, pg, win):
        self.v.stdin.write(pg.image.tobytes(win, "RGB")); self.n += 1

    def close(self, mix, pieces=None):
        self.v.stdin.close()
        if self.v.wait():
            raise SystemExit("ffmpeg failed")
        top = mix.save(self.path + ".wav", pieces)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", self.path + ".silent.mp4", "-i", self.path + ".wav", "-c:v", "copy", "-c:a", "aac",
                        "-b:a", "192k", "-movflags", "+faststart", self.path + ".mp4"], check=True)
        os.remove(self.path + ".silent.mp4"); os.remove(self.path + ".wav")
        return top


def demo(pg, artist, out, seed):
    """One minute. Between two changes of the coach that no piece shows, nothing is drawn, which saves most of the time."""
    win, shots, sounds = pg.Surface(SIZE), {}, {}
    for ends in ("lose", "win"):
        mine = [(i, a, b) for i, (e, a, b) in enumerate(DEMO) if e == ends]
        starts, k, mix = [], [0], Mixer(seed)
        ride(seed, ends, lambda c, moved: (starts.append(k[0]) if c.changed else None, k.__setitem__(0, k[0] + 1)))
        stop, k[0] = starts[1:] + [1 << 30], 0
        spans = [(p, q) for p, q in zip(starts, stop) if any(p < b * P.FPS and q > a * P.FPS for _, a, b in mine)]

        def each(c, moved):
            now = k[0]; k[0] += 1
            mix.picture(c, moved)
            if any(p <= now < q for p, q in spans) and now < max(b for *_, b in mine) * P.FPS:
                pic = artist.frame(c, moved)
                for i, a, b in mine:
                    if round(a * P.FPS) <= now < round(b * P.FPS):
                        shots.setdefault(i, []).append((pic.copy(), c.light() ** 2 * c.glow()))
        ride(seed, ends, each)
        for i, a, b in mine:
            x = mix.out[round(a * P.FPS) * mix.n:round(b * P.FPS) * mix.n].copy()
            m = int((1.0 if i == 0 else DIP) * S.RATE)
            x[:m] *= np.linspace(0, 1, m)[:, None]; m = int((.8 if i == len(DEMO) - 1 else DIP) * S.RATE); x[-m:] *= np.linspace(1, 0, m)[:, None]
            sounds[i] = x
    film, n = Film(os.path.join(out, "demo")), round(DIP * P.FPS)
    for i in range(len(DEMO)):
        for j, (pic, light) in enumerate(shots[i]):
            P.show(pg, win, pic, Lamp(light * min(1.0, (j + 1) / (n + 1), (len(shots[i]) - j) / (n + 1))), NoWords())
            film.add(pg, win)
    top = film.close(mix, [sounds[i] for i in range(len(DEMO))])
    print(f"{film.path}.mp4: {film.n / P.FPS:.1f} s, seed {seed}, drawn by {artist.name}, no text, loudest {top:.2f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ends", choices=[*BLIND, "demo"])
    p.add_argument("--model", default="")
    p.add_argument("--ae", default="")
    p.add_argument("--out", default="runs/film")
    p.add_argument("--seed", type=int, default=2, help="2 looks good for both; 0: the first one that ends this way")
    p.add_argument("--plain", action="store_true", help="no text in the picture")
    a = p.parse_args()
    import pygame as pg
    os.makedirs(a.out, exist_ok=True)
    artist = P.Network(a.model, a.ae) if a.model else P.Simulator()
    pg.display.init(); pg.font.init()
    if a.ends == "demo":
        return demo(pg, artist, a.out, a.seed or 2)
    want = {"win": "won", "lose": "lost"}[a.ends]
    seed = a.seed or next(s for s in range(1, 200) if (lambda c: c.over == want and c.clock > 118)(ride(s, a.ends)))
    win, words, mix = pg.Surface(SIZE), NoWords() if a.plain else G.Words(pg), Mixer(seed)
    film, log, last = Film(os.path.join(a.out, a.ends + "-plain" * a.plain)), [], [None]

    def each(c, moved):
        P.show(pg, win, artist.frame(c, moved), c, words)
        film.add(pg, win)
        mix.picture(c, moved)
        now = c.kind, c.stage, c.fate if c.phase >= c.lit else None, c.over
        if now != last[0]:
            log.append({"second": round(mix.i / P.FPS, 1), "lights": now[0], "stage": now[1], "he": now[2], "over": now[3], "bays": c.apart()})
            last[0] = now
    c = ride(seed, a.ends, each)
    top = film.close(mix)
    with open(film.path + ".json", "w") as f:
        json.dump({"seed": seed, "drawn by": artist.name, "over": c.over, "seconds": mix.i / P.FPS, "loudest": top, "log": log}, f, indent=1)
    print(f"{film.path}.mp4: {c.over}, {mix.i / P.FPS:.0f} s, seed {seed}, drawn by {artist.name}, loudest {top:.2f}")


if __name__ == "__main__":
    main()
