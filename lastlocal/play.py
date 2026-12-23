"""Play Last Local.

  python -m lastlocal.play                                          # the simulator draws: the 3D coach the footage was made in
  python -m lastlocal.play --model runs/wm --ae runs/ae             # the network draws every picture
  python -m lastlocal.play --free                                   # no rules: walk about for as long as you like

WASD to walk, the mouse to look, R starts again, M turns the sound off and on, F1 shows numbers, Esc gives the mouse back and then
quits. With --free, F fails the lights now. The rules of the round are in game.py.

Plain code moves the player, decides what changes in the dark, draws the fades and makes the sounds. The network only draws lit pictures. After
each failure of the lights it starts afresh from the first picture and eight reference views of the changed coach, which the
simulator still draws; the network that is meant to draw them is not trained yet.
"""
import argparse
import copy
import math
import os
import time

import numpy as np

from . import clips as CL
from . import driver as D
from . import render as R
from . import world as W
from .record import REF

FPS, FADE, DARK = 15, 0.35, 1.3                 # seconds for the lights to go or come, and of darkness
LIT = (8.0, 12.0)                               # seconds between two failures
MOUSE = 0.0022                                  # radians for each mouse count

TURN, TILT, EASE = 3.0, 0.75, 0.33              # the head's fastest turn and tilt, radians a second; how much of the way it goes each picture
UP, DOWN = 0.09, -0.32                          # how far it tilts: the footage hardly ever looks further up or down


class Head:
    """The mouse says where to look and the head follows, as smoothly as in the footage the network learned from. Raw mouse
    movement jerks, reverses and tilts in ways the network has never seen."""

    def __init__(self):
        self.yaw = self.pitch = 0.0                                     # how far there is still to go

    def follow(self, turn, look, pitch):
        """turn, look: radians the mouse asks for in this picture; pitch: how the head is tilted now. -> radians to turn and tilt"""
        far = TURN / FPS / EASE * 1.5                                   # a wild swipe must not keep turning for seconds
        self.yaw = max(-far, min(far, self.yaw + turn))
        self.pitch = max(DOWN - pitch, min(UP - pitch, self.pitch + look))
        a = max(-TURN / FPS, min(TURN / FPS, self.yaw * EASE))
        b = max(-TILT / FPS, min(TILT / FPS, self.pitch * EASE))
        self.yaw -= a; self.pitch -= b
        return a, b


class Coach:
    """The game state: one coach, the player in it, and the lights. Nothing here draws."""

    def __init__(self, seed, mix="ordinary"):
        self.rng = np.random.default_rng(seed)
        self.body = D.Body(float(self.rng.uniform(-W.END_X + .5, W.END_X - .5)))
        self.scene = W.new_scene(self.rng, self.body.x, mix, True)
        self.fan, self.t = 0.0, float(self.rng.uniform(0, 500))
        self.fade, self.dark, self.eye = FADE, DARK, R.EYE
        self.clear_player()
        self.lit, self.phase, self.cuts = self.rng.uniform(*LIT), 0.0, 0
        self.changed, self.new = True, True                             # a new coach to draw

    def clear_player(self):
        """If somebody now stands where the player is, the player stands a little aside."""
        b = self.body
        if W.blocked(self.scene, b.x, b.z):
            near = [(abs(dx) + abs(z - b.z), b.x + dx, z) for dx in np.arange(-3, 3.01, .1) for z in (b.z, 0.0, -.27, .27)]
            b.x, b.z = next(((float(x), float(z)) for _, x, z in sorted(near) if not W.blocked(self.scene, x, z)), (b.x, b.z))

    def fail(self):
        self.phase = max(self.phase, self.lit)

    def light(self):
        """1 lit, 0 dark"""
        p = self.phase - self.lit
        up = 1 - p / self.fade if p < self.fade + self.dark / 2 else (p - self.fade - self.dark) / self.fade
        return max(0.0, min(1.0, 1.0 if p < 0 else up))

    def blow(self):
        """How fast the fans turn, 1 as usual."""
        return 1.0

    def glow(self):
        """How bright the lit picture is shown, on top of `light`."""
        return 1.0

    def mood(self):
        """What the sounds need to know besides the light and the places."""
        m = self.scene.man()
        return {"cut": "hard",                                          # how the lights fail: hard, soft (a blink) or none
                "speed": 1.0, "quiet": 0.0,                             # of the train; 1: everything but him falls silent
                "drip": (m.x, m.z) if m else None, "pause": (.7, 1.9),  # where water drips, and seconds between two drops
                "breath": None, "walks": False}                         # a breath that is not his; whether he walks just now

    def change(self):
        """The middle of the dark. -> the coach as it will be when the lights return"""
        return W.after_dark(self.rng, self.scene, self.body.x)

    def lit_again(self):
        """The lights are fully back: when do they fail next?"""
        self.phase, self.lit = 0.0, self.rng.uniform(*LIT)

    def step(self, fwd, right, turn, look):
        """One picture's worth of time. turn, look: radians. -> what really moved, as the network is told"""
        self.changed, self.new, moved, n = self.new, False, np.zeros(4), D.TICKS // FPS
        before = self.phase
        for _ in range(n):
            moved += self.body.step(self.scene, fwd, right, turn / n, look / n, frozen=self.light() == 0)
            self.fan += self.scene.fan_speed * self.blow() / D.TICKS; self.t += 1 / D.TICKS; self.phase += 1 / D.TICKS
        mid = self.lit + self.fade + self.dark / 2
        if before < mid <= self.phase:                                  # the middle of the dark: now things change
            self.scene = self.change()
            self.clear_player()
            self.body.vx = self.body.vz = 0.0
            self.changed, self.cuts = True, self.cuts + 1
        if self.phase >= self.lit + 2 * self.fade + self.dark:
            self.lit_again()
        return moved

    def ready(self):
        """After the end: may a key start again, and does it start by itself?"""
        return False, False

    def display(self):
        """What the station display says, or None."""

    def whisper(self):
        """-> words close to your ear and what they mean, or None"""

    def pose(self):
        b = self.body
        return np.array((b.x, b.z, b.yaw, b.pitch, self.eye), "f4")

    def told(self, moved):
        """The network's inputs for this picture."""
        f = self.fan * 3
        return np.array((*moved, math.sin(f), math.cos(f), *self.scene.doors), "f4"), R.threat_map(self.scene, *self.pose())


class Simulator:
    """Draws with the renderer that made the footage."""
    name = "3D coach"

    def __init__(self):
        self.rend = R.Renderer()

    def frame(self, c, moved):
        if c.changed:
            self.rend.scene(c.scene, c.cuts)
        b = c.body
        return self.rend.draw(b.x, b.z, b.yaw, b.pitch, c.fan, c.t, c.eye)[0]


class Network:
    """Draws with the trained next-frame model."""
    name = "AI"

    def __init__(self, model, ae, steps=8, own=True, tau=0.2):
        import torch

        from . import model as M
        from .autoencoder import AE
        from .dream import Dream
        from .train import load
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.torch, self.rend = torch, R.Renderer()
        net, ck = load(os.path.join(model, "model.pt") if os.path.isdir(model) else model, dev, torch.bfloat16 if dev == "cuda" else torch.float32)
        self.ae = AE(os.path.join(ae, "ae.pt") if os.path.isdir(ae) else ae, dev)
        self.dream, self.name = Dream(net, steps, tau, own=own), f"AI, step {ck['step']}"
        self.known = self.refs = None                                   # the coach in the reference views, and those views
        ae, dt = self.ae, net.inp.weight.dtype
        ae.dec.to(dt)
        decode = lambda z: M.to_pic(ae.dec((z * ae.std + ae.mean)[None].to(dt))[0])
        if dev == "cuda":
            self.dream.record(decode)
        else:
            self.dream.decoder = decode

    def frame(self, c, moved):
        sig, threat = c.told(moved)
        if c.changed:
            b, same = c.body, c.scene == self.known                     # after a blink the reference views still hold, which saves most of the time
            if not same:
                self.rend.scene(c.scene, c.cuts)
            pics = [] if same else [self.rend.draw(x, z, y, 0.0, c.fan, c.t, R.EYE)[0] for x, z, y in REF]
            first = self.rend.draw(b.x, b.z, b.yaw, b.pitch, c.fan, c.t, c.eye)[0]
            lat = self.ae.encode(np.stack(pics + [first]))
            if not same:
                self.known, self.refs = copy.deepcopy(c.scene), lat[:-1]
            self.dream.reset(self.refs, np.array([(x, z, y, 0.0, R.EYE) for x, z, y in REF], "f4"), seed=c.cuts, things=CL.things(c.scene))
            self.dream.show(lat[-1], sig, threat, c.pose())
            return first
        self.dream.draw(sig, threat, c.pose(), fresh=1)
        return self.dream.pic.cpu().numpy()


def show(pg, win, pic, coach, words):
    """The picture as the player sees it: as bright as the lamps are, as big as the window, with the words over it."""
    light = coach.light() ** 2 * coach.glow()
    if light < 1:
        pic = (pic * light).astype(np.uint8)
    h, w = pic.shape[:2]
    s = pg.image.frombuffer(np.ascontiguousarray(pic).tobytes(), (w, h), "RGB")
    W_, H_ = win.get_size()
    f = min(W_ / w, H_ / h)
    size = int(w * f), int(h * f)
    win.fill((0, 0, 0))
    win.blit(pg.transform.smoothscale(s, size), ((W_ - size[0]) // 2, (H_ - size[1]) // 2))
    words.draw(win, coach)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="", help="a trained next-frame model; without it the simulator draws")
    p.add_argument("--ae", default="", help="the autoencoder it was trained with")
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--refs", action="store_true", help="recall only the reference views, not the network's own pictures")
    p.add_argument("--tau", type=float, default=0.2, help="noise mixed into the network's own past, so that it leans less on its mistakes")
    p.add_argument("--seed", type=int, default=0, help="which coach; 0 is a new one each time")
    p.add_argument("--free", action="store_true", help="no rules and no end: walk about")
    p.add_argument("--mix", default="ordinary", choices=list(W.MIX))
    p.add_argument("--scale", type=int, default=5)
    p.add_argument("--mute", action="store_true", help="no sound")
    p.add_argument("--test", type=float, default=0, help="play by itself for so many seconds and print the frame times")
    a = p.parse_args()
    import pygame as pg
    artist = Network(a.model, a.ae, a.steps, not a.refs, a.tau) if a.model else Simulator()
    seed = a.seed or int(time.time())
    if a.free or a.test:
        begin = lambda n, again=False: Coach(n, a.mix)
    else:
        from .game import Round as begin
    coach, head = begin(seed), Head()
    pg.init()
    h, w = R.RES
    win = pg.display.set_mode((w * a.scale, h * a.scale), pg.RESIZABLE)
    pg.display.set_caption(f"Last Local ({artist.name})")
    font, numbers, held = pg.font.Font(None, 26), bool(a.test), not a.test
    pg.event.set_grab(held); pg.mouse.set_visible(not held); pg.mouse.set_relative_mode(held) if hasattr(pg.mouse, "set_relative_mode") else None
    pg.mouse.get_rel()
    from .game import Words
    words, speaker = Words(pg), None
    if not (a.test or a.mute):
        try:
            from .sound import Speaker
            speaker = Speaker(pg, a.seed)
        except pg.error as e:
            print(f"no sound: {e}")
    due, ms, start = time.perf_counter(), [], time.perf_counter()
    while True:
        may, must = coach.ready()
        restart = (True, True) if must else None                        # (start again, after a loss)
        for e in pg.event.get():
            if e.type == pg.QUIT:
                return
            if e.type == pg.KEYDOWN and e.key == pg.K_ESCAPE:
                if not held:
                    return
                held = False
            elif e.type == pg.MOUSEBUTTONDOWN:
                held = True
            elif e.type == pg.KEYDOWN and e.key == pg.K_F1:
                numbers = not numbers
            elif e.type == pg.KEYDOWN and e.key == pg.K_f and a.free:
                coach.fail()
            elif e.type == pg.KEYDOWN and (e.key == pg.K_r or may and e.key in (pg.K_SPACE, pg.K_RETURN)):
                restart = True, may and coach.over == "lost"
            elif e.type == pg.KEYDOWN and e.key == pg.K_m and speaker:
                speaker.on = not speaker.on
            else:
                continue
            pg.event.set_grab(held); pg.mouse.set_visible(not held)
        if restart:
            seed += 1
            coach, head = begin(seed, restart[1]), Head()
            if speaker:
                speaker.again()
        k, (mx, my) = pg.key.get_pressed(), pg.mouse.get_rel()
        if a.test:                                                      # walks and looks about without anybody there
            t = time.perf_counter() - start
            fwd, right, mx, my = 1, 0, 30 * math.sin(t * .7), 0
            if t > a.test:
                break
        else:
            fwd, right = (k[pg.K_w] or k[pg.K_UP]) - (k[pg.K_s] or k[pg.K_DOWN]), k[pg.K_d] - k[pg.K_a]
            mx, my = (mx, my) if held else (0, 0)
        t0 = time.perf_counter()
        moved = coach.step(fwd, right, *head.follow(mx * MOUSE, -my * MOUSE, coach.body.pitch))
        pic = artist.frame(coach, moved)
        ms.append((time.perf_counter() - t0) * 1000)
        if speaker:
            speaker.picture(coach, moved, 1 / FPS)
        show(pg, win, pic, coach, words)
        if numbers:
            win.blit(font.render(f"{artist.name}   {np.mean(ms[-30:]):.0f} ms a picture   cut {coach.cuts}", True, (170, 180, 190)), (10, 8))
        pg.display.flip()
        due += 1 / FPS
        time.sleep(max(0.0, due - time.perf_counter()))
        due = max(due, time.perf_counter() - 1 / FPS)
    s = sorted(ms[5:])
    print(f"{artist.name}: {len(ms)} pictures, {len(ms) / a.test:.1f} a second, mean {np.mean(s):.1f} ms, p95 {s[int(.95 * len(s))]:.1f}, worst {s[-1]:.1f}, {coach.cuts} cuts")


if __name__ == "__main__":
    main()
