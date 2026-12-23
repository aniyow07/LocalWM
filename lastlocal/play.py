"""Play Last Local.

  python -m lastlocal.play                                    # the simulator draws
  python -m lastlocal.play --model runs/wm3 --ae runs/ae_c    # the network draws every picture
  python -m lastlocal.play --free                             # no rules: just walk about

WASD to walk, the mouse to look, R starts again, M turns the sound off and on, F1 shows numbers, Esc
gives the mouse back and then quits. With --free, F fails the lights now. The simulator is the 3D
coach that the footage was made in. The rules of the round are in game.py.

Plain code moves the player, decides what changes in the dark, draws the fades and makes the sounds.
The network only draws lit pictures; see artists.py.
"""

import argparse
import math
import os
import time

import numpy as np
import pygame

from . import render, sound, synth, world
from .artists import Network, Simulator, trained_file
from .coach import FPS, Coach, Head
from .game import Round

MOUSE = 0.0022  # radians for each mouse count


# ---- what is shown and heard


def show(window, picture, brightness):
    """The picture as big as the window allows. brightness: 1 as it was drawn, 0 black"""
    if brightness < 1:
        picture = (picture * brightness).astype(np.uint8)
    height, width = picture.shape[:2]
    pixels = np.ascontiguousarray(picture).tobytes()
    surface = pygame.image.frombuffer(pixels, (width, height), "RGB")
    window_width, window_height = window.get_size()
    zoom = min(window_width / width, window_height / height)
    size = int(width * zoom), int(height * zoom)
    corner = (window_width - size[0]) // 2, (window_height - size[1]) // 2
    window.fill((0, 0, 0))
    window.blit(pygame.transform.smoothscale(surface, size), corner)


def brightness(coach):
    return coach.light() ** 2 * coach.glow()


class Words:
    """The words over the picture: a small amber display above, a quiet line below."""

    def __init__(self):
        self.shown, self.sign = None, None  # the last text on the display, and its picture

    def draw(self, window, coach):
        text, whisper = coach.display(), coach.whisper()
        if text:
            self._draw_display(window, text)
        if whisper:
            self._draw_whisper(window, *whisper)

    def _draw_display(self, window, text):
        width, height = window.get_size()
        if self.shown != (text, width):
            self.shown, self.sign = (text, width), self._make_sign(text, width)
        sign_width, sign_height = self.sign.get_size()
        x, y, pad = (width - sign_width) // 2, height // 24, sign_height // 3
        frame = x - 2 * pad, y - pad, sign_width + 4 * pad, sign_height + 2 * pad
        pygame.draw.rect(window, (8, 6, 4), frame, border_radius=4)
        window.blit(self.sign, (x, y))

    @staticmethod
    def _make_sign(text, window_width):
        """Hard-edged letters, enlarged, so that they look like lamps."""
        font = pygame.font.Font(None, 16)
        # one by one: a small font spaces them badly
        letters = [font.render(letter, False, (255, 160, 40)) for letter in text]
        width = sum(letter.get_width() + 1 for letter in letters)
        sign = pygame.Surface((width, letters[0].get_height()), pygame.SRCALPHA)
        x = 0
        for letter in letters:
            sign.blit(letter, (x, 0))
            x += letter.get_width() + 1
        zoom = max(1, min(4, int(window_width * 0.8 / width)))
        return pygame.transform.scale(sign, (width * zoom, sign.get_height() * zoom))

    @staticmethod
    def _draw_whisper(window, words, meaning):
        width, height = window.get_size()
        y = int(height * 0.80)
        for text, size, colour in (
            (words, height // 15, (205, 212, 220)),
            (meaning, height // 22, (150, 158, 168)),
        ):
            if text:
                font = pygame.font.Font(None, size)
                font.set_italic(text is words)
                line, shadow = font.render(text, True, colour), font.render(text, True, (0, 0, 0))
                x = (width - line.get_width()) // 2
                window.blit(shadow, (x + 2, y + 2))
                window.blit(line, (x, y))
            y += int(size * 1.1)


class Speaker:
    """Plays what sound.Director decides."""

    def __init__(self, seed=0):
        self.director, self.rng = sound.Director(seed), np.random.default_rng(seed)
        self.on = True
        self.swell = None  # the channel on which the swell is playing
        pygame.mixer.init(synth.RATE, -16, 2, 512)
        pygame.mixer.set_num_channels(24)
        pygame.mixer.set_reserved(6)
        loops, single = synth.load()
        self.single = {
            name: [pygame.sndarray.make_sound(np.ascontiguousarray(wave)) for wave in waves]
            for name, waves in single.items()
        }
        self.loops = {}
        for i, (name, wave) in enumerate(loops.items()):
            channel = pygame.mixer.Channel(i)
            channel.play(pygame.sndarray.make_sound(wave), loops=-1, fade_ms=1500)
            channel.set_volume(0)
            self.loops[name] = channel

    def start_again(self):
        """A new round."""
        self.director = sound.Director(int(self.rng.integers(1 << 30)))

    def picture(self, coach, moved):
        """Called once for each picture."""
        volumes, starts = self.director.picture(coach, moved, 1 / FPS)
        for name, volume in volumes.items():
            self.loops[name].set_volume(volume * self.on)
        if self.on:
            for name, left, right in starts:
                self._start(name, left, right)

    def _start(self, name, left, right):
        if name == "fail" and self.swell:  # F cuts the swell short
            self.swell.fadeout(40)
            self.swell = None
        channel = pygame.mixer.find_channel()
        if not channel:
            return
        if name == "swell":
            self.swell = channel
        elif channel is self.swell:
            self.swell = None
        waves = self.single[name]
        channel.play(waves[int(self.rng.integers(len(waves)))])
        channel.set_volume(left, right)


# ---- the window


class Game:
    def __init__(self, args, artist):
        self.args, self.artist = args, artist
        self.seed = args.seed or int(time.time())
        self.coach, self.head = self._new_coach(again=False), Head()

        pygame.init()
        height, width = render.RESOLUTION
        size = width * args.scale, height * args.scale
        self.window = pygame.display.set_mode(size, pygame.RESIZABLE)
        pygame.display.set_caption(f"Last Local ({artist.name})")
        self.words, self.font = Words(), pygame.font.Font(None, 26)
        self.speaker = None if args.test or args.mute else self._open_speaker()

        self.numbers = bool(args.test)  # whether F1's numbers are shown
        self.milliseconds = []  # what each picture took
        self._hold_mouse(not args.test)
        if hasattr(pygame.mouse, "set_relative_mode"):
            pygame.mouse.set_relative_mode(self.mouse_held)
        pygame.mouse.get_rel()
        self.start = time.perf_counter()

    def _new_coach(self, again):
        if self.args.free or self.args.test:
            return Coach(self.seed, self.args.mix)
        return Round(self.seed, again)

    def _open_speaker(self):
        try:
            return Speaker(self.args.seed)
        except pygame.error as error:
            print(f"no sound: {error}")

    def _hold_mouse(self, held):
        self.mouse_held = held
        pygame.event.set_grab(held)
        pygame.mouse.set_visible(not held)

    def run(self):
        """-> whether it ran to the end of --test"""
        due = time.perf_counter()
        while self._handle_events():
            if self.args.test and time.perf_counter() - self.start > self.args.test:
                return True
            self._next_picture()
            due += 1 / FPS
            time.sleep(max(0.0, due - time.perf_counter()))
            due = max(due, time.perf_counter() - 1 / FPS)  # after a delay, do not hurry to catch up
        return False

    def _handle_events(self):
        """The keys that do something once, and the mouse button. -> False to quit"""
        may_restart, must_restart = self.coach.ready()
        restart = must_restart
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.MOUSEBUTTONDOWN:
                self._hold_mouse(True)
            if event.type != pygame.KEYDOWN:
                continue
            if event.key == pygame.K_ESCAPE:
                if not self.mouse_held:
                    return False
                self._hold_mouse(False)
            elif event.key == pygame.K_F1:
                self.numbers = not self.numbers
            elif event.key == pygame.K_f and self.args.free:
                self.coach.fail()
            elif event.key == pygame.K_m and self.speaker:
                self.speaker.on = not self.speaker.on
            elif event.key == pygame.K_r:
                restart = True
            elif event.key in (pygame.K_SPACE, pygame.K_RETURN) and may_restart:
                restart = True
        if restart:
            self._restart(again=may_restart and self.coach.over == "lost")
        return True

    def _restart(self, again):
        """again: a second try, which starts just before the station."""
        self.seed += 1
        self.coach, self.head = self._new_coach(again), Head()
        if self.speaker:
            self.speaker.start_again()

    def _controls(self):
        """-> forward, right, and how far the mouse moved to the right and down"""
        mouse_x, mouse_y = pygame.mouse.get_rel()
        if self.args.test:  # walks and looks about without anybody there
            seconds = time.perf_counter() - self.start
            return 1, 0, 30 * math.sin(seconds * 0.7), 0
        keys = pygame.key.get_pressed()
        forward = keys[pygame.K_w] or keys[pygame.K_UP]
        backward = keys[pygame.K_s] or keys[pygame.K_DOWN]
        if not self.mouse_held:
            mouse_x = mouse_y = 0
        return forward - backward, keys[pygame.K_d] - keys[pygame.K_a], mouse_x, mouse_y

    def _next_picture(self):
        forward, right, mouse_x, mouse_y = self._controls()
        coach = self.coach
        start = time.perf_counter()
        turn, look = self.head.follow(mouse_x * MOUSE, -mouse_y * MOUSE, coach.body.pitch)
        moved = coach.step(forward, right, turn, look)
        picture = self.artist.frame(coach, moved)
        self.milliseconds.append((time.perf_counter() - start) * 1000)

        if self.speaker:
            self.speaker.picture(coach, moved)
        show(self.window, picture, brightness(coach))
        self.words.draw(self.window, coach)
        if self.numbers:
            recent = np.mean(self.milliseconds[-30:])
            text = f"{self.artist.name}   {recent:.0f} ms a picture   cut {coach.cuts}"
            self.window.blit(self.font.render(text, True, (170, 180, 190)), (10, 8))
        pygame.display.flip()

    def report(self):
        """What --test found."""
        count, times = len(self.milliseconds), sorted(self.milliseconds[5:])
        return (
            f"{self.artist.name}: {count} pictures, {count / self.args.test:.1f} a second, "
            f"mean {np.mean(times):.1f} ms, p95 {times[int(0.95 * len(times))]:.1f}, "
            f"worst {times[-1]:.1f}, {self.coach.cuts} cuts"
        )


def main():
    parser = argparse.ArgumentParser()
    add = parser.add_argument
    add("--model", default="", help="a trained next-frame model; without it the simulator draws")
    add("--ae", default="", help="the autoencoder it was trained with")
    add("--steps", type=int, default=8, help="passes a picture")
    add("--refs", action="store_true", help="recall only the reference views, not its own pictures")
    add("--tau", type=float, default=0.2, help="noise mixed into the network's own past")
    add("--seed", type=int, default=0, help="which coach; 0 is a new one each time")
    add("--free", action="store_true", help="no rules and no end: walk about")
    add("--mix", default="ordinary", choices=list(world.MIX), help="the kind of coach, with --free")
    add("--scale", type=int, default=5, help="how many times larger the window is than the picture")
    add("--mute", action="store_true", help="no sound")
    add("--test", type=float, default=0, help="play by itself for so many seconds, print the times")
    args = parser.parse_args()
    if args.model:
        for path, name in ((args.model, "model.pt"), (args.ae, "ae.pt")):
            if not os.path.isfile(trained_file(path, name)):
                parser.error(
                    f"no trained network at '{path}' (see README.md). "
                    "Without --model the 3D coach draws."
                )
        artist = Network(args.model, args.ae, args.steps, not args.refs, args.tau)
    else:
        artist = Simulator()
    game = Game(args, artist)
    if game.run():
        print(game.report())


if __name__ == "__main__":
    main()
