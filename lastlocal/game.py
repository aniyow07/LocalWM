"""The three-minute round: when he moves, how you lose, how you get out.

He moves only when the lights fail. If you were looking at him just before, he stays where he is, but only twice in a row. If not, he
comes nearer. If he was already beside you, he takes you. At a station, stand in the doorway that the display names and he goes back.
At the last stop the open doors are behind him, and you have to walk past.

Plain code decides all of it. Nothing here looks at the picture that the network drew. The numbers below are meant to be changed.
"""
import copy
import math

import numpy as np

from . import driver as D
from . import render as R
from . import world as W
from .play import FADE, FPS, Coach

HOLD, WATCH, HOLDS = math.radians(15), 0.5, 2   # how near the middle of your view, for how long before the cut, how often in a row
TELL = {1: 2.0, 2: 1.6, 3: 1.2}                 # seconds of warning before the lights fail: the fans slow and the light sinks
CLOSEST = {1: 2, 2: 1, 3: 1}                    # bays: no nearer than this. He can take you only from stage 2 on
START, FAR, CATCH_UP = 4, 4, 3                  # bays away: at first; after you stood in the doorway; at most, after a missed cut in stage 2
BESIDE, FACE = 1.7, 0.62                        # metres in front of you: when he is one bay away, and when he takes you
REACH, NOTICE = 3.0, 1.0                        # he can take you only from this many metres, after this many seconds there in the light
FLASH = 1.5, 2.0                                # seconds after he takes you: the lights come back, for this long
WALK_OUT, HURRY = 1.5, 6.0                      # the lights hold this many times the walk to the last door, then fail this often (seconds)
STANDS = .85                                    # how often he stands. Seated, the benches hide him
JITTER = 1.5                                    # seconds a cut may come early or late

# cut: he may move. blink: nothing changes, it only gives the network a fresh picture. alone: a cut after which the others are gone.
RUN = ((10, "blink"), (20, "cut"), (28, "blink"), (36, "cut"), (50, "cut"), (64, "cut"), (75, "stop"), (84, "go"),
       (92, "blink"), (100, "alone"), (110, "cut"), (120, "cut"), (132, "cut"), (142, "cut"), (150, "exit"))
RETRY = 54                                      # after a loss the round starts here, just before the doorway is named
DOORWAY = 60                                    # when the display names it
LENGTHS = {"cut": (FADE, 1.3), "alone": (FADE, 2.0), "blink": (.10, .35), "stop": (.15, .8), "go": (.15, .6), "exit": (.15, 1.2)}

DISPLAY = ((.5, 7, "NEXT STATION: DADAR"), (24, 32, "PLEASE KEEP AN EYE ON YOUR FELLOW PASSENGER"),
           (93, 104, "THERE IS ONLY ONE PASSENGER IN THIS COACH"))
WHISPER = ((104.5, 109, "Mat mudna.", "Don't turn around."),)
WHY = {"missed": "The lights failed and you weren't watching him.", "waited": "He only waits twice. Then you have to get away from him."}


class Round(Coach):
    """One ride. `over` is None while it lasts, then "lost" or "won", and `end` counts the seconds since."""

    def __init__(self, seed, again=False):
        super().__init__(seed)
        self.clock, self.stage, self.kind = float(RETRY if again else 0), 1, "blink"
        self.again, self.over, self.end, self.why = again, None, 0.0, "missed"
        self.close = 0.0
        self.watch, self.holds, self.fate, self.asked = 0.0, 0, None, -1.0
        self.todo = [(t + (self.rng.uniform(-JITTER, JITTER) if k in ("cut", "alone") else 0), k) for t, k in RUN if t > self.clock]
        side = float(self.rng.choice([-1, 1]))                          # he is ahead of you, and there is room behind
        self.body.x, self.body.z, self.body.yaw = side * W.BAY_X[2], 0.0, 0.0 if side > 0 else math.pi
        self.scene = self._board()
        self.door = min((0, 1), key=lambda i: (abs(W.bay_of(self.body.x) - W.DOOR_BAYS[i]) < 1, self.rng.random()))   # the one you are not in
        self.next()
        self.phase = -1.5                                               # it starts in the dark

    # ---- the coach

    def _board(self):
        """Five passengers, and him in plain view ahead."""
        sc, here = W.new_scene(self.rng, self.body.x, "ordinary", False), W.bay_of(self.body.x)
        sc.people = [p for p in sc.people if not p.standing][:5]
        sc.bags = [b for b in sc.bags if not b.his][:2]
        sc.doors, sc.fan_speed = [0.0, 0.0], 4.0
        ahead = 1 if math.cos(self.body.yaw) > 0 else -1
        bay = here + ahead * (START if not self.again else CATCH_UP)
        m = W._white_shirt("man")
        m.x, m.z, m.yaw = W.BAY_X[bay], .36 * float(self.rng.choice([-1, 1])), math.pi if ahead > 0 else 0.0
        sc.people.append(m); sc.bags.append(W.his_bag(m))
        sc.lamps[bay] = max(sc.lamps[bay], .95)
        return sc

    def apart(self):
        """Bays between you and him."""
        m = self.scene.man()
        return abs(W.bay_of(m.x) - W.bay_of(self.body.x)) if m else 9

    def _put(self, sc, far, side=0):
        """Him, so many bays from you. side: 1 or -1 along the coach, 0 to choose."""
        m, here, px = sc.man(), W.bay_of(self.body.x), self.body.x
        ahead = 1 if math.cos(self.body.yaw) > 0 else -1
        was = 1 if m.x > px else -1
        side = side or (was if self.rng.random() < .65 else -was)
        sc.bags = [b for b in sc.bags if not b.his]
        if far <= 1:                                                    # beside you, and where you are looking
            side = ahead if abs(px + ahead * BESIDE) <= 8.5 else -ahead
            m.seat, m.x, m.z, m.yaw = -1, px + side * BESIDE, .36 * float(self.rng.choice([-1, 1])), math.pi if side > 0 else 0.0
        else:
            while far > 1 and not any(0 <= here + s * far < W.BAYS for s in (side, -side)):
                far -= 1
            bay = here + side * far if 0 <= here + side * far < W.BAYS else here - side * far
            m.seat, m.x = -1, 99.0
            W.place_man(self.rng, sc, m, px, bay, bool(self.rng.random() < STANDS))
        if self.rng.random() < .75:
            sc.bags.append(W.his_bag(m))

    def _others(self, sc):
        """Now and then somebody is gone, and the bag may stay."""
        for p in [p for p in sc.people if p.kind == "passenger" and not p.standing]:
            if self.rng.random() < .15:
                sc.people.remove(p)
                if self.rng.random() < .5:
                    sc.bags.append(W.Bag(p.x, .47, p.z, int(self.rng.integers(3)), int(self.rng.integers(3))))

    # ---- the lights

    def next(self):
        """What the lights do next, and when."""
        if not self.todo:                                               # you did not get off in time
            self.todo = [(self.clock + HURRY + self.rng.uniform(-1, 1), "cut")]
        at, self.kind = self.todo.pop(0)
        self.phase, self.lit = 0.0, max(1.5, at - self.clock)
        self.fade, self.dark = LENGTHS[self.kind]

    lit_again = next

    def tell(self):
        """0 to 1 over the last seconds before a cut that he can use. It never lies, and a blink has none."""
        left = self.lit - self.phase
        return 0.0 if self.over or self.kind not in ("cut", "alone") or left < 0 else max(0.0, 1 - left / TELL[self.stage])

    def blow(self):
        return 1 - .9 * self.tell()

    def glow(self):
        return 1 - .3 * self.tell()

    def light(self):
        if self.over == "lost":
            return float(FLASH[0] <= self.end < FLASH[1])
        if self.over == "won":
            e = self.end
            return max(0.0, 1 - e) if e < 4 else max(0.0, min(1.0, (e - 5) / 1.5)) if e < 14 else 0.0
        return 0.0 if self.phase < 0 else super().light() * min(1.0, self.phase / 1.5 if self.cuts == 0 else 1.0)

    def mood(self):
        b, m, real = self.body, super().mood(), self.kind in ("cut", "alone")
        m["cut"] = "none" if self.over == "won" or self.phase < 0 else "hard" if real or self.over else "soft"
        m["speed"] = float(not (self.kind == "go" and self.stage == 1 or self.stage == 3))
        if self.holds == HOLDS:                                         # he will not wait a third time
            m["pause"] = (.35, .8)
        m["walks"] = self.fate == "nearer" and self.light() == 0 and self.phase > self.lit and not self.over
        if self.over == "lost":
            m["quiet"] = float(self.end > 2)
        elif self.over == "won":
            m["quiet"], m["speed"] = float(1 < self.end < 4.5 or self.end > 14), float(self.end > 4)
            m["drip"] = (b.x, b.z) if self.end > 4.4 else None          # now it is you
        elif self._behind():
            m["quiet"], m["breath"] = 1.0, (b.x - .8 * math.cos(b.yaw), b.z - .8 * math.sin(b.yaw))
        return m

    def _behind(self):
        """Everything falls silent but a breath behind you."""
        return any(a - 1 <= self.clock < b for a, b, *_ in WHISPER)

    def way(self, x, z=0.0):
        """Where something is, for the display."""
        dx, dz = x - self.body.x, z - self.body.z
        a = W.wrap(math.atan2(dz, dx) - self.body.yaw)
        side = "AHEAD" if abs(a) < math.pi / 4 else "BEHIND YOU" if abs(a) > 3 * math.pi / 4 else "TO YOUR RIGHT" if a > 0 else "TO YOUR LEFT"
        return f"{side}, {max(1, round(math.hypot(dx, dz)))} M"

    def in_doorway(self):
        return abs(self.body.x - W.BAY_X[W.DOOR_BAYS[self.door]]) <= 1.0

    def seen(self):
        """He is near the middle of your view."""
        m, b = self.scene.man(), self.body
        if m is None:
            return False
        d = math.hypot(m.x - b.x, m.z - b.z)
        return abs(W.wrap(math.atan2(m.z - b.z, m.x - b.x) - b.yaw)) <= HOLD + math.atan2(.2, d)

    # ---- the rules

    def fails(self):
        """The instant the lights fail: what will he do?"""
        if self.kind not in ("cut", "alone"):
            return None
        held = self.watch >= WATCH
        if held and self.holds < HOLDS:
            self.holds += 1
            return "stays"
        self.why, self.holds = "waited" if held else "missed", 0
        return "takes" if self.stage > 1 and self.close >= NOTICE else "nearer"

    def change(self):
        sc = copy.deepcopy(self.scene)
        if self.kind in ("cut", "alone"):
            if self.fate == "takes":
                return self._take(sc)
            if self.fate == "nearer":
                old, far = sc.man(), self.apart() - 1
                x, z, y = old.x, old.z, 0.0 if old.standing else .47
                behind = -1 if math.cos(self.body.yaw) > 0 else 1
                first = self.stage == 1 and self.cuts > 2               # he is gone, his bag is still there, and something rustles behind you
                self._put(sc, max(CLOSEST[self.stage], far if self.stage == 1 else min(far, CATCH_UP)), behind if first else 0)
                if first:
                    sc.bags = [b for b in sc.bags if not b.his] + [W.Bag(x, y, z, 3, his=True)]
            if self.kind == "alone":
                for p in [p for p in sc.people if p.kind == "passenger"]:
                    sc.people.remove(p)
                    if not p.standing and self.rng.random() < .4:
                        sc.bags.append(W.Bag(p.x, .47, p.z, int(self.rng.integers(3)), int(self.rng.integers(3))))
            else:
                self._others(sc)
        elif self.kind == "stop":
            sc.doors[self.door] = 1.0
            if self.in_doorway():
                self._put(sc, FAR)
            else:
                self._put(sc, max(1, self.apart() - 2))
        elif self.kind == "go":
            sc.doors, self.stage = [0.0, 0.0], 2
        elif self.kind == "exit":
            self._last_stop(sc)
        taken = {(round(W.SEATS[t].x, 2), round(W.SEATS[t].z, 2)) for t in sc.taken()}
        sc.bags = [b for b in sc.bags if b.y != .47 or (round(b.x, 2), round(b.z, 2)) not in taken]
        return sc

    def _last_stop(self, sc):
        """The doors are open, and he is between you and them."""
        self.stage, here, m = 3, W.bay_of(self.body.x), sc.man()
        self.door = max((0, 1), key=lambda i: (abs(W.DOOR_BAYS[i] - here), (W.BAY_X[W.DOOR_BAYS[i]] - self.body.x) * (m.x - self.body.x) > 0))
        x = W.BAY_X[W.DOOR_BAYS[self.door]]
        side = 1 if x > self.body.x else -1
        sc.doors[self.door] = 1.0
        sc.bags = [b for b in sc.bags if not b.his]
        m.seat, m.x, m.z, m.yaw = -1, self.body.x + (x - self.body.x) * .55, .44, math.pi if side > 0 else 0.0
        sc.bags.append(W.his_bag(m))
        self.holds = 0
        self.todo = [(self.clock + self.dark + WALK_OUT * abs(x - self.body.x) / 1.1 + 2, "cut")]

    def _take(self, sc):
        """He is in front of your face. The lights come back for half a second, and then not again."""
        self.over, self.end, b, m = "lost", 0.0, self.body, sc.man()
        side = 1 if math.cos(b.yaw) > 0 else -1
        side = side if abs(b.x + side * FACE) < 8.6 else -side
        b.z = max(-.1, min(.1, b.z))
        m.seat, m.x, m.z, m.yaw = -1, b.x + side * FACE, b.z, math.pi if side > 0 else 0.0
        b.yaw, b.pitch = math.pi if side < 0 else 0.0, 0.0
        sc.people = [m]
        sc.bags = [b for b in sc.bags if not b.his]
        return sc

    def _his_seat(self):
        """You sit where he sat, wet, with a bag by your feet. Somebody gets on."""
        sc = W.new_scene(self.rng, 0.0, "empty", False)
        near = [s for s in W.SEATS if s.bay in (3, 5) and abs(s.z) < 1]
        seat = near[int(self.rng.integers(len(near)))]
        sc.seated_view, sc.doors, sc.fan_speed = seat.id, [0.0, 0.0], 4.0
        c = math.cos(seat.yaw)
        sc.people = [W.Person("passenger", -1, seat.x + 3.4 * c, 0.0, math.pi if c > 0 else 0.0, "blue", 1)]
        sc.bags = [W.Bag(seat.x + c * .55, 0.0, seat.z - math.copysign(.12, seat.z), 3)]
        sc.lamps = [max(.8, v) for v in sc.lamps]
        self.body.x, self.body.z, self.body.yaw, self.body.pitch, self.eye = seat.x, seat.z, seat.yaw, 0.0, R.SEATED_EYE
        self.body.vx = self.body.vz = 0.0
        self.scene, self.changed = sc, True

    def _squeeze(self, moved):
        """Somebody stands in the way: you slip past on the free side, as people do in a train."""
        b = self.body
        for p in self.scene.people:
            if p.standing and math.hypot(p.x - b.x, p.z - b.z) < .55:
                dz = -math.copysign(.5 / FPS, p.z)
                if not W.blocked(self.scene, b.x, b.z + dz):
                    b.z += dz
                    moved[0] += math.sin(b.yaw) * dz; moved[1] += math.cos(b.yaw) * dz

    def step(self, fwd, right, turn, look):
        """As in Coach."""
        dt = 1 / FPS
        if self.over:
            before, self.end = self.end, self.end + dt
            stuck = self.over == "lost" or self.end < 4.6
            self.changed, self.new, moved, n = self.new, False, np.zeros(4), D.TICKS // FPS
            for _ in range(n):
                moved += self.body.step(self.scene, 0, 0, 0 if stuck else turn / n, 0 if stuck else look / n, frozen=True)
                self.fan += self.scene.fan_speed / D.TICKS; self.t += 1 / D.TICKS
            if self.over == "won" and before < 4.4 <= self.end:
                self._his_seat()
            elif self.over == "lost" and before < FLASH[0] - dt <= self.end:
                self.changed = True                                     # a fresh picture of his face
            return moved
        was = self.phase
        moved = super().step(fwd if was >= 0 else 0, right if was >= 0 else 0, turn, look)
        self.clock += dt
        if self.over:
            return moved
        if (fwd or right) and math.hypot(moved[0], moved[1]) < .01:
            self._squeeze(moved)
        if was < self.lit <= self.phase:
            self.fate = self.fails()
        m, b = self.scene.man(), self.body
        if self.light() == 1:
            self.watch = self.watch + dt if self.seen() else 0.0
            self.close = self.close + dt if self.apart() <= 1 and math.hypot(m.x - b.x, m.z - b.z) < REACH else 0.0
        if self.stage == 3:
            x = W.BAY_X[W.DOOR_BAYS[self.door]]
            if self.asked < 0 and (b.x - m.x) * (x - m.x) > 0:          # you are past him
                self.asked = self.clock
            if self.light() > 0 and abs(b.x - x) < .8 and abs(b.z) > 1.0:
                self.over, self.end = "won", 0.0
        return moved

    # ---- words

    def display(self):
        """What the station display says now, or None."""
        if self.over == "lost":
            return "THANK YOU FOR TRAVELLING WITH US" if self.end > 3.2 else None
        if self.over == "won":
            return "NEXT STATION: DADAR" if 3 < self.end < 9 else "LAST LOCAL" if self.end > 15 else None
        if self.stage == 3:
            return "LAST STOP: DADAR. DOORS OPEN " + self.way(W.BAY_X[W.DOOR_BAYS[self.door]])
        if DOORWAY <= self.clock and self.stage == 1 and self.kind != "go":
            return "DADAR. STAND IN THE DOORWAY " + ("HERE. STAY" if self.in_doorway() else self.way(W.BAY_X[W.DOOR_BAYS[self.door]]))
        if self.kind == "go" and self.stage == 1:
            return "DADAR"
        if self.again and self.clock < DOORWAY:
            return DISPLAY[1][2]
        return next((s for a, b, s in DISPLAY if a <= self.clock < b), None)

    def whisper(self):
        """-> the words close to your ear and what they mean, or None"""
        if self.over == "won":
            return ("", "The dripping is coming from you.") if 9 < self.end < 14 else ("", "R: ride again") if self.end > 16 else None
        if self.over == "lost":
            return ("", WHY[self.why]) if self.end > 3.2 else None
        if 0 <= self.asked and self.clock < self.asked + 4:
            return "Utarna hai kya?", "Are you getting off?"
        return next((s for a, b, *s in WHISPER if a <= self.clock < b), None)

    def ready(self):
        """After a loss: may a key start the next try, and does it start by itself?"""
        return self.over is not None and self.end > (3.2 if self.over == "lost" else 15), self.over == "lost" and self.end > 9


class Words:
    """Draws them over the picture: a small amber display above, a quiet line below."""

    def __init__(self, pg):
        self.pg, self.last, self.kept = pg, None, {}

    def _led(self, text, wide):
        """Hard-edged letters, enlarged, so that they look like lamps."""
        key = text, wide
        if self.last != key:
            pg = self.pg
            letters = [pg.font.Font(None, 16).render(ch, False, (255, 160, 40)) for ch in text]      # one by one: a small font spaces them badly
            small = pg.Surface((sum(x.get_width() + 1 for x in letters), letters[0].get_height()), pg.SRCALPHA)
            x = 0
            for ch in letters:
                small.blit(ch, (x, 0)); x += ch.get_width() + 1
            k = max(1, min(4, int(wide * .8 / small.get_width())))
            self.last, self.sign = key, pg.transform.scale(small, (small.get_width() * k, small.get_height() * k))
        return self.sign

    def draw(self, win, coach):
        pg, (w, h) = self.pg, win.get_size()
        text, low = coach.display(), coach.whisper()
        if text:
            s = self._led(text, w)
            x, y, pad = (w - s.get_width()) // 2, h // 24, s.get_height() // 3
            pg.draw.rect(win, (8, 6, 4), (x - 2 * pad, y - pad, s.get_width() + 4 * pad, s.get_height() + 2 * pad), border_radius=4)
            win.blit(s, (x, y))
        if low:
            y = int(h * .80)
            for t, size, c in ((low[0], h // 15, (205, 212, 220)), (low[1], h // 22, (150, 158, 168))):
                if t:
                    f = pg.font.Font(None, size); f.set_italic(size == h // 15)
                    s = f.render(t, True, c)
                    win.blit(f.render(t, True, (0, 0, 0)), ((w - s.get_width()) // 2 + 2, y + 2)); win.blit(s, ((w - s.get_width()) // 2, y))
                y += int(size * 1.1)
