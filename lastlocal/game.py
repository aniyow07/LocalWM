"""The three-minute round: when he moves, how you lose, how you get out.

He moves only when the lights fail. If you were looking at him just before, he stays where he is,
but only twice in a row. If not, he comes nearer. If he was already beside you, he takes you. At a
station, stand in the doorway that the display names and he goes back. At the last stop the open
doors are behind him, and you have to walk past.

Plain code decides all of it. Nothing here looks at the picture that the network drew. The numbers
below are meant to be changed.
"""

import copy
import math

import numpy as np

from . import driver, render, world
from .coach import FADE, FPS, Coach

# What the lights do, and when, in seconds. In a "cut" he may move. A "blink" changes nothing: it
# only gives the network a fresh picture. "alone" is a cut after which the others are gone. The
# train stands at a station from "stop" to "go".
SCHEDULE = (
    (10, "blink"),
    (20, "cut"),
    (28, "blink"),
    (36, "cut"),
    (50, "cut"),
    (64, "cut"),
    (75, "stop"),
    (84, "go"),
    (92, "blink"),
    (100, "alone"),
    (110, "cut"),
    (120, "cut"),
    (132, "cut"),
    (142, "cut"),
    (150, "exit"),
)
HIS_CUTS = ("cut", "alone")  # the ones in which he may move
JITTER = 1.5  # seconds one of his cuts may come early or late
DOORWAY = 60  # when the display names the doorway
RETRY = 54  # after a loss the round starts here, just before that

# Seconds for the lights to go or to come back, and of darkness in between
LENGTHS = {
    "cut": (FADE, 1.3),
    "alone": (FADE, 2.0),
    "blink": (0.10, 0.35),
    "stop": (0.15, 0.8),
    "go": (0.15, 0.6),
    "exit": (0.15, 1.2),
}

# Holding him: how near the middle of your view he has to be, for how long before the cut, and how
# often in a row it works
HOLD_ANGLE, HOLD_SECONDS, HOLDS = math.radians(15), 0.5, 2

# The round has three stages: 1 before the station, 2 after it, 3 at the last stop.
# For so many seconds before a cut the fans slow and the light sinks.
WARNING = {1: 2.0, 2: 1.6, 3: 1.2}
# He comes no nearer than this many bays. He can take you only from stage 2 on.
CLOSEST = {1: 2, 2: 1, 3: 1}

START = 4  # how many bays away he is at first
FAR = 4  # and after you stood in the doorway
CATCH_UP = 3  # and at most after a missed cut from stage 2 on
BESIDE, FACE = 1.7, 0.62  # metres in front of you: when he is one bay away, and when he takes you
# He takes you only from this many metres, after this many seconds there in the light.
REACH, NOTICE = 3.0, 1.0
STANDS = 0.85  # how often he stands. Seated, the benches hide him

FLASH_START, FLASH_END = 1.5, 2.0  # seconds after he takes you between which the lights come back
WALK_OUT = 1.5  # at the last stop the lights hold for this many times the walk to the door
HURRY = 6.0  # after that they fail this often, in seconds

EYE_ON_PASSENGER = "PLEASE KEEP AN EYE ON YOUR FELLOW PASSENGER"
DISPLAY = (  # from when to when, in seconds
    (0.5, 7, "NEXT STATION: DADAR"),
    (24, 32, EYE_ON_PASSENGER),
    (93, 104, "THERE IS ONLY ONE PASSENGER IN THIS COACH"),
)
WHISPER_START, WHISPER_END = 104.5, 109
WHISPER = "Mat mudna.", "Don't turn around."
WHY = {
    "missed": "The lights failed and you weren't watching him.",
    "waited": "He only waits twice. Then you have to get away from him.",
}


def door_x(door):
    """Where a pair of doors is along the coach. door: 0 or 1"""
    return world.BAY_X[world.DOOR_BAYS[door]]


class Round(Coach):
    """One ride. `over` is None while it lasts, then "lost" or "won"."""

    def __init__(self, seed, again=False):
        """again: after a loss, a shorter round that starts just before the station."""
        super().__init__(seed)
        self.again = again
        self.clock = float(RETRY if again else 0)  # seconds
        self.stage = 1
        self.over, self.since_end = None, 0.0
        self.why = "missed"  # the reason for a loss: a key of WHY

        self.kind = "blink"  # what the lights do next: a key of LENGTHS
        self.fate = None  # what he did in the last cut: "stays", "nearer" or "takes"
        self.watched = 0.0  # for how many seconds you have looked at him
        self.holds = 0  # how often in a row that has held him
        self.beside = 0.0  # for how many seconds he has been within reach, in the light
        self.passed_at = None  # when you walked past him at the last stop

        self.todo = []  # what the lights still do: (when, kind)
        for when, kind in SCHEDULE:
            if when > self.clock:
                early = self.rng.uniform(-JITTER, JITTER) if kind in HIS_CUTS else 0
                self.todo.append((when + early, kind))

        side = float(self.rng.choice([-1, 1]))  # he is ahead of you, and there is room behind
        self.body.x, self.body.z = side * world.BAY_X[2], 0.0
        self.body.yaw = 0.0 if side > 0 else math.pi
        self.scene = self._board()
        self.door = self._other_door()  # the pair of doors that the display names
        self.next()
        self.phase = -1.5  # it starts in the dark

    # ---- the coach

    def _ahead(self):
        """1 if you look towards +x, else -1."""
        return 1 if math.cos(self.body.yaw) > 0 else -1

    def _board(self):
        """Five passengers, and him in plain view ahead."""
        scene = world.new_scene(self.rng, self.body.x, "ordinary", man=False)
        scene.people = [person for person in scene.people if not person.standing][:5]
        scene.bags = [bag for bag in scene.bags if not bag.his][:2]
        scene.doors, scene.fan_speed = [0.0, 0.0], 4.0

        ahead = self._ahead()
        bay = world.bay_of(self.body.x) + ahead * (CATCH_UP if self.again else START)
        man = world.white_shirt("man")
        man.x, man.z = world.BAY_X[bay], 0.36 * float(self.rng.choice([-1, 1]))
        man.yaw = math.pi if ahead > 0 else 0.0
        scene.people.append(man)
        scene.bags.append(world.his_bag(man))
        scene.lamps[bay] = max(scene.lamps[bay], 0.95)
        return scene

    def _other_door(self):
        """A pair of doors that you are not standing at."""
        here = world.bay_of(self.body.x)
        return min((0, 1), key=lambda i: (here == world.DOOR_BAYS[i], self.rng.random()))

    def bays_apart(self):
        """Bays between you and him."""
        man = self.scene.man()
        return abs(world.bay_of(man.x) - world.bay_of(self.body.x)) if man else 9

    def _distance(self):
        """Metres between you and him."""
        man = self.scene.man()
        return math.hypot(man.x - self.body.x, man.z - self.body.z)

    def _place_man(self, scene, bays, side=0):
        """Puts him so many bays from you. side: 1 or -1 along the coach, 0 to choose."""
        man, x = scene.man(), self.body.x
        if not side:
            same = 1 if man.x > x else -1
            side = same if self.rng.random() < 0.65 else -same
        scene.bags = [bag for bag in scene.bags if not bag.his]
        if bays <= 1:
            self._place_beside(man)
        else:
            here, coach = world.bay_of(x), range(world.BAYS)
            while bays > 1 and here - bays not in coach and here + bays not in coach:
                bays -= 1
            bay = here + side * bays
            if bay not in coach:
                bay = here - side * bays
            man.seat, man.x = -1, 99.0  # out of the way, so that his old seat counts as free
            stands = bool(self.rng.random() < STANDS)
            world.place_man(self.rng, scene, man, x, bay, stands)
        if self.rng.random() < 0.75:
            scene.bags.append(world.his_bag(man))

    def _place_beside(self, man):
        """Close to you, and where you are looking if there is room."""
        side = self._ahead()
        if abs(self.body.x + side * BESIDE) > 8.5:
            side = -side
        man.seat, man.x = -1, self.body.x + side * BESIDE
        man.z = 0.36 * float(self.rng.choice([-1, 1]))
        man.yaw = math.pi if side > 0 else 0.0

    # ---- the lights

    def next(self):
        """What the lights do next, and when."""
        if not self.todo:  # you did not get off in time
            self.todo = [(self.clock + HURRY + self.rng.uniform(-1, 1), "cut")]
        when, self.kind = self.todo.pop(0)
        self.phase, self.fails_at = 0.0, max(1.5, when - self.clock)
        self.fade, self.dark = LENGTHS[self.kind]

    lit_again = next

    def warning(self):
        """0 to 1 over the last seconds before a cut that he can use. It never lies: a blink has
        no warning."""
        left = self.fails_at - self.phase
        if self.over or self.kind not in HIS_CUTS or left < 0:
            return 0.0
        return max(0.0, 1 - left / WARNING[self.stage])

    def fan_power(self):
        return 1 - 0.9 * self.warning()

    def glow(self):
        return 1 - 0.3 * self.warning()

    def light(self):
        if self.over == "lost":
            return float(FLASH_START <= self.since_end < FLASH_END)
        if self.over == "won":
            return self._light_after_winning()
        if self.phase < 0:
            return 0.0
        rising = self.phase / 1.5 if self.cuts == 0 else 1.0  # slowly, the first time
        return super().light() * min(1.0, rising)

    def _light_after_winning(self):
        """It fades, comes back on you in his seat, and goes out."""
        if self.since_end < 4:
            return max(0.0, 1 - self.since_end)
        if self.since_end < 14:
            return max(0.0, min(1.0, (self.since_end - 5) / 1.5))
        return 0.0

    def mood(self):
        mood = super().mood()
        if self.over == "won" or self.phase < 0:
            mood.cut = "none"
        elif self.over or self.kind in HIS_CUTS:
            mood.cut = "hard"
        else:
            mood.cut = "soft"
        at_station = self.stage == 3 or (self.stage == 1 and self.kind == "go")
        mood.speed = float(not at_station)
        if self.holds == HOLDS:  # he will not wait a third time
            mood.pause = (0.35, 0.8)
        in_the_dark = self.light() == 0 and self.phase > self.fails_at
        mood.walks = in_the_dark and self.fate == "nearer" and not self.over

        body = self.body
        if self.over == "lost":
            mood.quiet = float(self.since_end > 2)
        elif self.over == "won":
            mood.quiet = float(1 < self.since_end < 4.5 or self.since_end > 14)
            mood.speed = float(self.since_end > 4)
            mood.drip = (body.x, body.z) if self.since_end > 4.4 else None  # now it is you
        elif WHISPER_START - 1 <= self.clock < WHISPER_END:
            # everything falls silent but a breath behind you
            mood.quiet = 1.0
            mood.breath = (body.x - 0.8 * math.cos(body.yaw), body.z - 0.8 * math.sin(body.yaw))
        return mood

    # ---- the rules

    def in_doorway(self):
        return abs(self.body.x - door_x(self.door)) <= 1.0

    def seen(self):
        """He is near the middle of your view."""
        man, body = self.scene.man(), self.body
        if man is None:
            return False
        off_centre = world.wrap(math.atan2(man.z - body.z, man.x - body.x) - body.yaw)
        half_his_width = math.atan2(0.2, self._distance())
        return abs(off_centre) <= HOLD_ANGLE + half_his_width

    def _decide(self):
        """The instant the lights fail: what will he do?"""
        if self.kind not in HIS_CUTS:
            return None
        held = self.watched >= HOLD_SECONDS
        if held and self.holds < HOLDS:
            self.holds += 1
            return "stays"
        self.why, self.holds = "waited" if held else "missed", 0
        return "takes" if self.stage > 1 and self.beside >= NOTICE else "nearer"

    def change(self):
        scene = copy.deepcopy(self.scene)
        if self.kind in HIS_CUTS:
            if self.fate == "takes":
                self._take(scene)
                return scene
            if self.fate == "nearer":
                self._come_nearer(scene)
            if self.kind == "alone":
                self._empty_the_coach(scene)
            else:
                self._lose_some(scene)
        elif self.kind == "stop":
            scene.doors[self.door] = 1.0
            self._place_man(scene, FAR if self.in_doorway() else max(1, self.bays_apart() - 2))
        elif self.kind == "go":
            scene.doors = [0.0, 0.0]
            self.stage = 2
        elif self.kind == "exit":
            self._last_stop(scene)
        scene.bags = world.bags_off_people(scene)
        return scene

    def _come_nearer(self, scene):
        man, bays = scene.man(), self.bays_apart() - 1
        if self.stage > 1:
            bays = min(bays, CATCH_UP)
        bays = max(CLOSEST[self.stage], bays)
        if self.stage == 1 and self.cuts > 2:
            # he is gone, his bag is still there, and something rustles behind you
            y = 0.0 if man.standing else world.SEAT_TOP
            bag = world.Bag(man.x, y, man.z, world.PLASTIC_BAG, his=True)
            self._place_man(scene, bays, side=-self._ahead())
            scene.bags = [other for other in scene.bags if not other.his] + [bag]
        else:
            self._place_man(scene, bays)

    def _lose_some(self, scene):
        """Now and then somebody is gone, and the bag may stay."""
        seated = [p for p in scene.people if p.kind == "passenger" and not p.standing]
        for person in seated:
            if self.rng.random() < 0.15:
                scene.people.remove(person)
                if self.rng.random() < 0.5:
                    scene.bags.append(world.left_bag(self.rng, person))

    def _empty_the_coach(self, scene):
        """Everybody but him is gone, and some of their bags stay."""
        passengers = [person for person in scene.people if person.kind == "passenger"]
        for person in passengers:
            scene.people.remove(person)
            if not person.standing and self.rng.random() < 0.4:
                scene.bags.append(world.left_bag(self.rng, person))

    def _last_stop(self, scene):
        """The doors are open, and he is between you and them."""
        self.stage, self.holds = 3, 0
        man, body = scene.man(), self.body
        here = world.bay_of(body.x)

        def preference(door):
            """The doors farther away, or else those on his side."""
            on_his_side = (door_x(door) - body.x) * (man.x - body.x) > 0
            return abs(world.DOOR_BAYS[door] - here), on_his_side

        self.door = max((0, 1), key=preference)
        x = door_x(self.door)
        scene.doors[self.door] = 1.0
        scene.bags = [bag for bag in scene.bags if not bag.his]
        man.seat, man.x, man.z = -1, body.x + (x - body.x) * 0.55, 0.44
        man.yaw = math.pi if x > body.x else 0.0
        scene.bags.append(world.his_bag(man))
        lit_for = WALK_OUT * abs(x - body.x) / driver.WALK + 2
        self.todo = [(self.clock + self.dark + lit_for, "cut")]

    def _take(self, scene):
        """He is in front of your face. The lights come back for half a second, then never again."""
        self.over, self.since_end = "lost", 0.0
        man, body = scene.man(), self.body
        side = self._ahead()
        if abs(body.x + side * FACE) >= 8.6:
            side = -side
        body.z = max(-0.1, min(0.1, body.z))
        body.yaw, body.pitch = 0.0 if side > 0 else math.pi, 0.0
        man.seat, man.x, man.z = -1, body.x + side * FACE, body.z
        man.yaw = math.pi if side > 0 else 0.0
        scene.people = [man]
        scene.bags = [bag for bag in scene.bags if not bag.his]

    def _his_seat(self):
        """You sit where he sat, wet, with a bag by your feet. Somebody gets on."""
        scene = world.new_scene(self.rng, 0.0, "empty", man=False)
        near = [seat for seat in world.SEATS if seat.bay in (3, 5) and abs(seat.z) < 1]
        seat = near[int(self.rng.integers(len(near)))]
        ahead = math.cos(seat.yaw)
        x, yaw = seat.x + 3.4 * ahead, math.pi if ahead > 0 else 0.0
        scene.people = [world.Person("passenger", -1, x, 0.0, yaw, "blue", 1)]
        x, z = seat.x + ahead * 0.55, seat.z - math.copysign(0.12, seat.z)
        scene.bags = [world.Bag(x, 0.0, z, world.PLASTIC_BAG)]
        scene.seated_view = seat.id
        scene.doors, scene.fan_speed = [0.0, 0.0], 4.0
        scene.lamps = [max(0.8, level) for level in scene.lamps]

        body = self.body
        body.x, body.z, body.yaw, body.pitch = seat.x, seat.z, seat.yaw, 0.0
        body.vx = body.vz = 0.0
        self.eye = render.SEATED_EYE
        self.scene, self.changed = scene, True

    # ---- time

    def step(self, forward, right, turn, look):
        """As in Coach."""
        if self.over:
            return self._step_after_the_end(turn, look)
        seconds = 1 / FPS
        before = self.phase
        if before < 0:  # still dark at the start
            forward = right = 0
        moved = super().step(forward, right, turn, look)
        self.clock += seconds
        if self.over:
            return moved

        if (forward or right) and math.hypot(moved[0], moved[1]) < 0.01:
            self._squeeze(moved)
        if before < self.fails_at <= self.phase:
            self.fate = self._decide()
        if self.light() == 1:
            self.watched = self.watched + seconds if self.seen() else 0.0
            within_reach = self.bays_apart() <= 1 and self._distance() < REACH
            self.beside = self.beside + seconds if within_reach else 0.0
        if self.stage == 3:
            self._walk_out()
        return moved

    def _step_after_the_end(self, turn, look):
        seconds = 1 / FPS
        before = self.since_end
        self.since_end += seconds
        self.changed, self.unseen = self.unseen, False
        if self.over == "lost" or self.since_end < 4.6:  # you cannot even turn your head
            turn = look = 0
        ticks = driver.TICKS // FPS
        moved = np.zeros(4)
        for _ in range(ticks):
            moved += self._tick(0, 0, turn / ticks, look / ticks, frozen=True)
        if self.over == "won" and before < 4.4 <= self.since_end:
            self._his_seat()
        elif self.over == "lost" and before < FLASH_START - seconds <= self.since_end:
            self.changed = True  # a fresh picture of his face
        return moved

    def _walk_out(self):
        """The last stop: are you past him, and are you out?"""
        body, man, x = self.body, self.scene.man(), door_x(self.door)
        if self.passed_at is None and (body.x - man.x) * (x - man.x) > 0:
            self.passed_at = self.clock
        if self.light() > 0 and abs(body.x - x) < 0.8 and abs(body.z) > 1.0:
            self.over, self.since_end = "won", 0.0

    def _squeeze(self, moved):
        """Somebody stands in the way: you slip past on the free side, as people do in a train."""
        body = self.body
        for person in self.scene.people:
            if not person.standing or math.hypot(person.x - body.x, person.z - body.z) >= 0.55:
                continue
            dz = -math.copysign(0.5 / FPS, person.z)
            if not world.blocked(self.scene, body.x, body.z + dz):
                body.z += dz
                moved[0] += math.sin(body.yaw) * dz
                moved[1] += math.cos(body.yaw) * dz

    # ---- words

    def _direction_to(self, x):
        """Where a place in the aisle is, for the display."""
        dx, dz = x - self.body.x, 0.0 - self.body.z
        angle = world.wrap(math.atan2(dz, dx) - self.body.yaw)
        if abs(angle) < math.pi / 4:
            side = "AHEAD"
        elif abs(angle) > 3 * math.pi / 4:
            side = "BEHIND YOU"
        else:
            side = "TO YOUR RIGHT" if angle > 0 else "TO YOUR LEFT"
        return f"{side}, {max(1, round(math.hypot(dx, dz)))} M"

    def display(self):
        """What the station display says now, or None."""
        if self.over == "lost":
            return "THANK YOU FOR TRAVELLING WITH US" if self.since_end > 3.2 else None
        if self.over == "won":
            if 3 < self.since_end < 9:
                return "NEXT STATION: DADAR"
            return "LAST LOCAL" if self.since_end > 15 else None
        if self.stage == 3:
            return "LAST STOP: DADAR. DOORS OPEN " + self._direction_to(door_x(self.door))
        if self.stage == 1 and self.kind == "go":
            return "DADAR"
        if self.stage == 1 and self.clock >= DOORWAY:
            where = "HERE. STAY" if self.in_doorway() else self._direction_to(door_x(self.door))
            return "DADAR. STAND IN THE DOORWAY " + where
        if self.again and self.clock < DOORWAY:
            return EYE_ON_PASSENGER
        return next((text for start, end, text in DISPLAY if start <= self.clock < end), None)

    def whisper(self):
        """-> the words close to your ear and what they mean, or None"""
        if self.over == "won":
            if 9 < self.since_end < 14:
                return "", "The dripping is coming from you."
            return ("", "R: ride again") if self.since_end > 16 else None
        if self.over == "lost":
            return ("", WHY[self.why]) if self.since_end > 3.2 else None
        if self.passed_at is not None and self.clock < self.passed_at + 4:
            return "Utarna hai kya?", "Are you getting off?"
        return WHISPER if WHISPER_START <= self.clock < WHISPER_END else None

    def ready(self):
        if self.over == "lost":
            return self.since_end > 3.2, self.since_end > 9
        return self.over == "won" and self.since_end > 15, False
