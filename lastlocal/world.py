"""The coach and everything that lasts: geometry, seats, people, bags, doors, and what may change in the dark.

Coordinates in metres: x along the coach (-9..9), y up, z across it. Angles: yaw 0 looks along +x, pi/2 along +z.
While the lights are on a `Scene` never changes. `after_dark` returns a new one, which is the only way people, bags
and doors change.
"""
import copy
import math
from dataclasses import dataclass, field

import numpy as np

LENGTH, HALF_W, HEIGHT = 18.0, 1.6, 2.6
BAYS = 9
BAY_X = [-8.0 + 2.0 * i for i in range(BAYS)]
DOOR_BAYS = (2, 6)
SEAT_BAYS = tuple(i for i in range(BAYS) if i not in DOOR_BAYS)
AISLE_Z, VEST_X, VEST_Z = 0.28, 0.85, 1.25      # where the player's centre may be
END_X = 8.6
PLAYER_R, PERSON_R = 0.18, 0.24

# name -> colour. White is worn by ordinary passengers too, so that white alone does not mean the man.
SHIRTS = {
    "white": (0.74, 0.75, 0.73), "red": (0.40, 0.09, 0.07), "yellow": (0.50, 0.37, 0.13), "green": (0.13, 0.27, 0.16),
    "blue": (0.13, 0.20, 0.38), "orange": (0.52, 0.25, 0.10), "maroon": (0.22, 0.05, 0.08), "grey": (0.27, 0.28, 0.30),
}
SHIRT_NAMES = list(SHIRTS)
BAG_COLOURS = [(0.12, 0.12, 0.14), (0.36, 0.20, 0.10), (0.14, 0.22, 0.32)]


@dataclass(frozen=True)
class Seat:
    id: int
    bay: int
    x: float
    z: float
    yaw: float          # the way someone sitting here faces


def _seats():
    out = []
    for bay in SEAT_BAYS:
        for side in (-1, 1):
            for facing in (1, -1):                    # two benches facing each other across the bay
                for z in (0.68, 1.24):
                    out.append(Seat(len(out), bay, BAY_X[bay] - facing * 0.63, side * z, 0.0 if facing > 0 else math.pi))
    return out


SEATS = _seats()


@dataclass
class Person:
    kind: str                       # "passenger", "man" or "lookalike"
    seat: int = -1                  # seat id, or -1 when standing
    x: float = 0.0
    z: float = 0.0
    yaw: float = 0.0                # the way the upper body faces
    shirt: str = "grey"
    shape: int = 1                  # 0 slight, 1 average, 2 heavy
    slumped: bool = False
    skin: int = 1
    trousers: int = 0
    long_hair: bool = False         # a woman; see render.body_of for the clothes

    @property
    def standing(self):
        return self.seat < 0


@dataclass
class Bag:
    x: float
    y: float
    z: float
    shape: int                      # 0 rucksack, 1 handbag, 2 box, 3 pale plastic bag
    colour: int = 0
    his: bool = False


@dataclass
class Scene:
    mix: str = "ordinary"
    people: list = field(default_factory=list)
    bags: list = field(default_factory=list)
    doors: list = field(default_factory=lambda: [0.0, 0.0])
    lamps: list = field(default_factory=lambda: [1.0] * BAYS)
    fan_speed: float = 4.0          # radians a second
    seated_view: int = -1           # the player sits on this seat (the ending's viewpoint)

    def man(self):
        return next((p for p in self.people if p.kind == "man"), None)

    def taken(self):
        return {p.seat for p in self.people if p.seat >= 0} | ({self.seated_view} if self.seated_view >= 0 else set())


def bay_of(x):
    return max(0, min(BAYS - 1, int((x + LENGTH / 2) // 2)))


def walkable(x, z):
    if abs(x) > END_X:
        return False
    return abs(z) <= AISLE_Z or any(abs(x - BAY_X[b]) <= VEST_X and abs(z) <= VEST_Z for b in DOOR_BAYS)


def blocked(scene, x, z):
    if not walkable(x, z):
        return True
    return any(p.standing and math.hypot(p.x - x, p.z - z) < PLAYER_R + PERSON_R for p in scene.people)


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


# ---- filling a coach

def _snap8(yaw):
    return wrap(round(yaw / (math.pi / 4)) * math.pi / 4)


def _passenger(rng, seat, shirt=None, slumped=None):
    s = SEATS[seat]
    turn = float(rng.choice([0, 0, 0, 0, -1, 1, -2, 2])) * math.pi / 4
    return Person("passenger", seat, s.x, s.z, wrap(s.yaw + turn), shirt or str(rng.choice(SHIRT_NAMES)), int(rng.integers(3)),
                  bool(rng.random() < 0.35) if slumped is None else slumped, int(rng.integers(4)), int(rng.integers(3)),
                  bool(rng.random() < 0.45))


def _seat_man(p, seat):
    s = SEATS[seat]
    p.seat, p.x, p.z, p.yaw = seat, s.x, s.z, s.yaw


def _stand_man(rng, p, bay, near_yaw):
    p.seat, p.x = -1, BAY_X[bay] + float(rng.uniform(-0.5, 0.5))
    p.z = float(rng.choice([-1, 1])) * (0.36 if bay not in DOOR_BAYS else float(rng.uniform(0.36, 0.8)))
    p.yaw = near_yaw


def _white_shirt(kind):
    return Person(kind, shirt="white", shape=1, slumped=True, skin=2, trousers=0, long_hair=False)


def place_man(rng, scene, p, px, bay, stand):
    """Put p in this bay, sitting if asked and if a seat is free, else standing and facing the player at px."""
    free = [s.id for s in SEATS if s.bay == bay and s.id not in scene.taken()]
    if not stand and free:
        _seat_man(p, int(rng.choice(free)))
    else:
        _stand_man(rng, p, bay, 0.0 if px > BAY_X[bay] else math.pi)
        others = [q for q in scene.people if q is not p and q.standing]
        clear = lambda x, z: all(math.hypot(q.x - x, q.z - z) >= 0.55 for q in others)
        spots = [(p.x + d, s * p.z) for d in (0, .3, -.3, .6, -.6, .9, -.9) for s in (1, -1) if abs(p.x + d - BAY_X[bay]) <= 0.9]
        p.x, p.z = next((c for c in spots if clear(*c)), (p.x, p.z))      # nobody stands inside someone else


MIX = {"ordinary": 0.35, "empty": 0.25, "lookalikes": 0.25, "facing": 0.05, "uniform": 0.05, "full": 0.05}


def new_scene(rng, px, mix=None, man=None):
    """A random coach around a player standing at px. mix: a key of MIX. man: whether he is there."""
    mix = mix or str(rng.choice(list(MIX), p=list(MIX.values())))
    sc = Scene(mix=mix)
    sc.lamps = [float(rng.uniform(0.75, 1.1)) if rng.random() > 0.15 else float(rng.uniform(0.0, 0.25)) for _ in range(BAYS)]
    if rng.random() < 0.35:                                  # and a stretch of two or three where the lamps have failed
        a = int(rng.integers(0, BAYS - 1))
        for i in range(a, min(BAYS, a + int(rng.integers(2, 4)))):
            sc.lamps[i] = float(rng.uniform(0.08, 0.30))
    sc.fan_speed = float(rng.choice([4.0, 4.0, 4.0, 2.0, 1.0, 0.0]))
    sc.doors = [float(rng.random() < 0.25), float(rng.random() < 0.25)]
    n = {"empty": int(rng.integers(0, 4)), "full": len(SEATS) - int(rng.integers(3, 9)),
         "facing": int(rng.integers(14, 40)), "uniform": int(rng.integers(8, 25))}.get(mix, int(rng.integers(4, 13)))
    seats = [int(s) for s in rng.permutation(len(SEATS))]
    same, slump = str(rng.choice(SHIRT_NAMES)), bool(rng.random() < 0.5)
    for s in seats[:n]:
        p = _passenger(rng, s, same if mix == "uniform" else None, slump if mix == "uniform" else None)
        if mix == "facing":
            p.yaw, p.slumped = _snap8(math.atan2(-p.z, px - p.x)), False
        sc.people.append(p)
    if man is None:
        man = rng.random() < 0.8
    whites = [_white_shirt("man")] if man else []
    if mix == "lookalikes":
        whites += [_white_shirt("lookalike") for _ in range(int(rng.integers(1, 4)))]
    for p in whites:
        here = bay_of(px)
        # he is close far more often than chance would have it: those are the pictures that matter most
        near = p.kind == "man" and rng.random() < 0.30
        far = [b for b in range(BAYS) if b != here]
        bay = int(rng.choice([b for b in (here - 1, here + 1) if 0 <= b < BAYS])) if near else int(rng.choice(far))
        place_man(rng, sc, p, px, bay, rng.random() < 0.28)
        sc.people.append(p)
        if p.kind == "man" and rng.random() < 0.75:
            sc.bags.append(his_bag(p))
    if rng.random() < 0.2:                                   # someone standing with their face to the wall
        b, side = int(rng.choice(DOOR_BAYS)), float(rng.choice([-1, 1]))
        sc.people.append(Person("passenger", -1, BAY_X[b] + float(rng.uniform(-0.4, 0.4)), side * 1.32, side * math.pi / 2,
                                str(rng.choice(SHIRT_NAMES)), int(rng.integers(3)), False, int(rng.integers(4)),
                                int(rng.integers(3)), bool(rng.random() < 0.45)))
    free = [s for s in seats if s not in sc.taken()]
    for s in free[:int(rng.integers(0, 4))]:
        sc.bags.append(left_bag(rng, SEATS[s]))
    if rng.random() < 0.15 and len(free) > 4:                # his bag, left on a seat without him
        s = free[4]
        sc.bags.append(Bag(SEATS[s].x, 0.47, SEATS[s].z, 3, his=True))
    return sc


def left_bag(rng, place):
    """A passenger's bag, left on the seat of this person, or on this seat."""
    return Bag(place.x, 0.47, place.z, int(rng.integers(3)), int(rng.integers(3)))


def bags_off_people(scene):
    """The bags without those on a seat that somebody sits on now."""
    taken = {(round(SEATS[t].x, 2), round(SEATS[t].z, 2)) for t in scene.taken()}
    return [b for b in scene.bags if b.y != 0.47 or (round(b.x, 2), round(b.z, 2)) not in taken]


def step_aside(scene, body, reach):
    """If somebody now stands where the player is, the player stands at the nearest free place along the coach."""
    if blocked(scene, body.x, body.z):
        near = [(abs(dx) + abs(z - body.z), body.x + dx, z) for dx in np.arange(-reach, reach + .01, .1) for z in (body.z, 0.0, -.27, .27)]
        body.x, body.z = next(((float(x), float(z)) for _, x, z in sorted(near) if not blocked(scene, x, z)), (body.x, body.z))


def his_bag(p):
    """The plastic bag that goes with him: on the floor by his feet, or in his hand."""
    c, s = math.cos(p.yaw), math.sin(p.yaw)
    if p.standing:
        return Bag(p.x - s * 0.27, 0.42, p.z + c * 0.27, 3, his=True)
    return Bag(p.x + c * 0.42, 0.0, p.z + s * 0.42 - math.copysign(0.22, p.z), 3, his=True)


def after_dark(rng, scene, px):
    """The coach when the lights return: he may have come nearer, someone may be gone, a door may have opened."""
    sc = copy.deepcopy(scene)
    m, here = sc.man(), bay_of(px)
    if m is not None:
        sc.bags = [b for b in sc.bags if not b.his]
        old = (m.seat, m.x, m.z)
        if rng.random() < 0.7:
            b = bay_of(m.x)
            b += (here > b) - (here < b) if abs(here - b) > 1 else 0
            m.seat, m.x = -1, 99.0
            place_man(rng, sc, m, px, b, rng.random() < 0.28)
        if rng.random() < 0.75:
            sc.bags.append(his_bag(m))
        elif old[0] >= 0 and old[0] != m.seat:
            sc.bags.append(Bag(old[1], 0.47, old[2], 3, his=True))
    seated = [p for p in sc.people if p.kind == "passenger" and not p.standing]
    for p in seated:
        r = rng.random()
        if r < 0.15:                                         # gone, and sometimes the bag stays
            sc.people.remove(p)
            if rng.random() < 0.5:
                sc.bags.append(left_bag(rng, p))
        elif r < 0.25:                                       # moved to another seat
            free = [s.id for s in SEATS if s.id not in sc.taken()]
            if free:
                s = SEATS[int(rng.choice(free))]
                p.seat, p.x, p.z, p.yaw = s.id, s.x, s.z, s.yaw
    sc.bags = bags_off_people(sc)
    for i in (0, 1):
        if rng.random() < 0.15:
            sc.doors[i] = 1.0 - sc.doors[i]
    if rng.random() < 0.3:
        sc.fan_speed = float(rng.choice([4.0, 2.0, 1.0, 0.0]))
    return sc
