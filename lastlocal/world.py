"""The coach and everything in it that lasts, and what may change in the dark.

Coordinates are in metres: x runs along the coach (-9..9), y up and z across it. Yaw 0 looks along
+x, pi/2 along +z. While the lights are on a `Scene` never changes. `after_dark` returns a new one,
which is the only way people, bags and doors change.
"""

import copy
import math
from dataclasses import dataclass, field

import numpy as np

LENGTH = 18.0
HALF_WIDTH = 1.6
HEIGHT = 2.6

# Nine bays in a row. Two of them have doors, the others have benches.
BAYS = 9
BAY_X = [-8.0 + 2.0 * bay for bay in range(BAYS)]
DOOR_BAYS = (2, 6)
SEAT_BAYS = tuple(bay for bay in range(BAYS) if bay not in DOOR_BAYS)

# Where the player's centre may be: in the aisle, and in the open space between two doors.
AISLE_Z = 0.28
DOORWAY_X, DOORWAY_Z = 0.85, 1.25
END_X = 8.6
PLAYER_RADIUS, PERSON_RADIUS = 0.18, 0.24

SEAT_TOP = 0.47  # the height of a bag that lies on a seat

# White is worn by ordinary passengers too, so that white alone does not mean the man.
SHIRTS = {
    "white": (0.74, 0.75, 0.73),
    "red": (0.40, 0.09, 0.07),
    "yellow": (0.50, 0.37, 0.13),
    "green": (0.13, 0.27, 0.16),
    "blue": (0.13, 0.20, 0.38),
    "orange": (0.52, 0.25, 0.10),
    "maroon": (0.22, 0.05, 0.08),
    "grey": (0.27, 0.28, 0.30),
}
SHIRT_NAMES = list(SHIRTS)
BAG_COLOURS = [(0.12, 0.12, 0.14), (0.36, 0.20, 0.10), (0.14, 0.22, 0.32)]
PLASTIC_BAG = 3  # a Bag's shape; his bag is one of these


@dataclass(frozen=True)
class Seat:
    id: int
    bay: int
    x: float
    z: float
    yaw: float  # the way someone sitting here faces


def _all_seats():
    seats = []
    for bay in SEAT_BAYS:
        for side in (-1, 1):
            for facing in (1, -1):  # two benches face each other across the bay
                for z in (0.68, 1.24):
                    x = BAY_X[bay] - facing * 0.63
                    yaw = 0.0 if facing > 0 else math.pi
                    seats.append(Seat(len(seats), bay, x, side * z, yaw))
    return seats


SEATS = _all_seats()


# The field names of the next three classes are also the names in every recorded scene.json.


@dataclass
class Person:
    kind: str  # "passenger", "man" or "lookalike"
    seat: int = -1  # seat id, or -1 when standing
    x: float = 0.0
    z: float = 0.0
    yaw: float = 0.0  # the way the upper body faces
    shirt: str = "grey"
    shape: int = 1  # 0 slight, 1 average, 2 heavy
    slumped: bool = False
    skin: int = 1
    trousers: int = 0
    long_hair: bool = False  # a woman; see render.body_of for the clothes

    @property
    def standing(self):
        return self.seat < 0

    def sit(self, seat):
        """Sits down on this Seat, facing the way it faces."""
        self.seat, self.x, self.z, self.yaw = seat.id, seat.x, seat.z, seat.yaw


@dataclass
class Bag:
    x: float
    y: float
    z: float
    shape: int  # 0 rucksack, 1 handbag, 2 box, 3 pale plastic bag
    colour: int = 0
    his: bool = False


@dataclass
class Scene:
    mix: str = "ordinary"
    people: list = field(default_factory=list)
    bags: list = field(default_factory=list)
    doors: list = field(default_factory=lambda: [0.0, 0.0])
    lamps: list = field(default_factory=lambda: [1.0] * BAYS)
    fan_speed: float = 4.0  # radians a second
    seated_view: int = -1  # the player sits on this seat (the ending's viewpoint)

    @classmethod
    def from_dict(cls, data):
        """data: what a recorded scene.json holds"""
        people = [Person(**person) for person in data["people"]]
        bags = [Bag(**bag) for bag in data["bags"]]
        return cls(**{**data, "people": people, "bags": bags})

    def man(self):
        return next((person for person in self.people if person.kind == "man"), None)

    def taken(self):
        """The ids of the seats somebody sits on, the player included."""
        seats = {person.seat for person in self.people if person.seat >= 0}
        if self.seated_view >= 0:
            seats.add(self.seated_view)
        return seats

    def free_seats(self):
        taken = self.taken()
        return [seat for seat in SEATS if seat.id not in taken]


def bay_of(x):
    return max(0, min(BAYS - 1, int((x + LENGTH / 2) // 2)))


def walkable(x, z):
    if abs(x) > END_X:
        return False
    if abs(z) <= AISLE_Z:
        return True
    return any(abs(x - BAY_X[bay]) <= DOORWAY_X and abs(z) <= DOORWAY_Z for bay in DOOR_BAYS)


def blocked(scene, x, z):
    if not walkable(x, z):
        return True
    reach = PLAYER_RADIUS + PERSON_RADIUS
    return any(
        person.standing and math.hypot(person.x - x, person.z - z) < reach
        for person in scene.people
    )


def wrap(angle):
    """The same angle between -pi and pi."""
    return (angle + math.pi) % (2 * math.pi) - math.pi


# ---- filling a coach
#
# A seed must always give the same coach, so the random numbers below are drawn in a fixed order.
# Some are drawn even when they are not needed.


def _snap_to_eighth(yaw):
    """The nearest of eight directions."""
    return wrap(round(yaw / (math.pi / 4)) * math.pi / 4)


def _passenger(rng, seat, shirt=None, slumped=None):
    eighths = float(rng.choice([0, 0, 0, 0, -1, 1, -2, 2]))
    return Person(
        "passenger",
        seat.id,
        seat.x,
        seat.z,
        wrap(seat.yaw + eighths * math.pi / 4),
        shirt=shirt or str(rng.choice(SHIRT_NAMES)),
        shape=int(rng.integers(3)),
        slumped=bool(rng.random() < 0.35) if slumped is None else slumped,
        skin=int(rng.integers(4)),
        trousers=int(rng.integers(3)),
        long_hair=bool(rng.random() < 0.45),
    )


def _facing_the_wall(rng):
    """Someone standing at a door with their face to it."""
    bay = int(rng.choice(DOOR_BAYS))
    side = float(rng.choice([-1, 1]))
    return Person(
        "passenger",
        -1,
        BAY_X[bay] + float(rng.uniform(-0.4, 0.4)),
        side * 1.32,
        side * math.pi / 2,
        shirt=str(rng.choice(SHIRT_NAMES)),
        shape=int(rng.integers(3)),
        slumped=False,
        skin=int(rng.integers(4)),
        trousers=int(rng.integers(3)),
        long_hair=bool(rng.random() < 0.45),
    )


def white_shirt(kind):
    """The man, or a lookalike: the same person but for `kind`."""
    return Person(kind, shirt="white", shape=1, slumped=True, skin=2, trousers=0, long_hair=False)


def _stand(rng, person, bay, yaw):
    person.seat = -1
    person.x = BAY_X[bay] + float(rng.uniform(-0.5, 0.5))
    side = float(rng.choice([-1, 1]))
    person.z = side * (0.36 if bay not in DOOR_BAYS else float(rng.uniform(0.36, 0.8)))
    person.yaw = yaw


def _make_room(scene, person, bay):
    """Moves someone who stands inside somebody else to the nearest clear spot in the bay."""
    others = [other for other in scene.people if other is not person and other.standing]

    def clear(x, z):
        return all(math.hypot(other.x - x, other.z - z) >= 0.55 for other in others)

    for step in (0, 0.3, -0.3, 0.6, -0.6, 0.9, -0.9):
        x = person.x + step
        if abs(x - BAY_X[bay]) > 0.9:
            continue
        for z in (person.z, -person.z):
            if clear(x, z):
                person.x, person.z = x, z
                return


def place_man(rng, scene, man, player_x, bay, stand):
    """Puts him in this bay: on a free seat, or, if asked or if none is free, standing and facing
    the player."""
    free = [seat.id for seat in scene.free_seats() if seat.bay == bay]
    if free and not stand:
        man.sit(SEATS[int(rng.choice(free))])
    else:
        _stand(rng, man, bay, 0.0 if player_x > BAY_X[bay] else math.pi)
        _make_room(scene, man, bay)


# kinds of coach, and how often each comes up
MIX = {
    "ordinary": 0.35,
    "empty": 0.25,
    "lookalikes": 0.25,
    "facing": 0.05,
    "uniform": 0.05,
    "full": 0.05,
}


def _random_lamps(rng):
    """How brightly each bay is lit. Some lamps are weak, at times two or three in a row."""
    lamps = []
    for _ in range(BAYS):
        works = rng.random() > 0.15
        lamps.append(float(rng.uniform(0.75, 1.1) if works else rng.uniform(0.0, 0.25)))
    if rng.random() < 0.35:
        first = int(rng.integers(0, BAYS - 1))
        last = min(BAYS, first + int(rng.integers(2, 4)))
        for bay in range(first, last):
            lamps[bay] = float(rng.uniform(0.08, 0.30))
    return lamps


def _passenger_count(rng, mix):
    counts = {
        "empty": int(rng.integers(0, 4)),
        "full": len(SEATS) - int(rng.integers(3, 9)),
        "facing": int(rng.integers(14, 40)),
        "uniform": int(rng.integers(8, 25)),
    }
    ordinary = int(rng.integers(4, 13))
    return counts.get(mix, ordinary)


def _add_passengers(rng, scene, player_x, seats):
    """Fills the first few of these seats, in the way the scene's mix asks for."""
    shirt = str(rng.choice(SHIRT_NAMES))
    slumped = bool(rng.random() < 0.5)
    alike = scene.mix == "uniform"
    for seat in seats:
        person = _passenger(rng, seat, shirt if alike else None, slumped if alike else None)
        if scene.mix == "facing":
            person.yaw = _snap_to_eighth(math.atan2(-person.z, player_x - person.x))
            person.slumped = False
        scene.people.append(person)


def _add_white_shirts(rng, scene, player_x, man):
    """The man, if he is there, and the lookalikes."""
    if man is None:
        man = rng.random() < 0.8
    people = [white_shirt("man")] if man else []
    if scene.mix == "lookalikes":
        people += [white_shirt("lookalike") for _ in range(int(rng.integers(1, 4)))]
    here = bay_of(player_x)
    next_door = [bay for bay in (here - 1, here + 1) if 0 <= bay < BAYS]
    elsewhere = [bay for bay in range(BAYS) if bay != here]
    for person in people:
        # closer, far more often than by chance: those are the pictures that matter most
        near = person.kind == "man" and rng.random() < 0.30
        bay = int(rng.choice(next_door if near else elsewhere))
        place_man(rng, scene, person, player_x, bay, rng.random() < 0.28)
        scene.people.append(person)
        if person.kind == "man" and rng.random() < 0.75:
            scene.bags.append(his_bag(person))


def new_scene(rng, player_x, mix=None, man=None):
    """A random coach around a player standing at player_x.
    mix: a key of MIX. man: whether he is there. None: by chance"""
    mix = mix or str(rng.choice(list(MIX), p=list(MIX.values())))
    scene = Scene(mix=mix, lamps=_random_lamps(rng))
    scene.fan_speed = float(rng.choice([4.0, 4.0, 4.0, 2.0, 1.0, 0.0]))
    scene.doors = [float(rng.random() < 0.25), float(rng.random() < 0.25)]
    count = _passenger_count(rng, mix)
    seats = [SEATS[int(i)] for i in rng.permutation(len(SEATS))]
    _add_passengers(rng, scene, player_x, seats[:count])
    _add_white_shirts(rng, scene, player_x, man)
    if rng.random() < 0.2:
        scene.people.append(_facing_the_wall(rng))
    taken = scene.taken()
    free = [seat for seat in seats if seat.id not in taken]
    for seat in free[: int(rng.integers(0, 4))]:
        scene.bags.append(left_bag(rng, seat))
    if rng.random() < 0.15 and len(free) > 4:  # his bag, left on a seat without him
        scene.bags.append(Bag(free[4].x, SEAT_TOP, free[4].z, PLASTIC_BAG, his=True))
    return scene


def left_bag(rng, place):
    """A passenger's bag, left on the seat of this Person, or on this Seat."""
    shape, colour = int(rng.integers(3)), int(rng.integers(3))
    return Bag(place.x, SEAT_TOP, place.z, shape, colour)


def bags_off_people(scene):
    """The bags without those on a seat that somebody sits on now."""
    taken = {(round(SEATS[i].x, 2), round(SEATS[i].z, 2)) for i in scene.taken()}
    return [
        bag
        for bag in scene.bags
        if bag.y != SEAT_TOP or (round(bag.x, 2), round(bag.z, 2)) not in taken
    ]


def step_aside(scene, body, reach):
    """If somebody now stands where the player is, the player moves to the nearest free place."""
    if not blocked(scene, body.x, body.z):
        return
    places = [
        (abs(dx) + abs(z - body.z), body.x + dx, z)
        for dx in np.arange(-reach, reach + 0.01, 0.1)
        for z in (body.z, 0.0, -0.27, 0.27)
    ]
    for _, x, z in sorted(places):
        if not blocked(scene, x, z):
            body.x, body.z = float(x), float(z)
            return


def his_bag(man):
    """The plastic bag that goes with him: on the floor by his feet, or in his hand."""
    cos, sin = math.cos(man.yaw), math.sin(man.yaw)
    if man.standing:
        return Bag(man.x - sin * 0.27, 0.42, man.z + cos * 0.27, PLASTIC_BAG, his=True)
    z = man.z + sin * 0.42 - math.copysign(0.22, man.z)
    return Bag(man.x + cos * 0.42, 0.0, z, PLASTIC_BAG, his=True)


# ---- while the lights are out


def _move_man(rng, scene, player_x):
    """He may have come a bay nearer, and his bag may have stayed where he was."""
    man = scene.man()
    if man is None:
        return
    scene.bags = [bag for bag in scene.bags if not bag.his]
    old_seat, old_x, old_z = man.seat, man.x, man.z
    if rng.random() < 0.7:
        here, bay = bay_of(player_x), bay_of(man.x)
        if abs(here - bay) > 1:
            bay += 1 if here > bay else -1
        man.seat, man.x = -1, 99.0  # out of the way, so that his old seat counts as free
        place_man(rng, scene, man, player_x, bay, rng.random() < 0.28)
    if rng.random() < 0.75:
        scene.bags.append(his_bag(man))
    elif old_seat >= 0 and old_seat != man.seat:
        scene.bags.append(Bag(old_x, SEAT_TOP, old_z, PLASTIC_BAG, his=True))


def _move_passengers(rng, scene):
    """Some are gone, and sometimes their bag stays. Others sit somewhere else."""
    seated = [p for p in scene.people if p.kind == "passenger" and not p.standing]
    for person in seated:
        fate = rng.random()
        if fate < 0.15:
            scene.people.remove(person)
            if rng.random() < 0.5:
                scene.bags.append(left_bag(rng, person))
        elif fate < 0.25:
            free = [seat.id for seat in scene.free_seats()]
            if free:
                person.sit(SEATS[int(rng.choice(free))])


def after_dark(rng, scene, player_x):
    """The coach when the lights return: he may have come nearer, someone may be gone, a door may be
    open."""
    scene = copy.deepcopy(scene)
    _move_man(rng, scene, player_x)
    _move_passengers(rng, scene)
    scene.bags = bags_off_people(scene)
    for door in (0, 1):
        if rng.random() < 0.15:
            scene.doors[door] = 1.0 - scene.doors[door]
    if rng.random() < 0.3:
        scene.fan_speed = float(rng.choice([4.0, 2.0, 1.0, 0.0]))
    return scene
