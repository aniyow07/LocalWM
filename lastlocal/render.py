"""Draws a `Scene` with OpenGL (ModernGL, off screen).

The result is the picture, and for each pixel what kind of thing it shows. Simple shapes and the
smooth human shapes from `people.npz` are placed many times. Each lamp casts soft shadows, drawn
once per scene, since nothing but fans and handles moves while the lights are on. A second pass
darkens corners and adds a glow around the lamps. The lamps stay at one dim blue level: fades,
flicker and black are added to finished pictures by plain code, never learned by the model.

The programs that run on the graphics card are in `shaders/`.
"""

import math
import sys
from enum import IntEnum
from pathlib import Path
from typing import NamedTuple

import moderngl
import numpy as np

from . import world

HERE = Path(__file__).parent

RESOLUTION = (144, 256)  # height, width
SUPERSAMPLE = 2  # drawn at twice the size and averaged down
FIELD_OF_VIEW = math.radians(75.0)  # across the picture
EYE, SEATED_EYE = 1.55, 1.18  # metres above the floor

# What a pixel can show. The numbers are in every recorded clip.
KINDS = ["coach", "passenger", "man", "lookalike", "pole", "door", "bag", "fan", "window"]
KIND = {name: i for i, name in enumerate(KINDS)}


class Material(IntEnum):
    """The same numbers as in shaders/coach.frag."""

    PLAIN = 0
    WALL = 1
    FLOOR = 2
    CEILING = 3
    METAL = 4
    BENCH = 5
    GLASS = 6
    LAMP = 7
    NIGHT = 8
    CLOTH = 9
    SKIN = 10
    PLASTIC = 11
    HAIR = 12
    SHIRT = 13
    CHECKED_SHIRT = 14
    WET_SHIRT = 15


def _load_bodies(path):
    """The people: bodies from MakeHuman, shaped, posed and dressed for this project (see NOTICE).
    The names in the file are "body/pose/part".
    -> {name: corners of triangles, each a position, a normal and a colour}, the names that are
    painted already, {"body/pose/": the point around which the upper body turns}"""
    parts, painted, hips = {}, set(), {}
    with np.load(path) as file:
        for name in file.files:
            corners = file[name]
            if name.endswith("/hip"):
                hips[name.removesuffix("hip")] = corners
            elif corners.shape[1] == 9:
                painted.add(name)
                parts[name] = corners.astype("f4")
            else:  # one tone, which becomes a grey
                parts[name] = np.repeat(corners.astype("f4"), [1] * 6 + [3], 1)
    return parts, painted, hips


BODY_PARTS, PAINTED, HIPS = _load_bodies(HERE / "people.npz")

# The shapes a copy can have: four simple ones, then every part of every body
BOX, CYLINDER, ROUND, SOFT_BOX = range(4)
BODY_SHAPE = {name: 4 + i for i, name in enumerate(BODY_PARTS)}

# A lamp on each side of every bay, and the size of its shadow picture
LAMP_Z, LAMP_Y = 0.57, 2.45
SHADOW_SIZE = 512

SKIN_COLOURS = [
    (0.62, 0.385, 0.245),
    (0.52, 0.305, 0.18),
    (0.43, 0.24, 0.135),
    (0.33, 0.175, 0.098),
]
TROUSERS = [(0.05, 0.05, 0.07), (0.13, 0.14, 0.19), (0.17, 0.13, 0.09)]
PALE = (0.46, 0.44, 0.38)
DARK_HAIR, GREY_HAIR = (0.014, 0.012, 0.011), (0.17, 0.165, 0.16)
# What goes with a shirt of each colour: scarves, sarees
ACCENT = {
    "white": (0.20, 0.05, 0.08),
    "red": (0.55, 0.42, 0.20),
    "yellow": (0.20, 0.30, 0.18),
    "green": (0.50, 0.36, 0.12),
    "blue": (0.55, 0.50, 0.42),
    "orange": (0.18, 0.10, 0.22),
    "maroon": (0.52, 0.40, 0.22),
    "grey": (0.40, 0.12, 0.16),
}
CREAM, BLUE, STEEL = (0.46, 0.47, 0.40), (0.07, 0.17, 0.30), (0.45, 0.47, 0.50)
FRAME = (0.20, 0.21, 0.22)
BLACK = (0, 0, 0)


# ---- shapes
#
# All have size 1 and their centre at 0; the cylinder stands along y. A row is a position and a
# normal.


def _box():
    corners = []
    for axis in range(3):
        u, v = (axis + 1) % 3, (axis + 2) % 3
        for side in (-1, 1):
            for a, b in ((-1, -1), (1, -1), (1, 1), (-1, -1), (1, 1), (-1, 1)):
                position, normal = [0, 0, 0], [0, 0, 0]
                position[axis], position[u], position[v] = side * 0.5, a * 0.5, b * 0.5
                normal[axis] = side
                corners.append(position + normal)
    return np.array(corners, "f4")


def _cylinder(sides=12):
    def corner(direction, y, normal):
        return [direction[0] * 0.5, y, direction[2] * 0.5, *normal]

    corners = []
    for i in range(sides):
        angles = 2 * math.pi * i / sides, 2 * math.pi * (i + 1) / sides
        a, b = ((math.cos(angle), 0, math.sin(angle)) for angle in angles)
        corners += [corner(a, -0.5, a), corner(b, -0.5, b), corner(b, 0.5, b)]
        corners += [corner(a, -0.5, a), corner(b, 0.5, b), corner(a, 0.5, a)]
        for y in (-0.5, 0.5):
            up = [0, 2 * y, 0]
            corners += [[0, y, 0, *up], corner(a, y, up), corner(b, y, up)]
    return np.array(corners, "f4")


def _rounded(softness=0.55, steps=10):
    """A box with soft corners (a superellipsoid): heads, limbs, bags."""

    def bent(value, power):
        return math.copysign(abs(value) ** power, value)

    def corner(i, j):
        up, around = -math.pi / 2 + math.pi * i / steps, 2 * math.pi * j / (2 * steps)

        def on_surface(power):
            across = bent(math.cos(up), power)
            return [
                across * bent(math.cos(around), power),
                bent(math.sin(up), power),
                across * bent(math.sin(around), power),
            ]

        position = [value * 0.5 for value in on_surface(softness)]
        normal = np.array(on_surface(2 - softness))
        return position + list(normal / (np.linalg.norm(normal) + 1e-9))

    corners = []
    for i in range(steps):
        for j in range(2 * steps):
            a, b, c, d = corner(i, j), corner(i, j + 1), corner(i + 1, j + 1), corner(i + 1, j)
            corners += [a, b, c, a, c, d]
    return np.array(corners, "f4")


# ---- 4x4 matrices for column vectors


def translate(x, y, z):
    matrix = np.eye(4)
    matrix[:3, 3] = x, y, z
    return matrix


def scale(x, y, z):
    return np.diag([x, y, z, 1.0])


def _rotate(angle, first, second):
    """Turns the first axis towards the second."""
    matrix = np.eye(4)
    matrix[first, first] = matrix[second, second] = math.cos(angle)
    matrix[first, second], matrix[second, first] = -math.sin(angle), math.sin(angle)
    return matrix


def rotate_x(angle):
    return _rotate(angle, 1, 2)


def rotate_y(angle):
    """Turns +x towards +z, like the yaw used everywhere."""
    return _rotate(angle, 0, 2)


def rotate_z(angle):
    return _rotate(angle, 0, 1)


def _perspective(x_scale, y_scale, near, far):
    matrix = np.zeros((4, 4))
    matrix[0, 0], matrix[1, 1] = x_scale, y_scale
    matrix[2, 2] = (far + near) / (near - far)
    matrix[2, 3] = 2 * far * near / (near - far)
    matrix[3, 2] = -1
    return matrix


def projection(near=0.05, far=40.0):
    height, width = RESOLUTION
    x_scale = 1 / math.tan(FIELD_OF_VIEW / 2)
    return _perspective(x_scale, x_scale * width / height, near, far)


def view_matrix(x, y, z, yaw, pitch):
    ahead = np.array(
        [math.cos(yaw) * math.cos(pitch), math.sin(pitch), math.sin(yaw) * math.cos(pitch)]
    )
    right = np.array([-math.sin(yaw), 0, math.cos(yaw)])
    matrix = np.eye(4)
    matrix[0, :3] = right
    matrix[1, :3] = np.cross(right, ahead)
    matrix[2, :3] = -ahead
    matrix[:3, 3] = -matrix[:3, :3] @ np.array([x, y, z])
    return matrix


def lamp_matrices():
    """How each lamp looks down on the coach, for its shadow picture: a very wide view.
    In order of bay, then side."""
    wide = 1 / math.tan(math.radians(76))
    view = _perspective(wide, wide, 0.05, 12.0)
    looking_down = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])
    return [
        view @ looking_down @ translate(-x, -LAMP_Y, -side * LAMP_Z)
        for x in world.BAY_X
        for side in (-1, 1)
    ]


# ---- placing shapes


class Parts:
    """Collects placed shapes, 18 numbers each: a 3x4 matrix, a colour, the material, the kind."""

    def __init__(self):
        self.rows = [[] for _ in range(4 + len(BODY_SHAPE))]

    def add(self, shape, matrix, colour, material=Material.PLAIN, kind="coach"):
        row = np.concatenate((matrix[:3].ravel(), (*colour, 1.0), (material, KIND[kind])))
        self.rows[shape].append(row)

    def box(self, x, y, z, colour, material=Material.PLAIN, kind="coach", shape=BOX):
        """x, y, z: from where to where."""
        middle = translate((x[0] + x[1]) / 2, (y[0] + y[1]) / 2, (z[0] + z[1]) / 2)
        size = scale(x[1] - x[0], y[1] - y[0], z[1] - z[0])
        self.add(shape, middle @ size, colour, material, kind)

    def soft_box(self, x, y, z, colour, material):
        self.box(x, y, z, colour, material, shape=SOFT_BOX)

    def arrays(self):
        return [np.array(rows, "f4").reshape(-1, 18) for rows in self.rows]


def span(a, b):
    """The two in order, whichever side of the coach they come from."""
    return (a, b) if a <= b else (b, a)


def coach_parts():
    """The parts of the coach that never move."""
    parts = Parts()
    end = world.LENGTH / 2
    across = (-world.HALF_WIDTH, world.HALF_WIDTH)
    ceiling = (world.HEIGHT, world.HEIGHT + 0.05)
    parts.box((-end, end), (-0.05, 0), across, (0.16, 0.15, 0.14), Material.FLOOR)
    parts.box((-end, end), ceiling, across, (0.42, 0.43, 0.40), Material.CEILING)
    for side in (-1, 1):
        _add_end(parts, side)
        parts.box((-end, end), (2.08, world.HEIGHT), _wall(side), CREAM, Material.WALL)
        for bay in range(world.BAYS):
            if bay in world.DOOR_BAYS:
                _add_doorway(parts, world.BAY_X[bay], side)
            else:
                _add_window_wall(parts, world.BAY_X[bay], side)
                _add_luggage_rack(parts, world.BAY_X[bay], side)
                _add_benches(parts, world.BAY_X[bay], side)
        rail = translate(0, 2.12, side * 0.42) @ rotate_z(math.pi / 2)
        rail = rail @ scale(0.035, world.LENGTH, 0.035)
        parts.add(CYLINDER, rail, STEEL, Material.METAL, "pole")
    return parts.arrays()


def _wall(side):
    """From where to where the wall on this side goes."""
    return side * world.HALF_WIDTH - 0.03, side * world.HALF_WIDTH + 0.03


def _add_end(parts, end):
    """The wall at one end of the coach, and the door in it, which is always shut."""
    x = end * (world.LENGTH / 2)
    across = (-world.HALF_WIDTH, world.HALF_WIDTH)
    parts.box((x - 0.03, x + 0.03), (0, world.HEIGHT), across, CREAM, Material.WALL)
    door = (x - end * 0.06, x - end * 0.03)
    parts.box(door, (0, 2.05), (-0.42, 0.42), (0.13, 0.20, 0.28), Material.WALL)


def _add_doorway(parts, x, side):
    """What stands around a door. The door itself moves; see _add_door."""
    for end in (-1, 1):
        post = span(x + end * 0.72, x + end * 1.0)
        parts.box(post, (0, 2.08), _wall(side), CREAM, Material.WALL)
        pole = translate(x + end * 0.97, world.HEIGHT / 2, side * 0.50)
        pole = pole @ scale(0.045, world.HEIGHT, 0.045)
        parts.add(CYLINDER, pole, STEEL, Material.METAL, "pole")
    outside = (side * (world.HALF_WIDTH + 0.10), side * (world.HALF_WIDTH + 0.12))
    parts.box((x - 0.72, x + 0.72), (-0.02, 2.08), outside, BLACK, Material.NIGHT, "window")


def _add_window_wall(parts, x, side):
    """A bay's wall with two barred windows."""
    parts.box((x - 1, x + 1), (0, 0.98), _wall(side), CREAM, Material.WALL)
    parts.box((x - 1, x + 1), (1.78, 2.08), _wall(side), CREAM, Material.WALL)
    for upright in ((x - 1, x - 0.82), (x - 0.08, x + 0.08), (x + 0.82, x + 1)):
        parts.box(upright, (0.98, 1.78), _wall(side), CREAM, Material.WALL)
    glass = (side * (world.HALF_WIDTH + 0.01), side * (world.HALF_WIDTH + 0.03))
    bar = (side * (world.HALF_WIDTH - 0.05), side * (world.HALF_WIDTH - 0.03))
    for window in ((x - 0.82, x - 0.08), (x + 0.08, x + 0.82)):
        parts.box(window, (0.98, 1.78), glass, BLACK, Material.GLASS, "window")
        for y in (1.18, 1.38, 1.58):
            parts.box(window, (y - 0.012, y + 0.012), bar, FRAME, Material.METAL, "window")


def _add_luggage_rack(parts, x, side):
    for i in range(4):
        z = side * (world.HALF_WIDTH - 0.06 - 0.10 * i)
        rod = translate(x, 1.90 + 0.012 * i, z) @ rotate_z(math.pi / 2)
        parts.add(CYLINDER, rod @ scale(0.022, 1.96, 0.022), STEEL, Material.METAL)
    depth = span(side * world.HALF_WIDTH, side * (world.HALF_WIDTH - 0.38))
    for end in (-0.94, 0.94):
        bracket = (x + end - 0.012, x + end + 0.012)
        parts.box(bracket, (1.86, 1.90), depth, FRAME, Material.METAL)


def _add_benches(parts, x, side):
    """Two benches that face each other, each with a pole at the aisle."""
    depth = span(side * 0.40, side * (world.HALF_WIDTH - 0.03))
    for end in (-1, 1):
        seat = span(x + end * 0.50, x + end * 0.92)
        parts.soft_box(seat, (0.37, 0.455), depth, BLUE, Material.BENCH)
        back = span(x + end * 0.93, x + end * 0.99)
        parts.soft_box(back, (0.30, 0.70), depth, BLUE, Material.BENCH)
        parts.soft_box(back, (0.71, 1.09), depth, BLUE, Material.BENCH)
        leg = span(x + end * 0.55, x + end * 0.60)
        leg_z = span(side * 0.44, side * 0.48)
        parts.box(leg, (0, 0.38), leg_z, (0.12, 0.12, 0.13), Material.METAL)
        pole = translate(x + end * 0.96, 1.45, side * 0.42) @ scale(0.04, 2.3, 0.04)
        parts.add(CYLINDER, pole, STEEL, Material.METAL, "pole")


def scene_parts(scene):
    """What stays the same while the lights are on: lamps, people, bags and doors."""
    parts = Parts()
    for x, level in zip(world.BAY_X, scene.lamps):
        _add_lamps(parts, x, level)
    for person in scene.people:
        _add_person(parts, person)
    for bag in scene.bags:
        _add_bag(parts, bag)
    for bay, opened in zip(world.DOOR_BAYS, scene.doors):
        for side in (-1, 1):
            _add_door(parts, world.BAY_X[bay], side, opened * 0.68)
    return parts.arrays()


def _add_lamps(parts, x, level):
    """The two lamps of a bay, each a box with a lit panel under it."""
    glow = 0.12 + 0.80 * min(level, 1.0)
    colour = (glow * 0.62, glow * 0.84, glow)
    top = world.HEIGHT
    for side in (-1, 1):
        z = side * LAMP_Z
        case = (x - 0.50, x + 0.50), (top - 0.05, top), (z - 0.08, z + 0.08)
        panel = (x - 0.45, x + 0.45), (top - 0.08, top - 0.05), (z - 0.05, z + 0.05)
        parts.box(*case, (0.30, 0.31, 0.30))
        parts.box(*panel, colour, Material.LAMP)


def _add_door(parts, x, side, opened):
    """Two leaves that slide behind the wall. opened: how far each has moved, in metres."""
    leaf_z = span(side * (world.HALF_WIDTH + 0.035), side * (world.HALF_WIDTH + 0.07))
    glass_z = span(side * (world.HALF_WIDTH + 0.025), side * (world.HALF_WIDTH + 0.035))
    for end in (-1, 1):
        leaf = span(x + end * opened, x + end * (opened + 0.72))
        parts.box(leaf, (0, 2.08), leaf_z, (0.13, 0.24, 0.34), Material.WALL, "door")
        if end > 0:
            glass = (x + end * (opened + 0.20), x + opened + 0.52)
        else:
            glass = (x - opened - 0.52, x - opened - 0.20)
        parts.box(glass, (1.15, 1.70), glass_z, BLACK, Material.GLASS, "window")


def body_of(person):
    """Which of the bodies in people.npz this person has. Women (long hair) wear a kurta, a salwar
    kameez or a saree."""
    if person.kind != "passenger":
        return "man"
    if person.long_hair:
        in_saree = person.trousers == 2 and person.shape == 1
        return "f3" if in_saree else f"f{person.shape}"
    if person.shape == 1:
        return ("m1", "m4", "m3")[person.trousers]
    return f"m{person.shape}"


def _clothes(person, body):
    """-> the colour and material of each part of a body"""
    shirt, accent = world.SHIRTS[person.shirt], ACCENT[person.shirt]
    in_saree = body in ("f2", "f3")
    if body in ("m3", "m4"):
        legs = PALE
    elif body == "f1":
        legs = accent
    else:
        legs = TROUSERS[person.trousers]
    if body == "m0":
        shirt_material = Material.CHECKED_SHIRT
    elif body.startswith("m"):
        shirt_material = Material.SHIRT
    else:
        shirt_material = Material.CLOTH
    return {
        "legs": (legs, Material.CLOTH),
        "dark": ((0.045, 0.030, 0.022), Material.SKIN),
        "skirt": (shirt, Material.CLOTH),
        "shirt": (accent if in_saree else shirt, shirt_material),
        "wrap": (shirt if in_saree else accent, Material.CLOTH),
        "skin": (SKIN_COLOURS[person.skin], Material.SKIN),
        "hair": (GREY_HAIR if body[1] == "3" else DARK_HAIR, Material.HAIR),
        "eye": ((0.62, 0.60, 0.56), Material.SKIN),
    }


def _add_person(parts, person):
    """The upper body is placed by itself, so that someone seated can turn towards the player."""
    body = body_of(person)
    if person.standing:
        pose, feet_yaw, twist = "stand", person.yaw, 0
    else:
        pose = "slump" if person.slumped and person.kind == "passenger" else "sit"
        feet_yaw = world.SEATS[person.seat].yaw
        twist = person.yaw - feet_yaw
    name = f"{body}/{pose}/"
    lower = translate(person.x, 0, person.z) @ rotate_y(feet_yaw)
    hip = HIPS[name]
    upper = lower @ translate(hip[0], 0, hip[2]) @ rotate_y(twist) @ translate(-hip[0], 0, -hip[2])

    for part, (colour, material) in _clothes(person, body).items():
        if name + part not in BODY_SHAPE:
            continue
        if name + part in PAINTED:  # the man
            colour = (1.1, 1.14, 1.16) if part == "skin" else (1, 1, 1)
            material = Material.WET_SHIRT if part == "shirt" else material
        matrix = lower if part in ("legs", "dark", "skirt") else upper
        parts.add(BODY_SHAPE[name + part], matrix, colour, material, person.kind)


def _add_bag(parts, bag):
    place = translate(bag.x, bag.y, bag.z)
    if bag.shape == world.PLASTIC_BAG:
        matrix = place @ rotate_y(math.pi / 2)
        shape, colour = BODY_SHAPE["bag/his/bag"], (0.85, 0.87, 0.84)
        parts.add(shape, matrix, colour, Material.PLASTIC, "bag")
        return
    shape, size = (
        (ROUND, (0.24, 0.42, 0.34)),
        (ROUND, (0.18, 0.26, 0.34)),
        (BOX, (0.32, 0.26, 0.40)),
    )[bag.shape]
    matrix = place @ translate(0, size[1] / 2, 0) @ scale(*size)
    parts.add(shape, matrix, world.BAG_COLOURS[bag.colour], Material.CLOTH, "bag")


def moving_parts(fan, swing):
    """The fans, turned to this angle, and the hand straps, swinging by this one."""
    parts = Parts()
    for bay in world.SEAT_BAYS:
        _add_fan(parts, translate(world.BAY_X[bay], world.HEIGHT - 0.22, 0), fan)
    for i in range(24):
        x, side = -8.4 + i * 0.73, (-1, 1)[i % 2]
        angle = swing * (1 + 0.25 * math.sin(i * 2.4))  # no two swing alike
        _add_strap(parts, translate(x, 2.12, side * 0.42) @ rotate_z(angle))
    return parts.arrays()


def _add_fan(parts, place, angle):
    rod = place @ translate(0, 0.11, 0) @ scale(0.05, 0.22, 0.05)
    parts.add(CYLINDER, rod, (0.10, 0.10, 0.11), Material.METAL, "fan")
    hub = place @ scale(0.20, 0.10, 0.20)
    parts.add(CYLINDER, hub, (0.13, 0.13, 0.14), kind="fan")
    for i in range(3):
        blade = place @ rotate_y(angle + i * 2 * math.pi / 3) @ translate(0.30, 0, 0)
        blade = blade @ rotate_x(0.25) @ scale(0.44, 0.015, 0.17)
        parts.add(BOX, blade, (0.24, 0.23, 0.20), kind="fan")


def _add_strap(parts, place):
    """A strap with a square handle."""
    strap = place @ translate(0, -0.13, 0) @ scale(0.025, 0.26, 0.012)
    parts.add(BOX, strap, (0.30, 0.29, 0.25), kind="pole")
    left, right = (-0.06, -0.32, 0.02, 0.13), (0.06, -0.32, 0.02, 0.13)
    bottom, top = (0, -0.385, 0.14, 0.02), (0, -0.26, 0.14, 0.02)
    for x, y, width, height in (left, right, bottom, top):
        bar = place @ translate(x, y, 0) @ scale(width, height, 0.02)
        parts.add(BOX, bar, (0.62, 0.62, 0.58), kind="pole")


# ---- drawing


class Batch(NamedTuple):
    """All copies of one shape, on the graphics card."""

    copies: moderngl.Buffer
    picture: moderngl.VertexArray  # draws them in the picture
    shadow: moderngl.VertexArray  # draws them in a shadow picture
    corners: int
    count: int


def _bytes(matrix):
    """As OpenGL wants it: column by column."""
    return matrix.T.astype("f4").tobytes()


class Renderer:
    def __init__(self):
        backend = {} if sys.platform == "win32" else {"backend": "egl"}
        self.gl = moderngl.create_context(standalone=True, **backend)
        self.coach_program = self._program("coach.vert", "coach.frag")
        self.shadow_program = self._program("shadow.vert", "shadow.frag")
        self.finish_program = self._program("finish.vert", "finish.frag")
        self._make_targets()

        simple = [_box(), _cylinder(), _rounded(), _rounded(0.22)]
        white = ((0, 0), (0, 3))  # three more columns: the colour, 1
        shapes = [np.pad(shape, white, constant_values=1) for shape in simple]
        shapes += BODY_PARTS.values()
        self.shapes = [(self.gl.buffer(shape.tobytes()), len(shape)) for shape in shapes]
        self.batches = {"coach": self._upload(coach_parts()), "scene": [], "moving": []}

        self.projection = projection()
        self.lamp_views = lamp_matrices()
        self.coach_program["lamp_views"].write(b"".join(map(_bytes, self.lamp_views)))
        self.coach_program["shadows"].value = 2
        self.finish_program["picture"].value = 0
        self.finish_program["depth"].value = 1
        self.finish_program["lens"].value = (1 / self.projection[0, 0], 1 / self.projection[1, 1])

    def _program(self, vertex, fragment):
        folder = HERE / "shaders"
        return self.gl.program(
            vertex_shader=(folder / vertex).read_text(encoding="utf8"),
            fragment_shader=(folder / fragment).read_text(encoding="utf8"),
        )

    def _make_targets(self):
        """The textures that are drawn into."""
        gl = self.gl
        height, width = RESOLUTION
        size = (width * SUPERSAMPLE, height * SUPERSAMPLE)

        # the first pass: light, kinds and depth
        self.light = gl.texture(size, 4, dtype="f2")
        self.light.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        self.light.repeat_x = self.light.repeat_y = False
        self.kinds = gl.texture(size, 4)
        self.depth = gl.depth_texture(size)
        self.depth.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.depth.repeat_x = self.depth.repeat_y = False
        self.depth.compare_func = ""
        self.first_pass = gl.framebuffer([self.light, self.kinds], self.depth)

        # the second pass: the finished picture
        self.finished = gl.texture(size, 4)
        self.second_pass = gl.framebuffer([self.finished])
        self.whole_picture = gl.vertex_array(self.finish_program, [])

        # the shadow pictures of all lamps side by side, in 3 rows of 6
        self.shadows = gl.depth_texture((6 * SHADOW_SIZE, 3 * SHADOW_SIZE))
        self.shadows.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.shadows.compare_func = "<="
        self.shadow_pass = gl.framebuffer(depth_attachment=self.shadows)

    def _upload(self, arrays, old=()):
        """arrays: for each shape, the rows of its copies. old: the Batches these replace."""
        for batch in old:
            batch.picture.release()
            batch.shadow.release()
            batch.copies.release()
        batches = []
        for (shape, corners), rows in zip(self.shapes, arrays, strict=True):
            if not len(rows):
                continue
            copies = self.gl.buffer(rows.tobytes())
            matrix = "row_x", "row_y", "row_z"
            picture = self.gl.vertex_array(
                self.coach_program,
                [
                    (shape, "3f 3f 3f", "position", "normal", "tone"),
                    (copies, "4f 4f 4f 4f 2f/i", *matrix, "colour", "what"),
                ],
            )
            shadow = self.gl.vertex_array(
                self.shadow_program,
                [(shape, "3f 24x", "position"), (copies, "4f 4f 4f 24x/i", *matrix)],
            )
            batches.append(Batch(copies, picture, shadow, corners, len(rows)))
        return batches

    def set_scene(self, scene, seed=0):
        """Everything drawn from now on shows this scene. seed: which stains and lamps outside."""
        self.batches["scene"] = self._upload(scene_parts(scene), self.batches["scene"])
        self.coach_program["lamps"].value = tuple(scene.lamps)
        self.coach_program["seed"].value = float(seed % 97)

        self.shadow_pass.use()
        self.shadow_pass.clear(depth=1.0)
        self.gl.enable(moderngl.DEPTH_TEST)
        for i, view in enumerate(self.lamp_views):
            if scene.lamps[i // 2] <= 0:
                continue
            corner = i % 6 * SHADOW_SIZE, i // 6 * SHADOW_SIZE
            self.shadow_pass.viewport = (*corner, SHADOW_SIZE, SHADOW_SIZE)
            self.shadow_program["view"].write(_bytes(view))
            for batch in self.batches["coach"] + self.batches["scene"]:
                batch.shadow.render(
                    moderngl.TRIANGLES, vertices=batch.corners, instances=batch.count
                )

    def draw(self, x, z, yaw, pitch, fan, time, eye=EYE):
        """The scene from this place. fan: the angle of the fans.
        time: seconds, for the straps and the world outside.
        -> picture uint8 [144, 256, 3], kinds uint8 [144, 256] (indices into KINDS)"""
        moving = moving_parts(fan, 0.10 * math.sin(time * 3.1))
        self.batches["moving"] = self._upload(moving, self.batches["moving"])
        view = self.projection @ view_matrix(x, eye, z, yaw, pitch)
        self.coach_program["view"].write(_bytes(view))
        self.coach_program["eye"].value = (x, eye, z)
        self.coach_program["time"].value = time

        self.shadows.use(2)
        self.first_pass.use()
        self.first_pass.clear(0, 0, 0, 1)
        self.gl.enable(moderngl.DEPTH_TEST)
        for batches in self.batches.values():
            for batch in batches:
                batch.picture.render(
                    moderngl.TRIANGLES, vertices=batch.corners, instances=batch.count
                )

        self.light.build_mipmaps()
        self.second_pass.use()
        self.gl.disable(moderngl.DEPTH_TEST)
        self.light.use(0)
        self.depth.use(1)
        self.whole_picture.render(moderngl.TRIANGLES, vertices=3)
        return self._read_picture(), self._read_kinds()

    def _read_picture(self):
        """The finished picture, averaged down and the right way up."""
        height, width = RESOLUTION
        pixels = np.frombuffer(self.finished.read(), np.uint8)
        pixels = pixels.reshape(height, SUPERSAMPLE, width, SUPERSAMPLE, 4)[..., :3]
        total, samples = pixels.astype(np.uint16).sum((1, 3)), SUPERSAMPLE * SUPERSAMPLE
        return ((total + samples // 2) // samples).astype(np.uint8)[::-1].copy()

    def _read_kinds(self):
        height, width = RESOLUTION
        kinds = np.frombuffer(self.kinds.read(), np.uint8)
        kinds = kinds.reshape(height * SUPERSAMPLE, width * SUPERSAMPLE, 4)
        return kinds[::SUPERSAMPLE, ::SUPERSAMPLE, 0][::-1].copy()


# ---- what the model is told about the man


def _covered(cells, low, high):
    """How much of each of these cells in a row lies between low and high, in cells."""
    cell = np.arange(cells)
    return np.clip(np.minimum(cell + 1, high) - np.maximum(cell, low), 0, 1)


def threat_map(scene, x, z, yaw, pitch, eye=EYE):
    """What the model is told about the man: float [3, 9, 16]. Channel 0 is how much of each cell
    his outline covers, 1 how near he is, 2 whether he stands. It comes from the game state alone,
    so whatever hides him is ignored."""
    told = np.zeros((3, 9, 16), np.float32)
    man = scene.man()
    if man is None:
        return told

    # points on a flat figure that faces the viewer
    towards = math.atan2(man.z - z, man.x - x)
    height = 1.72 if man.standing else 1.36
    y, across = np.meshgrid(
        np.linspace(0.05, height, 24), np.linspace(-0.24, 0.24, 9), indexing="ij"
    )
    figure = (
        man.x - across * math.sin(towards),
        y,
        man.z + across * math.cos(towards),
        np.ones_like(y),
    )
    points = np.stack(figure, -1).reshape(-1, 4)
    points = points @ (projection() @ view_matrix(x, eye, z, yaw, pitch)).T
    points = points[points[:, 3] > 0.05]  # in front of the camera
    if not len(points):
        return told

    # the cells inside its outline
    across, up = points[:, 0] / points[:, 3], points[:, 1] / points[:, 3]
    left, right = (across.min() + 1) * 8, (across.max() + 1) * 8
    top, bottom = (1 - up.max()) * 4.5, (1 - up.min()) * 4.5
    covered = np.outer(_covered(9, top, bottom), _covered(16, left, right))
    distance = math.hypot(man.x - x, man.z - z)
    told[0] = covered
    told[1] = covered * min(1.0, 1.0 / max(0.5, distance))
    told[2] = covered * float(man.standing)
    return told
