"""What the next-frame network is told about each of the 9 x 16 cells of a picture.

All of it is worked out from the state of the game, never from a picture:

threat   where the man appears: render.threat_map
place    which spot of the empty coach the cell looks at
crowd    who and what stands there, and what they look like
light    how brightly the lamps light it

A pose is x, z, yaw, pitch, eye height. A row of `things` (clips.things) is one person, bag or lamp;
its columns are named below. The leading dimensions "..." may be anything, for example windows and
pictures.
"""

import math

import torch

ROWS, COLUMNS = 9, 16

# the coach and the camera, as in world.py and render.py
SHELL = (9.0, 2.6, 1.6)  # half its length, its height, half its width, in metres
FIELD_OF_VIEW = math.radians(75.0)  # across the picture
LAMP_HEIGHT, LAMP_SIDE = 2.45, 0.57  # metres above the floor, and to each side of the middle

# the columns of a row of `things`
PRESENT, KIND, X, Z, YAW, LOW, HIGH, HALF_WIDTH = range(8)
LAMP_LEVEL = Z  # a lamp has its brightness there
PERSON, BAG, LAMP = 0, 1, 2  # the values of KIND
LOOKS_START = 8  # the first of them says whether it is the man, or his bag
# numbers: that, standing, slumped, colour (3), trousers, skin, and which of ten bodies or four bags
LOOKS = 22
THING = LOOKS_START + LOOKS

# how many channels each map has
THREAT = 3
WAVES = (  # wavelengths in metres along, up and across the coach
    (36.0, 12.0, 4.0, 1.5),
    (5.2, 2.0, 0.8),
    (6.4, 2.0, 0.8),
)
PLACE = 2 * sum(map(len, WAVES)) + 9
CROWD = 2 * (7 + LOOKS)
LIGHT = 4


def told(channels, threat, pose, things):
    """All that comes with pictures, `channels` in all: a network is told the first one, two, three
    or four maps.
    threat [..., 3, 9, 16], pose [..., 5], things [..., n, THING] -> [..., channels, 9, 16]"""
    maps = [threat]
    if channels > THREAT:
        maps.append(place_map(pose))
    if channels > THREAT + PLACE:
        maps.append(crowd_map(pose, things))
    if channels > THREAT + PLACE + CROWD:
        maps.append(light_map(pose, things))
    return torch.cat(maps, -3) if len(maps) > 1 else threat


# ---- the camera


def _camera(pose):
    """-> where the camera is, and its forward, right and up. Each is x, y, z."""
    x, z, yaw, pitch, eye = pose.float().unbind(-1)
    forward = yaw.cos() * pitch.cos(), pitch.sin(), yaw.sin() * pitch.cos()
    right = -yaw.sin(), torch.zeros_like(yaw), yaw.cos()
    up = (
        right[1] * forward[2] - right[2] * forward[1],
        right[2] * forward[0] - right[0] * forward[2],
        right[0] * forward[1] - right[1] * forward[0],
    )
    return (x, eye, z), forward, right, up


def _look_at_shell(pose):
    """Where the ray through the middle of each cell meets the walls, floor or ceiling of the coach.
    -> camera, ray and point [..., 3, 9, 16], distance [..., 1, 9, 16]"""
    device = pose.device
    half = math.tan(FIELD_OF_VIEW / 2)
    across = ((torch.arange(COLUMNS, device=device) + 0.5) / COLUMNS * 2 - 1) * half
    upward = (1 - (torch.arange(ROWS, device=device) + 0.5) / ROWS * 2) * half * ROWS / COLUMNS
    upward, across = torch.meshgrid(upward, across, indexing="ij")
    position, forward, right, up = _camera(pose[..., None, None, :])
    ray = [forward[i] + across * right[i] + upward * up[i] for i in range(3)]
    ray = torch.stack(ray, -3)
    ray = ray / ray.norm(dim=-3, keepdim=True)
    camera = torch.stack([part.expand(ray[..., 0, :, :].shape) for part in position], -3)

    low = torch.tensor((-SHELL[0], 0.0, -SHELL[2]), device=device)[:, None, None]
    high = torch.tensor(SHELL, device=device)[:, None, None]
    ahead = ray > 0
    room = torch.where(ahead, high - camera, low - camera)
    speed = torch.where(ahead, ray.clamp(min=1e-6), ray.clamp(max=-1e-6))
    distance = (room / speed).amin(-3, keepdim=True).clamp(0.05, 30)
    return camera, ray, camera + distance * ray, distance


# ---- the maps


def place_map(pose):
    """Which spot of the empty coach each cell looks at, from the camera alone: waves of the point
    where its ray meets the shell, where the camera stands, the ray, and how near the point is. It
    says nothing about people, bags or doors.
    -> [..., PLACE, 9, 16]"""
    circle = 2 * math.pi
    camera, ray, point, distance = _look_at_shell(pose)
    channels = []
    for axis, wavelengths in enumerate(WAVES):
        for wavelength in wavelengths:
            angle = point[..., axis, :, :] * circle / wavelength
            channels += [torch.sin(angle), torch.cos(angle)]
    for wavelength in (36, 6):
        angle = camera[..., 0, :, :] * circle / wavelength
        channels += [torch.sin(angle), torch.cos(angle)]
    channels.append(camera[..., 2, :, :] / SHELL[2])
    return torch.cat((torch.stack(channels, -3), ray, 1 / (1 + distance)), -3)


def crowd_map(pose, things):
    """Who and what stands where in a picture, whatever hides them. For the nearest person of each
    cell, then for the nearest bag: how much of the cell the outline covers, how near it is, which
    way it faces as the camera sees it, its looks, and which part of it the cell shows: how far to
    its side, how high up it (0 feet, 1 top of the head), and how tall it appears.
    -> [..., CROWD, 9, 16]"""
    rows = things.float()
    left, right, top, bottom, distance = _outlines(pose, rows)
    present, kind = rows[..., PRESENT, None, None], rows[..., KIND, None, None]
    column = torch.arange(COLUMNS, device=pose.device)
    row = torch.arange(ROWS, device=pose.device)
    cover = _overlap(row, top, bottom)[..., None] * _overlap(column, left, right)[..., None, :]
    cover = cover * present  # [..., n, 9, 16]
    near = 1 / distance

    # what is the same in all cells of a thing [..., n, 4 + LOOKS]
    facing = rows[..., YAW, None] - pose[..., None, None, 2].float()
    looks = [
        torch.ones_like(distance),
        1 / distance.clamp(min=0.5) * 0.5,
        facing.sin(),
        facing.cos(),
    ]
    looks = torch.stack(looks, -1)[..., 0, :]
    looks = torch.cat((looks, rows[..., LOOKS_START:].expand(*looks.shape[:-1], LOOKS)), -1)

    # which part of the thing each cell shows [..., 3, n, 9, 16]
    height, width = (bottom - top).clamp(min=0.01), (right - left).clamp(min=0.01)
    aside = ((column + 0.5 - (left + right) / 2) / width * 2)[..., None, :]
    upward = ((bottom - row - 0.5) / height)[..., None]
    tall = (height / ROWS)[..., None]
    part = [value.clamp(-2, 2).expand(cover.shape) for value in (aside, upward, tall)]
    part = torch.stack(part, -4)

    count, channels = looks.shape[-2:]
    looks = looks.transpose(-1, -2)[..., None, None]
    looks = looks.expand(*looks.shape[:-4], channels, count, ROWS, COLUMNS)
    everything = torch.cat((looks, part), -4)  # [..., 7 + LOOKS, n, 9, 16]

    maps = []
    for wanted in (PERSON, BAG):
        covers = cover * (kind == wanted)
        nearest = torch.where(covers > 0.05, near[..., None], covers * 0.001)
        nearest = nearest.argmax(-3, keepdim=True)
        covers = covers.gather(-3, nearest)
        index = nearest[..., None, :, :, :].expand(*everything.shape[:-3], 1, ROWS, COLUMNS)
        maps.append(everything.gather(-3, index)[..., 0, :, :] * covers)
    return torch.cat(maps, -3)


def _outlines(pose, rows):
    """The outline of each thing in the picture, as if it were a flat board that faces the camera.
    -> left, right, top, bottom, in cells, and how far away it is in metres, each [..., n, 1]"""
    device = pose.device
    x, z, low, high, half = (rows[..., i, None] for i in (X, Z, LOW, HIGH, HALF_WIDTH))
    camera, forward, right, up = _camera(pose[..., None, None, :])
    dx, dz = x - camera[0], z - camera[2]
    distance = torch.hypot(dx, dz).clamp(min=1e-3)

    # points up both sides of the board, from the camera [..., n, 2 sides, 24 heights]
    side = torch.tensor([-1.0, 1.0], device=device)[:, None]
    steps = torch.linspace(0, 1, 24, device=device)
    point_y = (low + (high - low) * steps)[..., None, :] - camera[1][..., None]
    point_x = dx[..., None] + -dz[..., None] / distance[..., None] * half[..., None] * side
    point_z = dz[..., None] + dx[..., None] / distance[..., None] * half[..., None] * side

    def along(axis):
        return (
            point_x * axis[0][..., None]
            + point_y * axis[1][..., None]
            + point_z * axis[2][..., None]
        )

    aside, upward, ahead = along(right), along(up), along(forward)
    in_front, half_view = ahead > 0.05, math.tan(FIELD_OF_VIEW / 2)
    ahead = ahead.clamp(min=0.05)
    column = (1 + aside / ahead / half_view) * COLUMNS / 2
    row = (1 - upward / ahead / half_view * COLUMNS / ROWS) * ROWS / 2

    def ends(value):
        first = torch.where(in_front, value, 1e6).flatten(-2).amin(-1)
        last = torch.where(in_front, value, -1e6).flatten(-2).amax(-1)
        return first[..., None], last[..., None]

    return *ends(column), *ends(row), distance


def _overlap(cell, start, end):
    """How much of each cell lies between start and end."""
    return (torch.minimum(cell + 1, end) - torch.maximum(cell, start)).clamp(0, 1)


def light_map(pose, things):
    """How brightly the lamps light the shell at each cell, and the air at the camera and 2 metres
    ahead: the falloff of the renderer, without shadows. Then the level of the nearest lamps.
    -> [..., LIGHT, 9, 16]"""
    camera, ray, point, _ = _look_at_shell(pose)
    rows = things.float()[..., None, None]  # [..., n, THING, 1, 1]
    on = rows[..., PRESENT, :, :] * (rows[..., KIND, :, :] == LAMP)
    x, level = rows[..., X, :, :], rows[..., LAMP_LEVEL, :, :]
    channels = []
    for place in (point, camera, camera + 2 * ray):
        dx = place[..., 0:1, :, :] - x
        dy = place[..., 1:2, :, :] - LAMP_HEIGHT
        dz = place[..., 2:3, :, :]
        shine = 0
        for side in (-1, 1):
            square = dx**2 + dy**2 + (dz - side * LAMP_SIDE) ** 2
            shine = shine + 0.5 / (0.35 + square * square.sqrt() * 0.5)
        channels.append((on * level * shine).sum(-3, keepdim=True).sqrt())
    near = on * torch.exp(-(((point[..., 0:1, :, :] - x) / 0.8) ** 2))
    total = near.sum(-3, keepdim=True).clamp(min=1e-3)
    return torch.cat((*channels, (near * level).sum(-3, keepdim=True) / total), -3)


def importance(crowd):
    """How much each cell counts in training: people more than the coach, him more, heads most.
    crowd: a crowd_map -> [..., 1, 9, 16]"""
    cover, him, upward = (crowd[..., i : i + 1, :, :] for i in (0, 4, 5 + LOOKS))
    return 1 + cover + 2 * him + 3 * cover * (upward > 0.72 * cover)
