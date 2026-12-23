"""How good a picture is: against the real one, and on people's heads.

Scores are in dB, on brightened pictures (the square roots the networks work with), over the whole
picture or over the pixels of one kind of thing.
"""

import math

import numpy as np

from .render import KIND

HEAD = 48  # pixels: the side of a square around a head


def _brighten(pictures):
    return np.sqrt(np.asarray(pictures, "f4") / 255)


def db(pictures, real, mask=None):
    """dB between uint8 pictures: higher is closer. mask: which pixels count"""
    error = (_brighten(pictures) - _brighten(real)) ** 2
    if mask is not None:
        error = error[mask]
    if not error.size:
        return float("nan")
    return -10 * math.log10(max(float(error.mean()), 1e-9))


def find_heads(kinds, rng):
    """For each picture with people: a square around somebody's head, his in half of the pictures
    that show him. A head is taken to be the top of a person's outline.
    kinds: what each pixel shows [n, height, width] -> [(number of the picture, top, left)]"""
    found = []
    for number, kind in enumerate(kinds):
        him = kind == KIND["man"]
        people = him | (kind == KIND["passenger"]) | (kind == KIND["lookalike"])
        shown = him if him.sum() > 60 and rng.random() < 0.5 else people
        if shown.sum() < 60:
            continue
        height, width = kind.shape
        x = int(rng.choice(np.flatnonzero(shown.any(0))))
        # the highest point close by, not a shoulder
        near = np.arange(max(0, x - 8), min(width, x + 9))
        tops = np.where(shown[:, near].any(0), shown[:, near].argmax(0), 999)
        x, y = int(near[tops.argmin()]), int(tops.min()) + 8
        top = min(max(y - HEAD // 2, 0), height - HEAD)
        left = min(max(x - HEAD // 2, 0), width - HEAD)
        found.append((number, top, left))
    return found


def _detail(picture):
    """Each pixel against its four neighbours."""
    x = _brighten(picture).mean(-1)
    return x[1:-1, 1:-1] * 4 - x[:-2, 1:-1] - x[2:, 1:-1] - x[1:-1, :-2] - x[1:-1, 2:]


def sharpness(pictures, real, squares, size=HEAD):
    """How much of the fine detail in these squares survives, in the right place: 1 is all of it."""
    kept, total = 0, 0
    for number, top, left in squares:
        square = number, slice(top, top + size), slice(left, left + size)
        detail, truth = _detail(pictures[square]), _detail(real[square])
        kept += (detail * truth).sum()
        total += (truth * truth).sum()
    return float(kept / max(1e-9, total))
